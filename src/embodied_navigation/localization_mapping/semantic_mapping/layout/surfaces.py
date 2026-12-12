"""从同一验证切片的局部有限面与九自由度物体构造各层实测几何。"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import replace

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points

from ..hybrid_store.contact import horizontal_hull, polygon_rows
from ..hybrid_store.planes import plane_box_boundary
from .geometry import anchor_poses, nearest_footprints, point_in_polygon, records, ring_area
from .models import DerivedGeometry, Floor, LayoutObject, MeasuredFace, Stair, SupportSurface
from .models import VerifiedMapSnapshotLike
from .wall_sections import build_walls


def _refs(faces):
    return tuple(sorted({ref for face in faces for ref in face.evidence_refs}))


def _clip_observed(ring, bounds):
    """仅保留本验证体素实测包围盒内的轮廓，避免重复采用同源全局环。"""
    points = np.asarray(ring, dtype=float)
    for axis in range(3):
        for sign, bound in ((1, bounds[0][axis]), (-1, bounds[1][axis])):
            distances = sign * (points[:, axis] - bound)
            inside = distances >= -1e-8
            if np.all(inside):
                continue
            if not np.any(inside):
                return ()
            result = []
            for i, pt in enumerate(points):
                j = i - 1
                if inside[i] != inside[j]:
                    t = distances[j] / (distances[j] - distances[i])
                    result.append(points[j] + np.clip(t, 0., 1.) * (pt - points[j]))
                if inside[i]:
                    result.append(pt)
            points = np.asarray(result)
    return polygon_rows(points) if len(points) >= 3 else ()


def _face(source, poses, voxel_m):
    normal = np.asarray(source.normal_W, dtype=float)
    normal = normal / np.linalg.norm(normal)
    holes = ()
    boundary = "bounds_only"
    if len(source.local_polygon) >= 3:
        if source.anchor_id not in poses:
            return None
        transform = np.asarray(poses[source.anchor_id], dtype=float)
        outer = _clip_observed(transform_points(transform, np.asarray(source.local_polygon)), source.support_bounds_W)
        holes = tuple(h for ring in source.holes
                      if (h := _clip_observed(transform_points(transform, np.asarray(ring)), source.support_bounds_W)))
        boundary = "measured"
    else:
        outer = plane_box_boundary(source.center_W, normal, source.support_bounds_W)
        span = np.subtract(source.support_bounds_W[1], source.support_bounds_W[0])
        if max(span) <= voxel_m + 1e-7:
            boundary = "voxel_support"
    if len(outer) < 3:
        return None
    return MeasuredFace(source.surface_id, outer, holes, tuple(normal), source.anchor_id,
                        tuple(source.evidence_ids), source.first_ns, source.map_role,
                        source.plane_cov, boundary, source.physical_group_id)


def _inside_face(xy, face):
    return point_in_polygon(xy, face.outer_xyz, face.holes_xyz)


def _floor_groups(rows):
    groups = []
    for z, face in sorted(rows, key=lambda item: (item[0], item[1].surface_id)):
        if not groups or z - groups[-1][0][0] > 0.10:
            groups.append([])
        groups[-1].append((z, face))
    floors = []
    for group in groups:
        patches = tuple(f for _, f in group if f.boundary_source != "bounds_only")
        if not patches:
            continue
        areas = [ring_area(f.outer_xyz) - sum(ring_area(h) for h in f.holes_xyz) for f in patches]
        if sum(areas) < 0.8:
            continue
        zs = [np.mean(np.asarray(f.outer_xyz)[:, 2]) for f in patches]
        fid = "floor:" + min(f.physical_group_id or f.surface_id for f in patches)
        floors.append(Floor(fid, float(np.average(zs, weights=areas)), patches, _refs(patches)))
    names = [floor.floor_id for floor in floors]
    return tuple(replace(f, floor_id=f"{f.floor_id}:{i}") if names.count(f.floor_id) > 1 else f
                 for i, f in enumerate(floors))


def _floor_near(floors, xy, bottom):
    below = [floor for floor in floors if floor.z_m <= bottom + 0.15]
    if len(below) <= 1:
        return below[0] if below else None
    covered = [floor for floor in below if any(_inside_face(xy, p) for p in floor.patches)]
    return max(covered or below, key=lambda f: f.z_m, default=None)


def box_face(transform, half_axes, axis, sign):
    """按盒的局部轴选取一个有序面，保留翻转与倾斜姿态。"""
    indices = [j for j in range(3) if j != axis]
    local = np.zeros((4, 3))
    local[:, axis] = sign
    local[:, indices] = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    return transform_points(transform, local * half_axes)


def _object(source, floors):
    pose = np.asarray(source.T_W_object, dtype=float)
    half = np.asarray(source.half_axes_m)
    center = tuple(pose[:3, 3])
    bottom = ()
    top = None
    if source.shape_kind == "obb":
        axis = int(np.argmax(np.abs(pose[2, :3])))
        up_sign = np.sign(pose[2, axis])
        down = box_face(pose, half, axis, -up_sign)
        top = box_face(pose, half, axis, up_sign)
        corners = np.vstack((down, top))
        footprint = polygon_rows(horizontal_hull(corners, 0.0)[:, :2])
        bottom = polygon_rows(down)
        low = float(np.min(corners[:, 2]))
    else:
        # 椭球的正交投影仍是椭圆，不把外接盒的四个角算入占据域。
        projection = pose[:2, :3] * half
        vals, axes = np.linalg.eigh(projection @ projection.T)
        theta = np.linspace(0, 2 * math.pi, 64, endpoint=False)
        ring = np.column_stack((np.cos(theta), np.sin(theta))) * np.sqrt(np.maximum(vals, 0))
        footprint = polygon_rows(ring @ axes.T + pose[:2, 3])
        low = center[2] - np.linalg.norm(pose[2, :3] * half)
    floor = _floor_near(floors, center[:2], low)
    floor_id = floor.floor_id if floor else ""
    partial = any(getattr(e, "source_kind", "").startswith("habitat_mask_depth:") for e in source.evidence)
    # 可见盒未观测背面和底面，足迹只支持带不确定性的空间线索。
    obj = LayoutObject(source.entity_id, floor_id, center, footprint, () if partial else bottom, polygon_rows(pose),
                       tuple(half), tuple(source.orientation_observable), source.map_role,
                       tuple(source.semantic_p), tuple(e.event_id for e in source.evidence),
                       source.anchor_id, source.tau_first_ns, source.tau_last_ns,
                       source.shape_kind, source.generation,
                       tuple(sorted({e.capture_id for e in source.evidence})), partial)
    if top is None or partial:
        return obj, None
    label = max(source.semantic_p, key=lambda p: p[1], default=("", 0))[0].lower().replace("_", " ")
    tops = {"table": "tabletop", "desk": "tabletop", "counter": "countertop", "bed": "bed_top",
            "sofa": "seat", "bench": "seat", "cabinet": "cabinet_top", "shelf": "shelf"}
    kind = next((value for name, value in tops.items() if name in label.split()), None)
    normal = up_sign * pose[:3, axis]
    if kind is None or normal[2] < math.cos(math.radians(15)) or ring_area(top) < 0.06:
        return obj, None
    face = MeasuredFace(f"{obj.entity_id}:top", polygon_rows(top), (), tuple(normal),
                        obj.anchor_id, obj.evidence_refs, obj.first_ns, obj.map_role, boundary_source="obb")
    return obj, SupportSurface(face.surface_id, obj.entity_id, floor_id, face, kind, "obb")


def _tread_groups(treads):
    """以同一物理面和局部连通性拼合落入相邻体素的踏面，保留每个成员的有限边界。"""
    groups = defaultdict(list)
    for face, explicit in treads:
        if face.boundary_source == "bounds_only":
            continue
        key = face.physical_group_id or face.surface_id
        xy = tuple(p[:2] for p in face.outer_xyz)
        z = float(np.mean(np.asarray(face.outer_xyz)[:, 2]))
        matches = []
        for i, parts in enumerate(groups[key]):
            if any(abs(z - part_z) < 0.04 and nearest_footprints(xy, ring)[0] <= 0.015
                   for _, _, ring, part_z in parts):
                matches.append(i)
        group = [(face, explicit, xy, z)]
        for i in reversed(matches):
            group.extend(groups[key].pop(i))
        groups[key].append(group)
    steps = []
    for chunks in groups.values():
        for chunk in chunks:
            patches = tuple(item[0] for item in chunk)
            areas = [ring_area(f.outer_xyz) for f in patches]
            if sum(areas) < 0.05:
                continue
            center = np.average([np.mean(f.outer_xyz, axis=0) for f in patches], axis=0, weights=areas)
            points = np.concatenate([np.asarray(f.outer_xyz) for f in patches])
            steps.append((center, patches, any(item[1] for item in chunk), points))
    return sorted(steps, key=lambda t: (t[0][2], t[1][0].surface_id))


def _stair_groups(treads, risers, floors):
    steps = _tread_groups(treads)
    centers = np.array([row[0] for row in steps])
    consumed = set()
    stairs = []
    for i in range(len(steps)):
        if i in consumed:
            continue
        chain = [i]
        axis = None
        while True:
            delta = centers - centers[chain[-1]]
            advance = np.linalg.norm(delta[:, :2], axis=1)
            mask = (delta[:, 2] >= 0.08) & (delta[:, 2] <= 0.23) & (advance >= 0.18) & (advance <= 0.45)
            if axis is not None:
                mask &= delta[:, :2] @ axis >= advance * math.cos(math.radians(15))
            choices = []
            for j in np.flatnonzero(mask):
                if j in consumed:
                    continue
                direction = delta[j, :2] / advance[j]
                depths = [np.ptp(steps[k][3][:, :2] @ direction) for k in (chain[-1], j)]
                if all(0.18 - 1e-7 <= depth <= 0.45 + 1e-7 for depth in depths):
                    choices.append(j)
            if not choices:
                break
            j = min(choices, key=lambda idx: advance[idx])
            if axis is None:
                axis = delta[j, :2] / advance[j]
            chain.append(j)
        if len(chain) < 3:
            continue
        chain_centers = centers[chain]
        measured = []
        completed = 0
        for lo, hi in zip(chain_centers, chain_centers[1:]):
            mid = (lo + hi) / 2
            matches = []
            for f in risers:
                points = np.asarray(f.outer_xyz)
                if (abs(f.normal_W[:2] @ axis) > 0.9 and
                        np.linalg.norm(points.mean(axis=0)[:2] - mid[:2]) < 0.20 and
                        abs(points[:, 2].min() - lo[2]) < 0.06 and abs(points[:, 2].max() - hi[2]) < 0.06):
                    matches.append(f)
            measured.extend(matches)
            completed += bool(matches)
        # 普通台面、架板也可能逐级排列；由未标注面推断楼梯须有相邻立面逐级印证。
        if not all(steps[j][2] for j in chain) and completed != len(chain) - 1:
            continue
        patch_groups = tuple(steps[j][1] for j in chain)
        all_treads = tuple(f for group in patch_groups for f in group)
        representatives = tuple(max(group, key=lambda f: ring_area(f.outer_xyz)) for group in patch_groups)
        riser_faces = tuple(dict.fromkeys(measured))
        start = chain_centers[0]
        floor = _floor_near(floors, start[:2], start[2])
        stairs.append(Stair("stair_" + representatives[0].surface_id, floor.floor_id if floor else "",
                            representatives, riser_faces, tuple(axis), _refs(all_treads + riser_faces), patch_groups))
        consumed.update(chain)
    return tuple(stairs)


def derive_surfaces(snapshot: VerifiedMapSnapshotLike) -> DerivedGeometry:
    """仅在已提交的有效区间内投影结构与物体，家具支撑独立于行走支撑。"""
    poses = anchor_poses(snapshot)
    roles = []
    for item in records(snapshot.surfaces):
        if item.state != "verified" or item.first_ns > snapshot.key.as_of_ns:
            continue
        face = _face(item, poses, snapshot.voxel_m)
        if face is not None:
            roles.append((item, face))
    floors = _floor_groups((s.center_W[2], f) for s, f in roles
                           if s.role == "floor" and f.map_role == "permanent"
                           and f.normal_W[2] >= math.cos(math.radians(12)))
    objects, supports = [], []
    for obj in records(snapshot.objects):
        if (obj.state != "verified" or obj.tau_first_ns > snapshot.key.as_of_ns
                or (obj.tau_last_ns is not None and obj.tau_last_ns <= snapshot.key.as_of_ns)):
            continue
        result, support = _object(obj, floors)
        objects.append(result)
        if support:
            supports.append(support)
    ceilings = [(s.center_W[2], f) for s, f in roles if f.normal_W[2] < -0.97 and f.map_role == "permanent"]
    walls, treads, risers = [], [], []
    measured = defaultdict(list)
    furniture = {o.entity_id for o in objects}
    for source, face in roles:
        if source.role == "floor":
            continue
        up = face.normal_W[2]
        xy = source.center_W[:2]
        bottom = min(p[2] for p in face.outer_xyz)
        floor = _floor_near(floors, xy, bottom)
        if face.boundary_source != "bounds_only" and source.physical_group_id not in furniture:
            if source.role in ("support_surface", "other", "stair_tread") and up >= 0.966:
                treads.append((face, source.role == "stair_tread"))
            elif source.role in ("other", "stair_riser") and abs(up) <= 0.208:
                risers.append(face)
        if source.role == "wall" and face.map_role == "permanent" and abs(up) <= math.sin(math.radians(12)):
            walls.append((face, floor))
        elif source.role == "support_surface" and up >= math.cos(math.radians(15)) and face.boundary_source != "bounds_only":
            parent = source.physical_group_id or source.surface_id
            floor_id = floor.floor_id if floor else ""
            measured[parent, floor_id].append(SupportSurface(face.surface_id, parent, floor_id, face,
                                                             source=face.boundary_source))
    measured_supports = [item for group in measured.values()
                         if sum(ring_area(s.face.outer_xyz) - sum(ring_area(h) for h in s.face.holes_xyz)
                                for s in group) >= 0.06 for item in group]
    parents = {s.parent_id for s in measured_supports}
    supports = [s for s in supports if s.parent_id not in parents] + measured_supports
    return DerivedGeometry(floors, build_walls(walls, ceilings), tuple(supports), _stair_groups(treads, risers, floors), tuple(objects))
