"""用有限接触面、实墙与带孔房间计算空间关系并按空间桶增量更新。"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from ..hybrid_store.contact import contact_measurement, convex_clip
from .contact_union import combined_contact_coverage
from .geometry import footprint_overlap, nearest_footprints, ring_area, segments_cross
from .models import SpatialRelation
from .surfaces import box_face


def _edge(obj, predicate, other_id, evidence, key, *, certainty="confirmed", gap=None,
          overlap=None, start=0, end=None):
    if obj.visible_extent_only:
        certainty = "uncertain"
    until = [v for v in (obj.valid_until_ns, end) if v is not None]
    return SpatialRelation(obj.entity_id, predicate, other_id, tuple(sorted(set(obj.evidence_refs + evidence))),
                           max(obj.first_ns, start), min(until, default=None), key.pose_revision,
                           certainty, gap, overlap)


def _contacts(obj, geometry, key):
    if not obj.bottom_xyz:
        return []
    measured = []
    for surface in geometry.support_surfaces:
        if surface.floor_id == obj.floor_id and surface.parent_id != obj.entity_id:
            measured.append((surface.parent_id, surface.face))
    for floor in geometry.floors:
        if floor.floor_id == obj.floor_id:
            measured.extend((floor.floor_id, f) for f in floor.patches)
    by_parent = defaultdict(list)
    lower, upper = np.min(obj.footprint_xy, axis=0), np.max(obj.footprint_xy, axis=0)
    for parent_id, face in measured:
        if face.boundary_source == "bounds_only":
            continue
        points = np.asarray(face.outer_xyz)
        if np.any(points[:, :2].max(axis=0) < lower) or np.any(points[:, :2].min(axis=0) > upper):
            continue
        measurement = contact_measurement(points, obj.bottom_xyz, face.normal_W, face.holes_xyz)
        if measurement is None:
            continue
        lo, hi, ratio = measurement
        if lo >= -0.08 and hi <= 0.18 and ratio > 1e-9:
            by_parent[parent_id].append((lo, hi, ratio, face))
    edges = []
    for parent_id, measurements in by_parent.items():
        for strong in (True, False):
            selected = [m for m in measurements if not strong or (m[0] >= -0.03 and m[1] <= 0.06)]
            if not selected:
                continue
            ratio = max(m[2] for m in selected)
            if len(selected) > 1:
                ratio = combined_contact_coverage(obj.bottom_xyz, [m[3] for m in selected])
            if ratio < 0.5 - 1e-9:
                continue
            refs = tuple(sorted({r for _, _, _, f in selected for r in (*f.evidence_refs, f.surface_id)}))
            gap = max((g for lo, hi, _, _ in selected for g in (lo, hi)), key=abs)
            edges.append(_edge(obj, "on_top_of", parent_id, refs, key,
                               certainty="confirmed" if strong else "uncertain", gap=gap,
                               overlap=ratio, start=max(m[3].first_ns for m in selected)))
            break
    return edges


def _wall_edge(obj, wall, key):
    if obj.shape_kind != "obb" or (wall.face and wall.face.boundary_source == "bounds_only"):
        return None
    pose = np.asarray(obj.T_W_object)
    n = np.array((*wall.normal_xy, 0.))
    tangent = np.array([-n[1], n[0], 0.])
    origin = np.array((*wall.start_xy, 0.))
    if (pose[:3, 3] - origin) @ n < 0:
        return None
    scores = pose[:3, :3].T @ n
    axis = int(np.argmax(np.abs(scores)))
    if abs(scores[axis]) < math.cos(math.radians(20.)):
        return None
    side = box_face(pose, obj.half_axes_m, axis, -np.sign(scores[axis]))
    gaps = (side - origin) @ n
    if np.min(gaps) < -0.03 or np.max(gaps) > 0.12:
        return None

    def along_height(points):
        points = np.asarray(points)
        return np.column_stack(((points - origin) @ tangent, points[:, 2]))

    end = (np.asarray(wall.end_xy) - wall.start_xy) @ tangent[:2]
    bounds = ((0., wall.z_min_m), (end, wall.z_min_m), (end, wall.z_max_m), (0., wall.z_max_m))
    projected = along_height(side)
    finite_side = convex_clip(projected, bounds)
    if len(finite_side) < 3:
        return None
    faces = wall.patches or ((wall.face,) if wall.face else ())
    area = ring_area(finite_side)
    if faces:
        area = min(area, sum(footprint_overlap(finite_side, along_height(face.outer_xyz),
                                               [along_height(h) for h in face.holes_xyz]) for face in faces))
    if area <= 1e-8:
        return None
    return _edge(obj, "against_wall", wall.wall_id, wall.evidence_refs, key,
                 gap=float(np.min(gaps)), overlap=area/ring_area(projected),
                 start=wall.face.first_ns if wall.face else 0)


def _location_edges(obj, geometry, rooms, key):
    out = _contacts(obj, geometry, key)
    for wall in geometry.walls:
        if obj.floor_id == wall.floor_id:
            edge = _wall_edge(obj, wall, key)
            if edge:
                out.append(edge)
    area = ring_area(obj.footprint_xy)
    for room in rooms:
        if obj.floor_id != room.floor_id or area <= 0:
            continue
        ratio = min(1.0, footprint_overlap(obj.footprint_xy, room.outer_xy, room.holes_xy) / area)
        if ratio <= 1e-8:
            continue
        out.append(_edge(obj, "inside_room", room.room_id, room.evidence_refs, key,
                         certainty="confirmed" if ratio >= 0.7 else "uncertain",
                         overlap=ratio, start=key.as_of_ns))
    return out


def _separated(a, b, p, q, walls, doors):
    for wall in walls:
        if wall.floor_id != a.floor_id:
            continue
        if wall.z_min_m > max(a.center_W[2], b.center_W[2]) or wall.z_max_m < min(a.center_W[2], b.center_W[2]):
            continue
        if segments_cross(p, q, wall.start_xy, wall.end_xy):
            return True
    for door in doors:
        if door.floor_id != a.floor_id:
            continue
        n = np.asarray(door.normal_xy)
        c = np.asarray(door.center_xy)
        delta = door.width_m * 0.5 * np.array([-n[1], n[0]])
        if (np.asarray(a.center_W[:2]) - c) @ n * ((np.asarray(b.center_W[:2]) - c) @ n) >= 0:
            continue
        if segments_cross(a.center_W[:2], b.center_W[:2], c-delta, c+delta):
            return True
    return False


def _near_edge(a, b, local_a, local_b, geometry, doors, key):
    if not a.floor_id or a.floor_id != b.floor_id:
        return ()
    for rows, other in ((local_a, b), (local_b, a)):
        if any(r.predicate == "on_top_of" and r.object_id == other.entity_id for r in rows):
            return ()
    memberships = [{r.object_id for r in rows if r.predicate == "inside_room" and r.certainty == "confirmed"}
                   for rows in (local_a, local_b)]
    if all(memberships) and not memberships[0].intersection(memberships[1]):
        return ()
    gap, p, q = nearest_footprints(a.footprint_xy, b.footprint_xy)
    if gap > 0.75 or _separated(a, b, p, q, geometry.walls, doors):
        return ()
    return tuple(_edge(subject, "next_to", other.entity_id, other.evidence_refs, key,
                       certainty="uncertain" if other.visible_extent_only else "confirmed",
                       gap=float(gap), start=other.first_ns, end=other.valid_until_ns)
                 for subject, other in ((a, b), (b, a)))


def _tiles(obj, pad=0.0):
    points = np.asarray(obj.footprint_xy)
    lower = np.floor(points.min(axis=0) - pad).astype(int)
    upper = np.floor(points.max(axis=0) + pad).astype(int)
    for x in range(lower[0], upper[0] + 1):
        for y in range(lower[1], upper[1] + 1):
            yield (obj.floor_id, x, y)


class RelationIndex:
    """保留每个物体的空间桶、局部关系及有限邻居边，发布不可变结果。"""

    def __init__(self):
        self._objects = {}
        self._tiles = defaultdict(set)
        self._local = {}
        self._pairs = {}
        self._neighbors = defaultdict(set)
        self._context = None

    def update(self, geometry, rooms, doors, snapshot_key):
        objects = {obj.entity_id: obj for obj in geometry.objects if len(obj.footprint_xy) >= 3}
        key = snapshot_key
        context = (key.map_id, key.session_id, key.epoch, key.config_digest, key.pose_revision,
                   geometry.floors, geometry.walls, geometry.support_surfaces, tuple(rooms), tuple(doors))
        changed = {i for i in objects.keys() | self._objects.keys() if objects.get(i) != self._objects.get(i)}
        if context != self._context:
            changed.update(objects)
        self._context = context
        for i in changed:
            old = self._objects.get(i)
            if old is not None:
                for tile in _tiles(old):
                    bucket = self._tiles[tile]
                    bucket.discard(i)
                    if not bucket:
                        del self._tiles[tile]
            self._local.pop(i, None)
            for j in self._neighbors.pop(i, ()):
                self._pairs.pop(tuple(sorted((i, j))), None)
                self._neighbors[j].discard(i)
        self._objects = objects
        for i in changed.intersection(objects):
            obj = objects[i]
            for tile in _tiles(obj):
                self._tiles[tile].add(i)
            self._local[i] = _location_edges(obj, geometry, rooms, key)
        pairs = set()
        for i in changed.intersection(objects):
            for tile in _tiles(objects[i], 0.75):
                pairs.update(tuple(sorted((i, j))) for j in self._tiles.get(tile, ()) if j != i)
        for i, j in pairs:
            edges = _near_edge(objects[i], objects[j], self._local[i], self._local[j], geometry, doors, key)
            if edges:
                self._pairs[i, j] = edges
                self._neighbors[i].add(j)
                self._neighbors[j].add(i)
        rows = [r for local in self._local.values() for r in local]
        rows.extend(r for pair in self._pairs.values() for r in pair)
        return tuple(sorted(rows, key=lambda r: (r.subject_id, r.predicate, r.object_id)))
