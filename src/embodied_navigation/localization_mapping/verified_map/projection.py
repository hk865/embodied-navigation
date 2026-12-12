"""把固定日志前缀投影到同一位姿版本，并在脏桶内从原始捕获重放反证。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import ConvexHull

from embodied_navigation.common.geometry.rigid import transform_points
from ..semantic_mapping.memory_ir.events import ObservationEvent, SubmapPoseEvent
from ..semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent,
)
from .evidence import WorldRay, ray_cells, ray_margin
from .lifecycle import Vote, replay_votes
from .moments import fit_oriented_plane
from .objects import project_objects, semantic_posterior, static_prior
from .spatial_index import (
    SpatialIndex, bounds_of_points, cell_bounds, cell_of, project_contribution, transform_bounds,
)
from .storage import digest
from .types import (
    Coverage, DynamicTrackSnapshot, MapChanges, ProjectedRay, VerifiedMapSnapshot, VerifiedSurfaceCluster,
    VerifiedVoxelState,
)


@dataclass(frozen=True)
class Piece:
    source: LocalSurfaceSupportEvent
    bucket: object
    contribution: object
    normal: tuple
    polygon_W: tuple
    holes_W: tuple


def identifier(category, *components):
    return category + "-" + digest(components)


def clip_halfspaces(vertices, planes):
    """逐半空间裁剪有限支撑，点和线段均不提供面积。"""
    ring = list(np.asarray(vertices, dtype=float))
    for center, inward in planes:
        if not ring:
            return ()
        clipped = []
        a = ring[-1]
        da = (a - center) @ inward
        for b in ring:
            db = (b - center) @ inward
            if (da >= -1e-10) != (db >= -1e-10):
                clipped.append(a + (b - a) * np.clip(da / (da - db), 0., 1.))
            if db >= -1e-10:
                clipped.append(b)
            a, da = b, db
        ring = clipped
    # 去掉边界裁剪留下的重合顶点，并用相对原点计算有向面积。
    points = []
    for vertex in ring:
        if not points or np.linalg.norm(vertex - points[-1]) > 1e-10:
            points.append(vertex)
    if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) < 1e-10:
        points.pop()
    if len(points) < 3:
        return ()
    relative = np.asarray(points) - points[0]
    area = np.linalg.norm(np.cross(relative, np.roll(relative, -1, axis=0)).sum(axis=0))
    return tuple(tuple(map(float, p)) for p in points) if area > 1e-14 else ()


def ring_key(ring):
    """统一循环起点和环绕方向，使不同宿主的相同世界轮廓可合并。"""
    vertices = tuple(tuple(round(coord, 9) for coord in point) for point in ring)
    if not vertices:
        return ()
    first = vertices.index(min(vertices))
    rotated = vertices[first:] + vertices[:first]
    return min(rotated, rotated[:1] + rotated[:0:-1])


def ring_area(vertices):
    if not vertices:
        return 0.
    points = np.asarray(vertices) - vertices[0]
    return .5 * np.linalg.norm(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0))


def convex_planes(ring, normal):
    """返回凸环各边向内的半空间；凹环交集可能分裂成多个独立面。"""
    points = np.asarray(ring)
    edges = np.roll(points, -1, axis=0) - points
    normals = np.cross(normal, edges)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    if (points.mean(axis=0) - points[0]) @ normals[0] < 0.:
        normals *= -1.
    planes = tuple(zip(points, normals))
    if any(np.min((points - center) @ inward) < -1e-9 for center, inward in planes):
        return ()
    return planes


def piece_domain(rings_W, bounds):
    if not rings_W:
        return (), ()
    axes = np.eye(3)
    planes = [(np.asarray(corner), sign * axis) for corner, sign in zip(bounds, (1., -1.)) for axis in axes]
    outer = clip_halfspaces(rings_W[0], planes)
    holes = tuple(hole for ring in rings_W[1:] if (hole := clip_halfspaces(ring, planes)))
    return outer, holes


def surface_pieces(event, pose, origin, voxel_m, blocks, available_members=None):
    members_data = event.members if available_members is None else available_members
    c = event.contribution
    pose = np.asarray(pose)
    if not members_data:
        low, high = transform_bounds(c.bounds_K, pose)
        if cell_of(low, origin, voxel_m) != cell_of(high, origin, voxel_m):
            return ()
    buckets = project_contribution(c, pose, origin, voxel_m, lambda _: members_data)
    normal = ()
    if c.normal_K is not None:
        direction = pose[:3, :3] @ c.normal_K
        length = np.linalg.norm(direction)
        if length > 0:
            normal = tuple(map(float, direction / length))
    rings = tuple(transform_points(pose, np.asarray(ring)) for ring in (event.local_polygon, *event.holes)
                  if ring) if event.local_polygon else ()
    pieces = []
    members = None
    for bucket in buckets:
        part = c
        if bucket.sample_ids is not None:
            if members is None:
                members = {row[0]: row for row in members_data}
            subset = tuple(members[key] for key in bucket.sample_ids)
            block_id = digest(subset)
            blocks[block_id] = subset
            part = replace(c, contribution_id=identifier("part", c.contribution_id, block_id),
                           point_count=bucket.point_count, moment10=bucket.local_moment10,
                           bounds_K=bucket.bounds_K, member_block=block_id)
        polygon, holes = piece_domain(rings, bucket.bounds_W)
        pieces.append(Piece(event, bucket, part, normal, polygon, holes))
    return tuple(pieces)


def project_rays(event, pose, origin, voxel_m, config):
    result = []
    pose = np.asarray(pose)
    for sample in event.rays:
        local = [sample.endpoint_K]
        if sample.origin_K is not None:
            local.append(sample.origin_K)
        points = transform_points(pose, np.asarray(local, dtype=float))
        start = tuple(points[1]) if len(points) == 2 else None
        ray = WorldRay(event.evidence, sample.sample_id, start, tuple(points[0]),
                       sample.return_kind, sample.range_sigma_m)
        result.append((ray, tuple(ray_cells(ray, origin, voxel_m, config))))
    return tuple(result)


def common_domain(base, incoming, outer, holes):
    """已量测的交叠外环保留共同支持域；各次观测发现的孔都从中扣除。"""
    if not base.source.local_polygon and not incoming.source.local_polygon:
        return (), ()
    if not outer or not incoming.polygon_W or len(base.holes_W) != len(incoming.holes_W):
        return None
    if ring_key(outer) == ring_key(incoming.polygon_W):
        common = outer
    else:
        planes = convex_planes(incoming.polygon_W, base.normal)
        if not planes or not convex_planes(outer, base.normal):
            return None
        common = clip_halfspaces(outer, planes)
        if ring_area(common) < .5 * max(ring_area(base.polygon_W), ring_area(incoming.polygon_W)):
            return None
    remaining = list(holes)
    merged = []
    for new in incoming.holes_W:
        for i, old in enumerate(remaining):
            if ring_key(new) == ring_key(old):
                merged.append(old)
                break
            planes = convex_planes(old, base.normal)
            if not planes or not convex_planes(new, base.normal):
                continue
            overlap = clip_halfspaces(new, planes)
            if ring_area(overlap) < .5 * max(ring_area(old), ring_area(new)):
                continue
            # 同一孔的边缘随测量略有漂移，取凸包络保守扣除其间不确定区域。
            vertices = np.asarray((*old, *new))
            axes = [axis for axis in range(3) if axis != np.argmax(np.abs(base.normal))]
            hull = ConvexHull(vertices[:, axes])
            merged.append(tuple(tuple(map(float, p)) for p in vertices[hull.vertices]))
            break
        else:
            return None
        remaining.pop(i)
    return common, tuple(merged)


def oriented_groups(pieces, config):
    groups = defaultdict(list)
    for piece in pieces:
        c = piece.contribution
        key = (piece.source.physical_group_id or c.component_id, c.component_id,
               piece.source.role, piece.source.map_role)
        sides = groups[key]
        for index, (side, outer, holes) in enumerate(sides):
            base = side[0]
            if bool(base.normal) != bool(piece.normal):
                continue
            if base.normal and np.dot(piece.normal, base.normal) <= .8:
                continue
            if base.normal:
                a, b = base.bucket.moment10, piece.bucket.moment10
                if a[-1] > 0. and b[-1] > 0.:
                    displacement = np.asarray(a[6:9]) / a[-1] - np.asarray(b[6:9]) / b[-1]
                    if abs(displacement @ base.normal) > config.range_guard_m:
                        continue
            if not base.normal and (base.source.local_polygon or piece.source.local_polygon):
                continue
            domain = common_domain(base, piece, outer, holes)
            if domain is not None:
                side.append(piece)
                sides[index] = (side, *domain)
                break
        else:
            sides.append(([piece], piece.polygon_W, piece.holes_W))
    for key, sides in sorted(groups.items()):
        for side, outer, holes in sides:
            # 移走正面后，留下的背面不能继承正面的旧编号。
            yield key[0], key[1], side[0].source.evidence.event_id, side, outer, holes


def polygon_contains(point, vertices, normal, *, include_boundary):
    """沿主法向投影到二维，按奇偶规则检查有限支撑外环及内孔。"""
    axes = [i for i in range(3) if i != np.argmax(np.abs(normal))]
    x, y = point[axes]
    ring = np.asarray(vertices)[:, axes]
    inside = False
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        delta = b - a
        rel = (x, y) - a
        if (abs(delta[0]*rel[1] - delta[1]*rel[0]) <= 1e-10 * np.linalg.norm(delta)
                and rel @ (rel - delta) <= 1e-16):
            return include_boundary
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0]) * (y-a[1]) / (b[1]-a[1]) + a[0]:
            inside = not inside
    return inside


def supported(point, pieces, outer, holes, normal, *, hit):
    if outer:
        return (polygon_contains(point, outer, normal, include_boundary=hit)
                and not any(polygon_contains(point, hole, normal, include_boundary=True) for hole in holes))
    for piece in pieces:
        lo, hi = np.asarray(piece.bucket.bounds_W)
        if np.all(point >= lo - 1e-8) and np.all(point <= hi + 1e-8):
            return True
    return False


def local_ring(ring, pose, fit):
    """将共同支持域贴到合并平面，再转回发布宿主。"""
    if not ring:
        return ()
    points, normal = np.asarray(ring), np.asarray(fit.normal)
    projected = points - np.outer(points @ normal + fit.offset, normal)
    local = (projected - pose[:3, 3]) @ pose[:3, :3]
    return tuple(tuple(map(float, p)) for p in local)


def surface_vote(ray, kind, fit, pieces, outer, holes, config):
    if fit is None:
        return None
    normal = np.asarray(fit.normal)
    if kind == "hit":
        end = np.asarray(ray.endpoint_W)
        distance = normal @ end + fit.offset
        if abs(distance) > ray_margin(ray, config):
            return None
        point = end - distance * normal
        if ray.segment() is not None and (np.asarray(ray.origin_W) - point) @ normal <= 0.:
            return None
    else:
        start, direction, length = ray.segment()
        incidence = normal @ direction
        if abs(incidence) < 1e-6:
            return None
        distance = -(normal @ start + fit.offset) / incidence
        if not 0 < distance < length - ray_margin(ray, config):
            return None
        point = start + distance * direction
    if supported(point, pieces, outer, holes, normal, hit=kind == "hit"):
        return Vote(kind, ray.evidence, False)
    return None


def voxel_record(cell, component, history, ttl):
    until = None if history.last_hit_ns is None else history.last_hit_ns + ttl
    return VerifiedVoxelState(cell, component, history.state, history.occupancy,
                              history.log_odds, history.hit_captures, history.clear_since_hit,
                              history.first_ns, history.last_hit_ns, history.last_clear_ns,
                              until, history.evidence)


def project_cell(cell, pieces, beams, anchors, config, ttl):
    surfaces, voxels, transitions = [], [], []
    for group, component, side, parts, outer, holes in oriented_groups(pieces, config):
        first = parts[0]
        moments = np.sum([p.bucket.moment10 for p in parts], axis=0)
        fit = fit_oriented_plane(moments, first.normal or None)
        if ((first.source.local_polygon and not outer)
                or (fit is not None and np.dot(fit.normal, first.normal) <= .8)):
            fit = None
        captures = defaultdict(list)
        for part in parts:
            captures[part.source.evidence.capture_id].append(part)
        votes = []
        for views in captures.values():
            local_fit = fit_oriented_plane(np.sum([p.bucket.moment10 for p in views], axis=0), first.normal or None)
            consistent = (fit is not None and local_fit is not None
                          and np.dot(fit.normal, local_fit.normal) > .8)
            votes.extend(Vote("hit", p.source.evidence, consistent) for p in views)
        votes.extend(v for ray, kind in beams
                     if (v := surface_vote(ray, kind, fit, parts, outer, holes, config)) is not None)
        hist = replay_votes(votes, config)
        sid = identifier("surface", cell, group, component, side)
        transitions.extend((sid, 0, t, hist.evidence) for t in hist.transitions)
        voxels.append(voxel_record(cell, sid, hist, ttl))
        if fit is None:
            continue
        semantic = semantic_posterior([(p.source.evidence.capture_id, p.source.semantic_p, 1.0)
                                       for p in parts if p.source.semantic_p])
        event = first.source
        host = np.asarray(anchors[first.contribution.anchor_id])
        polygon_K = local_ring(outer, host, fit)
        if outer and holes:
            planes = convex_planes(outer, fit.normal)
            if planes:
                holes = tuple(clipped for ring in holes if (clipped := clip_halfspaces(ring, planes)))
        holes_K = tuple(local_ring(ring, host, fit) for ring in holes)
        if polygon_K:
            bounds = bounds_of_points(transform_points(host, np.asarray(polygon_K)))
        else:
            bounds = bounds_of_points([corner for p in parts for corner in p.bucket.bounds_W])
        surfaces.append(VerifiedSurfaceCluster(
            sid, group, first.contribution.anchor_id, cell, component,
            tuple(p.contribution for p in parts), fit.center, fit.normal, fit.offset, fit.eigenvalues,
            None, bounds, polygon_K, holes_K, event.role, event.map_role,
            hist.state, hist.first_ns, hist.last_hit_ns, semantic, static_prior(semantic),
            tuple(r.event_id for r in hist.evidence),
        ))
    if beams:
        votes = [Vote(kind, ray.evidence, False) for ray, kind in beams]
        # 汇总体素也遵守同捕获命中优先，定向分量仍分别复判其有限支撑。
        votes.extend(Vote("hit", p.source.evidence, False) for p in pieces)
        voxels.append(voxel_record(cell, None, replay_votes(votes, config), ttl))
    return tuple(surfaces), tuple(voxels), tuple(transitions)


def shape_bounds(pose, half_axes):
    return transform_bounds((tuple(-x for x in half_axes), half_axes), pose)


class Projection:
    """写者私有的派生块缓存；每次构建独立根，历史切片可脱离写者重放。"""

    def __init__(self):
        self.raw = {}
        self.cells = {}
        self.entities = {}
        self.blocks = {}
        self.transitions = []
        self.snapshot = None

    def build(self, prefix, key, settings, previous=None):
        anchors, pose_times, facts = {}, {}, []
        has_observations = False
        for event in prefix:
            if isinstance(event, SubmapPoseEvent):
                if anchors.get(event.submap_id) != event.T_world_submap:
                    pose_times[event.submap_id] = event.published_ns
                anchors[event.submap_id] = event.T_world_submap
            elif isinstance(event, (LocalSurfaceSupportEvent, LocalRayBlockEvent, LocalObjectMeasurementEvent)):
                facts.append(event)
            elif isinstance(event, ObservationEvent):
                has_observations = True
        origin, size, config = settings.grid_origin_W, settings.voxel_m, settings.lifecycle
        piece_cells, beam_cells = defaultdict(list), defaultdict(list)
        ray_entries, ray_geometry = [], []
        measurements = defaultdict(list)
        reasons, source_kinds = set(), set()
        # 先登记完整前缀中的不可变块，补录的同一块可解开早期只带引用的局部簇。
        for event in facts:
            if isinstance(event, LocalSurfaceSupportEvent) and event.members:
                block = event.contribution.member_block
                if self.blocks.setdefault(block, event.members) != event.members:
                    raise ValueError(f"conflicting member block: {block}")
        for event in facts:
            ref = event.evidence
            source_kinds.add(ref.source_kind)
            members = ()
            if isinstance(event, LocalSurfaceSupportEvent):
                members = self.blocks.get(event.contribution.member_block, ())
                if not members:
                    reasons.add("unavailable_member_block")
            pose = anchors.get(ref.anchor_id)
            if pose is None:
                reasons.add("unlocated_anchor")
                continue
            if isinstance(event, LocalObjectMeasurementEvent):
                measurements[event.entity_id].append(event)
                continue
            old = previous.raw.get(ref.event_id) if previous else None
            members_known = bool(members)
            if old is not None and old[:2] == (pose, members_known):
                data, blocks = old[2:]
            elif isinstance(event, LocalSurfaceSupportEvent):
                blocks = {}
                data = surface_pieces(event, pose, origin, size, blocks, members)
            else:
                blocks = {}
                data = project_rays(event, pose, origin, size, config)
            self.raw[ref.event_id] = (pose, members_known, data, blocks)
            self.blocks.update(blocks)
            if isinstance(event, LocalSurfaceSupportEvent):
                if not data:
                    reasons.add("missing_split_members")
                for piece in data:
                    piece_cells[piece.bucket.cell].append(piece)
            else:
                for sample, (ray, footprint) in zip(event.rays, data):
                    points = (ray.endpoint_W,) if ray.origin_W is None else (ray.origin_W, ray.endpoint_W)
                    bounds = bounds_of_points(points)
                    projected = ProjectedRay(**vars(ref), sample_id=ray.sample_id, origin_W=ray.origin_W,
                                             endpoint_W=ray.endpoint_W, return_kind=ray.return_kind,
                                             range_sigma_m=ray.range_sigma_m, time_offset_ns=sample.time_offset_ns)
                    ray_entries.append((projected, bounds))
                    ray_geometry.append((ray, bounds))
                    for cell, kind in footprint:
                        beam_cells[cell].append((ray, kind))

        surface_entries, voxel_entries = [], []
        for cell in sorted(piece_cells.keys() | beam_cells.keys()):
            # 投影块的身份同时包含宿主贡献与所有经过该桶的射线，包括未动宿主的旧束。
            pieces = tuple(piece_cells[cell])
            beams = tuple(beam_cells[cell])
            old = previous.cells.get(cell) if previous else None
            if old is not None and old[:2] == (pieces, beams):
                result = old[2]
            else:
                result = project_cell(cell, pieces, beams, anchors, config, settings.recent_obstacle_ns)
            self.cells[cell] = pieces, beams, result
            surfaces, voxels, transitions = result
            self.transitions.extend(transitions)
            surface_entries.extend((s, s.support_bounds_W) for s in surfaces)
            voxel_entries.extend((v, cell_bounds(cell, origin, size)) for v in voxels)

        beam_index = SpatialIndex(ray_geometry)
        obj_entries = []
        for entity, items in sorted(measurements.items()):
            poses = tuple(anchors[m.evidence.anchor_id] for m in items)
            # 对所有可能的融合朝向及中心取保守包络，收集包括未移动宿主在内的相交射线。
            radius = max(np.linalg.norm(m.half_axes_m) for m in items)
            centers = [np.asarray(p) @ np.asarray(m.T_K_object)[:, 3] for m, p in zip(items, poses)]
            lo, hi = np.min(centers, axis=0)[:3], np.max(centers, axis=0)[:3]
            beams = beam_index.within((lo - radius, hi + radius))
            relevant_anchors = {m.evidence.anchor_id for m in items} | {r.evidence.anchor_id for r in beams}
            inputs = (tuple(items), poses, beams, tuple(sorted((a, pose_times[a]) for a in relevant_anchors)))
            old_entity = previous.entities.get(entity) if previous else None
            if old_entity is not None and old_entity[0] == inputs:
                objects, transitions = old_entity[1:]
            else:
                transitions = []
                objects = project_objects(items, anchors, beams, config=config, transition_sink=transitions)
                objects = tuple(replace(obj, closed_learned_ns=max(
                    obj.closed_learned_ns, *(pose_times[r.anchor_id] for r in obj.evidence)
                )) if obj.state == "evicted" else obj for obj in objects)
            self.entities[entity] = inputs, objects, transitions
            self.transitions.extend(transitions)
            obj_entries.extend((obj, shape_bounds(obj.T_W_object, obj.half_axes_m)) for obj in objects)
        tracks = []
        for obj, bounds in obj_entries:
            if obj.track_ref is None or obj.state != "evicted":
                continue
            clear_ids = tuple(r.event_id for r in obj.evidence if r.observed_ns > obj.last_positive_ns)
            tracks.append((DynamicTrackSnapshot(
                obj.track_ref, obj.anchor_id, obj.state, obj.last_positive_ns, obj.closed_learned_ns,
                obj.last_positive_ns, shape_bounds(obj.T_K_object, obj.half_axes_m),
                (0., 0., 0.), None, (), clear_ids,
            ), bounds))
        bounds = [b for _, b in surface_entries + voxel_entries + obj_entries + ray_entries]
        ray_capable = any(r.segment() is not None for r, _ in ray_geometry)
        if not ray_capable:
            reasons.add("no_trusted_rays")
        if has_observations and not facts:
            reasons.add("legacy_observations_without_local_geometry")
        coverage = Coverage((bounds_of_points([p for b in bounds for p in b]),) if bounds else (),
                            tuple(sorted(source_kinds)), key.end_offset, ray_capable, tuple(sorted(reasons)))
        self.snapshot = VerifiedMapSnapshot(
            key, settings.frame_id, settings.clock_id, origin, size, anchors, SpatialIndex(surface_entries),
            SpatialIndex(obj_entries), SpatialIndex(voxel_entries), SpatialIndex(ray_entries),
            SpatialIndex(tracks), (), coverage,
        )
        delta = snapshot_changes(previous.snapshot if previous else None, self.snapshot)
        self.snapshot = replace(self.snapshot, changed_bounds_W=delta.changed_bounds_W)
        return self


def indexed_rows(snapshot):
    rows = {}
    if snapshot is not None:
        for index, identity in (
            (snapshot.surfaces, lambda x: x.surface_id),
            (snapshot.voxels, lambda x: identifier("voxel", x.cell, x.component_id)),
            (snapshot.objects, lambda x: identifier("object", x.entity_id, x.generation)),
            (snapshot.rays, lambda x: identifier("ray", x.event_id, x.sample_id)),
            (snapshot.dynamic_tracks, lambda x: x.instance_id),
        ):
            rows.update((identity(value), (value, bounds)) for value, bounds in index.entries())
    return rows


def snapshot_changes(old, new):
    before, after = indexed_rows(old), indexed_rows(new)
    changed = [key for key in before.keys() | after.keys() if before.get(key) != after.get(key)]
    bounds = {table[key][1] for key in changed for table in (before, after) if key in table}
    return MapChanges(old.key if old else new.key, new.key, tuple(sorted(bounds)),
                      tuple(sorted(set(changed) & before.keys())),
                      tuple(sorted(set(changed) & after.keys())), old is None)
