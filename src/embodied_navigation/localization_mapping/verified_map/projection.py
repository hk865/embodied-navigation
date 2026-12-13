"""把固定日志前缀投影到同一位姿版本，并在脏桶内从原始捕获重放反证。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.spatial import ConvexHull

from embodied_navigation.common.geometry.rigid import transform_points
from ..semantic_mapping.memory_ir.codec import payload
from ..semantic_mapping.memory_ir.events import ObservationEvent, SubmapPoseEvent
from ..semantic_mapping.memory_ir.map_events import (
    LocalObjectMeasurementEvent, LocalRayBlockEvent, LocalSurfaceSupportEvent, MapDerivedEvent,
)
from .evidence import WorldRay, ray_cells, ray_margin
from .lifecycle import Vote, replay_votes
from .moments import fit_oriented_plane, transform_moments
from .objects import project_objects, semantic_posterior, static_prior
from .spatial_index import (
    LazySpatialIndex, SpatialIndex, bounds_of_points, cell_bounds, cell_of, project_contribution, transform_bounds,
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
    px, py, pz = float(point[0]), float(point[1]), float(point[2])
    for piece in pieces:
        lo, hi = piece.bucket.bounds_W
        if (lo[0] - 1e-8 <= px <= hi[0] + 1e-8
                and lo[1] - 1e-8 <= py <= hi[1] + 1e-8
                and lo[2] - 1e-8 <= pz <= hi[2] + 1e-8):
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


_UNSET = object()


def surface_vote(ray, kind, fit, pieces, outer, holes, config, *, _normal=None, _segment=_UNSET):
    if fit is None:
        return None
    normal = np.asarray(fit.normal) if _normal is None else _normal
    if kind == "hit":
        end = np.asarray(ray.endpoint_W)
        distance = normal @ end + fit.offset
        if abs(distance) > ray_margin(ray, config):
            return None
        point = end - distance * normal
        seg = ray.segment() if _segment is _UNSET else _segment
        if seg is not None and (seg[0] - point) @ normal <= 0.:
            return None
    else:
        seg = ray.segment() if _segment is _UNSET else _segment
        start, direction, length = seg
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


def project_cell(cell, pieces, beams, anchors, config, ttl, *, _segment_cache=None):
    surfaces, voxels, transitions = [], [], []
    beam_segments = None
    if beams and _segment_cache is not None:
        beam_segments = []
        for ray, kind in beams:
            rid = id(ray)
            seg = _segment_cache.get(rid)
            if seg is None and rid not in _segment_cache:
                seg = ray.segment()
                _segment_cache[rid] = seg
            beam_segments.append((ray, kind, seg))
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
            if local_fit is None:
                # 跨体素边界切分后单次落入本格的点数可能过少，回退到同捕获完整局部面片校验法向一致性。
                local_fit = fit_oriented_plane(
                    np.sum([transform_moments(p.source.contribution.moment10, anchors[p.source.contribution.anchor_id])
                            for p in views], axis=0),
                    first.normal or None,
                )
            consistent = (fit is not None and local_fit is not None
                          and np.dot(fit.normal, local_fit.normal) > .8)
            votes.extend(Vote("hit", p.source.evidence, consistent) for p in views)
        if fit is not None and beams:
            fit_normal = np.asarray(fit.normal)
            if beam_segments is not None:
                votes.extend(v for ray, kind, seg in beam_segments
                             if (v := surface_vote(ray, kind, fit, parts, outer, holes, config,
                                                   _normal=fit_normal, _segment=seg)) is not None)
            else:
                votes.extend(v for ray, kind in beams
                             if (v := surface_vote(ray, kind, fit, parts, outer, holes, config,
                                                   _normal=fit_normal)) is not None)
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


def _boxes_intersect(a, b):
    return all(a[0][i] <= b[1][i] and b[0][i] <= a[1][i] for i in range(3))


def _box_contains(a, b):
    return all(a[0][i] <= b[0][i] and b[1][i] <= a[1][i] for i in range(3))


def _merge_bounds(boxes):
    """合并多个三维包围盒为单一最小外包盒；空序列返回 None。"""
    iterator = iter(boxes)
    first = next(iterator, None)
    if first is None:
        return None
    lx, ly, lz = first[0]
    hx, hy, hz = first[1]
    for lo, hi in iterator:
        if lo[0] < lx:
            lx = lo[0]
        if lo[1] < ly:
            ly = lo[1]
        if lo[2] < lz:
            lz = lo[2]
        if hi[0] > hx:
            hx = hi[0]
        if hi[1] > hy:
            hy = hi[1]
        if hi[2] > hz:
            hz = hi[2]
    return ((float(lx), float(ly), float(lz)), (float(hx), float(hy), float(hz)))


def _touches_boundary(box, global_box):
    return any(box[0][i] <= global_box[0][i] or box[1][i] >= global_box[1][i] for i in range(3))


def _transition_claims(transitions):
    """把局部状态迁移记录编码为增量声明映射。"""
    claims = {}
    for target, generation, transition, evidence in transitions:
        ref = transition.evidence
        ids = tuple(dict.fromkeys(item.event_id for item in evidence[:transition.evidence_count]))
        slot = (target, generation, "state_transition", ref.event_id)
        claim_key = identifier("claim", *slot)
        claims[claim_key] = (
            slot, ref.observed_ns, ids,
            {"before": transition.before, "after": transition.after, "claim_key": claim_key},
        )
    return claims


def _entity_claims_map(transitions, objects):
    """为单个实体生成状态迁移与逐出交接的全部声明。"""
    claims = _transition_claims(transitions)
    for obj in objects:
        if obj.state == "evicted":
            values = payload(obj)
            values.pop("evidence")
            ids = tuple(dict.fromkeys(item.event_id for item in obj.evidence))
            slot = (obj.entity_id, obj.generation, "object_handoff", "")
            claim_key = identifier("claim", *slot)
            values["claim_key"] = claim_key
            claims[claim_key] = (slot, obj.tau_last_ns, ids, values)
    return claims


def _diff_table_bounds(old_entries, new_entries, key_fn, changed_bounds):
    """只比较脏域内条目，收集新增、删除或变更条目的包围盒。"""
    before = {key_fn(value): (value, bounds) for value, bounds in old_entries}
    after = {key_fn(value): (value, bounds) for value, bounds in new_entries}
    for key in before.keys() | after.keys():
        old_row, new_row = before.get(key), after.get(key)
        if old_row != new_row:
            if old_row is not None:
                changed_bounds.add(old_row[1])
            if new_row is not None:
                changed_bounds.add(new_row[1])


class Projection:
    """写者私有的派生块缓存；每次构建独立根，历史切片可脱离写者重放。"""

    def __init__(self):
        self.raw = {}
        self.cells = {}
        self.entities = {}
        self.blocks = {}
        self.added_blocks = {}
        self.added_fragments = {}
        self.snapshot = None
        self.settings = None
        self.source_end_offset = 0
        self.as_of_ns = None
        self.pose_revision_filter = None
        self.pose_revision = 0
        self.max_pose_published_ns = -1
        self.has_observations = False
        self.has_facts = False
        self.next_event_seq = 0
        self.source_kinds = set()
        self.anchors = {}
        self.pose_times = {}
        self.pose_basis = {}
        self.evidence_refs = {}
        self.events_by_id = {}
        self.event_log_index = {}
        self.anchor_events = {}
        self.unlocated_event_ids = set()
        self.block_waiters = {}
        self.empty_split_events = set()
        self.event_piece_cells = {}
        self.event_beam_cells = {}
        self.cell_piece_sources = {}
        self.cell_beam_sources = {}
        self.cell_surfaces = {}
        self.cell_voxels = {}
        self.cell_bounds_box = {}
        self.cell_claims = {}
        self.ray_specs_by_event = {}
        self.ray_geom_by_event = {}
        self.ray_sample_idx_by_event = {}
        self.ray_event_bounds_box = {}
        self.ray_event_order = []
        self.ray_capable_events = set()
        self.measurements_by_entity = {}
        self.entity_bounds = {}
        self.entity_objects = {}
        self.entity_tracks = {}
        self.entity_bounds_box = {}
        self.entity_claims = {}
        self.claims = {}
        self.dirty_claim_keys = None
        self.global_bounds = None

    @property
    def transitions(self):
        """按单元格与实体的规范顺序物化全部状态迁移记录。"""
        items = []
        for cell in sorted(self.cells):
            items.extend(self.cells[cell][2][2])
        for entity in sorted(self.entities):
            items.extend(self.entities[entity][2])
        return items

    def can_extend(self, prefix, settings=None) -> bool:
        """判断当前投影是否为给定日志前缀的直接祖先。"""
        if self.snapshot is None:
            return False
        if settings is not None and self.settings != settings:
            return False
        return (
            prefix.as_of_ns == self.as_of_ns
            and prefix.pose_revision == self.pose_revision_filter
            and self.source_end_offset <= prefix.end_offset
        )

    def _only_unreferenced_poses(self, prefix):
        """新增锚若已有悬空观测，仍须唤醒全部相关射线、面片与物体。"""
        for event in prefix.events_from(self.source_end_offset):
            if isinstance(event, MapDerivedEvent):
                continue
            if not isinstance(event, SubmapPoseEvent):
                return False
            if (event.submap_id in self.anchor_events
                    and self.anchors.get(event.submap_id) != event.T_world_submap):
                return False
        return True

    def _init_state(self, prefix, settings, previous, incremental, poses_only):
        """初始化写时复制状态，确保父投影完全不可变。"""
        # 纯位姿提交只复制锚表。后续几何提交仍按写时复制分离所有可变根。
        if poses_only:
            self.__dict__.update(vars(previous))
        self.settings = settings
        self.source_end_offset = prefix.end_offset
        self.as_of_ns = prefix.as_of_ns
        self.pose_revision_filter = prefix.pose_revision
        self.added_blocks = {}
        self.added_fragments = {}
        if not incremental:
            self.dirty_claim_keys = None
            return 0
        self.pose_revision = previous.pose_revision
        self.max_pose_published_ns = previous.max_pose_published_ns
        self.has_observations = previous.has_observations
        self.has_facts = previous.has_facts
        self.next_event_seq = previous.next_event_seq
        self.source_kinds = set(previous.source_kinds)
        self.anchors = dict(previous.anchors)
        self.pose_times = dict(previous.pose_times)
        self.pose_basis = dict(previous.pose_basis)
        self.dirty_claim_keys = set()
        if poses_only:
            return previous.source_end_offset
        self.evidence_refs = dict(previous.evidence_refs)
        self.blocks = dict(previous.blocks)
        self.events_by_id = dict(previous.events_by_id)
        self.event_log_index = dict(previous.event_log_index)
        self.raw = dict(previous.raw)
        self.anchor_events = dict(previous.anchor_events)
        self.unlocated_event_ids = set(previous.unlocated_event_ids)
        self.block_waiters = dict(previous.block_waiters)
        self.empty_split_events = set(previous.empty_split_events)
        self.event_piece_cells = dict(previous.event_piece_cells)
        self.event_beam_cells = dict(previous.event_beam_cells)
        self.cell_piece_sources = dict(previous.cell_piece_sources)
        self.cell_beam_sources = dict(previous.cell_beam_sources)
        self.cells = dict(previous.cells)
        self.cell_surfaces = dict(previous.cell_surfaces)
        self.cell_voxels = dict(previous.cell_voxels)
        self.cell_bounds_box = dict(previous.cell_bounds_box)
        self.cell_claims = dict(previous.cell_claims)
        self.ray_specs_by_event = dict(previous.ray_specs_by_event)
        self.ray_geom_by_event = dict(previous.ray_geom_by_event)
        self.ray_sample_idx_by_event = dict(previous.ray_sample_idx_by_event)
        self.ray_event_bounds_box = dict(previous.ray_event_bounds_box)
        self.ray_event_order = list(previous.ray_event_order)
        self.ray_capable_events = set(previous.ray_capable_events)
        self.measurements_by_entity = dict(previous.measurements_by_entity)
        self.entities = dict(previous.entities)
        self.entity_bounds = dict(previous.entity_bounds)
        self.entity_objects = dict(previous.entity_objects)
        self.entity_tracks = dict(previous.entity_tracks)
        self.entity_bounds_box = dict(previous.entity_bounds_box)
        self.entity_claims = dict(previous.entity_claims)
        self.claims = dict(previous.claims)
        return previous.source_end_offset

    def build(self, prefix, key, settings, previous=None):
        incremental = previous is not None and previous.can_extend(prefix, settings)
        poses_only = incremental and previous._only_unreferenced_poses(prefix)
        start_offset = self._init_state(prefix, settings, previous, incremental, poses_only)
        origin, size, config = settings.grid_origin_W, settings.voxel_m, settings.lifecycle

        pose_changed_anchors = set()
        new_facts = []
        copied_anchors = set()
        for event in prefix.events_from(start_offset):
            if isinstance(event, SubmapPoseEvent):
                if event.pose_revision > self.pose_revision:
                    self.pose_revision = event.pose_revision
                if event.published_ns > self.max_pose_published_ns:
                    self.max_pose_published_ns = event.published_ns
                if self.anchors.get(event.submap_id) != event.T_world_submap:
                    self.pose_times[event.submap_id] = event.published_ns
                    self.pose_basis[event.submap_id] = (event.published_ns, event.pose_revision)
                    self.anchors[event.submap_id] = event.T_world_submap
                    pose_changed_anchors.add(event.submap_id)
            elif isinstance(event, (LocalSurfaceSupportEvent, LocalRayBlockEvent, LocalObjectMeasurementEvent)):
                self.has_facts = True
                new_facts.append(event)
                ref = event.evidence
                self.source_kinds.add(ref.source_kind)
                self.evidence_refs[ref.event_id] = ref
                self.events_by_id[ref.event_id] = event
                self.event_log_index[ref.event_id] = self.next_event_seq
                self.next_event_seq += 1
                aid = ref.anchor_id
                if aid not in copied_anchors:
                    self.anchor_events[aid] = list(self.anchor_events.get(aid, ()))
                    copied_anchors.add(aid)
                self.anchor_events[aid].append(ref.event_id)
            elif isinstance(event, ObservationEvent):
                self.has_observations = True

        if poses_only:
            self.snapshot = replace(
                previous.snapshot, key=key, anchors=MappingProxyType(self.anchors), changed_bounds_W=(),
                coverage=replace(previous.snapshot.coverage, evidence_watermark=key.end_offset),
            )
            return self

        # 先登记新增局部支持块，解锁此前因缺少成员块而挂起的事件。
        unlocked_event_ids = set()
        for event in new_facts:
            if isinstance(event, LocalSurfaceSupportEvent) and event.members:
                block = event.contribution.member_block
                existing = self.blocks.get(block)
                if existing is not None:
                    if existing != event.members:
                        raise ValueError(f"conflicting member block: {block}")
                else:
                    self.blocks[block] = event.members
                    self.added_blocks[block] = event.members
                    if block in self.block_waiters:
                        unlocked_event_ids.update(self.block_waiters.pop(block))

        events_to_project = []
        seen_project = set()
        dirty_entities = set()
        measurements_changed_entities = set()
        copied_entities_meas = set()
        copied_waiters = set()

        def schedule_event(eid):
            if eid not in seen_project:
                seen_project.add(eid)
                events_to_project.append(eid)

        def append_entity_measurement(event):
            entity = event.entity_id
            if entity not in copied_entities_meas:
                self.measurements_by_entity[entity] = list(self.measurements_by_entity.get(entity, ()))
                copied_entities_meas.add(entity)
            self.measurements_by_entity[entity].append(event)
            dirty_entities.add(entity)
            measurements_changed_entities.add(entity)

        for aid in pose_changed_anchors:
            for eid in self.anchor_events.get(aid, ()):
                ev = self.events_by_id[eid]
                if isinstance(ev, LocalObjectMeasurementEvent):
                    if eid in self.unlocated_event_ids:
                        self.unlocated_event_ids.discard(eid)
                        append_entity_measurement(ev)
                    else:
                        dirty_entities.add(ev.entity_id)
                        measurements_changed_entities.add(ev.entity_id)
                else:
                    schedule_event(eid)

        for event in new_facts:
            eid = event.evidence.event_id
            if isinstance(event, LocalSurfaceSupportEvent):
                block = event.contribution.member_block
                if not self.blocks.get(block):
                    if block not in copied_waiters:
                        self.block_waiters[block] = set(self.block_waiters.get(block, ()))
                        copied_waiters.add(block)
                    self.block_waiters[block].add(eid)
            if self.anchors.get(event.evidence.anchor_id) is None:
                self.unlocated_event_ids.add(eid)
                continue
            if isinstance(event, LocalObjectMeasurementEvent):
                append_entity_measurement(event)
            else:
                schedule_event(eid)

        for eid in unlocked_event_ids:
            ev = self.events_by_id[eid]
            if self.anchors.get(ev.evidence.anchor_id) is not None:
                schedule_event(eid)

        dirty_cells = set()
        dirty_ray_events = set()
        reprojected_ray_events = set()
        newly_located_ray_events = []
        changed_ray_bounds = []
        changed_new_ray_geoms = []
        copied_piece_cells = set()
        copied_beam_cells = set()

        def cow_cell_pieces(cell):
            if cell not in copied_piece_cells:
                self.cell_piece_sources[cell] = dict(self.cell_piece_sources.get(cell, ()))
                copied_piece_cells.add(cell)
            elif cell not in self.cell_piece_sources:
                self.cell_piece_sources[cell] = {}

        def cow_cell_beams(cell):
            if cell not in copied_beam_cells:
                self.cell_beam_sources[cell] = dict(self.cell_beam_sources.get(cell, ()))
                copied_beam_cells.add(cell)
            elif cell not in self.cell_beam_sources:
                self.cell_beam_sources[cell] = {}

        for eid in events_to_project:
            event = self.events_by_id[eid]
            ref = event.evidence
            pose = self.anchors[ref.anchor_id]
            self.unlocated_event_ids.discard(eid)
            members = self.blocks.get(event.contribution.member_block, ()) if isinstance(event, LocalSurfaceSupportEvent) else ()
            members_known = bool(members)
            old_raw = previous.raw.get(eid) if incremental else None
            if old_raw is not None and old_raw[:2] == (pose, members_known):
                continue

            if isinstance(event, LocalSurfaceSupportEvent):
                blocks = {}
                data = surface_pieces(event, pose, origin, size, blocks, members)
                self.raw[eid] = (pose, members_known, data, blocks)
                for block_id, block_members in blocks.items():
                    if block_id not in self.blocks:
                        self.blocks[block_id] = block_members
                        self.added_blocks[block_id] = block_members
                        self.added_fragments[block_id] = block_members
                if not data:
                    self.empty_split_events.add(eid)
                else:
                    self.empty_split_events.discard(eid)
                for cell in self.event_piece_cells.get(eid, ()):
                    cow_cell_pieces(cell)
                    self.cell_piece_sources[cell].pop(eid, None)
                    if not self.cell_piece_sources[cell]:
                        del self.cell_piece_sources[cell]
                    dirty_cells.add(cell)
                by_cell = defaultdict(list)
                for piece in data:
                    by_cell[piece.bucket.cell].append(piece)
                for cell, plist in by_cell.items():
                    cow_cell_pieces(cell)
                    self.cell_piece_sources[cell][eid] = tuple(plist)
                    dirty_cells.add(cell)
                self.event_piece_cells[eid] = tuple(by_cell.keys())
            else:
                blocks = {}
                data = project_rays(event, pose, origin, size, config)
                self.raw[eid] = (pose, members_known, data, blocks)
                dirty_ray_events.add(eid)
                was_located = eid in self.ray_geom_by_event
                if was_located:
                    reprojected_ray_events.add(eid)
                    for _, rb in self.ray_geom_by_event[eid]:
                        changed_ray_bounds.append(rb)
                ev_ray_specs = []
                ev_ray_geoms = []
                by_cell = defaultdict(list)
                capable = False
                for sample, (ray, footprint) in zip(event.rays, data):
                    points = (ray.endpoint_W,) if ray.origin_W is None else (ray.origin_W, ray.endpoint_W)
                    bounds = bounds_of_points(points)
                    # 射线快照包装在下游消费时才惰性物化，避免热路径为数千条射线逐一深拷贝校验。
                    ev_ray_specs.append((ray, bounds, sample.time_offset_ns))
                    ev_ray_geoms.append((ray, bounds))
                    changed_ray_bounds.append(bounds)
                    changed_new_ray_geoms.append((ray, bounds))
                    if not capable and ray.segment() is not None:
                        capable = True
                    for cell, kind in footprint:
                        by_cell[cell].append((ray, kind))
                self.ray_specs_by_event[eid] = tuple(ev_ray_specs)
                self.ray_geom_by_event[eid] = tuple(ev_ray_geoms)
                if eid not in self.ray_sample_idx_by_event:
                    self.ray_sample_idx_by_event[eid] = {sample.sample_id: i for i, sample in enumerate(event.rays)}
                rbox = _merge_bounds(b for _, b, _ in ev_ray_specs)
                if rbox is not None:
                    self.ray_event_bounds_box[eid] = rbox
                else:
                    self.ray_event_bounds_box.pop(eid, None)
                if capable:
                    self.ray_capable_events.add(eid)
                else:
                    self.ray_capable_events.discard(eid)
                if not was_located:
                    newly_located_ray_events.append(eid)
                for cell in self.event_beam_cells.get(eid, ()):
                    cow_cell_beams(cell)
                    self.cell_beam_sources[cell].pop(eid, None)
                    if not self.cell_beam_sources[cell]:
                        del self.cell_beam_sources[cell]
                    dirty_cells.add(cell)
                for cell, blist in by_cell.items():
                    cow_cell_beams(cell)
                    self.cell_beam_sources[cell][eid] = tuple(blist)
                    dirty_cells.add(cell)
                self.event_beam_cells[eid] = tuple(by_cell.keys())

        if newly_located_ray_events:
            if (not self.ray_event_order
                    or min(self.event_log_index[e] for e in newly_located_ray_events)
                    > self.event_log_index[self.ray_event_order[-1]]):
                newly_located_ray_events.sort(key=self.event_log_index.__getitem__)
                self.ray_event_order.extend(newly_located_ray_events)
            else:
                self.ray_event_order.extend(newly_located_ray_events)
                self.ray_event_order.sort(key=self.event_log_index.__getitem__)

        segment_cache = {}
        for cell in dirty_cells:
            piece_map = self.cell_piece_sources.get(cell)
            beam_map = self.cell_beam_sources.get(cell)
            if not piece_map and not beam_map:
                self.cells.pop(cell, None)
                self.cell_surfaces.pop(cell, None)
                self.cell_voxels.pop(cell, None)
                self.cell_bounds_box.pop(cell, None)
                old_c_claims = self.cell_claims.pop(cell, None)
                if old_c_claims:
                    for ck in old_c_claims:
                        self.claims.pop(ck, None)
                        if self.dirty_claim_keys is not None:
                            self.dirty_claim_keys.add(ck)
                continue
            if not piece_map:
                pieces = ()
            elif len(piece_map) == 1:
                pieces = next(iter(piece_map.values()))
            else:
                pieces = tuple(p for eid in sorted(piece_map, key=self.event_log_index.__getitem__)
                               for p in piece_map[eid])
            if not beam_map:
                beams = ()
            elif len(beam_map) == 1:
                beams = next(iter(beam_map.values()))
            else:
                beams = tuple(b for eid in sorted(beam_map, key=self.event_log_index.__getitem__)
                              for b in beam_map[eid])
            old_cell = previous.cells.get(cell) if incremental else None
            if (old_cell is not None and old_cell[:2] == (pieces, beams)
                    and not any(p.contribution.anchor_id in pose_changed_anchors for p in pieces)):
                result = old_cell[2]
            else:
                result = project_cell(cell, pieces, beams, self.anchors, config, settings.recent_obstacle_ns,
                                      _segment_cache=segment_cache)
            self.cells[cell] = pieces, beams, result
            surfaces, voxels, transitions = result
            s_entries = tuple((s, s.support_bounds_W) for s in surfaces)
            cb = cell_bounds(cell, origin, size)
            v_entries = tuple((v, cb) for v in voxels)
            self.cell_surfaces[cell] = s_entries
            self.cell_voxels[cell] = v_entries
            cbox = _merge_bounds(b for _, b in (*s_entries, *v_entries))
            if cbox is not None:
                self.cell_bounds_box[cell] = cbox
            else:
                self.cell_bounds_box.pop(cell, None)
            old_c_claims = self.cell_claims.get(cell, {})
            new_c_claims = _transition_claims(transitions)
            self.cell_claims[cell] = new_c_claims
            if self.dirty_claim_keys is not None:
                for ck in old_c_claims.keys() | new_c_claims.keys():
                    if old_c_claims.get(ck) != new_c_claims.get(ck):
                        self.dirty_claim_keys.add(ck)
            for ck in old_c_claims:
                if ck not in new_c_claims:
                    self.claims.pop(ck, None)
            self.claims.update(new_c_claims)

        if self.measurements_by_entity:
            if incremental and pose_changed_anchors:
                for entity, old_ent in previous.entities.items():
                    if entity not in dirty_entities and any(
                        r.evidence.anchor_id in pose_changed_anchors for r in old_ent[0][2]
                    ):
                        dirty_entities.add(entity)
            if incremental and changed_ray_bounds:
                union_rb = _merge_bounds(changed_ray_bounds)
                for entity, ebox in self.entity_bounds.items():
                    if (entity not in dirty_entities and _boxes_intersect(ebox, union_rb)
                            and any(_boxes_intersect(ebox, rb) for rb in changed_ray_bounds)):
                        dirty_entities.add(entity)

            beam_index = None

            def get_beam_index():
                nonlocal beam_index
                if beam_index is None:
                    all_ray_geom = []
                    for eid in self.ray_event_order:
                        all_ray_geom.extend(self.ray_geom_by_event[eid])
                    beam_index = SpatialIndex(all_ray_geom, _pre_frozen=True)
                return beam_index

            for entity in sorted(dirty_entities):
                items = self.measurements_by_entity[entity]
                if entity in measurements_changed_entities or not incremental or entity not in previous.entities:
                    if len(items) > 1:
                        items.sort(key=lambda m: self.event_log_index[m.evidence.event_id])
                    poses = tuple(self.anchors[m.evidence.anchor_id] for m in items)
                    # 对所有可能的融合朝向及中心取保守包络，收集包括未移动宿主在内的相交射线。
                    radius = max(np.linalg.norm(m.half_axes_m) for m in items)
                    centers = [np.asarray(p) @ np.asarray(m.T_K_object)[:, 3] for m, p in zip(items, poses)]
                    lo, hi = np.min(centers, axis=0)[:3], np.max(centers, axis=0)[:3]
                    ebox = (tuple(map(float, lo - radius)), tuple(map(float, hi + radius)))
                    self.entity_bounds[entity] = ebox
                    beams = get_beam_index().within(ebox)
                else:
                    old_inputs = previous.entities[entity][0]
                    poses = old_inputs[1]
                    ebox = self.entity_bounds[entity]
                    kept = [r for r in old_inputs[2] if r.evidence.event_id not in reprojected_ray_events]
                    added = [r for r, rb in changed_new_ray_geoms if _boxes_intersect(ebox, rb)]
                    if not added:
                        beams = tuple(kept)
                    else:
                        combined = kept + added
                        combined.sort(key=lambda r: (
                            self.event_log_index[r.evidence.event_id],
                            self.ray_sample_idx_by_event[r.evidence.event_id][r.sample_id],
                        ))
                        beams = tuple(combined)
                relevant_anchors = {m.evidence.anchor_id for m in items} | {r.evidence.anchor_id for r in beams}
                inputs = (tuple(items), poses, beams, tuple(sorted((a, self.pose_times[a]) for a in relevant_anchors)))
                old_entity = previous.entities.get(entity) if incremental else None
                if old_entity is not None and old_entity[0] == inputs:
                    objects, transitions = old_entity[1:]
                else:
                    transitions = []
                    objects = project_objects(items, self.anchors, beams, config=config, transition_sink=transitions)
                    objects = tuple(replace(obj, closed_learned_ns=max(
                        obj.closed_learned_ns, *(self.pose_times[r.anchor_id] for r in obj.evidence)
                    )) if obj.state == "evicted" else obj for obj in objects)
                self.entities[entity] = inputs, objects, transitions
                o_entries = tuple((obj, shape_bounds(obj.T_W_object, obj.half_axes_m)) for obj in objects)
                t_entries = tuple(
                    (DynamicTrackSnapshot(
                        obj.track_ref, obj.anchor_id, obj.state, obj.last_positive_ns, obj.closed_learned_ns,
                        obj.last_positive_ns, shape_bounds(obj.T_K_object, obj.half_axes_m),
                        (0., 0., 0.), None, (),
                        tuple(r.event_id for r in obj.evidence if r.observed_ns > obj.last_positive_ns),
                    ), bounds)
                    for obj, bounds in o_entries if obj.track_ref is not None and obj.state == "evicted"
                )
                self.entity_objects[entity] = o_entries
                self.entity_tracks[entity] = t_entries
                e_bbox = _merge_bounds(b for _, b in o_entries)
                if e_bbox is not None:
                    self.entity_bounds_box[entity] = e_bbox
                else:
                    self.entity_bounds_box.pop(entity, None)
                old_e_claims = self.entity_claims.get(entity, {})
                new_e_claims = _entity_claims_map(transitions, objects)
                self.entity_claims[entity] = new_e_claims
                if self.dirty_claim_keys is not None:
                    for ck in old_e_claims.keys() | new_e_claims.keys():
                        if old_e_claims.get(ck) != new_e_claims.get(ck):
                            self.dirty_claim_keys.add(ck)
                for ck in old_e_claims:
                    if ck not in new_e_claims:
                        self.claims.pop(ck, None)
                self.claims.update(new_e_claims)

        if incremental and not dirty_cells:
            surfaces_index = previous.snapshot.surfaces
            voxels_index = previous.snapshot.voxels
        else:
            surface_entries, voxel_entries = [], []
            for cell in sorted(self.cells):
                surface_entries.extend(self.cell_surfaces[cell])
                voxel_entries.extend(self.cell_voxels[cell])
            surfaces_index = SpatialIndex(surface_entries, _pre_frozen=True)
            voxels_index = SpatialIndex(voxel_entries, _pre_frozen=True)

        if not self.measurements_by_entity:
            objects_index = SpatialIndex((), _pre_frozen=True)
            tracks_index = SpatialIndex((), _pre_frozen=True)
        elif incremental and not dirty_entities:
            objects_index = previous.snapshot.objects
            tracks_index = previous.snapshot.dynamic_tracks
        else:
            obj_entries, tracks = [], []
            for entity in sorted(self.entities):
                obj_entries.extend(self.entity_objects[entity])
                tracks.extend(self.entity_tracks[entity])
            objects_index = SpatialIndex(obj_entries, _pre_frozen=True)
            tracks_index = SpatialIndex(tracks, _pre_frozen=True)

        if incremental and not dirty_ray_events:
            rays_index = previous.snapshot.rays
        elif not self.ray_event_order:
            rays_index = SpatialIndex((), _pre_frozen=True)
        else:
            specs_snap = tuple(self.ray_specs_by_event[eid] for eid in self.ray_event_order)

            def _build_rays(rows=specs_snap):
                entries = []
                for specs in rows:
                    for ray, bounds, time_offset_ns in specs:
                        r = ray.evidence
                        projected = ProjectedRay(
                            r.event_id, r.observation_id, r.capture_id, r.anchor_id,
                            r.observed_ns, r.learned_ns, r.source_kind, r.calib_ref, r.block_digest,
                            sample_id=ray.sample_id, origin_W=ray.origin_W,
                            endpoint_W=ray.endpoint_W, return_kind=ray.return_kind,
                            range_sigma_m=ray.range_sigma_m, time_offset_ns=time_offset_ns,
                        )
                        entries.append((projected, bounds))
                return SpatialIndex(entries, _pre_frozen=True)

            rays_index = LazySpatialIndex(_build_rays)

        if incremental and previous.global_bounds is not None:
            old_g = previous.global_bounds
            might_shrink = (
                any(
                    (old_b := previous.cell_bounds_box.get(c)) is not None
                    and _touches_boundary(old_b, old_g)
                    and ((new_b := self.cell_bounds_box.get(c)) is None or not _box_contains(new_b, old_b))
                    for c in dirty_cells
                )
                or any(
                    (old_b := previous.ray_event_bounds_box.get(eid)) is not None
                    and _touches_boundary(old_b, old_g)
                    and ((new_b := self.ray_event_bounds_box.get(eid)) is None or not _box_contains(new_b, old_b))
                    for eid in reprojected_ray_events
                )
                or any(
                    (old_b := previous.entity_bounds_box.get(e)) is not None
                    and _touches_boundary(old_b, old_g)
                    and ((new_b := self.entity_bounds_box.get(e)) is None or not _box_contains(new_b, old_b))
                    for e in dirty_entities
                )
            )
            if not might_shrink:
                new_boxes = [old_g]
                for c in dirty_cells:
                    if c in self.cell_bounds_box:
                        new_boxes.append(self.cell_bounds_box[c])
                for eid in dirty_ray_events:
                    if eid in self.ray_event_bounds_box:
                        new_boxes.append(self.ray_event_bounds_box[eid])
                for e in dirty_entities:
                    if e in self.entity_bounds_box:
                        new_boxes.append(self.entity_bounds_box[e])
                self.global_bounds = _merge_bounds(new_boxes)
            else:
                self.global_bounds = _merge_bounds(
                    (*self.cell_bounds_box.values(), *self.ray_event_bounds_box.values(),
                     *self.entity_bounds_box.values())
                )
        else:
            self.global_bounds = _merge_bounds(
                (*self.cell_bounds_box.values(), *self.ray_event_bounds_box.values(),
                 *self.entity_bounds_box.values())
            )

        reasons = []
        if self.unlocated_event_ids:
            reasons.append("unlocated_anchor")
        if self.block_waiters:
            reasons.append("unavailable_member_block")
        if self.empty_split_events:
            reasons.append("missing_split_members")
        ray_capable = bool(self.ray_capable_events)
        if not ray_capable:
            reasons.append("no_trusted_rays")
        if self.has_observations and not self.has_facts:
            reasons.append("legacy_observations_without_local_geometry")
        coverage = Coverage(
            (self.global_bounds,) if self.global_bounds is not None else (),
            tuple(sorted(self.source_kinds)), key.end_offset, ray_capable, tuple(sorted(reasons)),
        )

        if incremental:
            changed_bounds = set()
            for cell in dirty_cells:
                _diff_table_bounds(previous.cell_surfaces.get(cell, ()), self.cell_surfaces.get(cell, ()),
                                   lambda x: x.surface_id, changed_bounds)
                _diff_table_bounds(previous.cell_voxels.get(cell, ()), self.cell_voxels.get(cell, ()),
                                   lambda x: (x.cell, x.component_id), changed_bounds)
            for entity in dirty_entities:
                _diff_table_bounds(previous.entity_objects.get(entity, ()), self.entity_objects.get(entity, ()),
                                   lambda x: (x.entity_id, x.generation), changed_bounds)
                _diff_table_bounds(previous.entity_tracks.get(entity, ()), self.entity_tracks.get(entity, ()),
                                   lambda x: x.instance_id, changed_bounds)
            for eid in dirty_ray_events:
                old_specs = previous.ray_specs_by_event.get(eid, ())
                new_specs = self.ray_specs_by_event.get(eid, ())
                old_map = {(r.evidence.event_id, r.sample_id): (r, b, t) for r, b, t in old_specs}
                new_map = {(r.evidence.event_id, r.sample_id): (r, b, t) for r, b, t in new_specs}
                for k in old_map.keys() | new_map.keys():
                    old_item, new_item = old_map.get(k), new_map.get(k)
                    if old_item != new_item:
                        if old_item is not None:
                            changed_bounds.add(old_item[1])
                        if new_item is not None:
                            changed_bounds.add(new_item[1])
            changed_bounds_W = tuple(sorted(changed_bounds))
        elif previous is None:
            changed_bounds_W = tuple(sorted({
                b for _, b in (
                    *surfaces_index.entries(), *voxels_index.entries(),
                    *objects_index.entries(), *rays_index.entries(), *tracks_index.entries(),
                )
            }))
        else:
            changed_bounds_W = ()

        self.snapshot = VerifiedMapSnapshot(
            key, settings.frame_id, settings.clock_id, origin, size, MappingProxyType(self.anchors),
            surfaces_index, objects_index, voxels_index, rays_index, tracks_index,
            changed_bounds_W, coverage,
        )
        if not incremental and previous is not None:
            delta = snapshot_changes(previous.snapshot, self.snapshot)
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
