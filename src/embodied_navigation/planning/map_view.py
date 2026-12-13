"""冻结地图的只读消费端，按锚点撤换局部贡献并原子发布规划切片。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, fields, replace
from itertools import product
import json
import math
from pathlib import Path
from threading import RLock
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Protocol, Tuple

import numpy as np

from embodied_navigation.common.geometry.rigid import aabb_obb_disjoint
from .distance_fields import (
    TILE, VoxelField, combine_voxels, derive_tile, grid_index, immutable_map, swept_volume_reason,
)
from .support_layers import GridXY, NodeId, RobotProfile, SupportNode, SupportPoint, Vec3
from .support_layers import allowed_transition, continuous_seam, covered_sweep, project_surface


class KeyLike(Protocol):
    @property
    def map_id(self) -> str: ...

    @property
    def session_id(self) -> str: ...

    @property
    def epoch(self) -> int: ...

    @property
    def end_offset(self) -> int: ...

    @property
    def as_of_ns(self) -> int: ...

    @property
    def pose_revision(self) -> int: ...

    @property
    def config_digest(self) -> str: ...


@dataclass(frozen=True)
class SnapshotKey:
    map_id: str
    session_id: str
    epoch: int
    end_offset: int
    as_of_ns: int
    pose_revision: int
    config_digest: str

    @classmethod
    def from_key(cls, key):
        if isinstance(key, cls):
            return key
        get = key.__getitem__ if isinstance(key, Mapping) else lambda name: getattr(key, name)
        return cls(*(get(f.name) for f in fields(cls)))


class SurfaceLike(Protocol):
    @property
    def surface_id(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def normal_W(self) -> Vec3: ...

    @property
    def offset_W(self) -> float: ...

    @property
    def support_bounds_W(self) -> Tuple[Vec3, Vec3]: ...

    @property
    def local_polygon(self) -> Tuple[Vec3, ...]: ...

    @property
    def holes(self) -> Tuple[Tuple[Vec3, ...], ...]: ...

    @property
    def role(self) -> str: ...

    @property
    def state(self) -> str: ...


class SnapshotLike(Protocol):
    @property
    def key(self) -> KeyLike: ...

    @property
    def frame_id(self) -> str: ...

    @property
    def clock_id(self) -> str: ...

    @property
    def grid_origin_W(self) -> Vec3: ...

    @property
    def voxel_m(self) -> float: ...

    @property
    def anchors(self) -> Mapping: ...

    @property
    def surfaces(self) -> Iterable[SurfaceLike]: ...

    @property
    def objects(self) -> Iterable: ...

    @property
    def voxels(self) -> Iterable: ...

    @property
    def rays(self) -> Iterable: ...

    @property
    def dynamic_tracks(self) -> Iterable: ...

    @property
    def changed_bounds_W(self) -> Iterable: ...

    @property
    def coverage(self) -> Any: ...


class UnifiedMapView(Protocol):
    def latest(self) -> SnapshotLike: ...
    def slice(self, as_of_ns: int, pose_revision: int, *, end_offset: Optional[int] = None) -> SnapshotLike: ...
    def changes(self, since: KeyLike, until: KeyLike) -> Any: ...


def planning_effect(state):
    return {
        "verified": "persistent_support_or_static_obstacle",
        "candidate": "immediate_obstacle_no_support",
        "tentative": "immediate_obstacle_no_support",
        "evicted": "revoke_old_static_handoff_4d",
    }[state]


class _Record(Mapping):
    """保留冻结契约及上游扩展字段的深只读 JSON 记录。"""

    __slots__ = ("_items",)

    def __init__(self, items):
        object.__setattr__(self, "_items", MappingProxyType(items))

    def __getitem__(self, key):
        return self._items[key]

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getattr__(self, name):
        try:
            return self._items[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        raise AttributeError("immutable snapshot")


def _freeze(obj):
    if isinstance(obj, Mapping):
        return _Record({key: _freeze(value) for key, value in obj.items()})
    if isinstance(obj, (tuple, list)):
        return tuple(_freeze(value) for value in obj)
    return obj


def snapshot_from_dict(payload):
    """从冻结字段反序列化，锚点矩阵按行储存，集合可为记录列表或标识到记录的映射。"""
    data = {k: _freeze(v) for k, v in payload.items()}
    data["key"] = SnapshotKey.from_key(payload["key"])
    return _Record(data)


def read_snapshot(path):
    return snapshot_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _values(collection):
    return collection.values() if isinstance(collection, Mapping) else collection


def _tile(xy):
    return (xy[0] // TILE, xy[1] // TILE)


def _range(a, b, origin, pitch):
    return range(grid_index(a, origin, pitch), grid_index(b, origin, pitch) + 1)


def _raster_surface(s, anchor, origin, pitch, hits, supports):
    info = project_surface(s, anchor, pitch)
    if info is None:
        lo, hi = s.support_bounds_W
        for cell in product(*(_range(a, b, o, pitch) for a, b, o in zip(lo, hi, origin))):
            hits[cell].add("obstacle" if s.state == "verified" else "immediate")
        return
    axis, axes, footprint, ring = info
    normal = np.asarray(s.normal_W)
    upward = normal[2] / np.linalg.norm(normal)
    qualified = s.state == "verified" and s.role in ("floor", "support_surface", "stair_tread")
    # 坡度在发布前按机器人配置筛选。近垂直面只能产生障碍。
    qualified = qualified and axis == 2 and upward > 0
    if qualified and s.role in ("floor", "stair_tread"):
        material = "ground" if s.role == "floor" else "stair"
    elif s.role == "stair_riser" and s.state == "verified":
        material = "stair"
    else:
        material = "obstacle" if s.state == "verified" else "immediate"
    lo = np.maximum(ring.min(axis=0), s.support_bounds_W[0])
    hi = np.minimum(ring.max(axis=0), s.support_bounds_W[1])
    for iu, iv in product(*(_range(lo[d], hi[d], origin[d], pitch) for d in axes)):
        low = [origin[d] + i*pitch for d, i in zip(axes, (iu, iv))]
        if not footprint.intersects_cell(*low, pitch):
            continue
        mid = [coord + pitch/2 for coord in low]
        zaxis = -(s.offset_W + normal[axes[0]]*mid[0] + normal[axes[1]]*mid[1]) / normal[axis]
        span = pitch/2 * (abs(normal[axes[0]]) + abs(normal[axes[1]])) / abs(normal[axis])
        za, zb = max(lo[axis], zaxis-span), min(hi[axis], zaxis+span)
        if za > zb + 1e-8:
            continue
        for w in _range(za, zb, origin[axis], pitch):
            cell = [0, 0, 0]
            cell[axis], cell[axes[0]], cell[axes[1]] = w, iu, iv
            hits[tuple(cell)].add(material)
            if s.role == "stair_riser" and s.state == "verified":
                hits[tuple(cell)].add("riser")
        if qualified and za-1e-8 <= zaxis <= zb+1e-8 and footprint.contains(mid):
            point = SupportPoint((mid[0], mid[1], float(zaxis)), s.surface_id, s.anchor_id, s.role,
                                 footprint, (*normal, s.offset_W))
            supports[(iu, iv)].append(point)


def _raster_object(obj, origin, pitch, hits):
    matrix = np.asarray(obj.T_W_object, dtype=float)
    axes = np.asarray(obj.half_axes_m, dtype=float)
    box = {"r": matrix[:3, :3], "c": matrix[:3, 3], "h": axes}
    extent = np.abs(box["r"]) @ axes
    tag = ("object", obj.entity_id, obj.generation)
    # 椭球的有向外包盒为保守碰撞边界。
    for cell in product(*(_range(c-e, c+e, o, pitch) for c, e, o in zip(box["c"], extent, origin))):
        lo = np.asarray(origin) + np.asarray(cell)*pitch
        if not aabb_obb_disjoint(lo, lo+pitch, box, 1e-10):
            hits[cell].add(tag)


def _voxel_materials(surfaces, voxels):
    """聚合体素与有向支撑可复用同次测量；只有同格同来源才消去重复碰撞。"""
    supports = {s.surface_id: ("ground" if s.role == "floor" else "stair") for s in surfaces
                if s.state == "verified" and s.role in ("floor", "stair_tread", "stair_riser")}
    evidence = defaultdict(list)
    for v in voxels:
        sid = getattr(v, "component_id", None)
        if v.state == "verified" and v.occupancy == "occupied" and sid in supports:
            refs = {r.event_id for r in v.evidence}
            if refs:
                evidence[tuple(v.cell)].append((refs, supports[sid]))
    for v in voxels:
        sid = getattr(v, "component_id", None)
        tag = None
        if v.occupancy == "free":
            tag = "free"
        elif v.occupancy == "occupied" and v.state != "evicted":
            tag = "measured" if v.state == "verified" else "immediate"
            if v.state == "verified" and sid in supports:
                tag = supports[sid]
            elif sid is None and tuple(v.cell) in evidence:
                refs = {r.event_id for r in getattr(v, "evidence", ())}
                if refs:
                    match = next((t for seen, t in evidence[tuple(v.cell)] if refs <= seen), None)
                    tag = match or tag
        if tag is not None:
            yield tag, v


def _raster_group(records, matrix, origin, pitch, profile):
    hits = defaultdict(set)
    supports = defaultdict(list)
    for kind, record in records:
        if kind not in ("object", "surface"):
            hits[tuple(record.cell)].add(kind)
            continue
        if record.state == "evicted":
            continue
        if kind == "object":
            _raster_object(record, origin, pitch, hits)
        else:
            normal = np.asarray(record.normal_W)
            slope_ok = normal[2] >= np.linalg.norm(normal)*math.cos(math.radians(profile.max_slope_deg))
            _raster_surface(record, matrix, origin, pitch, hits, supports if slope_ok else defaultdict(list))
    tiles = defaultdict(lambda: ({}, {}))
    for cell, materials in hits.items():
        tiles[_tile(cell)][0][cell] = materials
    for xy, column in supports.items():
        tiles[_tile(xy)][1][xy] = column
    return dict(tiles)


def _anchor_matrices(snapshot):
    if isinstance(snapshot.anchors, Mapping):
        items = snapshot.anchors.items()
    else:
        items = ((anchor.anchor_id, anchor) for anchor in snapshot.anchors)
    return {key: tuple(tuple(row) for row in getattr(value, "T_W_K", value)) for key, value in items}


def _has_riser(field, x, y, lo_z, hi_z):
    # 立面恰位于格界时，须在相邻闭格中核对整个高度区间。
    for eps_x, eps_y in product((-1e-8, 1e-8), repeat=2):
        xy = field.cell((x+eps_x, y+eps_y, lo_z))[:2]
        if all("riser" in field.materials.get((*xy, k), ())
               for k in _range(lo_z+1e-8, hi_z-1e-8, field.grid_origin_W[2], field.voxel_m)):
            return True
    return False


def _sweep_shapes(field, profile, column_at, a, b):
    shapes = {a.footprint, b.footprint}
    half = profile.radius_m
    xs, ys = [(min(a.xyz[d], b.xyz[d])-half, max(a.xyz[d], b.xyz[d])+half) for d in (0,1)]
    for x, y in product(_range(*xs, field.grid_origin_W[0], field.voxel_m),
                        _range(*ys, field.grid_origin_W[1], field.voxel_m)):
        for point in column_at((x,y), ()):
            if point.role == "support_surface" or point.footprint in shapes:
                continue
            for end in (a,b):
                dz = point.xyz[2]-end.xyz[2]
                if continuous_seam(end, point):
                    shapes.add(point.footprint)
                    break
                limit = max(profile.max_step_up_m, profile.max_step_down_m)
                if abs(dz) > limit or "stair_tread" not in (end.role, point.role):
                    continue
                for t in end.footprint.cuts(end.xyz[:2], point.xyz[:2]):
                    px, py = (end.xyz[d]+(point.xyz[d]-end.xyz[d])*t for d in (0,1))
                    if _has_riser(field, px, py, min(point.xyz[2], end.xyz[2]), max(point.xyz[2], end.xyz[2])):
                        shapes.add(point.footprint)
                        break
    return tuple(shapes)


@dataclass(frozen=True)
class PlannerSlice:
    key: SnapshotKey
    frame_id: str
    clock_id: str
    grid_origin_W: Vec3
    resolution_m: float
    profile: RobotProfile
    anchors: Mapping
    nodes: Mapping[NodeId, SupportNode]
    columns: Mapping[GridXY, tuple]
    voxels: VoxelField
    dynamic_tracks: tuple
    objects: tuple
    changed_tiles: frozenset
    valid_until_ns: Optional[int] = None

    @property
    def snapshot_key(self):
        return self.key

    def cell_xy(self, x, y):
        return (grid_index(x, self.grid_origin_W[0], self.resolution_m),
                grid_index(y, self.grid_origin_W[1], self.resolution_m))

    def has_riser(self, x, y, lo_z, hi_z):
        return _has_riser(self.voxels, x, y, lo_z, hi_z)

    def support_footprints(self, a, b):
        return _sweep_shapes(self.voxels, self.profile, self.columns.get, a, b)

    def sweep_reason(self, p, q, a, b):
        """在支撑高度坐标检查实际折线段，可用于格心之间或带亚格偏移的轨迹交付。"""
        if p is not a.xyz or q is not b.xyz:
            a, b = replace(a, xyz=tuple(p)), replace(b, xyz=tuple(q))
        shapes = self.support_footprints(a, b)
        if not covered_sweep(p[:2], q[:2], self.profile.radius_m, shapes):
            return "unsupported_footprint"
        return swept_volume_reason(self.voxels, self.profile, p, q)

    def approach_stances(self, entity_id):
        """返回可站立且从机体上沿能看到目标边界的实测站位，按边界距离排序。"""
        active = (obj for obj in self.objects if obj.entity_id == entity_id and obj.state != "evicted")
        obj = max(active, key=lambda item: item.generation, default=None)
        if obj is None:
            return ()
        pose = np.asarray(obj.T_W_object)
        axes = np.asarray(obj.half_axes_m)
        if not (np.isfinite(axes).all() and (axes > 0).all() and np.isfinite(pose).all()):
            return ()
        rotation, center = pose[:3,:3], pose[:3,3]
        distance_limit = self.profile.max_approach_m
        bound = abs(rotation) @ axes + distance_limit
        xr, yr = (_range(center[d]-bound[d], center[d]+bound[d], self.grid_origin_W[d], self.resolution_m)
                  for d in (0,1))
        identity = ("object", obj.entity_id, obj.generation)
        stances = {}
        for xy in product(xr,yr):
            for n in self.columns.get(xy, ()):
                if not n.traversable:
                    continue
                eye = np.asarray(n.xyz) + (0., 0., self.profile.height_m)
                local = rotation.T @ (eye-center)
                scaled = local/axes
                if obj.shape_kind == "ellipsoid":
                    stretch = np.linalg.norm(scaled)
                    if stretch <= 1.:
                        continue
                    endpoints = [local/stretch]
                else:
                    if max(np.abs(scaled)) <= 1.:
                        continue
                    endpoints = [np.clip(local, -axes, axes)]
                # 可见近端被遮时，继续检查其它面向观察点的半轴端点。
                for axis in range(3):
                    if abs(local[axis]) > axes[axis]:
                        point = np.zeros(3)
                        point[axis] = math.copysign(axes[axis], local[axis])
                        endpoints.append(point)
                for endpoint in endpoints:
                    distance = float(np.linalg.norm(local-endpoint))
                    if distance <= distance_limit and self.voxels.visible_to_object(
                            eye, center+rotation@endpoint, identity):
                        stances[n.xyz] = min(distance, stances.get(n.xyz, math.inf))
        return tuple(sorted(stances, key=lambda point: (stances[point], point)))

    def neighbors(self, node_id):
        x, y, _ = node_id
        a = self.nodes[node_id]
        if not a.traversable:
            return ()
        found = []
        for dx, dy in product((-1, 0, 1), repeat=2):
            if dx == dy == 0:
                continue
            if dx and dy and not all(any(n.surface_id == a.surface_id and n.traversable
                                         for n in self.columns.get(side, ()))
                                     for side in ((x+dx, y), (x, y+dy))):
                continue
            for b in self.columns.get((x+dx, y+dy), ()):
                if allowed_transition(self, a, b, (dx, dy)):
                    found.append((x+dx, y+dy, b.surface_id))
        return tuple(found)


class PlannerMapView:
    """对不可变完整快照作差，只重栅格化改变的锚点并重算外扩影响区。"""

    def __init__(self, profile=RobotProfile(), *, truncation_m=1.0, source: Optional[UnifiedMapView] = None):
        if not math.isfinite(truncation_m) or truncation_m <= profile.radius_m:
            raise ValueError("truncation must exceed robot radius")
        self.profile = profile
        self.truncation_m = truncation_m
        self.source = source
        self._lock = RLock()
        self._published = None
        self._groups = {}
        self._tiles = {}

    def latest(self):
        if self.source is not None:
            return self.update(self.source.latest())
        with self._lock:
            return self._published

    def slice(self, as_of_ns, pose_revision, *, end_offset=None):
        """历史读取不更改执行端活动切片；追加日志前缀可由调用方精确指定。"""
        if self.source is None:
            current = self.latest()
            if current and current.key.as_of_ns == as_of_ns and current.key.pose_revision == pose_revision:
                if end_offset is None or end_offset == current.key.end_offset:
                    return current
            raise KeyError("historical snapshot needs a source")
        historical = self.source.slice(as_of_ns, pose_revision, end_offset=end_offset)
        return PlannerMapView(self.profile, truncation_m=self.truncation_m).update(historical)

    def update(self, snapshot: SnapshotLike) -> PlannerSlice:
        with self._lock:
            return self._update(snapshot)

    def _update(self, snapshot):
        key = SnapshotKey.from_key(snapshot.key)
        previous = self._published
        deadline = getattr(snapshot, "valid_until_ns", None)
        if deadline is not None and (type(deadline) is not int or deadline < key.as_of_ns):
            raise ValueError("invalid_slice_deadline")
        if previous and previous.key == key:
            if previous.valid_until_ns != deadline:
                self._published = replace(previous, valid_until_ns=deadline)
            return self._published
        origin, pitch = tuple(snapshot.grid_origin_W), float(snapshot.voxel_m)
        if not math.isfinite(pitch) or pitch <= 0 or not all(map(math.isfinite, origin)):
            raise ValueError("invalid metric map grid")
        stream = (key.map_id, key.session_id, key.epoch, key.config_digest)
        if previous:
            p = previous.key
            if (p.map_id, p.session_id) == (key.map_id, key.session_id) and key.epoch < p.epoch:
                raise ValueError("stale planner epoch")
            if (p.map_id, p.session_id, p.epoch, p.config_digest) == stream:
                if key.pose_revision < p.pose_revision or key.end_offset < p.end_offset or key.as_of_ns < p.as_of_ns:
                    raise ValueError("stale planner snapshot")
        reusable = previous and (p.map_id, p.session_id, p.epoch, p.config_digest) == stream and (
            origin, pitch, snapshot.frame_id, snapshot.clock_id) == (
                previous.grid_origin_W, previous.resolution_m, previous.frame_id, previous.clock_id)
        anchors = _anchor_matrices(snapshot)
        inputs = defaultdict(list)
        surfaces = tuple(_values(snapshot.surfaces))
        objects = tuple(_values(snapshot.objects))
        for kind, rows in (("surface", surfaces), ("object", objects)):
            for row in rows:
                inputs[("geometry", row.anchor_id)].append((kind, row))
        # 世界体素在上游已按当前位姿修订重投影；按块失效，不再应用锚点变换。
        for tag, row in _voxel_materials(surfaces, tuple(_values(snapshot.voxels))):
            inputs[("voxel", _tile(row.cell))].append((tag, row))
        old_groups = self._groups if reusable else {}
        groups = {}
        tiles = self._tiles.copy() if reusable else {}
        dirty = set()
        for group in old_groups.keys() | inputs.keys():
            old = old_groups.get(group)
            matrix = anchors.get(group[1]) if group[0] == "geometry" else None
            records = tuple(inputs.get(group, ()))
            if old and old[0] == records and old[1] == matrix:
                groups[group] = old
                continue
            raster = _raster_group(records, matrix, origin, pitch, self.profile)
            if records:
                groups[group] = records, matrix, raster
            for tile in raster.keys() | (old[2].keys() if old else set()):
                if tile not in dirty:
                    tiles[tile] = tiles.get(tile, {}).copy()
                    dirty.add(tile)
                if tile in raster:
                    tiles[tile][group] = raster[tile]
                else:
                    tiles[tile].pop(group, None)
        labels = dict(previous.voxels.labels) if reusable else {}
        materials = dict(previous.voxels.materials) if reusable else {}
        # 按旧块枚举待撤销格，保留同块内其他锚点的有效来源。
        for tile in dirty:
            if reusable:
                for old_hits, _ in self._tiles.get(tile, {}).values():
                    for cell in old_hits:
                        labels.pop(cell, None)
                        materials.pop(cell, None)
            merged = defaultdict(set)
            for hits, _ in tiles[tile].values():
                for cell, tags in hits.items():
                    merged[cell].update(tags)
            for cell, tags in merged.items():
                labels[cell], materials[cell] = combine_voxels(tags)
            if not tiles[tile]:
                del tiles[tile]
        voxel_tiles = dict(previous.voxels.tiles) if reusable else {}
        for tile in dirty:
            if tile in tiles:
                voxel_tiles[tile] = immutable_map({c: labels[c] for hits, _ in tiles[tile].values() for c in hits})
            else:
                voxel_tiles.pop(tile, None)
        contacts = dict(previous.voxels.contacts) if reusable else {}
        for tile in dirty:
            if reusable:
                for _, old_points in self._tiles.get(tile, {}).values():
                    for xy in old_points:
                        contacts.pop(xy, None)
            bands = defaultdict(set)
            for _, points in tiles.get(tile, {}).values():
                for xy, column in points.items():
                    for point in column:
                        if point.role == "support_surface":
                            continue
                        nx, ny, nz, _ = point.plane
                        span = (abs(nx) + abs(ny))*pitch/(2*nz)
                        bounds = tuple(grid_index(point.xyz[2]+h, origin[2], pitch) for h in (-span,span))
                        bands[xy].add((point.xyz[2], *bounds))
            contacts.update((xy, tuple(sorted(rows))) for xy, rows in bands.items())
        field = VoxelField(origin, pitch, immutable_map(labels), immutable_map(materials),
                           immutable_map(voxel_tiles), immutable_map(contacts))

        def raw_column(xy, default):
            return [p for _, points in tiles.get(_tile(xy), {}).values() for p in points.get(xy, default)]

        def footprints(a, b):
            return _sweep_shapes(field, self.profile, raw_column, a, b)

        halo = math.ceil((self.truncation_m + self.profile.radius_m) / (pitch*TILE)) + 1
        affected = {(x+dx, y+dy) for x, y in dirty for dx in range(-halo, halo+1) for dy in range(-halo, halo+1)}
        columns = dict(previous.columns) if reusable else {}
        nodes = dict(previous.nodes) if reusable else {}
        for tile in affected:
            if reusable:
                for _, old_points in self._tiles.get(tile, {}).values():
                    for xy in old_points:
                        for n in columns.pop(xy, ()):
                            nodes.pop((*xy, n.surface_id), None)
            points = defaultdict(list)
            for _, contributions in tiles.get(tile, {}).values():
                for xy, column in contributions.items():
                    points[xy].extend(column)
            derived = derive_tile(tile, points, field, self.profile, self.truncation_m, footprints)
            nodes.update(derived)
            for xy, column in points.items():
                ordered = sorted(column, key=lambda n: (n.xyz[2], n.surface_id))
                columns[xy] = tuple(derived[(*xy, n.surface_id)] for n in ordered)
        result = PlannerSlice(key, snapshot.frame_id, snapshot.clock_id, origin, pitch, self.profile,
                              immutable_map(anchors), immutable_map(nodes), immutable_map(columns), field,
                              tuple(_values(snapshot.dynamic_tracks)), objects, frozenset(affected), deadline)
        self._groups, self._tiles, self._published = groups, tiles, result
        return result
