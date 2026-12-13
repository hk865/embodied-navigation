"""从同一世界切片栅格化结构墙、可见自由域、支撑和截断距离骨架。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage

from ..hybrid_store.contact import horizontal_hull
from .geometry import records


def frozen_array(array):
    """冻结底层缓冲区，外部无法通过修改视图污染历史切片。"""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class Grid:
    origin_xy: tuple
    step: float
    shape: tuple

    def indices(self, points):
        """返回点所在格子的列、行。"""
        return np.floor((np.asarray(points)[..., :2] - self.origin_xy) / self.step + 1e-9).astype(int)

    def centers(self, indices):
        return (np.asarray(indices) + 0.5) * self.step + self.origin_xy

    def in_bounds(self, indices):
        return np.all((indices >= 0) & (indices < self.shape[::-1]), axis=-1)


def ring_mask(grid, ring):
    """以格心是否在实测多边形内部栅格化，兼容凹多边形。"""
    mask = np.zeros(grid.shape, bool)
    if len(ring) < 3:
        return mask
    corners = np.asarray(ring)[:, :2]
    low = np.maximum(0, grid.indices(corners.min(axis=0)))
    high = np.minimum(grid.shape[::-1], grid.indices(corners.max(axis=0)) + 1)
    if np.any(high <= low):
        return mask
    x = grid.origin_xy[0] + (np.arange(low[0], high[0]) + 0.5) * grid.step
    y = grid.origin_xy[1] + (np.arange(low[1], high[1])[:, None] + 0.5) * grid.step
    interior = mask[low[1]:high[1], low[0]:high[0]]
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        if a[1] != b[1]:
            interior ^= ((a[1] > y) != (b[1] > y)) & (x < a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
    return mask


def polygon_mask(grid, outer, holes):
    mask = ring_mask(grid, outer)
    for hole in holes:
        mask &= ~ring_mask(grid, hole)
    return mask


def polygon_window(grid, outer, holes=()):
    """局部包围格窗内扫描实测面，避免每个小片持有整层画布。"""
    pts = np.asarray(outer)[:, :2]
    low = np.clip(grid.indices(pts.min(axis=0)), 0, grid.shape[::-1])
    high = np.clip(grid.indices(pts.max(axis=0)) + 1, 0, grid.shape[::-1])
    window = (slice(low[1], high[1]), slice(low[0], high[0]))
    local = Grid(tuple(np.asarray(grid.origin_xy) + low * grid.step), grid.step, tuple((high-low)[::-1]))
    return window, polygon_mask(local, outer, holes)


def segment_cells(grid, a, b):
    """截取格网内的有限线段并采样到八邻接格。"""
    a, b = np.asarray(a)[:2], np.asarray(b)[:2]
    delta = b - a
    low, high = np.asarray(grid.origin_xy), np.asarray(grid.origin_xy) + grid.step * np.array(grid.shape[::-1])
    t0, t1 = 0.0, 1.0
    for d in range(2):
        if abs(delta[d]) < 1e-10:
            if a[d] < low[d] or a[d] >= high[d]:
                return np.empty((0, 2), int)
        else:
            ta, tb = (low[d] - a[d]) / delta[d], (high[d] - a[d]) / delta[d]
            t0, t1 = max(t0, min(ta, tb)), min(t1, max(ta, tb))
    if t1 < t0:
        return np.empty((0, 2), int)
    n = int(np.ceil(3 * max(abs(delta)) * (t1 - t0) / grid.step)) + 2
    indices = grid.indices(a + np.linspace(t0, t1, n)[:, None] * delta)
    return indices[grid.in_bounds(indices)]


@dataclass(frozen=True)
class RaySegment:
    origin: tuple
    endpoint: tuple
    ref: str


def world_rays(snapshot, anchor_poses):
    """只投影有发射原点、量测终点和有效返回类型的射线。"""
    rays = []
    for ray in records(snapshot.rays):
        kind = getattr(ray, 'return_kind', 'hit')
        evidence = getattr(ray, 'evidence', ray)
        if kind != 'hit' or getattr(evidence, 'source_kind', '') == 'lio_deskewed_map':
            continue
        a, b = getattr(ray, 'origin_W', None), getattr(ray, 'endpoint_W', None)
        if a is None or b is None:
            a, b = getattr(ray, 'origin_K', None), getattr(ray, 'endpoint_K', None)
            pose = anchor_poses.get(getattr(ray, 'anchor_id', None))
            if a is None or b is None or pose is None:
                continue
            a, b = (pose[:3, :3] @ p + pose[:3, 3] for p in (a, b))
        ref = getattr(evidence, 'event_id', '') or getattr(evidence, 'capture_id', '')
        rays.append(RaySegment(tuple(a), tuple(b), ref))
    return tuple(rays)


@dataclass(frozen=True)
class Layer:
    floor_id: str
    z_m: float
    grid: Grid
    wall: np.ndarray
    free: np.ndarray
    support: np.ndarray
    walkable: np.ndarray
    blocked: np.ndarray
    clearance_m: np.ndarray
    ridge: np.ndarray
    nearest_wall: np.ndarray
    wall_ids: tuple
    floor_sources: tuple
    structural_domain: np.ndarray


def _distance_field(wall_ids, free, step):
    """在已知自由域提取来自不同实墙且支撑方向相反的中轴点。"""
    if not np.any(wall_ids):
        return np.full(free.shape, 2.0), np.zeros_like(free), np.zeros_like(wall_ids)
    dist, nearest = ndimage.distance_transform_edt(wall_ids == 0, return_indices=True)
    labels = wall_ids[tuple(nearest)]
    rows, cols = np.indices(free.shape)
    dr, dc = nearest[0] - rows, nearest[1] - cols
    ridge = np.zeros_like(free)
    for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
        src = (slice(0, -dy or None), slice(max(-dx, 0), -max(dx, 0) or None))
        dst = (slice(dy, None), slice(max(dx, 0), -max(-dx, 0) or None))
        opposing = dr[src] * dr[dst] + dc[src] * dc[dst] < -0.30 * dist[src] * dist[dst]
        transition = opposing & (labels[src] != labels[dst])
        ridge[src] |= transition
        ridge[dst] |= transition
    ridge &= free & (dist * step < 2.0)
    return np.minimum(dist * step, 2.0), ridge, labels


def _dynamic_footprints(snapshot, floor_z, poses):
    """将当前有效的动态局部包围盒投影到对应楼面；过期位置只留给历史切片。"""
    footprints = []
    for track in records(getattr(snapshot, 'dynamic_tracks', ())):
        stamp = snapshot.key.as_of_ns
        if (track.available_ns > stamp or track.measured_ns > stamp
                or (track.valid_until_ns is not None and stamp > track.valid_until_ns)):
            continue
        if track.anchor_id not in poses:
            continue
        matrix = poses[track.anchor_id]
        points = np.array(list(product(*zip(*track.local_box)))) @ matrix[:3, :3].T + matrix[:3, 3]
        if np.min(points[:, 2]) < floor_z + 1.65 and np.max(points[:, 2]) > floor_z + 0.03:
            footprints.append(horizontal_hull(points, floor_z))
    return footprints


def build_layer(snapshot, floor, walls, objects, rays, poses):
    """多层投影仅采用相应楼面高度带内的射线、体素和实体。"""
    vertices = [p[:2] for face in floor.patches for p in face.outer_xyz]
    if not vertices:
        return None
    voxel = float(snapshot.voxel_m)
    step = min(0.10, max(0.05, voxel))
    base = np.asarray(snapshot.grid_origin_W, float)[:2]
    lo = np.floor((np.min(vertices, axis=0) - base) / step).astype(int) - 3
    hi = np.ceil((np.max(vertices, axis=0) - base) / step).astype(int) + 3
    grid = Grid(tuple(base + lo * step), step, tuple((hi - lo)[::-1]))
    support = np.zeros(grid.shape, bool)
    for face in floor.patches:
        window, area = polygon_window(grid, face.outer_xyz, face.holes_xyz)
        support[window] |= area
    wall_index = np.zeros(grid.shape, np.int32)
    for i, wall in enumerate(walls, 1):
        if wall.z_min_m > floor.z_m + 1.65 or wall.z_max_m <= floor.z_m + 0.05:
            continue
        cells = segment_cells(grid, wall.start_xy, wall.end_xy)
        wall_index[cells[:, 1], cells[:, 0]] = i
    blocked = np.zeros(grid.shape, bool)
    # 体素边界会把同一实测面裁成多个小片。按格内实测面积采样恢复结构轮廓，
    # 防止恰落在两片缝上的一列格心把连续房间分裂；可站立域仍用原格心。
    samples = np.zeros(grid.shape, np.uint8)
    for dx, dy in product((-0.25, 0.25), repeat=2):
        offset = np.asarray(grid.origin_xy) + grid.step * np.array((dx, dy))
        subgrid = Grid(tuple(offset), grid.step, grid.shape)
        covered = np.zeros(grid.shape, bool)
        for face in floor.patches:
            window, area = polygon_window(subgrid, face.outer_xyz, face.holes_xyz)
            covered[window] |= area
        samples += covered
    structural_domain = support | (samples >= 2)
    adjacent_support = ndimage.binary_dilation(support)
    for obj in objects:
        footprint = ring_mask(grid, obj.footprint_xy)
        blocked |= footprint
        # 床或柜子遮去地板时仍占房间面积，只有实测近地面且接邻楼面的足迹可补此孔。
        base = getattr(obj, "bottom_xyz", ())
        if base and abs(min(p[2] for p in base) - floor.z_m) < 0.15 and np.any(footprint & adjacent_support):
            structural_domain |= footprint
    for footprint in _dynamic_footprints(snapshot, floor.z_m, poses):
        blocked |= ring_mask(grid, footprint)
    free = np.zeros_like(support)
    origin = np.asarray(snapshot.grid_origin_W)
    for state in records(snapshot.voxels):
        center = origin + (np.asarray(state.cell) + 0.5) * voxel
        if not floor.z_m + 0.03 <= center[2] < floor.z_m + 1.65:
            continue
        if state.occupancy == 'free':
            dest = free
        elif state.occupancy == 'occupied' and state.state != 'evicted':
            dest = blocked
        else:
            continue
        start = np.maximum(0, grid.indices(center - 0.5 * voxel))
        end = np.minimum(grid.shape[::-1], grid.indices(center + 0.5 * voxel - 1e-7) + 1)
        if np.all(start < end):
            dest[start[1]:end[1], start[0]:end[0]] = True
    for ray in rays:
        a, b = np.asarray(ray.origin), np.asarray(ray.endpoint)
        delta = b - a
        limit = 1.0 - grid.step / max(np.linalg.norm(delta), grid.step)
        lower, upper = 0., limit
        if abs(delta[2]) < 1e-8:
            if not floor.z_m + 0.03 <= a[2] <= floor.z_m + 1.65:
                continue
        else:
            times = sorted((floor.z_m + h - a[2]) / delta[2] for h in (0.03, 1.65))
            lower, upper = max(lower, times[0]), min(upper, times[1])
        if lower < upper:
            cells = segment_cells(grid, a + lower * delta, a + upper * delta)
            free[cells[:, 1], cells[:, 0]] = True
    wall = wall_index != 0
    free &= ~(wall | blocked)
    walkable = free & support
    dist, ridge, nearest = _distance_field(wall_index, free, step)
    return Layer(floor.floor_id, floor.z_m, grid, *map(
        frozen_array, (wall, free, support, walkable, blocked, dist, ridge, nearest)),
        tuple(w.wall_id for w in walls),
        tuple((p.anchor_id, p.physical_group_id or p.surface_id) for p in floor.patches),
        frozen_array(structural_domain))
