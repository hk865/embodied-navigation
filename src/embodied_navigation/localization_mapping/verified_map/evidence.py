"""由真实首回波生成体素、盒内芯和椭球内芯的可见性证据。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .lifecycle import LifecycleConfig
from .types import EvidenceRef, Vec3


@dataclass(frozen=True)
class WorldRay:
    evidence: EvidenceRef
    sample_id: str
    origin_W: Optional[Vec3]
    endpoint_W: Vec3
    return_kind: str = "hit"
    range_sigma_m: float = 0.0

    def segment(self):
        """地图系点云只提供端点；只有已知发射原点的实测首回波可以穿空。"""
        if (self.return_kind != "hit" or self.origin_W is None
                or self.evidence.source_kind == "lio_deskewed_map"):
            return None
        start = np.asarray(self.origin_W, dtype=float)
        delta = np.asarray(self.endpoint_W) - start
        length = float(np.linalg.norm(delta))
        if length <= 0:
            return None
        return start, delta / length, length


def ray_margin(ray, config):
    return config.range_guard_m + config.range_sigma_factor * ray.range_sigma_m


def _interior_interval(start, direction, half_axes, shape_kind):
    """在单位形状中求直线严格穿过内部的开区间，拒绝切线与贴面。"""
    p = start / half_axes
    d = direction / half_axes
    if shape_kind == "ellipsoid":
        a = float(d @ d)
        b = float(d @ p)
        det = b * b - a * (float(p @ p) - 1.0)
        if det <= 0:
            return None
        root = np.sqrt(det)
        return (-b - root) / a, (-b + root) / a
    moving = np.abs(d) > 1e-14
    if np.any(np.abs(p[~moving]) >= 1.0):
        return None
    near = (-1.0 - p[moving]) / d[moving]
    far = (1.0 - p[moving]) / d[moving]
    enter = float(np.minimum(near, far).max())
    leave = float(np.maximum(near, far).min())
    return (enter, leave) if enter < leave else None


def ray_cells(ray: WorldRay, grid_origin_W, voxel_m, config=LifecycleConfig()):
    """沿半开体素精确步进，首个实测终点命中；内芯穿越且有远界余量时投穿空。"""
    if ray.return_kind != "hit":
        return
    grid = np.asarray(grid_origin_W, dtype=float)
    end = np.asarray(ray.endpoint_W, dtype=float)
    end_cell = np.floor((end - grid) / voxel_m).astype(np.int64)
    segment = ray.segment()
    if segment is not None:
        start, direction, length = segment
        cell = np.floor((start - grid) / voxel_m).astype(np.int64)
        steps = np.sign(direction).astype(np.int64)
        moving = steps != 0
        next_face = grid + (cell + (steps > 0)) * voxel_m
        cross = np.full(3, np.inf)
        period = np.full(3, np.inf)
        cross[moving] = (next_face[moving] - start[moving]) / direction[moving]
        period[moving] = voxel_m / np.abs(direction[moving])
        half_core = np.full(3, 0.5 * voxel_m * config.voxel_core_fraction)
        free_limit = length - ray_margin(ray, config)
        entered = 0.0
        while not np.array_equal(cell, end_cell):
            leave = float(cross.min())
            if leave >= free_limit:
                break
            center = grid + (cell + 0.5) * voxel_m
            if entered > 0 and _interior_interval(start - center, direction, half_core, "obb"):
                yield tuple(map(int, cell)), "clear"
            axes = cross <= leave + 1e-13 * max(1.0, abs(leave))
            cell[axes] += steps[axes]
            cross[axes] += period[axes]
            entered = leave
    yield tuple(map(int, end_cell)), "hit"


def object_ray_vote(rays, pose, half_axes_m, shape_kind, config=LifecycleConfig()):
    """同一捕获中，命中优先；至少两条空间分离的内芯穿越才能判定整物离开。"""
    transform = np.asarray(pose, dtype=float)
    half = np.asarray(half_axes_m, dtype=float)
    centers = set()
    clearing_refs = []
    occluded = []
    for ray in rays:
        segment = ray.segment()
        if segment is None:
            if ray.return_kind == "hit":
                endpoint = (np.asarray(ray.endpoint_W) - transform[:3, 3]) @ transform[:3, :3] / half
                inside = (endpoint @ endpoint <= 1 if shape_kind == "ellipsoid"
                          else np.max(np.abs(endpoint)) <= 1)
                if inside:
                    return "hit", (ray.evidence,)
            continue
        origin, direction, length = segment
        local = (origin - transform[:3, 3]) @ transform[:3, :3]
        local_dir = direction @ transform[:3, :3]
        full = _interior_interval(local, local_dir, half, shape_kind)
        if full is None or full[1] <= 0:
            continue
        margin = ray_margin(ray, config)
        if full[0] - margin <= length <= full[1] + margin:
            return "hit", (ray.evidence,)
        core = _interior_interval(local, local_dir, half * config.object_core_fraction, shape_kind)
        if core is None or core[0] < 0:
            continue
        if length < full[0] - margin:
            occluded.append(ray.evidence)
        elif length > full[1] + margin:
            midpoint = (local + 0.5 * sum(core) * local_dir) / half
            centers.add(tuple(midpoint))
            clearing_refs.append(ray.evidence)
    if len(centers) >= 2:
        offsets = np.asarray(list(centers))
        spread = np.ptp(offsets, axis=0)
        separated = np.max(spread) >= config.object_min_separation
        if not separated and np.linalg.norm(spread) >= config.object_min_separation:
            separated = any(np.any(np.linalg.norm(offsets[i+1:] - row, axis=1)
                                   >= config.object_min_separation) for i, row in enumerate(offsets[:-1]))
        if separated:
            return "clear", tuple(dict.fromkeys(clearing_refs))
    return ("occluded", tuple(dict.fromkeys(occluded))) if occluded else ("unknown", ())
