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


from math import floor, inf, sqrt


def _obb_interior_hit(ox: float, oy: float, oz: float,
                      dx: float, dy: float, dz: float,
                      hx: float, hy: float, hz: float) -> bool:
    """标量判定直线是否严格穿过中心在原点、半轴为 (hx, hy, hz) 的包围盒内部。"""
    px, py, pz = ox / hx, oy / hy, oz / hz
    vx, vy, vz = dx / hx, dy / hy, dz / hz
    enter = -inf
    leave = inf
    for p_val, v_val in ((px, vx), (py, vy), (pz, vz)):
        if -1e-14 <= v_val <= 1e-14:
            if p_val <= -1.0 or p_val >= 1.0:
                return False
        else:
            t0 = (-1.0 - p_val) / v_val
            t1 = (1.0 - p_val) / v_val
            if t0 > t1:
                t0, t1 = t1, t0
            if t0 > enter:
                enter = t0
            if t1 < leave:
                leave = t1
            if enter >= leave:
                return False
    return enter < leave


def ray_cells(ray: WorldRay, grid_origin_W, voxel_m, config=LifecycleConfig()):
    """沿半开体素精确步进，首个实测终点命中；内芯穿越且有远界余量时投穿空。"""
    if ray.return_kind != "hit":
        return
    gx, gy, gz = float(grid_origin_W[0]), float(grid_origin_W[1]), float(grid_origin_W[2])
    vm = float(voxel_m)
    inv_vm = 1.0 / vm
    ex, ey, ez = float(ray.endpoint_W[0]), float(ray.endpoint_W[1]), float(ray.endpoint_W[2])
    end_cx = floor((ex - gx) * inv_vm)
    end_cy = floor((ey - gy) * inv_vm)
    end_cz = floor((ez - gz) * inv_vm)
    origin_W = ray.origin_W
    if origin_W is not None and ray.evidence.source_kind != "lio_deskewed_map":
        sx, sy, sz = float(origin_W[0]), float(origin_W[1]), float(origin_W[2])
        ddx, ddy, ddz = ex - sx, ey - sy, ez - sz
        length = sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
        if length > 0.0:
            inv_len = 1.0 / length
            dx, dy, dz = ddx * inv_len, ddy * inv_len, ddz * inv_len
            cx = floor((sx - gx) * inv_vm)
            cy = floor((sy - gy) * inv_vm)
            cz = floor((sz - gz) * inv_vm)
            step_x = 1 if dx > 0.0 else (-1 if dx < 0.0 else 0)
            step_y = 1 if dy > 0.0 else (-1 if dy < 0.0 else 0)
            step_z = 1 if dz > 0.0 else (-1 if dz < 0.0 else 0)
            tx = (gx + (cx + (1 if step_x > 0 else 0)) * vm - sx) / dx if step_x else inf
            ty = (gy + (cy + (1 if step_y > 0 else 0)) * vm - sy) / dy if step_y else inf
            tz = (gz + (cz + (1 if step_z > 0 else 0)) * vm - sz) / dz if step_z else inf
            px = vm / abs(dx) if step_x else inf
            py = vm / abs(dy) if step_y else inf
            pz = vm / abs(dz) if step_z else inf
            half_core = 0.5 * vm * float(config.voxel_core_fraction)
            free_limit = length - ray_margin(ray, config)
            entered = 0.0
            while not (cx == end_cx and cy == end_cy and cz == end_cz):
                leave = tx if tx <= ty else ty
                if tz < leave:
                    leave = tz
                if leave >= free_limit:
                    break
                if entered > 0.0:
                    ccx = gx + (cx + 0.5) * vm
                    ccy = gy + (cy + 0.5) * vm
                    ccz = gz + (cz + 0.5) * vm
                    if _obb_interior_hit(sx - ccx, sy - ccy, sz - ccz, dx, dy, dz, half_core, half_core, half_core):
                        yield (cx, cy, cz), "clear"
                tol = leave + 1e-13 * (1.0 if abs(leave) <= 1.0 else abs(leave))
                if tx <= tol:
                    cx += step_x
                    tx += px
                if ty <= tol:
                    cy += step_y
                    ty += py
                if tz <= tol:
                    cz += step_z
                    tz += pz
                entered = leave
    yield (end_cx, end_cy, end_cz), "hit"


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
