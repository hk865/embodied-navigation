"""Habitat 坐标转换、位姿与针孔深度射线测量。"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from embodied_navigation.common.geometry import pose_from_xyz_yaw as pose_matrix_zup


def hab_to_mem(xyz_hab: Sequence[float]) -> tuple[float, float, float]:
    """将 Habitat 向上的 Y 轴转换为机器人系向上的 Z 轴。"""
    return (float(xyz_hab[0]), -float(xyz_hab[2]), float(xyz_hab[1]))


def mem_to_hab(xyz_mem: Sequence[float]) -> tuple[float, float, float]:
    """将机器人坐标转换为 Habitat 的世界坐标。"""
    return (float(xyz_mem[0]), float(xyz_mem[2]), -float(xyz_mem[1]))


def hab_quat_to_mem_yaw(quat_wxyz: Sequence[float]) -> float:
    """从 Habitat 四元数计算记忆坐标系航向角，单位为弧度。"""
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    # 用单位四元数旋转相机前向向量。
    fx = -2.0 * (x * z + w * y)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    # 将前向量转换为记忆坐标系的航向。
    return math.atan2(-fz, fx)


def measure_depth_bearing_range(
    depth_m: np.ndarray,
    bearing_deg: float,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.25,
    max_range_m: float = 10.0,
    band_half_deg: float = 5.0,
) -> float | None:
    """沿相机水平视角测量平面深度，正方位朝左，超出视场返回空值。"""
    if depth_m is None or depth_m.ndim < 2 or depth_m.size == 0:
        return None
    half_fov = 0.5 * float(hfov_deg)
    b_deg = float(bearing_deg)
    if abs(b_deg) > half_fov:
        return None
    h, w = depth_m.shape[:2]
    arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
    fx = (0.5 * w) / math.tan(math.radians(half_fov))
    b_lo = math.radians(max(-half_fov + 0.5, b_deg - band_half_deg))
    b_hi = math.radians(min(half_fov - 0.5, b_deg + band_half_deg))
    # 图像列向右递增，正方位向左，对应较小列号。
    col_a = int(round(0.5 * w - fx * math.tan(b_hi)))
    col_b = int(round(0.5 * w - fx * math.tan(b_lo)))
    c0 = max(0, min(w - 1, min(col_a, col_b)))
    c1 = max(c0 + 1, min(w, max(col_a, col_b) + 1))
    r0 = int(0.25 * h)
    r1 = max(r0 + 1, int(0.75 * h))
    patch = arr[r0:r1, c0:c1]
    valid = patch[np.isfinite(patch) & (patch >= min_range_m) & (patch <= max_range_m)]
    if valid.size == 0:
        return None
    return round(float(np.percentile(valid, 25)), 3)


def depth_bearing_to_local_xy(planar_depth_m: float, bearing_deg: float) -> tuple[float, float]:
    """将针孔深度与水平视角转换为机器人局部坐标。"""
    d = float(planar_depth_m)
    b_rad = math.radians(float(bearing_deg))
    return (d, d * math.tan(b_rad))


def measure_depth_bearing_patch(
    depth_m: np.ndarray,
    bearing_deg: float,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.25,
    max_range_m: float = 10.0,
    band_half_deg: float = 6.0,
) -> tuple[float, tuple[float, float, float]] | None:
    """估计指定视角的平面深度与局部三维尺寸。"""
    d_med = measure_depth_bearing_range(
        depth_m,
        bearing_deg,
        hfov_deg=hfov_deg,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
        band_half_deg=band_half_deg,
    )
    if d_med is None:
        return None
    half_fov = 0.5 * float(hfov_deg)
    h, w = depth_m.shape[:2]
    arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
    fx = (0.5 * w) / math.tan(math.radians(half_fov))
    b_lo = math.radians(max(-half_fov + 0.5, float(bearing_deg) - band_half_deg))
    b_hi = math.radians(min(half_fov - 0.5, float(bearing_deg) + band_half_deg))
    col_a = int(round(0.5 * w - fx * math.tan(b_hi)))
    col_b = int(round(0.5 * w - fx * math.tan(b_lo)))
    c0 = max(0, min(w - 1, min(col_a, col_b)))
    c1 = max(c0 + 1, min(w, max(col_a, col_b) + 1))
    r0 = int(0.25 * h)
    r1 = max(r0 + 1, int(0.75 * h))
    patch = arr[r0:r1, c0:c1]
    near_mask = np.isfinite(patch) & (np.abs(patch - d_med) <= max(0.35, 0.2 * d_med))
    ys, xs = np.nonzero(near_mask)
    if ys.size < 4:
        return (d_med, (0.2, 0.2, 0.2))
    dx = max(0.1, min(3.0, float(np.percentile(patch[near_mask], 90) - np.percentile(patch[near_mask], 10))))
    dy = max(0.1, min(3.0, float(np.percentile(xs, 90) - np.percentile(xs, 10)) * d_med / fx))
    dz = max(0.1, min(2.5, float(np.percentile(ys, 90) - np.percentile(ys, 10)) * d_med / fx))
    return (d_med, (round(dx, 2), round(dy, 2), round(dz, 2)))
