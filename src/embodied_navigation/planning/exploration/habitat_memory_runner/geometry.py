"""Coordinate conversions, pose helpers, and pinhole depth raycasting utilities."""

from __future__ import annotations

import math
import threading
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Coordinate Conversion: Habitat (Y-up, -Z forward) <-> Memory (Z-up, +X fwd)
# ---------------------------------------------------------------------------


_MATPLOTLIB_LOCK = threading.Lock()


def hab_to_mem(xyz_hab: Sequence[float]) -> tuple[float, float, float]:
    """Convert Habitat Y-up world coordinates to Z-up robotics coordinates."""
    return (float(xyz_hab[0]), -float(xyz_hab[2]), float(xyz_hab[1]))


def mem_to_hab(xyz_mem: Sequence[float]) -> tuple[float, float, float]:
    """Convert Z-up robotics coordinates back to Habitat Y-up world coordinates."""
    return (float(xyz_mem[0]), float(xyz_mem[2]), -float(xyz_mem[1]))


def hab_quat_to_mem_yaw(quat_wxyz: Sequence[float]) -> float:
    """Extract Z-up heading yaw (rad) from a Habitat agent quaternion (w, x, y, z).

    Habitat's forward axis at identity rotation is (0, 0, -1), which maps to
    (0, +1, 0) in Z-up memory coordinates (yaw = +pi/2).
    """
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    # Rotate v = (0, 0, -1) by unit quaternion (w, x, y, z)
    fx = -2.0 * (x * z + w * y)
    fy = -2.0 * (y * z - w * x)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    # Map forward vector to Z-up memory frame: (fx, -fz, fy)
    return math.atan2(-fz, fx)


def _pose_matrix_zup(xyz_mem: Sequence[float], yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    mat[:3, 3] = [float(xyz_mem[0]), float(xyz_mem[1]), float(xyz_mem[2])]
    return mat


pose_matrix_zup = _pose_matrix_zup


# ---------------------------------------------------------------------------
# Pure-Numpy Depth Raycast & 2D Occupancy / Frontier Builder
# ---------------------------------------------------------------------------


def measure_depth_bearing_range(
    depth_m: np.ndarray,
    bearing_deg: float,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.25,
    max_range_m: float = 10.0,
    band_half_deg: float = 5.0,
) -> float | None:
    """Measure real planar camera depth along a camera-relative horizontal bearing.

    ``bearing_deg`` uses robotics convention: 0 straight ahead, +left, -right.
    Returns ``None`` if ``bearing_deg`` lies outside the camera's horizontal FOV.
    """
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
    # In image coords: +x_col is RIGHT, so +bearing (left) corresponds to smaller col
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
    """Convert pinhole planar depth ``d`` and horizontal bearing ``b`` (+left) to robot-local ``(x, y)``.

    Matches ``DepthOccupancyGrid`` backprojection: ``x_cam = d``, ``y_cam = d * tan(b)``.
    """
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
    """Measure planar depth and approximate 3D patch extent ``(dx, dy, dz)`` along a bearing.

    Returns ``None`` if ``bearing_deg`` lies outside the horizontal FOV or lacks valid depth.
    """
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
