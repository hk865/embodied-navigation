"""Per-point timestamp deskewing and 32-beam sparse ray-casting dynamic LiDAR filter."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import quaternion_matrix


def _rotation_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 SO(3) matrix to a canonical unit [w, x, y, z] quaternion (Shepperd)."""
    R = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s],
            dtype=np.float64,
        )
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) * 2.0
        q = np.array(
            [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s],
            dtype=np.float64,
        )
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2])) * 2.0
        q = np.array(
            [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s],
            dtype=np.float64,
        )
    else:
        s = math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1])) * 2.0
        q = np.array(
            [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s],
            dtype=np.float64,
        )
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def _slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between unit WXYZ quaternions."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return q0.copy()
    if a >= 1.0:
        return q1.copy()
    q1_adj = -q1 if float(np.dot(q0, q1)) < 0.0 else q1
    dot = float(np.clip(np.dot(q0, q1_adj), -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        q = (1.0 - a) * q0 + a * q1_adj
        return q / max(1e-12, float(np.linalg.norm(q)))
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - a) * theta) / sin_theta
    w1 = math.sin(a * theta) / sin_theta
    q = w0 * q0 + w1 * q1_adj
    return q / max(1e-12, float(np.linalg.norm(q)))


_HOMOGENEOUS_ROW = np.array([0.0, 0.0, 0.0, 1.0])
_ROTATION_IDENTITY = np.eye(3)
# 保留原逐元素绝对误差及对角元的相对误差。
_ROW_TOLERANCE = 1e-5 + 1e-5 * _HOMOGENEOUS_ROW
_ROTATION_TOLERANCE = 1e-4 + 1e-5 * _ROTATION_IDENTITY


def _validate_se3(transform: np.ndarray, name: str = "transform") -> np.ndarray:
    T = np.asarray(transform, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"{name} must be a finite 4x4 SE(3) matrix")
    if (np.abs(T[3] - _HOMOGENEOUS_ROW) - _ROW_TOLERANCE).max() > 0.0:
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    R = T[:3, :3]
    gram_error = np.abs(R.T @ R - _ROTATION_IDENTITY)
    orthogonal = (gram_error - _ROTATION_TOLERANCE).max() <= 0.0
    if not orthogonal or np.linalg.det(R) <= 0.0:
        raise ValueError(f"{name} rotation block must belong to SO(3)")
    return T.copy()


class Se3Trajectory:
    """Timestamped SE(3) pose trajectory supporting SO(3) SLERP + linear translation.

    Never synthesizes odometry from velocity commands; only interpolates measured
    or estimator-propagated SE(3) pose samples.
    """

    def __init__(
        self,
        samples: Sequence[tuple[float, np.ndarray]],
        *,
        max_boundary_pad_s: float = 0.02,
    ) -> None:
        if not samples:
            raise ValueError("Se3Trajectory requires at least one (time_s, T_world_body) sample")
        if isinstance(max_boundary_pad_s, bool) or max_boundary_pad_s < 0.0 or not math.isfinite(max_boundary_pad_s):
            raise ValueError("max_boundary_pad_s must be finite and non-negative")
        self.max_boundary_pad_s = float(max_boundary_pad_s)

        parsed: list[tuple[float, np.ndarray]] = []
        for idx, (t_raw, T_raw) in enumerate(samples):
            if isinstance(t_raw, bool) or not isinstance(t_raw, (int, float, np.floating, np.integer)):
                raise ValueError(f"sample[{idx}] timestamp must be a finite number")
            t = float(t_raw)
            if not math.isfinite(t):
                raise ValueError(f"sample[{idx}] timestamp must be finite")
            T = _validate_se3(T_raw, f"sample[{idx}].transform")
            parsed.append((t, T))
        parsed.sort(key=lambda item: item[0])

        dedup_times: list[float] = []
        dedup_trans: list[np.ndarray] = []
        dedup_quats: list[np.ndarray] = []
        for t, T in parsed:
            if dedup_times and abs(t - dedup_times[-1]) <= 1e-12:
                if not np.allclose(T[:3, 3], dedup_trans[-1], atol=1e-4):
                    raise ValueError(f"conflicting duplicate timestamp {t}")
                continue
            dedup_times.append(t)
            dedup_trans.append(T[:3, 3])
            dedup_quats.append(_rotation_to_quaternion_wxyz(T[:3, :3]))

        self.times_s = np.asarray(dedup_times, dtype=np.float64)
        self.translations = np.vstack(dedup_trans)
        self.quaternions_wxyz = np.vstack(dedup_quats)

    @property
    def start_time_s(self) -> float:
        return float(self.times_s[0])

    @property
    def end_time_s(self) -> float:
        return float(self.times_s[-1])

    def causal_view(self, max_time_s: float) -> Se3Trajectory:
        """Return a causal trajectory prefix containing only samples with ``t <= max_time_s``."""
        cutoff = float(max_time_s)
        if not math.isfinite(cutoff):
            raise ValueError("max_time_s must be finite")
        n_keep = int(np.searchsorted(self.times_s, cutoff + 1e-12, side="right"))
        if n_keep < 1:
            raise ValueError(
                f"no causal trajectory sample exists at or before {cutoff:.4f}s "
                f"(earliest sample is {float(self.times_s[0]):.4f}s)"
            )
        view = Se3Trajectory.__new__(Se3Trajectory)
        view.max_boundary_pad_s = self.max_boundary_pad_s
        view.times_s = self.times_s[:n_keep]
        view.translations = self.translations[:n_keep]
        view.quaternions_wxyz = self.quaternions_wxyz[:n_keep]
        return view

    def pose_at(self, time_s: float) -> np.ndarray:
        """Interpolate a single 4x4 SE(3) pose at ``time_s``."""
        return self.poses_at(np.asarray([time_s], dtype=np.float64))[0]

    def poses_at(self, times_s: np.ndarray) -> np.ndarray:
        """Vectorized SE(3) SLERP + linear translation for an array of timestamps."""
        t = np.asarray(times_s, dtype=np.float64)
        if t.ndim != 1 or (t.size > 0 and not np.isfinite(t).all()):
            raise ValueError("times_s must be a finite 1D array")
        if t.size == 0:
            return np.empty((0, 4, 4), dtype=np.float64)

        t_min = float(self.times_s[0])
        t_max = float(self.times_s[-1])
        if float(np.min(t)) < t_min - self.max_boundary_pad_s or float(np.max(t)) > t_max + self.max_boundary_pad_s:
            raise ValueError(
                f"query timestamps [{float(np.min(t)):.4f}, {float(np.max(t)):.4f}] exceed "
                f"trajectory range [{t_min:.4f}, {t_max:.4f}] +/- {self.max_boundary_pad_s:.4f}s"
            )
        t_clamped = np.clip(t, t_min, t_max)

        out = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], t.size, axis=0)
        if len(self.times_s) == 1:
            R0 = quaternion_matrix(*self.quaternions_wxyz[0])
            out[:, :3, :3] = R0
            out[:, :3, 3] = self.translations[0]
            return out

        idx_hi = np.searchsorted(self.times_s, t_clamped, side="right")
        idx_hi = np.clip(idx_hi, 1, len(self.times_s) - 1)
        idx_lo = idx_hi - 1

        t0 = self.times_s[idx_lo]
        t1 = self.times_s[idx_hi]
        dt = np.maximum(t1 - t0, 1e-12)
        alpha = np.clip((t_clamped - t0) / dt, 0.0, 1.0)

        # Linear translation interpolation
        trans = (1.0 - alpha[:, None]) * self.translations[idx_lo] + alpha[:, None] * self.translations[idx_hi]
        out[:, :3, 3] = trans

        # Vectorized shortest-arc SLERP on unit WXYZ quaternions
        q0 = self.quaternions_wxyz[idx_lo]
        q1 = self.quaternions_wxyz[idx_hi].copy()
        dots = np.sum(q0 * q1, axis=1)
        flip = dots < 0.0
        q1[flip] = -q1[flip]
        dots = np.clip(np.abs(dots), -1.0, 1.0)

        near = dots > 1.0 - 1e-8
        q_interp = np.empty_like(q0)
        if np.any(near):
            q_n = (1.0 - alpha[near, None]) * q0[near] + alpha[near, None] * q1[near]
            q_n /= np.maximum(1e-12, np.linalg.norm(q_n, axis=1, keepdims=True))
            q_interp[near] = q_n
        far = ~near
        if np.any(far):
            theta = np.arccos(dots[far])
            sin_theta = np.sin(theta)
            w0 = np.sin((1.0 - alpha[far]) * theta) / sin_theta
            w1 = np.sin(alpha[far] * theta) / sin_theta
            q_f = w0[:, None] * q0[far] + w1[:, None] * q1[far]
            q_f /= np.maximum(1e-12, np.linalg.norm(q_f, axis=1, keepdims=True))
            q_interp[far] = q_f

        w = q_interp[:, 0]
        x = q_interp[:, 1]
        y = q_interp[:, 2]
        z = q_interp[:, 3]
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        out[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
        out[:, 0, 1] = 2.0 * (xy - wz)
        out[:, 0, 2] = 2.0 * (xz + wy)
        out[:, 1, 0] = 2.0 * (xy + wz)
        out[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
        out[:, 1, 2] = 2.0 * (yz - wx)
        out[:, 2, 0] = 2.0 * (xz - wy)
        out[:, 2, 1] = 2.0 * (yz + wx)
        out[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
        return out


@dataclass(frozen=True)
class DynamicLidarFilterConfig:
    """Configuration for per-point deskewing and conservative 32-beam ever-free filtering."""

    voxel_m: float = 0.15
    min_ray_range_m: float = 0.35
    max_ray_range_m: float = 35.0
    surface_tolerance_m: float = 0.25
    vertical_beam_gait_margin_deg: float = 2.5
    azimuth_guard_deg: float = 1.5
    core_half_ratio: float = 0.40
    static_confirm_scans: int = 2
    cluster_radius_m: float = 0.35
    min_dynamic_cluster_points: int = 4
    min_seed_points: int = 2
    shield_hit_one_ring: bool = True
    # 当已确认静态体素被自由射线连续击穿达到此次数时触发半静态驱逐（0 表示保持永久锁定）
    semi_static_evict_clears: int = 0
    # 仅允许距自由空域种子不超过该距离的未见体素加入动态簇，防止户外未见地面连续泛滥扩展
    max_unseen_expansion_m: float = 0.85
    # 单个动态连通簇的最大轴向尺度，超限退化回仅标记核心种子点
    max_cluster_extent_m: float = 4.5

    def __post_init__(self) -> None:
        for name in (
            "voxel_m",
            "min_ray_range_m",
            "max_ray_range_m",
            "surface_tolerance_m",
            "vertical_beam_gait_margin_deg",
            "azimuth_guard_deg",
            "core_half_ratio",
            "cluster_radius_m",
            "max_unseen_expansion_m",
            "max_cluster_extent_m",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.core_half_ratio > 0.5:
            raise ValueError("core_half_ratio must be <= 0.5")
        if self.max_ray_range_m <= self.min_ray_range_m:
            raise ValueError("max_ray_range_m must exceed min_ray_range_m")
        for name in ("static_confirm_scans", "min_dynamic_cluster_points", "min_seed_points"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.semi_static_evict_clears, bool) or not isinstance(self.semi_static_evict_clears, int) or self.semi_static_evict_clears < 0:
            raise ValueError("semi_static_evict_clears must be a non-negative integer")


@dataclass(frozen=True)
class DynamicFilterResult:
    """Output of a single 10 Hz scan through PerPointDynamicLidarFilter."""

    scan_time_s: float
    points_world: np.ndarray
    origins_world: np.ndarray
    points_deskewed_ref: np.ndarray
    static_points_world: np.ndarray
    dynamic_points_world: np.ndarray
    static_points_ref: np.ndarray
    dynamic_points_ref: np.ndarray
    dynamic_mask: np.ndarray
    ever_free_seed_mask: np.ndarray
    newly_cleared_voxels: int
    total_ever_free_voxels: int
    total_static_confirmed_voxels: int
    cleared_voxel_keys: frozenset[tuple[int, int, int]] = frozenset()
    evicted_static_voxel_keys: frozenset[tuple[int, int, int]] = frozenset()


_ONE_RING_OFFSETS = np.array(
    [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
    dtype=np.int64,
)


def _voxel_keys(points: np.ndarray, voxel_m: float) -> np.ndarray:
    return np.floor(points / voxel_m).astype(np.int64)


def _tuples_from_keys(keys: np.ndarray) -> list[tuple[int, int, int]]:
    if keys.size == 0:
        return []
    return list(map(tuple, keys.tolist()))


def spherical_guard_ranges(ray_dirs, ranges, config):
    """计算相邻束保护锥内的最短命中距离。"""
    d_az = math.radians(config.azimuth_guard_deg)
    d_el = math.radians(config.vertical_beam_gait_margin_deg)
    n_az = max(4, int(math.ceil(2.0 * math.pi / d_az)))
    n_el = max(4, int(math.ceil(math.pi / d_el)))

    az = np.arctan2(ray_dirs[:, 1], ray_dirs[:, 0])
    el = np.arcsin(np.clip(ray_dirs[:, 2], -1.0, 1.0))

    az_bin = np.floor((az + math.pi) / (2.0 * math.pi) * n_az).astype(np.int64) % n_az
    el_bin = np.clip(np.floor((el + 0.5 * math.pi) / math.pi * n_el).astype(np.int64), 0, n_el - 1)

    grid = np.full((n_az, n_el), np.inf, dtype=np.float64)
    np.minimum.at(grid, (az_bin, el_bin), ranges)

    guard_grid = grid.copy()
    for daz in (-1, 0, 1):
        shifted_az = np.roll(grid, shift=daz, axis=0)
        for del_ in (-1, 0, 1):
            if del_ == 0:
                cand = shifted_az
            elif del_ == -1:
                cand = np.empty_like(shifted_az)
                cand[:, 0] = np.inf
                cand[:, 1:] = shifted_az[:, :-1]
            else:
                cand = np.empty_like(shifted_az)
                cand[:, -1] = np.inf
                cand[:, :-1] = shifted_az[:, 1:]
            guard_grid = np.minimum(guard_grid, cand)

    return guard_grid[az_bin, el_bin]


def ray_protection(points, origins, config):
    """返回各束最大可穿空距离及邻束未遮挡标志，保留体素和姿态余量。"""
    delta = np.asarray(points) - origins
    ranges = np.linalg.norm(delta, axis=1)
    valid = (ranges >= config.min_ray_range_m) & (ranges <= config.max_ray_range_m)
    limits = np.zeros(len(points))
    unobstructed = np.zeros(len(points), dtype=bool)
    if valid.any():
        near = spherical_guard_ranges(delta[valid] / ranges[valid, None], ranges[valid], config)
        unobstructed[valid] = near >= ranges[valid] - 1e-9
        margin = config.surface_tolerance_m + math.sqrt(3.) * config.voxel_m
        limits[valid] = np.maximum(0., near * (1. - math.sin(math.radians(config.vertical_beam_gait_margin_deg))) - margin)
    return limits, unobstructed


def scan_ray_geometry(points, times, trajectory, transform, scan_time):
    """以真实束时刻与安装杆臂构造原点、终点和扫描参考姿态。"""
    if len(times) and np.max(times) > scan_time + 1e-9:
        raise ValueError("point_times_s exceeds causal ref_time_s")
    poses = trajectory.causal_view(scan_time)
    per_ray = poses.poses_at(times)
    body = np.asarray(points) @ transform[:3, :3].T + transform[:3, 3]
    origins = np.einsum("nij,j->ni", per_ray[:, :3, :3], transform[:3, 3]) + per_ray[:, :3, 3]
    endpoints = np.einsum("nij,nj->ni", per_ray[:, :3, :3], body) + per_ray[:, :3, 3]
    return origins, endpoints, poses.pose_at(scan_time)


class PerPointDynamicLidarFilter:
    """Causal 10 Hz LiDAR dynamic/static separator with per-point SE(3) deskewing.

    Strictly forbids clearing static obstacles across 32-beam elevation gaps,
    no-return azimuth sectors, or quadruped gait pitch jitter. Only rays with
    measured hits clear strictly-interior ``ever_free`` voxels after subtracting
    surface thickness, voxel diagonal, and 32-beam/gait angular margins.
    """

    def __init__(self, config: DynamicLidarFilterConfig | None = None) -> None:
        self.config = config or DynamicLidarFilterConfig()
        self.ever_free_voxels: set[tuple[int, int, int]] = set()
        self.static_confirmed_voxels: set[tuple[int, int, int]] = set()
        self.static_hit_counts: dict[tuple[int, int, int], int] = {}
        self.free_clear_counts: dict[tuple[int, int, int], int] = {}
        self.semi_static_evicted_voxels: set[tuple[int, int, int]] = set()
        self.scan_count: int = 0

    def seed_static_voxels(self, static_points_world: np.ndarray) -> None:
        """Optionally pre-seed known static points as ``static_confirmed``."""
        pts = np.asarray(static_points_world, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("static_points_world must have shape (N, 3)")
        if len(pts) == 0:
            return
        unique_keys = np.unique(_voxel_keys(pts, self.config.voxel_m), axis=0)
        for key in _tuples_from_keys(unique_keys):
            if key not in self.ever_free_voxels and key not in self.semi_static_evicted_voxels:
                self.static_confirmed_voxels.add(key)
                self.static_hit_counts[key] = max(
                    self.config.static_confirm_scans, self.static_hit_counts.get(key, 0)
                )

    def reset(self) -> None:
        self.ever_free_voxels.clear()
        self.static_confirmed_voxels.clear()
        self.static_hit_counts.clear()
        self.free_clear_counts.clear()
        self.semi_static_evicted_voxels.clear()
        self.scan_count = 0

    def query_voxel_persistence(self, points_world: np.ndarray) -> np.ndarray:
        """查询世界系点对应的体素静态持久度评分 ``p in [0, 1]``。

        已被标记为 ``ever_free`` 或发生半静态驱逐的体素评分为 ``0.0``；其余体素按
        ``hits / (hits + 2 * clears + 1)`` 估计持久度，未受自由射线击穿的已确认静态体素不低于 ``0.75``。
        """
        pts = np.asarray(points_world, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points_world must have shape (N, 3)")
        if len(pts) == 0:
            return np.empty((0,), dtype=np.float64)
        keys = _tuples_from_keys(_voxel_keys(pts, self.config.voxel_m))
        scores = np.empty(len(keys), dtype=np.float64)
        for i, key in enumerate(keys):
            if key in self.ever_free_voxels or key in self.semi_static_evicted_voxels:
                scores[i] = 0.0
                continue
            hits = float(self.static_hit_counts.get(key, 0))
            clears = float(self.free_clear_counts.get(key, 0))
            score = hits / (hits + 2.0 * clears + 1.0)
            if key in self.static_confirmed_voxels and clears == 0.0:
                score = max(score, 0.75)
            scores[i] = score
        return scores

    def filter_scan(
        self,
        points_lidar: np.ndarray,
        point_times_s: np.ndarray,
        trajectory: Se3Trajectory,
        *,
        T_body_lidar: np.ndarray | None = None,
        ref_time_s: float | None = None,
    ) -> DynamicFilterResult:
        """Deskew points per timestamp, separate dynamic vs static, and update voxel states."""
        pts = np.asarray(points_lidar, dtype=np.float64)
        times = np.asarray(point_times_s, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or (pts.size > 0 and not np.isfinite(pts).all()):
            raise ValueError("points_lidar must be finite with shape (N, 3)")
        if times.ndim != 1 or len(times) != len(pts) or (times.size > 0 and not np.isfinite(times).all()):
            raise ValueError("point_times_s must be finite with shape (N,)")

        T_bl = np.eye(4, dtype=np.float64) if T_body_lidar is None else _validate_se3(T_body_lidar, "T_body_lidar")
        if ref_time_s is not None:
            if isinstance(ref_time_s, bool) or not math.isfinite(float(ref_time_s)):
                raise ValueError("ref_time_s must be finite")
            scan_t = float(ref_time_s)
        elif len(times) > 0:
            scan_t = float(np.max(times))
        else:
            scan_t = trajectory.end_time_s

        if len(pts) == 0:
            empty = np.empty((0, 3), dtype=np.float64)
            empty_b = np.zeros((0,), dtype=bool)
            self.scan_count += 1
            return DynamicFilterResult(
                scan_time_s=scan_t,
                points_world=empty,
                origins_world=empty,
                points_deskewed_ref=empty,
                static_points_world=empty,
                dynamic_points_world=empty,
                static_points_ref=empty,
                dynamic_points_ref=empty,
                dynamic_mask=empty_b,
                ever_free_seed_mask=empty_b,
                newly_cleared_voxels=0,
                total_ever_free_voxels=len(self.ever_free_voxels),
                total_static_confirmed_voxels=len(self.static_confirmed_voxels),
            )

        if float(np.max(times)) > scan_t + 1e-9:
            raise ValueError(
                f"point_times_s max ({float(np.max(times)):.6f}s) exceeds causal ref_time_s ({scan_t:.6f}s)"
            )
        origins_world, points_world, T_wb_ref = scan_ray_geometry(pts, times, trajectory, T_bl, scan_t)
        T_ref_world = np.linalg.inv(T_wb_ref)
        points_ref = points_world @ T_ref_world[:3, :3].T + T_ref_world[:3, 3]

        c = self.config
        voxel_keys_arr = _voxel_keys(points_world, c.voxel_m)
        voxel_tuples = _tuples_from_keys(voxel_keys_arr)

        # 1) Causal classification against voxel state accumulated from previous scans.
        seed_mask = np.fromiter(
            ((k in self.ever_free_voxels) and (k not in self.static_confirmed_voxels) for k in voxel_tuples),
            dtype=bool,
            count=len(voxel_tuples),
        )
        dynamic_mask = self._expand_dynamic_clusters(points_world, voxel_tuples, seed_mask)
        static_mask = ~dynamic_mask

        # 2) Update static occupancy counts using non-ever-free static points.
        static_keys = voxel_keys_arr[static_mask]
        if len(static_keys) > 0:
            unique_static = np.unique(static_keys, axis=0)
            for key in _tuples_from_keys(unique_static):
                if key not in self.ever_free_voxels:
                    cnt = self.static_hit_counts.get(key, 0) + 1
                    self.static_hit_counts[key] = cnt
                    if cnt >= c.static_confirm_scans:
                        self.static_confirmed_voxels.add(key)

        # 3) Update strictly-interior ever_free voxels along measured hit rays only.
        newly_cleared, cleared_keys, evicted_keys = self._update_ever_free_rays(
            points_world, origins_world, voxel_keys_arr
        )
        self.scan_count += 1

        return DynamicFilterResult(
            scan_time_s=scan_t,
            points_world=points_world,
            origins_world=origins_world,
            points_deskewed_ref=points_ref,
            static_points_world=points_world[static_mask],
            dynamic_points_world=points_world[dynamic_mask],
            static_points_ref=points_ref[static_mask],
            dynamic_points_ref=points_ref[dynamic_mask],
            dynamic_mask=dynamic_mask,
            ever_free_seed_mask=seed_mask,
            newly_cleared_voxels=newly_cleared,
            total_ever_free_voxels=len(self.ever_free_voxels),
            total_static_confirmed_voxels=len(self.static_confirmed_voxels),
            cleared_voxel_keys=cleared_keys,
            evicted_static_voxel_keys=evicted_keys,
        )

    def _expand_dynamic_clusters(
        self,
        points_world: np.ndarray,
        voxel_tuples: list[tuple[int, int, int]],
        seed_mask: np.ndarray,
    ) -> np.ndarray:
        c = self.config
        n = len(points_world)
        dynamic_mask = np.zeros(n, dtype=bool)
        if not np.any(seed_mask):
            return dynamic_mask

        # 仅当未见体素（static_hit_counts == 0）位于自由空域种子 max_unseen_expansion_m 邻域内才允许扩展，杜绝整片地面/墙体级联误标。
        seed_pts = points_world[seed_mask]
        seed_tree = cKDTree(seed_pts)
        nearest_seed_dist, _ = seed_tree.query(points_world, distance_upper_bound=c.max_unseen_expansion_m)
        within_seed_reach = np.isfinite(nearest_seed_dist)

        expandable = np.fromiter(
            (
                seed_mask[i]
                or (
                    within_seed_reach[i]
                    and (voxel_tuples[i] not in self.static_confirmed_voxels)
                    and (self.static_hit_counts.get(voxel_tuples[i], 0) == 0)
                )
                for i in range(n)
            ),
            dtype=bool,
            count=n,
        )
        cand_indices = np.flatnonzero(expandable)
        if len(cand_indices) < c.min_dynamic_cluster_points:
            # Retain isolated seeds only if they form enough points on their own.
            if int(np.count_nonzero(seed_mask)) >= c.min_dynamic_cluster_points:
                return seed_mask.copy()
            return dynamic_mask

        cand_pts = points_world[cand_indices]
        cand_is_seed = seed_mask[cand_indices]
        tree = cKDTree(cand_pts)
        neighbors_list = tree.query_ball_tree(tree, r=c.cluster_radius_m)

        visited = np.zeros(len(cand_indices), dtype=bool)
        for start in np.flatnonzero(cand_is_seed):
            if visited[start]:
                continue
            queue = [int(start)]
            visited[start] = True
            component: list[int] = []
            seed_count = 0
            while queue:
                cur = queue.pop()
                component.append(cur)
                if cand_is_seed[cur]:
                    seed_count += 1
                for nb in neighbors_list[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
            if seed_count >= c.min_seed_points and len(component) >= c.min_dynamic_cluster_points:
                comp_arr = np.asarray(component, dtype=np.int64)
                span = np.ptp(cand_pts[comp_arr], axis=0)
                if float(np.max(span)) <= c.max_cluster_extent_m:
                    dynamic_mask[cand_indices[comp_arr]] = True
                else:
                    # 连通分量跨度超限代表已沾染建筑连续表面，仅在核心种子自身满足尺度上限时退回保留种子点。
                    seed_only = [idx for idx in component if cand_is_seed[idx]]
                    if len(seed_only) >= c.min_dynamic_cluster_points:
                        seed_arr = np.asarray(seed_only, dtype=np.int64)
                        seed_span = np.ptp(cand_pts[seed_arr], axis=0)
                        if float(np.max(seed_span)) <= c.max_cluster_extent_m:
                            dynamic_mask[cand_indices[seed_arr]] = True
        return dynamic_mask

    def _update_ever_free_rays(
        self,
        points_world: np.ndarray,
        origins_world: np.ndarray,
        hit_voxel_keys: np.ndarray,
    ) -> tuple[int, frozenset[tuple[int, int, int]], frozenset[tuple[int, int, int]]]:
        """沿有效命中射线内部更新 ``ever_free`` 状态，并在启用半静态阈值时驱逐被击穿的静态体素。"""
        c = self.config
        empty_keys: frozenset[tuple[int, int, int]] = frozenset()
        dvec = points_world - origins_world
        ranges = np.linalg.norm(dvec, axis=1)
        valid = (ranges >= c.min_ray_range_m) & (ranges <= c.max_ray_range_m)
        if not np.any(valid):
            return 0, empty_keys, empty_keys

        r_val = ranges[valid]
        o_val = origins_world[valid]
        u_val = dvec[valid] / r_val[:, None]

        # 本帧命中保护集：所有当前帧命中体素及可选 1-ring 邻域，防止掠射擦伤静态边沿。
        unique_hits = np.unique(hit_voxel_keys, axis=0)
        hit_shielded: set[tuple[int, int, int]] = set()
        if c.shield_hit_one_ring and len(unique_hits) > 0:
            dilated = (unique_hits[:, None, :] + _ONE_RING_OFFSETS[None, :, :]).reshape(-1, 3)
            hit_shielded.update(map(tuple, dilated.tolist()))
        elif len(unique_hits) > 0:
            hit_shielded.update(_tuples_from_keys(unique_hits))

        limits, _ = ray_protection(points_world, origins_world, c)
        t_end = limits[valid]

        active = t_end > c.min_ray_range_m
        if not np.any(active):
            return 0, empty_keys, empty_keys

        o_act = o_val[active]
        u_act = u_val[active]
        t_act = t_end[active]

        step = 0.45 * c.voxel_m
        max_t = float(np.max(t_act))
        t_grid = np.arange(c.min_ray_range_m, max_t + 0.5 * step, step, dtype=np.float64)
        if len(t_grid) == 0:
            return 0, empty_keys, empty_keys

        scan_cleared_candidates: set[tuple[int, int, int]] = set()
        core_limit = c.core_half_ratio * c.voxel_m
        chunk_size = 512
        for start in range(0, len(o_act), chunk_size):
            end = min(len(o_act), start + chunk_size)
            o_blk = o_act[start:end]
            u_blk = u_act[start:end]
            t_blk = t_act[start:end]
            local_max = float(np.max(t_blk))
            tg = t_grid[t_grid <= local_max + 1e-9]
            if len(tg) == 0:
                continue

            q = o_blk[:, None, :] + tg[None, :, None] * u_blk[:, None, :]
            in_span = tg[None, :] <= t_blk[:, None]
            v_idx = np.floor(q / c.voxel_m).astype(np.int64)
            centers = (v_idx.astype(np.float64) + 0.5) * c.voxel_m
            delta = np.abs(q - centers)
            in_core = (delta[..., 0] <= core_limit) & (delta[..., 1] <= core_limit) & (delta[..., 2] <= core_limit)
            keep = in_span & in_core
            if not np.any(keep):
                continue

            # 同一射线的连续采样常落入同一体素，跨射线重复项交给集合去重。
            cand = v_idx[keep]
            changed = np.empty(len(cand), dtype=bool)
            changed[0] = True
            changed[1:] = (
                (cand[1:, 0] != cand[:-1, 0])
                | (cand[1:, 1] != cand[:-1, 1])
                | (cand[1:, 2] != cand[:-1, 2])
            )
            scan_cleared_candidates.update(map(tuple, cand[changed].tolist()))

        newly_cleared = 0
        cleared_keys: set[tuple[int, int, int]] = set()
        evicted_keys: set[tuple[int, int, int]] = set()
        evict_thresh = c.semi_static_evict_clears

        # 按“每帧每体素最多累计 1 次穿空”语义更新自由与半静态驱逐集合。
        for key in scan_cleared_candidates:
            if key in hit_shielded:
                continue
            if evict_thresh == 0:
                if key not in self.static_confirmed_voxels and key not in self.ever_free_voxels:
                    self.ever_free_voxels.add(key)
                    cleared_keys.add(key)
                    newly_cleared += 1
                continue

            clear_cnt = self.free_clear_counts.get(key, 0) + 1
            self.free_clear_counts[key] = clear_cnt
            if key in self.static_confirmed_voxels:
                if clear_cnt >= evict_thresh:
                    self.static_confirmed_voxels.remove(key)
                    self.semi_static_evicted_voxels.add(key)
                    self.ever_free_voxels.add(key)
                    evicted_keys.add(key)
                    cleared_keys.add(key)
                    newly_cleared += 1
            elif key not in self.ever_free_voxels:
                self.ever_free_voxels.add(key)
                cleared_keys.add(key)
                newly_cleared += 1

        return newly_cleared, frozenset(cleared_keys), frozenset(evicted_keys)
