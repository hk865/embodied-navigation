"""Wave 2A 统一四态球面占据、物理误差死区、SPRT 与几何切簇-Track 合一引擎。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from functools import partial
from itertools import islice
import math
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from .dynamic_occupancy import (
    DynamicOccupancyConfig,
    DynamicSegmentationResult,
    PointDynamicClass,
    SurfaceLifecycleState,
    estimate_local_support_with_plane_stats,
    retire_split_surface,
)
from .optical_paths import optical_hits
from .store import MidtermSpatialMap
from .types import DynamicCluster, DynamicTrackSnapshot, RawRayFrame, SurfaceElement

if TYPE_CHECKING:
    from .dynamic_tracker import MidtermDynamicTracker

_AXIS_BITS = 21
_AXIS_OFFSET = 1 << (_AXIS_BITS - 1)
_AXIS_MASK = (1 << _AXIS_BITS) - 1
_HALF_OFFSETS_26 = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) > (0, 0, 0)
)


def _transform_pts(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """用 4x4 刚体变换矩阵批量变换 (N, 3) 点云。"""
    pts64 = np.asarray(pts, dtype=np.float64)
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return pts64 @ T[:3, :3].T + T[:3, 3]


def _pack_coords_int64(coords: np.ndarray) -> np.ndarray:
    """将 (N, 3) int64 体素坐标打包为唯一 int64 键（21 位/轴）。"""
    shifted = coords + _AXIS_OFFSET
    valid = (
        (shifted[:, 0] >= 0) & (shifted[:, 0] <= _AXIS_MASK)
        & (shifted[:, 1] >= 0) & (shifted[:, 1] <= _AXIS_MASK)
        & (shifted[:, 2] >= 0) & (shifted[:, 2] <= _AXIS_MASK)
    )
    keys = np.full(coords.shape[0], -1, dtype=np.int64)
    if np.any(valid):
        s = shifted[valid]
        keys[valid] = (s[:, 0] << (2 * _AXIS_BITS)) | (s[:, 1] << _AXIS_BITS) | s[:, 2]
    return keys


@dataclass(frozen=True)
class SensorProjectionProfile:
    """按传感器真实视场与角分辨率定义的球面深度图投影配置。"""

    name: str
    az_bins: int
    el_bins: int
    el_min_deg: float
    el_max_deg: float
    max_range: float
    support_cell_size: float
    az_min_deg: float = -180.0
    az_max_deg: float = 180.0
    full_360: bool = True
    min_free_votes: int = 3


def sensor_profile_preset(name: str) -> SensorProjectionProfile:
    """返回常见激光雷达的球面投影预设参数（显式固定基线/单测兼容）。"""
    presets = {
        "kitti64": SensorProjectionProfile("kitti64", 1024, 64, -25.0, 4.5, 50.0, 1.8, min_free_votes=3),
        "os1_32": SensorProjectionProfile("os1_32", 1024, 32, -22.5, 22.5, 30.0, 0.8, min_free_votes=2),
        "mid360": SensorProjectionProfile("mid360", 512, 32, -7.0, 52.0, 35.0, 1.2, min_free_votes=3),
        "avia": SensorProjectionProfile("avia", 320, 128, -39.0, 39.0, 40.0, 1.2, -35.5, 35.5, False, 3),
    }
    if name not in presets:
        raise ValueError(f"未知传感器投影预设: {name}，可选 {sorted(presets)}")
    return presets[name]


def auto_calibrate_profile(
    pts_lidar: np.ndarray,
    max_range: float | None = None,
    *,
    name: str = "auto",
) -> SensorProjectionProfile:
    """由实测点云自动标定视场、线束垂直角间距与投影分辨率（无需手写预设）。"""
    pts = np.asarray(pts_lidar, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 64:
        return sensor_profile_preset("os1_32")
    r = np.linalg.norm(pts, axis=1)
    fin = np.isfinite(r) & (r > 0.5)
    if not np.any(fin):
        return sensor_profile_preset("os1_32")
    r_valid = r[fin]
    if max_range is None or max_range <= 0.0:
        max_r = float(np.clip(np.percentile(r_valid, 98.5), 15.0, 60.0))
    else:
        max_r = float(max_range)
    sel = fin & (r <= max_r)
    if int(np.sum(sel)) < 64:
        sel = fin
    p = pts[sel]
    rr = r[sel]
    n_eff = int(p.shape[0])
    az = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    el = np.degrees(np.arcsin(np.clip(p[:, 2] / np.maximum(rr, 1e-6), -1.0, 1.0)))

    el_lo, el_hi = np.percentile(el, [0.5, 99.5])
    el_min = max(-89.0, float(el_lo) - 1.5)
    el_max = min(89.0, float(el_hi) + 1.5)
    if el_max - el_min < 5.0:
        el_min, el_max = -15.0, 15.0

    # 按 36 个 10° 扇区判别是否为 360° 全周扫描雷达。
    sec = np.clip(np.floor((az + 180.0) / 10.0).astype(np.int32), 0, 35)
    occ_sec = int(np.unique(sec).size)
    full_360 = occ_sec >= 30
    if full_360:
        az_min, az_max = -180.0, 180.0
        centers = (-90.0, 0.0, 90.0, 180.0)
    else:
        az_lo, az_hi = np.percentile(az, [0.5, 99.5])
        az_min = max(-180.0, float(az_lo) - 2.0)
        az_max = min(180.0, float(az_hi) + 2.0)
        centers = tuple(np.linspace(az_min + 5.0, az_max - 5.0, 4).tolist())

    # 在 4 个窄方位楔形内排序俯仰角，用中位差估计真实线束垂直角间距。
    diffs: list[np.ndarray] = []
    for c in centers:
        d_az = np.abs(((az - c + 180.0) % 360.0) - 180.0)
        wm = d_az < 2.0
        if int(np.sum(wm)) >= 6:
            els_s = np.sort(el[wm])
            de = np.diff(els_s)
            good = de[(de >= 0.15) & (de <= 5.0)]
            if good.size > 0:
                diffs.append(good)
    d_el = float(np.median(np.concatenate(diffs))) if diffs else 1.0
    d_el = float(np.clip(d_el, 0.25, 3.0))

    # 全周旋转雷达上限 64 线防双雷达交错过采样挤占方位分辨率；窄视场固态雷达允许至 128。
    el_cap = 64 if full_360 else 128
    el_bins = int(np.clip(round((el_max - el_min) / d_el), 16, el_cap))
    az_raw = round(n_eff / max(1.0, 0.85 * el_bins))
    az_bins = int(np.clip(round(az_raw / 32.0) * 32, 256, 1024))
    support_cell = float(np.clip(0.03 * max_r, 0.8, 2.0))
    return SensorProjectionProfile(
        name=name,
        az_bins=az_bins,
        el_bins=el_bins,
        el_min_deg=el_min,
        el_max_deg=el_max,
        max_range=max_r,
        support_cell_size=support_cell,
        az_min_deg=az_min,
        az_max_deg=az_max,
        full_360=full_360,
        min_free_votes=3,
    )


@dataclass
class SphericalOccupancyConfig:
    """精简后的四态时间栅格、物理误差死区、SPRT 与几何簇投票配置。"""

    profile: SensorProjectionProfile
    # 局部滑窗关键帧参数（默认 fifo 保持基线；multiscale 为三层等预算留存）。
    max_keyframes: int = 10
    kf_retention_policy: str = "fifo"
    kf_min_dt_ns: int = 250_000_000
    kf_min_trans_m: float = 0.30
    kf_min_rot_deg: float = 5.0
    near_kf_min_dt_ns: int = 180_000_000
    ms_recent_s: float = 0.5
    ms_mid_s: float = 3.0
    ms_far_s: float = 12.0
    # 传感器物理参数（由 params.yaml 或默认规格给出，误差死区据此自动推导）。
    auto_calibrate_sensor: bool = False
    min_range: float = 0.5
    sigma_r_m: float = 0.02
    sigma_beam_rad: float = 0.002
    sigma_pose_m: float = 0.015
    voxel_downsample_m: float = 0.05
    k_sigma: float = 2.5
    min_incidence_cos: float = 0.25
    # 3x3 邻域与真实单像素命中门限。
    min_valid_neighbors: int = 2
    min_free_votes: int | None = None
    min_dynamic_neighbors_5x5: int = 4
    enable_exact_pixel_hit: bool = True
    # SPRT 序贯似然比打分（替代启发式时间衰减与多层比值门）。
    enable_sprt: bool = True
    sprt_l_free: float = 2.83
    sprt_l_hit: float = -1.85
    sprt_t_dyn: float = 6.86
    sprt_t_static: float = -3.5
    # 静态结构屏障模式：sprt / strong_hit / none（用于阶段 B 消融验证）。
    barrier_mode: str = "sprt"
    # 物理掠射角参考余弦上限（对应约 65° 入射角，tan(65°)=2.1445）。
    grazing_tan: float = 2.1445
    # 单次纯几何 26-邻域体素切簇 + 簇级双向投票（同时服务 2A-1 与 2A-2 Track）。
    enable_cluster_voting: bool = True
    cluster_voxel_m: float = 0.0
    cluster_min_points: int = 6
    cluster_min_seeds: int = 6
    cluster_promote_ratio: float = 0.20
    cluster_suppress_ratio: float = 0.10
    cluster_max_xy_m: float = 16.0
    cluster_max_z_m: float = 5.0
    # 反向实->空表面清退与局部拆分门限（逐帧去重 + 连续穿空 + 时间跨度）。
    verify_hit_frames: int = 3
    dispute_free_streak: int = 2
    retire_free_streak: int = 4
    retire_min_span_ns: int = 300_000_000
    mixed_min_hit_frames: int = 3
    mixed_min_free_frames: int = 3
    mixed_split_min_sep_m: float = 0.12
    # 局部静态支撑面保护上限（实际容差由格内拟合残差 sigma_plane 自适应推导）。
    support_max_tilt_deg: float = 35.0
    support_plane_tol_m: float = 0.12
    adaptive_support_tol: bool = True
    # 2A-2 默认只读消费，不覆写静态点。
    allow_tracker_prior_override: bool = False
    # 纯观测诊断开关：默认关闭，零开销且绝不改变任何判定决策。
    record_diagnostics: bool = False


@dataclass
class SurfaceTemporalState:
    """挂在每个 SurfaceElement 上的四态逐帧时间证据统计。"""

    hit_frames: int = 0
    free_frames: int = 0
    free_streak: int = 0
    occluded_frames: int = 0
    last_hit_ns: int = 0
    first_free_ns: int = 0
    last_free_ns: int = 0
    last_eval_frame_id: int = -1
    hit_centroid_sum: np.ndarray | None = None
    hit_centroid_frames: int = 0
    free_centroid_sum: np.ndarray | None = None
    free_centroid_frames: int = 0
    lifecycle: SurfaceLifecycleState = SurfaceLifecycleState.CANDIDATE


@dataclass(frozen=True)
class SphericalKeyframe:
    """固定尺寸的球面深度图关键帧及其 3x3 预计算统计。"""

    frame_id: int
    stamp_ns: int
    T_submap_lidar: np.ndarray
    R_lidar_submap: np.ndarray
    t_submap_lidar: np.ndarray
    depth_map: np.ndarray
    min_depth_3x3: np.ndarray
    max_depth_3x3: np.ndarray
    valid_count_3x3: np.ndarray
    pixel_rep_idx: np.ndarray
    submap_id: str | None = None


@dataclass(frozen=True)
class SphericalCandidateEvidence:
    """单次前向查空产生的逐点证据，顺序与原始回波一致。

    cur_valid 表示投影有效，in_range 另排除近场盲区与已确认光学边界后的远层。有效投票数为零时
    不能从零穿空推断静态。几何簇、视觉和追踪共享同一次扫描的坐标。
    """

    frame_id: int
    stamp_ns: int
    submap_id: str
    history_len: int
    points_submap: np.ndarray
    cur_valid: np.ndarray
    in_range: np.ndarray
    true_ground: np.ndarray
    support_mask: np.ndarray
    seed_mask: np.ndarray
    barrier_mask: np.ndarray
    unknown_mask: np.ndarray
    valid_votes: np.ndarray
    free_votes: np.ndarray
    hit_votes: np.ndarray
    llr: np.ndarray
    oldest_hit_age_s: np.ndarray

    def __post_init__(self) -> None:
        # 数组由本帧独占，只有同时交付给分割结果的掩码需在构造前复制。
        for value in vars(self).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)


class _BackwardEvidence(NamedTuple):
    """反向投影的射线方向、距离与三类有效观测掩码。"""

    directions: np.ndarray
    r_plane: np.ndarray
    r_min: np.ndarray
    hit: np.ndarray
    free: np.ndarray
    occluded: np.ndarray


def _project_points_to_bins(
    pts_lidar: np.ndarray,
    profile: SensorProjectionProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将雷达系 (N, 3) 点云批量投影为球面像素 (v, u, r, valid)。"""
    n = pts_lidar.shape[0]
    if n == 0:
        ei = np.zeros(0, dtype=np.int32)
        return ei, ei, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)

    x, y, z = pts_lidar[:, 0], pts_lidar[:, 1], pts_lidar[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    valid = np.isfinite(r) & (r > 1e-4) & (r <= profile.max_range)
    if not np.any(valid):
        return np.zeros(n, dtype=np.int32), np.zeros(n, dtype=np.int32), r.astype(np.float32), valid

    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arcsin(np.clip(np.where(valid, z / np.maximum(r, 1e-6), 0.0), -1.0, 1.0)))
    v_f = (el - profile.el_min_deg) / (profile.el_max_deg - profile.el_min_deg) * profile.el_bins
    u_f = (az - profile.az_min_deg) / (profile.az_max_deg - profile.az_min_deg) * profile.az_bins

    in_el = (v_f >= 0.0) & (v_f < profile.el_bins)
    if profile.full_360:
        u = np.floor(u_f).astype(np.int32) % profile.az_bins
        in_az = np.ones(n, dtype=bool)
    else:
        in_az = (u_f >= 0.0) & (u_f < profile.az_bins)
        u = np.clip(np.floor(u_f).astype(np.int32), 0, profile.az_bins - 1)
    v = np.clip(np.floor(v_f).astype(np.int32), 0, profile.el_bins - 1)
    return v, u, r.astype(np.float32), valid & in_el & in_az


def _compute_3x3_stats(depth_map: np.ndarray, full_360: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """向量化预计算球面深度图 3x3 邻域的最小深度、最大深度与有效像素数。"""
    h, w = depth_map.shape
    inf_val = np.float32(np.inf)
    valid = np.isfinite(depth_map) & (depth_map > 0.0)
    d_min_src = np.where(valid, depth_map, inf_val)
    d_max_src = np.where(valid, depth_map, np.float32(-1.0))

    min_out = np.full((h, w), inf_val, dtype=np.float32)
    max_out = np.full((h, w), np.float32(-1.0), dtype=np.float32)
    cnt_out = np.zeros((h, w), dtype=np.uint8)
    for dy in (-1, 0, 1):
        yd0, yd1 = max(0, -dy), h - max(0, dy)
        ys0, ys1 = max(0, dy), h - max(0, -dy)
        if full_360:
            for dx in (-1, 0, 1):
                np.minimum(min_out[yd0:yd1], np.roll(d_min_src[ys0:ys1], -dx, axis=1), out=min_out[yd0:yd1])
                np.maximum(max_out[yd0:yd1], np.roll(d_max_src[ys0:ys1], -dx, axis=1), out=max_out[yd0:yd1])
                cnt_out[yd0:yd1] += np.roll(valid[ys0:ys1], -dx, axis=1)
        else:
            for dx in (-1, 0, 1):
                xd0, xd1 = max(0, -dx), w - max(0, dx)
                xs0, xs1 = max(0, dx), w - max(0, -dx)
                np.minimum(min_out[yd0:yd1, xd0:xd1], d_min_src[ys0:ys1, xs0:xs1], out=min_out[yd0:yd1, xd0:xd1])
                np.maximum(max_out[yd0:yd1, xd0:xd1], d_max_src[ys0:ys1, xs0:xs1], out=max_out[yd0:yd1, xd0:xd1])
                cnt_out[yd0:yd1, xd0:xd1] += valid[ys0:ys1, xs0:xs1]
    return min_out, max_out, cnt_out


def build_spherical_keyframe(
    frame_id: int,
    stamp_ns: int,
    T_submap_lidar: np.ndarray,
    pts_lidar: np.ndarray,
    profile: SensorProjectionProfile,
    *,
    min_range: float = 0.5,
    submap_id: str | None = None,
    excluded: np.ndarray | None = None,
) -> SphericalKeyframe:
    """用当前帧原始去噪观测构建球面深度图（同像素取最小有效深度）。"""
    h, w = profile.el_bins, profile.az_bins
    T = np.array(T_submap_lidar, dtype=np.float64, copy=True)
    depth_map = np.full((h, w), np.float32(np.inf), dtype=np.float32)
    pixel_rep_idx = np.full((h, w), -1, dtype=np.int32)
    v, u, r, valid = _project_points_to_bins(np.asarray(pts_lidar, dtype=np.float64), profile)
    valid = valid & (r >= min_range)
    if excluded is not None:
        valid &= ~excluded
    if np.any(valid):
        v_idx = np.flatnonzero(valid)
        np.minimum.at(depth_map, (v[v_idx], u[v_idx]), r[v_idx])
        sel = v_idx[np.argsort(r[v_idx], kind="stable")[::-1]]
        pixel_rep_idx[v[sel], u[sel]] = sel.astype(np.int32)
    depth_map = np.where(np.isfinite(depth_map), depth_map, np.float32(0.0))
    min3, max3, cnt3 = _compute_3x3_stats(depth_map, profile.full_360)
    return SphericalKeyframe(
        int(frame_id), int(stamp_ns), T, T[:3, :3].T.copy(), T[:3, 3].copy(),
        depth_map, min3, max3, cnt3, pixel_rep_idx, submap_id,
    )


def _filter_dynamic_5x5(
    cand_mask: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    valid: np.ndarray,
    profile: SensorProjectionProfile,
    min_neighbors: int,
) -> np.ndarray:
    """在当前帧球面深度图上执行 5x5 局部动态邻域计数滤波，剔除孤立边缘噪点。"""
    if min_neighbors <= 1 or not np.any(cand_mask):
        return cand_mask
    h, w = profile.el_bins, profile.az_bins
    grid = np.zeros((h, w), dtype=np.int16)
    sel = cand_mask & valid
    if not np.any(sel):
        return np.zeros_like(cand_mask)
    np.add.at(grid, (v[sel], u[sel]), 1)
    py = np.pad(grid, ((2, 2), (0, 0)), mode="constant")
    row_sum = py[0:h] + py[1 : h + 1] + py[2 : h + 2] + py[3 : h + 3] + py[4 : h + 4]
    if profile.full_360:
        acc = row_sum.copy()
        for dx in (-2, -1, 1, 2):
            acc += np.roll(row_sum, shift=-dx, axis=1)
    else:
        px = np.pad(row_sum, ((0, 0), (2, 2)), mode="constant")
        acc = px[:, 0:w] + px[:, 1 : w + 1] + px[:, 2 : w + 2] + px[:, 3 : w + 3] + px[:, 4 : w + 4]
    keep = np.zeros_like(cand_mask)
    keep[sel] = acc[v[sel], u[sel]] >= min_neighbors
    return keep


def _physical_margin(
    r: np.ndarray,
    profile: SensorProjectionProfile,
    cfg: SphericalOccupancyConfig,
    inc_cos: np.ndarray | None = None,
) -> np.ndarray:
    """由体素降采样、测距/角误差、位姿噪声与投影角分辨率推导物理误差死区。"""
    d_az = math.radians((profile.az_max_deg - profile.az_min_deg) / max(1, profile.az_bins))
    d_el = math.radians((profile.el_max_deg - profile.el_min_deg) / max(1, profile.el_bins))
    d_eff = min(max(d_az, d_el), 0.025)
    base_sq = cfg.sigma_r_m * cfg.sigma_r_m + cfg.sigma_pose_m * cfg.sigma_pose_m
    if inc_cos is not None:
        cos_c = np.maximum(inc_cos, cfg.min_incidence_cos)
        term_base = base_sq / (cos_c * cos_c)
    else:
        term_base = base_sq
    r64 = np.asarray(r, dtype=np.float64)
    # 含单像素投影掠射深度拉伸项 r * tan(d_eff) * tan(alpha_ref)，压制长走廊墙面误检。
    proj_stretch = r64 * math.tan(d_eff) * cfg.grazing_tan
    ang_var = (r64 * cfg.sigma_beam_rad) ** 2 + proj_stretch * proj_stretch
    return (0.5 * math.sqrt(3.0) * cfg.voxel_downsample_m) + cfg.k_sigma * np.sqrt(term_base + ang_var)


def _cluster_and_vote(
    pts_submap: np.ndarray,
    seed_mask: np.ndarray,
    cand_mask: np.ndarray,
    cfg: SphericalOccupancyConfig,
    point_time_offsets_ns: np.ndarray | None = None,
    *,
    diag_out: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[DynamicCluster, ...]]:
    """单次 O(N) 26-邻域体素并查集切簇 + 簇级双向投票（同时输出完整动簇供 Track 消费）。"""
    n_pts = pts_submap.shape[0]
    cand_idx = np.flatnonzero(cand_mask)
    if cand_idx.size == 0 or not np.any(seed_mask):
        return np.zeros(n_pts, dtype=bool), ()

    cvox = cfg.cluster_voxel_m if cfg.cluster_voxel_m > 0.0 else max(0.20, 2.0 * cfg.voxel_downsample_m)
    coords = np.floor(pts_submap[cand_idx] / cvox).astype(np.int64)
    keys = _pack_coords_int64(coords)
    valid_k = keys >= 0
    if not np.any(valid_k):
        return seed_mask.copy(), ()
    cand_idx = cand_idx[valid_k]
    coords = coords[valid_k]
    keys = keys[valid_k]

    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_vox = uniq_keys.size
    key_to_id = {int(k): i for i, k in enumerate(uniq_keys.tolist())}
    parent = list(range(n_vox))

    def find(x: int) -> int:
        """查找候选体素所属连通分量的根节点，沿途压缩路径。"""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # 提取每个唯一体素的整数坐标并按 13 个半空间偏移做 26-邻域合并。
    first_pos = np.empty(n_vox, dtype=np.int64)
    first_pos[inv[::-1]] = np.arange(inv.size - 1, -1, -1)
    uc = coords[first_pos]
    for vi in range(n_vox):
        vx, vy, vz = int(uc[vi, 0]), int(uc[vi, 1]), int(uc[vi, 2])
        for dx, dy, dz in _HALF_OFFSETS_26:
            nx, ny, nz = vx + dx + _AXIS_OFFSET, vy + dy + _AXIS_OFFSET, vz + dz + _AXIS_OFFSET
            if nx < 0 or nx > _AXIS_MASK or ny < 0 or ny > _AXIS_MASK or nz < 0 or nz > _AXIS_MASK:
                continue
            nk = (nx << (2 * _AXIS_BITS)) | (ny << _AXIS_BITS) | nz
            ni = key_to_id.get(nk)
            if ni is not None:
                ra, rb = find(vi), find(ni)
                if ra != rb:
                    parent[rb] = ra

    roots = np.fromiter((find(int(v)) for v in inv.tolist()), dtype=np.int64, count=inv.size)
    order = np.argsort(roots, kind="mergesort")
    sr = roots[order]
    splits = np.flatnonzero(np.diff(sr)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [sr.size]))

    out_mask = np.zeros(n_pts, dtype=bool)
    clusters_out: list[DynamicCluster] = []
    if diag_out is not None:
        c_n_pts = np.zeros(n_pts, dtype=np.int32)
        c_n_seed = np.zeros(n_pts, dtype=np.int32)
        c_ratio = np.zeros(n_pts, dtype=np.float32)
        c_ext_xy = np.zeros(n_pts, dtype=np.float32)
        c_ext_z = np.zeros(n_pts, dtype=np.float32)
        c_oversized = np.zeros(n_pts, dtype=bool)
        c_id_arr = np.full(n_pts, -1, dtype=np.int32)
    for ci_raw, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        grp = cand_idx[order[s:e]]
        n_c = int(grp.size)
        n_seed = int(np.sum(seed_mask[grp]))
        p_c = pts_submap[grp]
        ext = p_c.max(axis=0) - p_c.min(axis=0)
        ext_xy = max(float(ext[0]), float(ext[1]))
        ext_z = float(ext[2])
        ratio = float(n_seed) / float(n_c)
        oversized = ext_xy > cfg.cluster_max_xy_m or ext_z > cfg.cluster_max_z_m
        if diag_out is not None:
            c_id_arr[grp] = ci_raw
            c_n_pts[grp] = n_c
            c_n_seed[grp] = n_seed
            c_ratio[grp] = ratio
            c_ext_xy[grp] = ext_xy
            c_ext_z[grp] = ext_z
            c_oversized[grp] = oversized
        if n_seed == 0:
            continue
        if oversized:
            # 超大簇（如连片建筑墙）严禁整簇提升，仅保留高精度种子点。
            out_mask[grp[seed_mask[grp]]] = True
            continue
        if n_c >= cfg.cluster_min_points and n_seed >= cfg.cluster_min_seeds and ratio >= cfg.cluster_promote_ratio:
            out_mask[grp] = True
            c_off = point_time_offsets_ns[grp] if point_time_offsets_ns is not None else None
            clusters_out.append(
                DynamicCluster(
                    points=p_c,
                    center=p_c.mean(axis=0),
                    extent_xyz=np.maximum(ext, 0.15),
                    seed_count=n_seed,
                    point_count=n_c,
                    point_indices=grp,
                    point_time_offsets_ns=c_off,
                )
            )
        elif n_seed < cfg.cluster_min_seeds or ratio < cfg.cluster_suppress_ratio:
            # 孤立边缘噪点簇整体洗回静态。
            continue
        else:
            out_mask[grp[seed_mask[grp]]] = True

    clusters_out.sort(key=lambda c: (-c.point_count, int(c.point_indices[0])))
    if diag_out is not None:
        diag_out["cluster_id"] = c_id_arr
        diag_out["cluster_n_pts"] = c_n_pts
        diag_out["cluster_n_seed"] = c_n_seed
        diag_out["cluster_ratio"] = c_ratio
        diag_out["cluster_ext_xy"] = c_ext_xy
        diag_out["cluster_ext_z"] = c_ext_z
        diag_out["cluster_oversized"] = c_oversized
    return out_mask, tuple(clusters_out)


class SphericalOccupancyEngine:
    """统一四态球面深度图引擎（物理死区 + SPRT + 几何切簇投票与只读 Track 合一）。"""

    def __init__(self, map_store: MidtermSpatialMap, config: SphericalOccupancyConfig) -> None:
        self.map_store = map_store
        self.config = config
        self._profile_calibrated = not config.auto_calibrate_sensor
        self._keyframes: deque[SphericalKeyframe] = deque(maxlen=config.max_keyframes)
        self._ms_keyframes: list[SphericalKeyframe] = []
        self._near_kf: SphericalKeyframe | None = None
        self._surface_states: dict[int, SurfaceTemporalState] = {}
        self._next_surface_id = 1_000_000
        self._last_dynamic_clusters: tuple[DynamicCluster, ...] = ()
        self._last_forward_diag: dict[str, object] | None = None
        self._rebuild_support_cfg()

    def _rebuild_support_cfg(self) -> None:
        self._support_cfg = DynamicOccupancyConfig(
            max_range=self.config.profile.max_range,
            support_cell_size=self.config.profile.support_cell_size,
            support_max_tilt_deg=self.config.support_max_tilt_deg,
            support_plane_tol_m=self.config.support_plane_tol_m,
        )

    @property
    def last_dynamic_clusters(self) -> tuple[DynamicCluster, ...]:
        """返回最近一次更新提取的动态点簇。"""
        return self._last_dynamic_clusters

    @property
    def last_forward_diag(self) -> dict[str, object] | None:
        """返回最近一帧的只读前向诊断快照（仅 record_diagnostics=True 时填充）。"""
        return self._last_forward_diag

    def get_surface_state(self, surface_id: int) -> SurfaceLifecycleState | None:
        """按面元标识查找生命周期状态，未登记时返回空值。"""
        st = self._surface_states.get(int(surface_id))
        return st.lifecycle if st is not None else None

    def get_surface_temporal(self, surface_id: int) -> SurfaceTemporalState | None:
        """读取面元的时序证据，未登记时返回空值。"""
        return self._surface_states.get(int(surface_id))

    @property
    def keyframe_count(self) -> int:
        """返回引擎当前保留的关键帧数。"""
        if self.config.kf_retention_policy == "multiscale":
            return len(self._ms_keyframes)
        return len(self._keyframes)

    def _effective_sprt_t_dyn(self) -> float:
        cfg = self.config
        if cfg.min_free_votes is not None:
            return min(cfg.sprt_t_dyn, float(cfg.min_free_votes) * cfg.sprt_l_free - 0.05)
        return float(cfg.sprt_t_dyn)

    def _history_keyframes(self, stamp_ns: int) -> list[SphericalKeyframe]:
        kfs = list(self._ms_keyframes) if self.config.kf_retention_policy == "multiscale" else list(self._keyframes)
        if (
            self._near_kf is not None
            and stamp_ns - self._near_kf.stamp_ns >= self.config.near_kf_min_dt_ns
            and all(k.frame_id != self._near_kf.frame_id for k in kfs)
        ):
            kfs.append(self._near_kf)
        kfs.sort(key=lambda k: k.stamp_ns)
        return kfs

    def _evict_multiscale(self, pool: list[SphericalKeyframe], now_kf: SphericalKeyframe) -> list[SphericalKeyframe]:
        """等预算三层时间尺度淘汰：原地等待仅淘汰近期冗余帧，保护中远期背景帧。"""
        cfg = self.config
        cap = max(1, int(cfg.max_keyframes))
        max_r = float(cfg.profile.max_range)
        far_ns = int(cfg.ms_far_s * 1e9)
        now_ts, now_pos = now_kf.stamp_ns, now_kf.t_submap_lidar
        kept = [
            k for k in pool
            if (k is now_kf) or (
                (now_ts - k.stamp_ns) <= far_ns
                and float(np.linalg.norm(k.t_submap_lidar - now_pos)) <= max_r
            )
        ]
        kept.sort(key=lambda k: k.stamp_ns)
        if len(kept) <= cap:
            return kept
        n_rec = max(2, cap * 3 // 10)
        n_mid = max(2, cap * 4 // 10)
        n_far = max(1, cap - n_rec - n_mid)
        rec_ns = int(cfg.ms_recent_s * 1e9)
        mid_ns = int(cfg.ms_mid_s * 1e9)
        while len(kept) > cap:
            recent_idx, mid_idx, far_idx = [], [], []
            for idx, k in enumerate(kept):
                if k is now_kf:
                    continue
                age = now_ts - k.stamp_ns
                if age <= rec_ns:
                    recent_idx.append(idx)
                elif age <= mid_ns:
                    mid_idx.append(idx)
                else:
                    far_idx.append(idx)
            # 优先从超额层淘汰；若更老层未满则淘汰最小间隔帧，确保最老帧可顺利晋升至中/远层。
            def _pick_victim(indices: list[int], allow_oldest: bool) -> int:
                if allow_oldest or len(indices) == 1:
                    return indices[0]
                cand = indices[1:]
                return min(cand, key=lambda j: (kept[j + 1].stamp_ns - kept[j].stamp_ns) if (j + 1) < len(kept) else 0)

            if len(recent_idx) + 1 > n_rec and recent_idx:
                victim = _pick_victim(recent_idx, allow_oldest=(len(mid_idx) >= n_mid))
            elif len(mid_idx) > n_mid and mid_idx:
                victim = _pick_victim(mid_idx, allow_oldest=(len(far_idx) >= n_far))
            elif len(far_idx) > n_far and far_idx:
                victim = far_idx[0]
            elif recent_idx:
                victim = _pick_victim(recent_idx, allow_oldest=False)
            elif mid_idx:
                victim = _pick_victim(mid_idx, allow_oldest=False)
            elif far_idx:
                victim = far_idx[0]
            else:
                victim = 0
            kept.pop(victim)
        return kept

    def _push_keyframe(self, kf: SphericalKeyframe) -> None:
        self._near_kf = kf
        if self.config.kf_retention_policy == "multiscale":
            if not self._ms_keyframes:
                self._ms_keyframes.append(kf)
                return
            last = self._ms_keyframes[-1]
            dt_ns = kf.stamp_ns - last.stamp_ns
            trans = float(np.linalg.norm(kf.t_submap_lidar - last.t_submap_lidar))
            cos_rot = float(np.clip((np.trace(last.R_lidar_submap @ kf.R_lidar_submap.T) - 1.0) * 0.5, -1.0, 1.0))
            if dt_ns >= self.config.kf_min_dt_ns or trans >= self.config.kf_min_trans_m or math.degrees(math.acos(cos_rot)) >= self.config.kf_min_rot_deg:
                self._ms_keyframes.append(kf)
                self._ms_keyframes = self._evict_multiscale(self._ms_keyframes, kf)
            return
        if self.config.kf_retention_policy != "fifo":
            raise ValueError(f"未知关键帧留存策略: {self.config.kf_retention_policy}")
        if not self._keyframes:
            self._keyframes.append(kf)
            return
        last = self._keyframes[-1]
        dt_ns = kf.stamp_ns - last.stamp_ns
        trans = float(np.linalg.norm(kf.t_submap_lidar - last.t_submap_lidar))
        cos_rot = float(np.clip((np.trace(last.R_lidar_submap @ kf.R_lidar_submap.T) - 1.0) * 0.5, -1.0, 1.0))
        if dt_ns >= self.config.kf_min_dt_ns or trans >= self.config.kf_min_trans_m or math.degrees(math.acos(cos_rot)) >= self.config.kf_min_rot_deg:
            self._keyframes.append(kf)

    def _forward_sprt_check(
        self,
        pts_submap: np.ndarray,
        support_mask: np.ndarray,
        cur_v: np.ndarray,
        cur_u: np.ndarray,
        in_range: np.ndarray,
        cur_valid: np.ndarray,
        stamp_ns: int,
        history: list[SphericalKeyframe],
        votes: dict[str, np.ndarray] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """前向查空得到种子、静态屏障和未知掩码，按需同步填入逐点票数。"""
        n = pts_submap.shape[0]
        seed_mask = np.zeros(n, dtype=bool)
        barrier_mask = np.zeros(n, dtype=bool)
        unknown_mask = ~cur_valid
        if n == 0 or len(history) < 2:
            return seed_mask, barrier_mask, np.ones(n, dtype=bool)

        cand_idx = np.flatnonzero(in_range & (~support_mask))
        if cand_idx.size == 0:
            return seed_mask, barrier_mask, unknown_mask

        pts_c = pts_submap[cand_idx]
        m_c = cand_idx.size
        free_votes = np.zeros(m_c, dtype=np.int16)
        hit_votes = np.zeros(m_c, dtype=np.int16)
        valid_votes = np.zeros(m_c, dtype=np.int16)
        llr = np.zeros(m_c, dtype=np.float64)
        # 回放时第一帧的时间戳可以为零，故用负值标记从未命中。
        oldest_hit_ns = np.full(m_c, -1, dtype=np.int64) if votes is not None else None

        cfg, prof = self.config, self.config.profile
        min_vc, exact_hit = cfg.min_valid_neighbors, cfg.enable_exact_pixel_hit
        for kf in history:
            pts_k = (pts_c - kf.t_submap_lidar) @ kf.R_lidar_submap.T
            vk, uk, rk, ok = _project_points_to_bins(pts_k, prof)
            if not np.any(ok):
                continue
            ok_idx = np.flatnonzero(ok)
            vv, uu, rr = vk[ok_idx], uk[ok_idx], rk[ok_idx]
            has_obs = kf.valid_count_3x3[vv, uu] >= min_vc
            if not np.any(has_obs):
                continue
            sub = ok_idx[has_obs]
            r_s = rr[has_obs]
            r_min_s = kf.min_depth_3x3[vv[has_obs], uu[has_obs]]
            r_max_s = kf.max_depth_3x3[vv[has_obs], uu[has_obs]]
            margin = _physical_margin(r_s, prof, cfg)

            cand_hit = (r_min_s <= r_s + margin) & (r_max_s >= r_s - margin)
            if exact_hit and np.any(cand_hit):
                h_loc = np.flatnonzero(cand_hit)
                hv, hu = vv[has_obs][h_loc], uu[has_obs][h_loc]
                hr, hm = r_s[h_loc].astype(np.float64), margin[h_loc]
                matched = np.zeros(h_loc.size, dtype=bool)
                for dy in (-1, 0, 1):
                    ny = hv + dy
                    in_y = (ny >= 0) & (ny < prof.el_bins)
                    if not np.any(in_y):
                        continue
                    for dx in (-1, 0, 1):
                        nx = hu + dx
                        if prof.full_360:
                            nx %= prof.az_bins
                            in_xy = in_y
                        else:
                            in_xy = in_y & (nx >= 0) & (nx < prof.az_bins)
                        ii = np.flatnonzero(in_xy & (~matched))
                        if ii.size == 0:
                            continue
                        dv = kf.depth_map[ny[ii], nx[ii]]
                        hit_px = (dv > 0.0) & (np.abs(dv.astype(np.float64) - hr[ii]) <= hm[ii])
                        if np.any(hit_px):
                            matched[ii[hit_px]] = True
                is_hit = np.zeros(sub.size, dtype=bool)
                is_hit[h_loc[matched]] = True
            else:
                is_hit = cand_hit
            is_free = r_min_s > (r_s + margin)

            valid_votes[sub] += 1
            hit_votes[sub] += is_hit.astype(np.int16)
            free_votes[sub] += is_free.astype(np.int16)
            llr[sub[is_free]] += cfg.sprt_l_free
            llr[sub[is_hit]] += cfg.sprt_l_hit
            if oldest_hit_ns is not None and np.any(is_hit):
                h_sub = sub[is_hit]
                first_m = oldest_hit_ns[h_sub] < 0
                if np.any(first_m):
                    oldest_hit_ns[h_sub[first_m]] = int(kf.stamp_ns)

        if cfg.enable_sprt:
            raw_dyn = llr >= self._effective_sprt_t_dyn()
        else:
            need_f = min(int(cfg.min_free_votes if cfg.min_free_votes is not None else prof.min_free_votes), len(history))
            tot = free_votes + hit_votes
            raw_dyn = (free_votes >= need_f) & (tot > 0) & ((free_votes / np.maximum(tot, 1)) >= 0.55)

        cand_seed = np.zeros(n, dtype=bool)
        cand_seed[cand_idx[raw_dyn]] = True
        seed_mask = _filter_dynamic_5x5(cand_seed, cur_v, cur_u, cur_valid, prof, cfg.min_dynamic_neighbors_5x5)

        if cfg.barrier_mode == "sprt":
            barrier_mask[cand_idx[llr <= cfg.sprt_t_static]] = True
        elif cfg.barrier_mode == "strong_hit":
            barrier_mask[cand_idx[(hit_votes >= 3) & (free_votes == 0)]] = True
        # barrier_mode == "none" 时不设静态屏障，仅靠地面剥离与最大簇尺寸护栏防粘连。
        unknown_mask[cand_idx[valid_votes == 0]] = True
        if votes is not None and oldest_hit_ns is not None:
            votes["valid_votes"][cand_idx] = valid_votes
            votes["free_votes"][cand_idx] = free_votes
            votes["hit_votes"][cand_idx] = hit_votes
            votes["llr"][cand_idx] = llr
            has_h = oldest_hit_ns >= 0
            votes["oldest_hit_age_s"][cand_idx[has_h]] = (stamp_ns - oldest_hit_ns[has_h]) * 1e-9
        return seed_mask, barrier_mask, unknown_mask

    def _alloc_surface_id(self) -> int:
        while self.map_store.get_surface(self._next_surface_id) is not None:
            self._next_surface_id += 1
        sid = self._next_surface_id
        self._next_surface_id += 1
        return sid

    def _active_surfaces_for_submap(self, submap_id: str) -> list[SurfaceElement]:
        return [s for s in self.map_store._surfaces.values() if s.active and s.submap_id == submap_id]

    def _backward_projection(
        self,
        cur_kf: SphericalKeyframe,
        centers: np.ndarray,
        normals: np.ndarray,
    ) -> _BackwardEvidence | None:
        """对面心和视觉点使用相同的视场、入射角、邻域与物理死区。"""
        dirs_w = centers - cur_kf.t_submap_lidar
        pts_l = dirs_w @ cur_kf.R_lidar_submap.T
        v, u, r_plane, in_fov = _project_points_to_bins(pts_l, self.config.profile)
        if not np.any(in_fov):
            return None

        cfg = self.config
        norms = np.maximum(np.linalg.norm(dirs_w, axis=1), 1e-6)
        directions = dirs_w / norms[:, None]
        inc_cos = np.abs(np.sum(normals * directions, axis=1))
        vc = cur_kf.valid_count_3x3[v, u]
        r_min = cur_kf.min_depth_3x3[v, u]
        r_max = cur_kf.max_depth_3x3[v, u]
        valid = (
            in_fov & (r_plane >= cfg.min_range)
            & (inc_cos >= cfg.min_incidence_cos) & (vc >= cfg.min_valid_neighbors)
        )
        margin = _physical_margin(r_plane, cfg.profile, cfg, inc_cos=inc_cos)
        is_hit = valid & (r_min <= r_plane + margin) & (r_max >= r_plane - margin)
        is_free = valid & (r_min > r_plane + margin)
        is_occ = valid & (r_max < r_plane - margin) & (~is_hit)
        return _BackwardEvidence(directions, r_plane, r_min, is_hit, is_free, is_occ)

    def _confirm_split_free(
        self,
        positions: np.ndarray,
        normal: np.ndarray,
        cur_kf: SphericalKeyframe,
        state: SurfaceTemporalState,
    ) -> np.ndarray:
        """面心穿空不代表图块也穿空，仅复核分裂候选在近期独立关键帧中的投影。"""
        needed = self.config.mixed_min_free_frames
        recent = [cur_kf, *islice(reversed(self._keyframes), max(0, needed - 1))]
        if (
            len({kf.frame_id for kf in recent}) < needed
            or any(kf.submap_id != cur_kf.submap_id for kf in recent)
            or any(kf.stamp_ns < state.first_free_ns or kf.stamp_ns <= state.last_hit_ns for kf in recent)
        ):
            return np.zeros(len(positions), dtype=bool)
        mask = np.ones(len(positions), dtype=bool)
        for kf in recent:
            evidence = self._backward_projection(kf, positions, normal)
            if evidence is None:
                return np.zeros_like(mask)
            mask &= evidence.free
            if not np.any(mask):
                break
        return mask

    def _backward_surface_check(
        self,
        cur_kf: SphericalKeyframe,
        submap_id: str,
        frame_id: int,
        stamp_ns: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """反向查 实->空：将活跃面元批量投影至当前深度图并执行四态逐帧演进。"""
        evicted_ids: list[int] = []
        split_ids: list[int] = []
        invalidated_visuals: list[int] = []
        surfaces = self._active_surfaces_for_submap(submap_id)
        if not surfaces:
            return evicted_ids, split_ids, invalidated_visuals

        cfg = self.config
        centers = np.vstack([s.center for s in surfaces])
        normals = np.vstack([s.normal for s in surfaces])
        evidence = self._backward_projection(cur_kf, centers, normals)
        if evidence is None:
            return evicted_ids, split_ids, invalidated_visuals
        directions, r_plane, r_min, is_hit, is_free, is_occ = evidence
        barriers = self.map_store.optical_surfaces(submap_id)
        if barriers:
            # 邻域最小深度可能来自边界旁的另一条束，不能反向清退玻璃和其后的面。
            paths = optical_hits(barriers, cur_kf.t_submap_lidar, centers)
            behind = paths.excess > 0.
            is_free &= ~behind & np.array([not surface.trust.optical_barrier for surface in surfaces])
            is_hit &= ~behind

        for idx in np.flatnonzero(is_hit | is_free | is_occ):
            surf = surfaces[int(idx)]
            sid = surf.surface_id
            st = self._surface_states.get(sid)
            if st is None:
                st = SurfaceTemporalState(
                    hit_frames=max(0, surf.hit_count),
                    last_hit_ns=int(surf.last_hit_ns),
                    lifecycle=SurfaceLifecycleState.ACTIVE if surf.active else SurfaceLifecycleState.EVICTED,
                )
                self._surface_states[sid] = st
            if st.last_eval_frame_id == frame_id:
                continue
            st.last_eval_frame_id = frame_id
            if is_hit[idx]:
                st.hit_frames += 1
                st.last_hit_ns = max(st.last_hit_ns, stamp_ns)
                st.free_streak = 0
                obs_pt = cur_kf.t_submap_lidar + directions[idx] * float(r_min[idx])
                st.hit_centroid_sum = obs_pt.copy() if st.hit_centroid_sum is None else st.hit_centroid_sum + obs_pt
                st.hit_centroid_frames += 1
                if st.hit_frames >= cfg.verify_hit_frames:
                    st.lifecycle = SurfaceLifecycleState.VERIFIED
                elif st.lifecycle is SurfaceLifecycleState.CANDIDATE:
                    st.lifecycle = SurfaceLifecycleState.ACTIVE
                self.map_store.record_surface_evidence(sid, stamp_ns, is_hit=True)
            elif is_occ[idx]:
                st.occluded_frames += 1
            elif is_free[idx]:
                st.free_frames += 1
                st.free_streak += 1
                if st.first_free_ns == 0:
                    st.first_free_ns = stamp_ns
                st.last_free_ns = max(st.last_free_ns, stamp_ns)
                pass_pt = cur_kf.t_submap_lidar + directions[idx] * float(r_plane[idx])
                st.free_centroid_sum = pass_pt.copy() if st.free_centroid_sum is None else st.free_centroid_sum + pass_pt
                st.free_centroid_frames += 1
                surf = self.map_store.record_surface_evidence(sid, stamp_ns, is_hit=False)

                span_ns = st.last_free_ns - st.first_free_ns
                if st.free_streak >= cfg.dispute_free_streak and st.last_free_ns > st.last_hit_ns:
                    st.lifecycle = SurfaceLifecycleState.DISPUTED
                if (
                    st.hit_centroid_frames >= cfg.mixed_min_hit_frames
                    and st.free_centroid_frames >= cfg.mixed_min_free_frames
                    and span_ns >= cfg.retire_min_span_ns
                    and st.hit_centroid_sum is not None
                    and st.free_centroid_sum is not None
                ):
                    hit_c = st.hit_centroid_sum / float(st.hit_centroid_frames)
                    free_c = st.free_centroid_sum / float(st.free_centroid_frames)
                    sep = float(np.linalg.norm(hit_c - free_c))
                    if sep >= cfg.mixed_split_min_sep_m:
                        new_r = max(0.08, min(surf.radius * 0.65, max(0.08, 0.55 * sep)))
                        kept = replace(surf, center=hit_c, radius=new_r, frozen=False, active=True)
                        self.map_store.replace_split_surface(kept)
                        dyn_sid = self._alloc_surface_id()
                        dyn_surf = replace(
                            surf, surface_id=dyn_sid, center=free_c,
                            radius=max(0.08, min(surf.radius * 0.5, 0.45 * sep)),
                            frozen=False, visual_point_ids=(), active=True,
                        )
                        invalidated_visuals.extend(retire_split_surface(
                            self.map_store, surf, kept, dyn_surf,
                            confirm_free=partial(
                                self._confirm_split_free, normal=surf.normal, cur_kf=cur_kf, state=st,
                            ),
                        ))
                        self._surface_states[dyn_sid] = SurfaceTemporalState(
                            free_frames=st.free_frames, free_streak=st.free_streak,
                            first_free_ns=st.first_free_ns, last_free_ns=st.last_free_ns,
                            last_eval_frame_id=frame_id, lifecycle=SurfaceLifecycleState.EVICTED,
                        )
                        st.free_centroid_sum = None
                        st.free_centroid_frames = 0
                        st.free_streak = 0
                        st.first_free_ns = 0
                        st.lifecycle = SurfaceLifecycleState.VERIFIED
                        split_ids.append(sid)
                        evicted_ids.append(dyn_sid)
                        continue
                if (
                    st.free_streak >= cfg.retire_free_streak
                    and span_ns >= cfg.retire_min_span_ns
                    and st.last_free_ns > st.last_hit_ns
                ):
                    invalidated_visuals.extend(self.map_store.retire_surface(sid))
                    st.lifecycle = SurfaceLifecycleState.EVICTED
                    evicted_ids.append(sid)
        return evicted_ids, split_ids, invalidated_visuals

    def process_frame(
        self,
        frame: RawRayFrame,
        *,
        tracker: MidtermDynamicTracker | None = None,
    ) -> DynamicSegmentationResult:
        """执行自适应标定、物理死区支撑面、SPRT 前向种子、单次切簇投票与 Track 联动。"""
        result, _ = self._process_frame(frame, tracker, with_evidence=False)
        return result

    def process_frame_with_evidence(
        self,
        frame: RawRayFrame,
        *,
        tracker: MidtermDynamicTracker | None = None,
    ) -> tuple[DynamicSegmentationResult, SphericalCandidateEvidence]:
        """一次处理同时交付分割与同帧证据，无须开启诊断或再次推进历史窗。"""
        result, evidence = self._process_frame(frame, tracker, with_evidence=True)
        return result, cast(SphericalCandidateEvidence, evidence)

    def _process_frame(
        self,
        frame: RawRayFrame,
        tracker: MidtermDynamicTracker | None,
        *,
        with_evidence: bool,
    ) -> tuple[DynamicSegmentationResult, SphericalCandidateEvidence | None]:
        """共用同一条分割路径，只有请求证据或诊断时才展开逐点票数。"""
        self._last_forward_diag = None
        T_submap_lidar = frame.T_odom_body @ frame.T_body_lidar
        pts_l = np.asarray(frame.points_lidar, dtype=np.float64)
        pts_s = _transform_pts(T_submap_lidar, pts_l)
        n_pts = pts_s.shape[0]

        if not self._profile_calibrated and n_pts >= 64:
            self.config.profile = auto_calibrate_profile(pts_l, max_range=self.config.profile.max_range)
            self._profile_calibrated = True
            self._rebuild_support_cfg()

        support_mask, support_height, min_obj_h = estimate_local_support_with_plane_stats(
            pts_s, self._support_cfg, sigma_r_m=self.config.sigma_r_m,
            adaptive_residual_tol=self.config.adaptive_support_tol,
        )
        cur_v, cur_u, cur_r, cur_valid = _project_points_to_bins(pts_l, self.config.profile)
        barriers = self.map_store.optical_surfaces(frame.submap_id)
        blocked = None
        if barriers:
            origins = _transform_pts(T_submap_lidar, frame.ray_origins_lidar.reshape(-1, 3))
            paths = optical_hits(barriers, origins, pts_s)
            margin = self.config.k_sigma * math.hypot(self.config.sigma_r_m, self.config.sigma_pose_m)
            blocked = paths.excess > margin
            support_mask[blocked] = False
        cur_kf = build_spherical_keyframe(
            frame.frame_id, frame.stamp_ns, T_submap_lidar, pts_l,
            self.config.profile, min_range=self.config.min_range, submap_id=frame.submap_id,
            excluded=blocked,
        )

        votes = None
        if with_evidence or self.config.record_diagnostics:
            votes = {
                "valid_votes": np.zeros(n_pts, dtype=np.int16),
                "free_votes": np.zeros(n_pts, dtype=np.int16),
                "hit_votes": np.zeros(n_pts, dtype=np.int16),
                "llr": np.zeros(n_pts, dtype=np.float32),
                "oldest_hit_age_s": np.zeros(n_pts, dtype=np.float32),
            }
        history = self._history_keyframes(frame.stamp_ns)
        in_range = cur_valid & (cur_r >= self.config.min_range)
        if blocked is not None:
            in_range &= ~blocked
        seed_mask, barrier_mask, unknown_mask = self._forward_sprt_check(
            pts_s, support_mask, cur_v, cur_u, in_range, cur_valid, frame.stamp_ns, history, votes,
        )
        if blocked is not None:
            unknown_mask |= blocked
        true_ground = support_mask & (support_height < min_obj_h)
        evidence = None
        if votes is not None:
            evidence = SphericalCandidateEvidence(
                frame_id=frame.frame_id, stamp_ns=frame.stamp_ns, submap_id=frame.submap_id,
                history_len=len(history), points_submap=pts_s, cur_valid=cur_valid, in_range=in_range,
                true_ground=true_ground, support_mask=support_mask.copy(), seed_mask=seed_mask.copy(),
                barrier_mask=barrier_mask, unknown_mask=unknown_mask, **votes,
            )
        dyn_clusters: tuple[DynamicCluster, ...] = ()
        diag_cluster: dict[str, np.ndarray] | None = {} if self.config.record_diagnostics else None
        if self.config.enable_cluster_voting and np.any(seed_mask):
            cand_cluster_mask = in_range & (~true_ground) & (~barrier_mask)
            dyn_mask, dyn_clusters = _cluster_and_vote(
                pts_s, seed_mask, cand_cluster_mask, self.config, frame.beam_offsets_ns,
                diag_out=diag_cluster,
            )
        else:
            dyn_mask = seed_mask
        if diag_cluster is not None and evidence is not None:
            # 诊断只观察已完成的投票和切簇，不把中间结果回灌业务路径。
            diag: dict[str, object] = {"history_len": evidence.history_len}
            for key, value in vars(evidence).items():
                if isinstance(value, np.ndarray) and key != "points_submap":
                    diag[key] = value.copy() if with_evidence else value
            diag.update(diag_cluster)
            for value in diag.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
            self._last_forward_diag = diag
        self._last_dynamic_clusters = dyn_clusters

        evicted_ids, split_ids, invalidated_visuals = self._backward_surface_check(
            cur_kf, frame.submap_id, frame.frame_id, frame.stamp_ns,
        )

        point_classes = np.full(n_pts, PointDynamicClass.STATIC, dtype=object)
        if np.any(unknown_mask & (~dyn_mask)):
            point_classes[unknown_mask & (~dyn_mask)] = PointDynamicClass.UNKNOWN
        if np.any(dyn_mask):
            point_classes[dyn_mask] = PointDynamicClass.DYNAMIC_FREE_SPACE

        snapshots: tuple[DynamicTrackSnapshot, ...] = ()
        if tracker is not None and tracker.config.enabled:
            if self.config.allow_tracker_prior_override and not tracker.config.read_only:
                prior = tracker.predict_prior_mask(pts_s, frame.stamp_ns) & (~support_mask)
                if blocked is not None:
                    prior &= ~blocked
                dyn_mask = dyn_mask | prior
                point_classes[prior] = PointDynamicClass.DYNAMIC_OCCLUSION
            if self.config.enable_cluster_voting:
                snapshots = tracker.update_from_clusters(dyn_clusters, frame.stamp_ns)
            else:
                snapshots = tracker.update(
                    pts_s, dyn_mask, support_mask, frame.stamp_ns,
                    point_time_offsets_ns=frame.beam_offsets_ns,
                )
            self.map_store.update_dynamic_tracks(snapshots)

        self._push_keyframe(cur_kf)
        hot_patch = self.map_store.publish_pending_hot_patch(frame.submap_id)
        return DynamicSegmentationResult(
            frame_id=frame.frame_id,
            stamp_ns=frame.stamp_ns,
            point_classes=point_classes,
            dynamic_mask=dyn_mask,
            support_mask=support_mask,
            evicted_surface_ids=tuple(evicted_ids),
            split_surface_ids=tuple(split_ids),
            invalidated_visual_ids=tuple(invalidated_visuals),
            track_snapshots=snapshots,
            hot_patch=hot_patch,
        ), evidence
