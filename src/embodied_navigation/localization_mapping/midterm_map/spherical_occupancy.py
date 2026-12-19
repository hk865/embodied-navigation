"""Wave 2A 路线重构（Arm 2）：四态时间栅格模型与高分辨率多关键帧球面深度图正反投影。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import numpy as np

from .dynamic_occupancy import (
    DynamicOccupancyConfig,
    DynamicSegmentationResult,
    PointDynamicClass,
    SurfaceLifecycleState,
    estimate_local_support_mask_with_height,
)
from .store import MidtermSpatialMap
from .types import DynamicTrackSnapshot, RawRayFrame, SurfaceElement


def _transform_pts(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """用 4x4 刚体变换矩阵批量变换 (N, 3) 点云。"""
    pts64 = np.asarray(pts, dtype=np.float64)
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return pts64 @ T[:3, :3].T + T[:3, 3]

if TYPE_CHECKING:
    from .dynamic_tracker import MidtermDynamicTracker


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
    """返回常见激光雷达的球面投影预设参数。"""
    presets = {
        "kitti64": SensorProjectionProfile(
            name="kitti64",
            az_bins=1024,
            el_bins=64,
            el_min_deg=-25.0,
            el_max_deg=4.5,
            max_range=50.0,
            support_cell_size=1.8,
            min_free_votes=3,
        ),
        "os1_32": SensorProjectionProfile(
            name="os1_32",
            az_bins=1024,
            el_bins=32,
            el_min_deg=-22.5,
            el_max_deg=22.5,
            max_range=30.0,
            support_cell_size=0.8,
            min_free_votes=2,
        ),
        "mid360": SensorProjectionProfile(
            name="mid360",
            az_bins=512,
            el_bins=32,
            el_min_deg=-7.0,
            el_max_deg=52.0,
            max_range=35.0,
            support_cell_size=1.2,
            min_free_votes=3,
        ),
        "avia": SensorProjectionProfile(
            name="avia",
            az_bins=320,
            el_bins=128,
            el_min_deg=-39.0,
            el_max_deg=39.0,
            max_range=40.0,
            support_cell_size=1.2,
            az_min_deg=-35.5,
            az_max_deg=35.5,
            full_360=False,
            min_free_votes=3,
        ),
    }
    if name not in presets:
        raise ValueError(f"未知传感器投影预设: {name}，可选 {sorted(presets)}")
    return presets[name]


@dataclass
class SphericalOccupancyConfig:
    """四态时间栅格与多关键帧球面深度图正反投影配置。"""

    profile: SensorProjectionProfile
    # 局部滑窗关键帧参数（固定容量、按时间/空间视差选帧，算力严格有界）。
    max_keyframes: int = 10
    kf_min_dt_ns: int = 250_000_000
    kf_min_trans_m: float = 0.30
    kf_min_rot_deg: float = 5.0
    near_kf_min_dt_ns: int = 180_000_000
    # 物理误差死区：margin(r, theta) = margin_base + margin_range_coeff * r + k_sigma * sigma_e。
    min_range: float = 0.5
    margin_base_m: float = 0.25
    margin_range_coeff: float = 0.015
    sigma_r_m: float = 0.02
    sigma_pose_m: float = 0.015
    k_sigma: float = 2.0
    min_incidence_cos: float = 0.25
    # 3x3 邻域与前向空->实判定门限。
    min_valid_neighbors: int = 2
    min_free_votes: int | None = None
    max_hit_votes: int = 10
    min_free_vote_ratio: float = 0.55
    min_dynamic_neighbors_5x5: int = 4
    # 边缘保护：拒绝跨深度跳变严重的 3x3 背景缝隙投票（防止植被/围栏/静态车误删）。
    neighbor_depth_spread_ratio: float = 0.0
    # 反向实->空表面清退与局部拆分门限（逐帧去重 + 连续穿空 + 时间跨度）。
    verify_hit_frames: int = 3
    dispute_free_streak: int = 2
    retire_free_streak: int = 4
    retire_min_span_ns: int = 300_000_000
    mixed_min_hit_frames: int = 3
    mixed_min_free_frames: int = 3
    mixed_split_min_sep_m: float = 0.12
    # 局部静态支撑面保护参数（兼容斜坡/楼梯，不假设 z==0）。
    support_max_tilt_deg: float = 35.0
    support_plane_tol_m: float = 0.12
    # 真实单像素命中校验（消除近处路面与远处背景组成的跨区间假 HIT）。
    enable_exact_pixel_hit: bool = True
    # 时间单调性“早空晚实”降权（仅对全部 HIT 均在近期窗内且翻转<=1 次的点生效）。
    enable_temporal_monotonicity: bool = True
    max_monotonic_flips: int = 1
    recent_hit_window_ns: int = 500_000_000
    recent_hit_weight: float = 0.25
    # 仅向下有界支撑面回收（吸收位于动态种子正下方、高于拟合地面>=4 cm 的轮胎/脚底点）。
    enable_downward_support_recovery: bool = True
    support_recovery_max_hops: int = 3
    support_recovery_max_3d_dist_m: float = 0.35
    support_recovery_depth_base_m: float = 0.25
    support_recovery_depth_range_coeff: float = 0.01
    support_recovery_max_seed_dist_m: float = 0.80
    support_recovery_min_height_m: float = 0.04
    support_recovery_max_xy_m: float = 0.50
    # 2A-2 默认冻结：仅当显式允许且只读时才接收动态跟踪器。
    allow_tracker_prior_override: bool = False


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


def _project_points_to_bins(
    pts_lidar: np.ndarray,
    profile: SensorProjectionProfile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """将雷达系 (N, 3) 点云批量投影为球面像素 (v, u, r, valid)。"""
    n = pts_lidar.shape[0]
    if n == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        empty_f = np.zeros(0, dtype=np.float32)
        empty_b = np.zeros(0, dtype=bool)
        return empty_i, empty_i, empty_f, empty_b

    x = pts_lidar[:, 0]
    y = pts_lidar[:, 1]
    z = pts_lidar[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    valid = np.isfinite(r) & (r > 1e-4) & (r <= profile.max_range)
    if not np.any(valid):
        return (
            np.zeros(n, dtype=np.int32),
            np.zeros(n, dtype=np.int32),
            r.astype(np.float32),
            valid,
        )

    az = np.degrees(np.arctan2(y, x))
    sin_el = np.where(valid, z / np.maximum(r, 1e-6), 0.0)
    el = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))

    el_span = profile.el_max_deg - profile.el_min_deg
    az_span = profile.az_max_deg - profile.az_min_deg
    v_f = (el - profile.el_min_deg) / el_span * profile.el_bins
    u_f = (az - profile.az_min_deg) / az_span * profile.az_bins

    in_el = (v_f >= 0.0) & (v_f < profile.el_bins)
    if profile.full_360:
        u = np.floor(u_f).astype(np.int32) % profile.az_bins
        in_az = np.ones(n, dtype=bool)
    else:
        in_az = (u_f >= 0.0) & (u_f < profile.az_bins)
        u = np.clip(np.floor(u_f).astype(np.int32), 0, profile.az_bins - 1)
    v = np.clip(np.floor(v_f).astype(np.int32), 0, profile.el_bins - 1)
    valid = valid & in_el & in_az
    return v, u, r.astype(np.float32), valid


def _compute_3x3_stats(
    depth_map: np.ndarray,
    full_360: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        y_dst_s = max(0, -dy)
        y_dst_e = h - max(0, dy)
        y_src_s = max(0, dy)
        y_src_e = h - max(0, -dy)
        if full_360:
            for dx in (-1, 0, 1):
                shifted_min = np.roll(d_min_src[y_src_s:y_src_e], shift=-dx, axis=1)
                shifted_max = np.roll(d_max_src[y_src_s:y_src_e], shift=-dx, axis=1)
                shifted_v = np.roll(valid[y_src_s:y_src_e], shift=-dx, axis=1)
                np.minimum(min_out[y_dst_s:y_dst_e], shifted_min, out=min_out[y_dst_s:y_dst_e])
                np.maximum(max_out[y_dst_s:y_dst_e], shifted_max, out=max_out[y_dst_s:y_dst_e])
                cnt_out[y_dst_s:y_dst_e] += shifted_v
        else:
            for dx in (-1, 0, 1):
                x_dst_s = max(0, -dx)
                x_dst_e = w - max(0, dx)
                x_src_s = max(0, dx)
                x_src_e = w - max(0, -dx)
                np.minimum(
                    min_out[y_dst_s:y_dst_e, x_dst_s:x_dst_e],
                    d_min_src[y_src_s:y_src_e, x_src_s:x_src_e],
                    out=min_out[y_dst_s:y_dst_e, x_dst_s:x_dst_e],
                )
                np.maximum(
                    max_out[y_dst_s:y_dst_e, x_dst_s:x_dst_e],
                    d_max_src[y_src_s:y_src_e, x_src_s:x_src_e],
                    out=max_out[y_dst_s:y_dst_e, x_dst_s:x_dst_e],
                )
                cnt_out[y_dst_s:y_dst_e, x_dst_s:x_dst_e] += valid[y_src_s:y_src_e, x_src_s:x_src_e]
    return min_out, max_out, cnt_out


def build_spherical_keyframe(
    frame_id: int,
    stamp_ns: int,
    T_submap_lidar: np.ndarray,
    pts_lidar: np.ndarray,
    profile: SensorProjectionProfile,
    *,
    min_range: float = 0.5,
) -> SphericalKeyframe:
    """用当前帧原始去噪观测构建高分辨率球面深度图（同像素取最小有效深度）。"""
    h, w = profile.el_bins, profile.az_bins
    T = np.array(T_submap_lidar, dtype=np.float64, copy=True)
    R = T[:3, :3]
    t = T[:3, 3]
    R_l_w = R.T.copy()

    depth_map = np.full((h, w), np.float32(np.inf), dtype=np.float32)
    pixel_rep_idx = np.full((h, w), -1, dtype=np.int32)
    pts64 = np.asarray(pts_lidar, dtype=np.float64)
    v, u, r, valid = _project_points_to_bins(pts64, profile)
    valid = valid & (r >= min_range)
    if np.any(valid):
        v_idx = np.flatnonzero(valid)
        np.minimum.at(depth_map, (v[v_idx], u[v_idx]), r[v_idx])
        # 按 (距离升序, 原始索引升序) 稳定排序后逆序覆盖，确定性保留最近且索引最小代表点。
        order = np.argsort(r[v_idx], kind="stable")[::-1]
        sel = v_idx[order]
        pixel_rep_idx[v[sel], u[sel]] = sel.astype(np.int32)

    depth_map = np.where(np.isfinite(depth_map), depth_map, np.float32(0.0))
    min3, max3, cnt3 = _compute_3x3_stats(depth_map, profile.full_360)
    return SphericalKeyframe(
        frame_id=int(frame_id),
        stamp_ns=int(stamp_ns),
        T_submap_lidar=T,
        R_lidar_submap=R_l_w,
        t_submap_lidar=t.copy(),
        depth_map=depth_map,
        min_depth_3x3=min3,
        max_depth_3x3=max3,
        valid_count_3x3=cnt3,
        pixel_rep_idx=pixel_rep_idx,
    )


def _filter_dynamic_5x5(
    cand_mask: np.ndarray,
    v: np.ndarray,
    u: np.ndarray,
    valid: np.ndarray,
    profile: SensorProjectionProfile,
    min_neighbors: int,
) -> np.ndarray:
    """在当前帧球面深度图上执行 5x5 局部动态邻域计数滤波，剔除孤立树叶与边缘噪点。"""
    if min_neighbors <= 1 or not np.any(cand_mask):
        return cand_mask
    h, w = profile.el_bins, profile.az_bins
    grid = np.zeros((h, w), dtype=np.int16)
    sel = cand_mask & valid
    if not np.any(sel):
        return np.zeros_like(cand_mask)
    np.add.at(grid, (v[sel], u[sel]), 1)

    # 通过行/列分离滑动求和计算 5x5 邻域计数（O(HW)）。
    padded_y = np.pad(grid, ((2, 2), (0, 0)), mode="constant")
    row_sum = (
        padded_y[0:h]
        + padded_y[1 : h + 1]
        + padded_y[2 : h + 2]
        + padded_y[3 : h + 3]
        + padded_y[4 : h + 4]
    )
    if profile.full_360:
        acc = row_sum.copy()
        for dx in (-2, -1, 1, 2):
            acc += np.roll(row_sum, shift=-dx, axis=1)
    else:
        padded_x = np.pad(row_sum, ((0, 0), (2, 2)), mode="constant")
        acc = (
            padded_x[:, 0:w]
            + padded_x[:, 1 : w + 1]
            + padded_x[:, 2 : w + 2]
            + padded_x[:, 3 : w + 3]
            + padded_x[:, 4 : w + 4]
        )

    keep = np.zeros_like(cand_mask)
    keep[sel] = acc[v[sel], u[sel]] >= min_neighbors
    return keep


class SphericalOccupancyEngine:
    """Arm 2：四态时间栅格模型 + 高分辨率多关键帧球面深度图正反投影引擎。

    设计原则：
    1. 前向查（空->实）将当前非支撑点投影至最近 K 个有视差历史深度图（3x3 min/max），
       历史深度图由原始去噪观测构建，彻底根治 ~dynamic_mask 死锁；
    2. 反向查（实->空）将活跃 SurfaceElement 中心投影至当前深度图，强制逐帧去重，
       HIT/FREE/OCCLUDED/UNKNOWN 严格区分且冻结面（frozen=True）持续接收穿空证据；
    3. 2A-2 Tracker 默认冻结，即使传入也仅作只读消费方（不覆写静态掩码）。
    """

    def __init__(self, map_store: MidtermSpatialMap, config: SphericalOccupancyConfig) -> None:
        self.map_store = map_store
        self.config = config
        self._keyframes: deque[SphericalKeyframe] = deque(maxlen=config.max_keyframes)
        self._near_kf: SphericalKeyframe | None = None
        self._surface_states: dict[int, SurfaceTemporalState] = {}
        self._next_surface_id = 1_000_000
        self._support_cfg = DynamicOccupancyConfig(
            max_range=config.profile.max_range,
            support_cell_size=config.profile.support_cell_size,
            support_max_tilt_deg=config.support_max_tilt_deg,
            support_plane_tol_m=config.support_plane_tol_m,
        )

    def get_surface_state(self, surface_id: int) -> SurfaceLifecycleState | None:
        st = self._surface_states.get(int(surface_id))
        return st.lifecycle if st is not None else None

    def get_surface_temporal(self, surface_id: int) -> SurfaceTemporalState | None:
        return self._surface_states.get(int(surface_id))

    @property
    def keyframe_count(self) -> int:
        return len(self._keyframes)

    def _effective_min_free_votes(self) -> int:
        if self.config.min_free_votes is not None:
            return int(self.config.min_free_votes)
        return int(self.config.profile.min_free_votes)

    def _history_keyframes(self, stamp_ns: int) -> list[SphericalKeyframe]:
        """按时间戳升序收集与当前帧具有最小时间间隔的历史关键帧集合（含近滞后高速捕捉帧）。"""
        kfs = list(self._keyframes)
        if (
            self._near_kf is not None
            and stamp_ns - self._near_kf.stamp_ns >= self.config.near_kf_min_dt_ns
            and all(k.frame_id != self._near_kf.frame_id for k in kfs)
        ):
            kfs.append(self._near_kf)
        kfs.sort(key=lambda k: k.stamp_ns)
        return kfs

    def _push_keyframe(self, kf: SphericalKeyframe) -> None:
        """按时间/空间视差准入更新关键帧滑窗，同时维护近滞后参考帧。"""
        self._near_kf = kf
        if not self._keyframes:
            self._keyframes.append(kf)
            return
        last = self._keyframes[-1]
        dt_ns = kf.stamp_ns - last.stamp_ns
        trans = float(np.linalg.norm(kf.t_submap_lidar - last.t_submap_lidar))
        cos_rot = float(np.clip((np.trace(last.R_lidar_submap @ kf.R_lidar_submap.T) - 1.0) * 0.5, -1.0, 1.0))
        rot_deg = math.degrees(math.acos(cos_rot))
        if (
            dt_ns >= self.config.kf_min_dt_ns
            or trans >= self.config.kf_min_trans_m
            or rot_deg >= self.config.kf_min_rot_deg
        ):
            self._keyframes.append(kf)

    def _forward_free_space_check(
        self,
        pts_submap: np.ndarray,
        support_mask: np.ndarray,
        cur_v: np.ndarray,
        cur_u: np.ndarray,
        cur_r: np.ndarray,
        cur_valid: np.ndarray,
        stamp_ns: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """前向查 空->实：将当前非支撑点投影至 K 个历史深度图执行多帧一致投票。"""
        n = pts_submap.shape[0]
        dyn_mask = np.zeros(n, dtype=bool)
        unknown_mask = ~cur_valid
        history = self._history_keyframes(stamp_ns)
        if not history or n == 0:
            return dyn_mask, unknown_mask

        cand_idx = np.flatnonzero(cur_valid & (~support_mask) & (cur_r >= self.config.min_range))
        if cand_idx.size == 0:
            return dyn_mask, unknown_mask

        pts_c = pts_submap[cand_idx]
        m_c = cand_idx.size
        free_votes = np.zeros(m_c, dtype=np.int16)
        hit_votes = np.zeros(m_c, dtype=np.int16)
        valid_votes = np.zeros(m_c, dtype=np.int16)
        early_free_votes = np.zeros(m_c, dtype=np.int16)
        recent_hit_votes = np.zeros(m_c, dtype=np.int16)
        seen_hit = np.zeros(m_c, dtype=bool)
        last_state = np.zeros(m_c, dtype=np.uint8)
        flip_count = np.zeros(m_c, dtype=np.int16)

        cfg = self.config
        prof = cfg.profile
        margin_const = cfg.margin_base_m + cfg.k_sigma * math.hypot(cfg.sigma_r_m, cfg.sigma_pose_m)
        min_vc = cfg.min_valid_neighbors
        exact_hit = cfg.enable_exact_pixel_hit
        use_mono = cfg.enable_temporal_monotonicity
        spread_ratio = cfg.neighbor_depth_spread_ratio

        for kf in history:
            pts_k = (pts_c - kf.t_submap_lidar) @ kf.R_lidar_submap.T
            vk, uk, rk, ok = _project_points_to_bins(pts_k, prof)
            if not np.any(ok):
                continue
            ok_idx = np.flatnonzero(ok)
            vv = vk[ok_idx]
            uu = uk[ok_idx]
            rr = rk[ok_idx]
            vc = kf.valid_count_3x3[vv, uu]
            r_min = kf.min_depth_3x3[vv, uu]
            r_max = kf.max_depth_3x3[vv, uu]
            has_obs = vc >= min_vc
            if not np.any(has_obs):
                continue
            sub = ok_idx[has_obs]
            r_s = rr[has_obs]
            r_min_s = r_min[has_obs]
            r_max_s = r_max[has_obs]
            margin = margin_const + cfg.margin_range_coeff * r_s

            cand_hit = (r_min_s <= r_s + margin) & (r_max_s >= r_s - margin)
            if exact_hit and np.any(cand_hit):
                h_loc = np.flatnonzero(cand_hit)
                hv, hu = vv[has_obs][h_loc], uu[has_obs][h_loc]
                hr, h_margin = r_s[h_loc].astype(np.float64), margin[h_loc]
                matched = np.zeros(h_loc.size, dtype=bool)
                for dy in (-1, 0, 1):
                    ny = hv + dy
                    in_y = (ny >= 0) & (ny < prof.el_bins)
                    if not np.any(in_y):
                        continue
                    for dx in (-1, 0, 1):
                        nx = hu + dx
                        if prof.full_360:
                            nx = nx % prof.az_bins
                            in_xy = in_y
                        else:
                            in_xy = in_y & (nx >= 0) & (nx < prof.az_bins)
                        ii = np.flatnonzero(in_xy & (~matched))
                        if ii.size == 0:
                            continue
                        d_val = kf.depth_map[ny[ii], nx[ii]]
                        hit_px = (d_val > 0.0) & (np.abs(d_val.astype(np.float64) - hr[ii]) <= h_margin[ii])
                        if np.any(hit_px):
                            matched[ii[hit_px]] = True
                is_hit = np.zeros(sub.size, dtype=bool)
                is_hit[h_loc[matched]] = True
            else:
                is_hit = cand_hit
            is_free = r_min_s > (r_s + margin)
            if spread_ratio > 0.0:
                stable = (r_max_s - r_min_s) <= np.maximum(0.6, spread_ratio * r_min_s)
                is_free = is_free & stable

            valid_votes[sub] += 1
            hit_votes[sub] += is_hit.astype(np.int16)
            free_votes[sub] += is_free.astype(np.int16)
            if use_mono:
                sub_f = sub[is_free]
                sub_h = sub[is_hit]
                if sub_f.size:
                    early_free_votes[sub_f] += (~seen_hit[sub_f]).astype(np.int16)
                    flip_count[sub_f] += (last_state[sub_f] == 2).astype(np.int16)
                    last_state[sub_f] = 1
                if sub_h.size:
                    if (stamp_ns - kf.stamp_ns) <= cfg.recent_hit_window_ns:
                        recent_hit_votes[sub_h] += 1
                    seen_hit[sub_h] = True
                    flip_count[sub_h] += (last_state[sub_h] == 1).astype(np.int16)
                    last_state[sub_h] = 2

        need_free = min(self._effective_min_free_votes(), len(history))
        if len(history) < 2:
            return dyn_mask, np.ones(n, dtype=bool)

        if use_mono:
            # 严格“早空晚实”：早期已有足够穿空、翻转<=1 次且全部 HIT 均在近期窗内。
            mono_ok = (
                (flip_count <= cfg.max_monotonic_flips)
                & (early_free_votes >= need_free)
                & (hit_votes == recent_hit_votes)
            )
            eff_hit = np.where(
                mono_ok,
                cfg.recent_hit_weight * recent_hit_votes,
                hit_votes.astype(np.float64),
            )
        else:
            eff_hit = hit_votes.astype(np.float64)
        total_hv = free_votes.astype(np.float64) + eff_hit
        ratio = np.where(total_hv > 0.0, free_votes / np.maximum(total_hv, 1e-9), 0.0)
        raw_dyn = (
            (free_votes >= need_free)
            & (hit_votes <= cfg.max_hit_votes)
            & (ratio >= cfg.min_free_vote_ratio)
        )
        cand_dyn = np.zeros(n, dtype=bool)
        cand_dyn[cand_idx[raw_dyn]] = True
        dyn_mask = _filter_dynamic_5x5(
            cand_dyn,
            cur_v,
            cur_u,
            cur_valid,
            prof,
            cfg.min_dynamic_neighbors_5x5,
        )
        unknown_mask[cand_idx[valid_votes == 0]] = True
        return dyn_mask, unknown_mask

    def _recover_support_below_seeds(
        self,
        dyn_mask: np.ndarray,
        pts_submap: np.ndarray,
        support_mask: np.ndarray,
        support_height: np.ndarray,
        cur_kf: SphericalKeyframe,
        cur_v: np.ndarray,
        cur_u: np.ndarray,
        cur_r: np.ndarray,
        cur_valid: np.ndarray,
    ) -> np.ndarray:
        """从高置信动态种子严格向下 BFS 吸收高出拟合地面>=4cm 的轮胎/脚底支撑点。"""
        if not np.any(dyn_mask):
            return dyn_mask
        cfg = self.config
        prof = cfg.profile
        h, w = prof.el_bins, prof.az_bins
        dmap = cur_kf.depth_map
        rep = cur_kf.pixel_rep_idx
        max_3d_sq = cfg.support_recovery_max_3d_dist_m ** 2
        max_seed_sq = cfg.support_recovery_max_seed_dist_m ** 2
        min_h = cfg.support_recovery_min_height_m
        max_xy_sq = cfg.support_recovery_max_xy_m ** 2

        seed_rep = np.full((h, w), -1, dtype=np.int32)
        seed_r = np.full((h, w), np.inf, dtype=np.float32)
        for idx in np.flatnonzero(dyn_mask & cur_valid):
            vv, uu, rr = int(cur_v[idx]), int(cur_u[idx]), float(cur_r[idx])
            if rr < seed_r[vv, uu]:
                seed_r[vv, uu] = rr
                seed_rep[vv, uu] = int(idx)

        grown = np.zeros((h, w), dtype=bool)
        seed_pos_map = np.zeros((h, w, 3), dtype=np.float64)
        q: deque[tuple[int, int, int, float, float, float]] = deque()
        # 严格按行主序入队保证 Python 与 C++17 逐像素一致。
        for v0 in range(h):
            for u0 in range(w):
                si = int(seed_rep[v0, u0])
                if si < 0:
                    continue
                grown[v0, u0] = True
                sx, sy, sz = float(pts_submap[si, 0]), float(pts_submap[si, 1]), float(pts_submap[si, 2])
                seed_pos_map[v0, u0] = (sx, sy, sz)
                q.append((v0, u0, 0, sx, sy, sz))

        while q:
            vp, up, hop, sx, sy, sz = q.popleft()
            if hop >= cfg.support_recovery_max_hops:
                continue
            rp = float(dmap[vp, up])
            pi = int(rep[vp, up])
            if rp <= 0.0 or pi < 0:
                continue
            px, py, pz = float(pts_submap[pi, 0]), float(pts_submap[pi, 1]), float(pts_submap[pi, 2])
            d_tol = cfg.support_recovery_depth_base_m + cfg.support_recovery_depth_range_coeff * rp
            # 严格仅向同排或更低仰角（vn <= vp）的支撑面像素扩展，绝不碰触非支撑点。
            for dy in (-1, 0):
                vn = vp + dy
                if vn < 0 or vn >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    un = up + dx
                    if prof.full_360:
                        un %= w
                    elif un < 0 or un >= w:
                        continue
                    if grown[vn, un]:
                        continue
                    rq = float(dmap[vn, un])
                    qi = int(rep[vn, un])
                    if rq <= 0.0 or qi < 0 or abs(rq - rp) > d_tol:
                        continue
                    if not bool(support_mask[qi]) or float(support_height[qi]) < min_h:
                        continue
                    qx, qy, qz = float(pts_submap[qi, 0]), float(pts_submap[qi, 1]), float(pts_submap[qi, 2])
                    if qz >= sz:
                        continue
                    if (qx - sx) ** 2 + (qy - sy) ** 2 > max_xy_sq:
                        continue
                    if (qx - px) ** 2 + (qy - py) ** 2 + (qz - pz) ** 2 > max_3d_sq:
                        continue
                    if (qx - sx) ** 2 + (qy - sy) ** 2 + (qz - sz) ** 2 > max_seed_sq:
                        continue
                    grown[vn, un] = True
                    seed_pos_map[vn, un] = (sx, sy, sz)
                    q.append((vn, un, hop + 1, sx, sy, sz))

        out_mask = dyn_mask.copy()
        val_idx = np.flatnonzero(cur_valid & (~out_mask) & support_mask)
        if val_idx.size == 0:
            return out_mask
        vv, uu = cur_v[val_idx], cur_u[val_idx]
        cand = val_idx[grown[vv, uu]]
        if cand.size == 0:
            return out_mask
        cv, cu = cur_v[cand], cur_u[cand]
        rd = dmap[cv, cu].astype(np.float64)
        rj = cur_r[cand].astype(np.float64)
        ok_d = np.abs(rj - rd) <= (cfg.support_recovery_depth_base_m + cfg.support_recovery_depth_range_coeff * rd)
        sp = seed_pos_map[cv, cu]
        pj = pts_submap[cand]
        ok_s = np.sum((pj - sp) ** 2, axis=1) <= max_seed_sq
        ok_sup = (
            (support_height[cand] >= min_h)
            & (pj[:, 2] < sp[:, 2])
            & ((pj[:, 0] - sp[:, 0]) ** 2 + (pj[:, 1] - sp[:, 1]) ** 2 <= max_xy_sq)
        )
        out_mask[cand[ok_d & ok_s & ok_sup]] = True
        return out_mask

    def _alloc_surface_id(self) -> int:
        while self.map_store.get_surface(self._next_surface_id) is not None:
            self._next_surface_id += 1
        sid = self._next_surface_id
        self._next_surface_id += 1
        return sid

    def _active_surfaces_for_submap(self, submap_id: str) -> list[SurfaceElement]:
        """收集当前子图全部活跃面元供向量化反向投影。"""
        return [
            surf
            for surf in self.map_store._surfaces.values()
            if surf.active and surf.submap_id == submap_id
        ]

    def _backward_surface_check(
        self,
        cur_kf: SphericalKeyframe,
        submap_id: str,
        frame_id: int,
        stamp_ns: int,
    ) -> tuple[list[int], list[int], list[int]]:
        """反向查 实->空：将活跃面元批量投影到当前深度图并执行四态逐帧演进。"""
        evicted_ids: list[int] = []
        split_ids: list[int] = []
        invalidated_visuals: list[int] = []

        surfaces = self._active_surfaces_for_submap(submap_id)
        if not surfaces:
            return evicted_ids, split_ids, invalidated_visuals

        centers = np.vstack([s.center for s in surfaces])
        normals = np.vstack([s.normal for s in surfaces])
        pts_l = (centers - cur_kf.t_submap_lidar) @ cur_kf.R_lidar_submap.T
        v, u, r_plane, in_fov = _project_points_to_bins(pts_l, self.config.profile)
        if not np.any(in_fov):
            return evicted_ids, split_ids, invalidated_visuals

        cfg = self.config
        base_sigma = math.hypot(cfg.sigma_r_m, cfg.sigma_pose_m)
        min_vc = cfg.min_valid_neighbors
        min_cos = cfg.min_incidence_cos

        dirs_w = centers - cur_kf.t_submap_lidar
        norms = np.maximum(np.linalg.norm(dirs_w, axis=1), 1e-6)
        inc_cos = np.abs(np.sum(normals * (dirs_w / norms[:, None]), axis=1))

        vc = cur_kf.valid_count_3x3[v, u]
        r_min = cur_kf.min_depth_3x3[v, u]
        r_max = cur_kf.max_depth_3x3[v, u]
        valid = in_fov & (r_plane >= cfg.min_range) & (inc_cos >= min_cos) & (vc >= min_vc)

        sigma_e = base_sigma / np.maximum(inc_cos, min_cos)
        margin = cfg.margin_base_m + cfg.margin_range_coeff * r_plane + cfg.k_sigma * sigma_e
        is_hit = valid & (r_min <= r_plane + margin) & (r_max >= r_plane - margin)
        is_free = valid & (r_min > r_plane + margin)
        is_occ = valid & (r_max < r_plane - margin) & (~is_hit)

        # 仅遍历有效命中/穿空/遮挡的面元，零开销跳过 UNKNOWN。
        active_idx = np.flatnonzero(is_hit | is_free | is_occ)
        for idx in active_idx:
            surf = surfaces[int(idx)]
            sid = surf.surface_id
            st = self._surface_states.setdefault(
                sid,
                SurfaceTemporalState(
                    hit_frames=max(0, surf.hit_count),
                    last_hit_ns=int(surf.last_hit_ns),
                    lifecycle=SurfaceLifecycleState.ACTIVE if surf.active else SurfaceLifecycleState.EVICTED,
                ),
            )
            # 强制逐帧去重：每帧对同一面元最多投 1 票。
            if st.last_eval_frame_id == frame_id:
                continue
            st.last_eval_frame_id = frame_id

            if is_hit[idx]:
                st.hit_frames += 1
                st.last_hit_ns = max(st.last_hit_ns, stamp_ns)
                st.free_streak = 0
                obs_pt = cur_kf.t_submap_lidar + (dirs_w[idx] / norms[idx]) * float(r_min[idx])
                if st.hit_centroid_sum is None:
                    st.hit_centroid_sum = obs_pt.copy()
                else:
                    st.hit_centroid_sum += obs_pt
                st.hit_centroid_frames += 1
                if st.hit_frames >= cfg.verify_hit_frames:
                    st.lifecycle = SurfaceLifecycleState.VERIFIED
                elif st.lifecycle is SurfaceLifecycleState.CANDIDATE:
                    st.lifecycle = SurfaceLifecycleState.ACTIVE
                self.map_store.record_surface_evidence(sid, stamp_ns, is_hit=True)
            elif is_occ[idx]:
                # 提前遮挡严格零反证不扣分。
                st.occluded_frames += 1
            elif is_free[idx]:
                # 即使 frozen=True 也持续记证，打破 FAST-LIVO2 死冻结。
                st.free_frames += 1
                st.free_streak += 1
                if st.first_free_ns == 0:
                    st.first_free_ns = stamp_ns
                st.last_free_ns = max(st.last_free_ns, stamp_ns)
                pass_pt = cur_kf.t_submap_lidar + (dirs_w[idx] / norms[idx]) * float(r_plane[idx])
                if st.free_centroid_sum is None:
                    st.free_centroid_sum = pass_pt.copy()
                else:
                    st.free_centroid_sum += pass_pt
                st.free_centroid_frames += 1
                self.map_store.record_surface_evidence(sid, stamp_ns, is_hit=False)

                span_ns = st.last_free_ns - st.first_free_ns
                if st.free_streak >= cfg.dispute_free_streak and st.last_free_ns > st.last_hit_ns:
                    st.lifecycle = SurfaceLifecycleState.DISPUTED

                # 混杂面元跨帧局部拆分（需满足多帧命中、多帧穿空、时间跨度与质心分离）。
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
                        new_radius = max(0.08, min(surf.radius * 0.65, max(0.08, 0.55 * sep)))
                        kept = replace(
                            surf,
                            center=hit_c,
                            radius=new_radius,
                            frozen=False,
                            active=True,
                        )
                        self.map_store._surfaces[sid] = kept
                        self.map_store._reindex_surface(kept)
                        self.map_store._dirty_updated_surfaces.add(sid)
                        dyn_sid = self._alloc_surface_id()
                        dyn_surf = replace(
                            surf,
                            surface_id=dyn_sid,
                            center=free_c,
                            radius=max(0.08, min(surf.radius * 0.5, 0.45 * sep)),
                            frozen=False,
                            visual_point_ids=(),
                            active=True,
                        )
                        self.map_store.upsert_surface(dyn_surf)
                        inv_dyn = self.map_store.retire_surface(dyn_sid)
                        invalidated_visuals.extend(inv_dyn)
                        self._surface_states[dyn_sid] = SurfaceTemporalState(
                            free_frames=st.free_frames,
                            free_streak=st.free_streak,
                            first_free_ns=st.first_free_ns,
                            last_free_ns=st.last_free_ns,
                            last_eval_frame_id=frame_id,
                            lifecycle=SurfaceLifecycleState.EVICTED,
                        )
                        st.free_centroid_sum = None
                        st.free_centroid_frames = 0
                        st.free_streak = 0
                        st.first_free_ns = 0
                        st.lifecycle = SurfaceLifecycleState.VERIFIED
                        split_ids.append(sid)
                        evicted_ids.append(dyn_sid)
                        continue

                # 完整面元清退：连续穿空 + 时间跨度 + 最新穿空晚于最新命中。
                if (
                    st.free_streak >= cfg.retire_free_streak
                    and span_ns >= cfg.retire_min_span_ns
                    and st.last_free_ns > st.last_hit_ns
                ):
                    inv = self.map_store.retire_surface(sid)
                    invalidated_visuals.extend(inv)
                    st.lifecycle = SurfaceLifecycleState.EVICTED
                    evicted_ids.append(sid)

        return evicted_ids, split_ids, invalidated_visuals

    def process_frame(
        self,
        frame: RawRayFrame,
        *,
        tracker: MidtermDynamicTracker | None = None,
    ) -> DynamicSegmentationResult:
        """执行单帧四态高分辨率球面深度图正反投影、生命周期演进与热补丁发布。"""
        T_submap_lidar = frame.T_odom_body @ frame.T_body_lidar
        pts_l = np.asarray(frame.points_lidar, dtype=np.float64)
        pts_s = _transform_pts(T_submap_lidar, pts_l)
        n_pts = pts_s.shape[0]

        support_mask, support_height = estimate_local_support_mask_with_height(pts_s, self._support_cfg)
        cur_v, cur_u, cur_r, cur_valid = _project_points_to_bins(pts_l, self.config.profile)
        cur_kf = build_spherical_keyframe(
            frame.frame_id,
            frame.stamp_ns,
            T_submap_lidar,
            pts_l,
            self.config.profile,
            min_range=self.config.min_range,
        )

        # 前向查 空->实（使用历史原始去噪深度图，避免 ~dynamic_mask 死锁）。
        dyn_mask, unknown_mask = self._forward_free_space_check(
            pts_s,
            support_mask,
            cur_v,
            cur_u,
            cur_r,
            cur_valid,
            frame.stamp_ns,
        )
        if self.config.enable_downward_support_recovery:
            dyn_mask = self._recover_support_below_seeds(
                dyn_mask,
                pts_s,
                support_mask,
                support_height,
                cur_kf,
                cur_v,
                cur_u,
                cur_r,
                cur_valid,
            )

        # 反向查 实->空（活跃面元批量投影到当前深度图）。
        evicted_ids, split_ids, invalidated_visuals = self._backward_surface_check(
            cur_kf,
            frame.submap_id,
            frame.frame_id,
            frame.stamp_ns,
        )

        point_classes = np.full(n_pts, PointDynamicClass.STATIC, dtype=object)
        if np.any(unknown_mask & (~dyn_mask)):
            point_classes[unknown_mask & (~dyn_mask)] = PointDynamicClass.UNKNOWN
        if np.any(dyn_mask):
            point_classes[dyn_mask] = PointDynamicClass.DYNAMIC_FREE_SPACE

        # 2A-2 默认冻结/只读消费：绝不允许未经验证的先验框覆写静态点。
        snapshots: tuple[DynamicTrackSnapshot, ...] = ()
        if tracker is not None and tracker.config.enabled:
            if self.config.allow_tracker_prior_override and not tracker.config.read_only:
                prior = tracker.predict_prior_mask(pts_s, frame.stamp_ns) & (~support_mask)
                dyn_mask = dyn_mask | prior
                point_classes[prior] = PointDynamicClass.DYNAMIC_OCCLUSION
            snapshots = tracker.update(
                points_submap=pts_s,
                dynamic_mask=dyn_mask,
                support_mask=support_mask,
                stamp_ns=frame.stamp_ns,
                point_time_offsets_ns=frame.point_time_offsets_ns,
            )
            self.map_store.update_dynamic_tracks(snapshots)

        # 更新滑窗关键帧（不依赖 ~dynamic_mask，阻断永久自污染死锁）。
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
        )
