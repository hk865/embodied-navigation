"""Wave 2A-1：中端双向占据动态分割、自由空间记忆与表面生命周期状态机。"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from .queries import trace_ordered_rays
from .store import MidtermSpatialMap
from .types import (
    DynamicTrackSnapshot,
    FrontendHotPatch,
    RawRayFrame,
    RayVerdict,
    SurfaceElement,
)

if TYPE_CHECKING:
    from .dynamic_tracker import MidtermDynamicTracker

# 体素整数坐标打包为单一 int64 的每轴位宽（21 位覆盖 [-2^20, 2^20) 体素）。
_AXIS_BITS = 21
_AXIS_OFFSET = 1 << (_AXIS_BITS - 1)
_AXIS_MASK = (1 << _AXIS_BITS) - 1


def _pack_voxel_keys(coords: np.ndarray) -> np.ndarray:
    """将 (N, 3) int64 体素坐标向量化打包为唯一 int64 键。"""
    shifted = coords + _AXIS_OFFSET
    valid = (
        (shifted[:, 0] >= 0)
        & (shifted[:, 0] <= _AXIS_MASK)
        & (shifted[:, 1] >= 0)
        & (shifted[:, 1] <= _AXIS_MASK)
        & (shifted[:, 2] >= 0)
        & (shifted[:, 2] <= _AXIS_MASK)
    )
    keys = np.full(coords.shape[0], -1, dtype=np.int64)
    if np.any(valid):
        s = shifted[valid]
        keys[valid] = (s[:, 0] << (2 * _AXIS_BITS)) | (s[:, 1] << _AXIS_BITS) | s[:, 2]
    return keys


def _transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """用 4x4 刚体变换矩阵批量变换 (N, 3) 点云。"""
    pts64 = np.asarray(pts, dtype=np.float64)
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return pts64 @ T[:3, :3].T + T[:3, 3]


class SurfaceLifecycleState(Enum):
    """表面元素在中端双向占据引擎中的生命周期状态。"""

    CANDIDATE = "candidate"
    ACTIVE = "active"
    VERIFIED = "verified"
    DISPUTED = "disputed"
    EVICTED = "evicted"


class PointDynamicClass(Enum):
    """单帧逐点动态分割类别标签。"""

    STATIC = "static"
    DYNAMIC_FREE_SPACE = "dynamic_free_space"
    DYNAMIC_OCCLUSION = "dynamic_occlusion"
    DYNAMIC_SURFACE_EVICTED = "dynamic_surface_evicted"
    UNKNOWN = "unknown"


@dataclass
class DynamicOccupancyConfig:
    """中端双向占据动态分割参数配置。"""

    sigma_r: float = 0.02
    sigma_pose: float = 0.015
    k_hit: float = 3.0
    k_free: float = 3.0
    free_margin: float = 0.15
    min_incidence_cos: float = 0.20
    max_range: float = 30.0
    free_voxel_size: float = 0.25
    ever_free_min_count: int = 2
    az_bins: int = 180
    el_bins: int = 32
    el_min_deg: float = -25.0
    el_max_deg: float = 25.0
    depth_jump_thresh: float = 0.45
    occlusion_neighbor_radius: int = 1
    verify_hit_count: int = 3
    dispute_free_count: int = 2
    retire_free_count: int = 4
    retire_free_ratio: float = 0.60
    post_freeze_retire_free_count: int = 3
    mixed_cell_min_hit: int = 3
    mixed_cell_min_free: int = 3
    mixed_split_min_sep_m: float = 0.12
    support_cell_size: float = 0.8
    support_max_tilt_deg: float = 35.0
    support_plane_tol_m: float = 0.08


@dataclass
class DynamicSegmentationResult:
    """单帧中端动态分割与地图演进结果汇总。"""

    frame_id: int
    stamp_ns: int
    point_classes: np.ndarray
    dynamic_mask: np.ndarray
    support_mask: np.ndarray
    evicted_surface_ids: tuple[int, ...]
    split_surface_ids: tuple[int, ...]
    invalidated_visual_ids: tuple[int, ...]
    track_snapshots: tuple[DynamicTrackSnapshot, ...]
    hot_patch: FrontendHotPatch


def estimate_local_support_with_plane_stats(
    points_submap: np.ndarray,
    config: DynamicOccupancyConfig,
    *,
    sigma_r_m: float = 0.02,
    adaptive_residual_tol: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按水平格网稳健拟合局部支撑平面，返回 (支撑面掩码, 有符号法向高度, 最小离地物体高度门限)。"""
    pts = np.asarray(points_submap, dtype=np.float64)
    n_pts = pts.shape[0]
    mask = np.zeros(n_pts, dtype=bool)
    heights = np.zeros(n_pts, dtype=np.float64)
    min_obj_h = np.full(n_pts, max(2.0 * float(sigma_r_m), 0.04), dtype=np.float64)
    if n_pts == 0:
        return mask, heights, min_obj_h

    finite = np.isfinite(pts).all(axis=1)
    if not np.any(finite):
        return mask, heights, min_obj_h

    cell_size = float(config.support_cell_size)
    max_tilt_tan = math.tan(math.radians(float(config.support_max_tilt_deg)))
    tol_cap = float(config.support_plane_tol_m)
    sub_size = cell_size / 3.0

    fin_idx = np.flatnonzero(finite)
    fp = pts[fin_idx]
    gx = np.floor(fp[:, 0] / cell_size).astype(np.int64)
    gy = np.floor(fp[:, 1] / cell_size).astype(np.int64)
    cell_keys = ((gx + _AXIS_OFFSET) << _AXIS_BITS) | (gy + _AXIS_OFFSET)
    order = np.argsort(cell_keys, kind="mergesort")
    sorted_keys = cell_keys[order]
    boundaries = np.flatnonzero(np.diff(sorted_keys)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [sorted_keys.size]))

    for s, e in zip(starts, ends):
        if e - s < 3:
            continue
        group_order = order[s:e]
        cell_pts = fp[group_order]
        if cell_pts.shape[0] < 3:
            continue

        # 按 3x3 子格提取局部最低点，兼顾大倾角斜坡覆盖与抗上方动态物体干扰。
        sx = np.floor((cell_pts[:, 0] - np.floor(cell_pts[0, 0] / cell_size) * cell_size) / sub_size).astype(np.int64)
        sy = np.floor((cell_pts[:, 1] - np.floor(cell_pts[0, 1] / cell_size) * cell_size) / sub_size).astype(np.int64)
        sx = np.clip(sx, 0, 2)
        sy = np.clip(sy, 0, 2)
        sub_id = sx * 3 + sy

        rep_list: list[np.ndarray] = []
        for sid in np.unique(sub_id):
            sub_pts = cell_pts[sub_id == sid]
            low_i = int(np.argmin(sub_pts[:, 2]))
            rep_list.append(sub_pts[low_i])

        if len(rep_list) >= 3:
            fit_pts = np.asarray(rep_list, dtype=np.float64)
        else:
            # 采样稀疏时退回低分位候选点，保证仍能拟合 3 点以上平面。
            z_order = np.argsort(cell_pts[:, 2])
            keep = max(3, min(cell_pts.shape[0], int(math.ceil(cell_pts.shape[0] * 0.4))))
            fit_pts = cell_pts[z_order[:keep]]

        # 使用最小二乘拟合 z = a*x + b*y + c，并做 2 轮内点精修以剔除悬空/离群低点。
        x0 = cell_pts[:, 0].mean()
        y0 = cell_pts[:, 1].mean()
        inliers = np.ones(fit_pts.shape[0], dtype=bool)
        plane: tuple[float, float, float] | None = None
        last_res = np.zeros(fit_pts.shape[0], dtype=np.float64)
        for _ in range(3):
            cur = fit_pts[inliers]
            if cur.shape[0] < 3:
                break
            A = np.column_stack((cur[:, 0] - x0, cur[:, 1] - y0, np.ones(cur.shape[0])))
            try:
                coeff, _, rank, _ = np.linalg.lstsq(A, cur[:, 2], rcond=None)
            except np.linalg.LinAlgError:
                break
            if rank < 3:
                # 退化共线时回退为水平面估计。
                a_f, b_f, c_f = 0.0, 0.0, float(np.median(cur[:, 2]))
            else:
                a_f, b_f, c_f = float(coeff[0]), float(coeff[1]), float(coeff[2])
            plane = (a_f, b_f, c_f)
            norm_scale = math.sqrt(a_f * a_f + b_f * b_f + 1.0)
            last_res = np.abs((fit_pts[:, 0] - x0) * a_f + (fit_pts[:, 1] - y0) * b_f + c_f - fit_pts[:, 2]) / norm_scale
            new_inliers = last_res <= max(tol_cap * 1.5, 0.12)
            if np.array_equal(new_inliers, inliers) or int(new_inliers.sum()) < 3:
                break
            inliers = new_inliers

        if plane is None:
            continue
        a_f, b_f, c_f = plane
        if math.hypot(a_f, b_f) > max_tilt_tan:
            continue
        inlier_res = last_res[inliers] if np.any(inliers) else last_res
        sigma_plane = float(np.sqrt(np.mean(inlier_res * inlier_res))) if inlier_res.size else float(sigma_r_m)
        if adaptive_residual_tol:
            tol_c = min(tol_cap, max(0.05, 3.0 * float(sigma_r_m), 2.5 * sigma_plane))
        else:
            tol_c = tol_cap
        h_gate_c = max(2.0 * float(sigma_r_m), 2.0 * sigma_plane)

        norm_scale = math.sqrt(a_f * a_f + b_f * b_f + 1.0)
        signed_height = (
            cell_pts[:, 2] - ((cell_pts[:, 0] - x0) * a_f + (cell_pts[:, 1] - y0) * b_f + c_f)
        ) / norm_scale
        ortho_dist = np.abs(signed_height)
        support_in_cell = ortho_dist <= tol_c
        if int(support_in_cell.sum()) >= 3:
            g_idx = fin_idx[group_order[support_in_cell]]
            mask[g_idx] = True
            heights[g_idx] = signed_height[support_in_cell]
            min_obj_h[g_idx] = h_gate_c

    return mask, heights, min_obj_h


def estimate_local_support_mask_with_height(
    points_submap: np.ndarray,
    config: DynamicOccupancyConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """按水平格网稳健拟合局部支撑平面，并返回 (支撑面掩码, 相对拟合平面的有符号法向高度)。"""
    mask, heights, _ = estimate_local_support_with_plane_stats(
        points_submap, config, adaptive_residual_tol=False,
    )
    return mask, heights


def estimate_local_support_mask(
    points_submap: np.ndarray,
    config: DynamicOccupancyConfig,
) -> np.ndarray:
    """按水平格网稳健拟合局部支撑平面（覆盖斜坡/楼梯，不假设 z==0）。"""
    mask, _ = estimate_local_support_mask_with_height(points_submap, config)
    return mask


class FreeSpaceGrid:
    """基于安全自由段的 ever-free 体素记忆网格（按帧去重计数）。"""

    def __init__(self, voxel_size: float = 0.25, ever_free_min_count: int = 2) -> None:
        if voxel_size <= 0.0 or not np.isfinite(voxel_size):
            raise ValueError("free_voxel_size 必须为有限正数")
        if ever_free_min_count < 1:
            raise ValueError("ever_free_min_count 必须 >= 1")
        self.voxel_size = float(voxel_size)
        self.ever_free_min_count = int(ever_free_min_count)
        self._counts: dict[int, int] = {}
        self._occ_counts: dict[int, int] = {}
        self._ever_free_set: set[int] = set()
        self._ever_free_sorted: np.ndarray = np.empty(0, dtype=np.int64)
        self._dirty: bool = False

    def _keys_for_points(self, points: np.ndarray) -> np.ndarray:
        coords = np.floor(points / self.voxel_size).astype(np.int64)
        return _pack_voxel_keys(coords)

    def _sync_sorted(self) -> None:
        if self._dirty:
            if self._ever_free_set:
                self._ever_free_sorted = np.sort(np.fromiter(self._ever_free_set, dtype=np.int64, count=len(self._ever_free_set)))
            else:
                self._ever_free_sorted = np.empty(0, dtype=np.int64)
            self._dirty = False

    def update(
        self,
        origins_submap: np.ndarray,
        endpoints_submap: np.ndarray,
        safe_free_ends: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> int:
        """沿安全自由段向体素累加观测帧计数，严格排除射线自身终点体素防自污染。"""
        pts = np.asarray(endpoints_submap, dtype=np.float64)
        origs = np.asarray(origins_submap, dtype=np.float64)
        sfe = np.asarray(safe_free_ends, dtype=np.float64)
        if pts.shape[0] == 0:
            return 0
        if origs.shape == (3,):
            origs = np.broadcast_to(origs, pts.shape)
        if valid_mask is not None:
            keep = np.asarray(valid_mask, dtype=bool)
        else:
            keep = np.ones(pts.shape[0], dtype=bool)

        vecs = pts - origs
        ranges = np.linalg.norm(vecs, axis=1)
        # 至少保留半个体素以上的安全自由段才进行采样。
        step = max(0.75 * self.voxel_size, 0.05)
        keep &= np.isfinite(pts).all(axis=1) & np.isfinite(origs).all(axis=1) & (ranges > 1e-6) & (sfe >= step)
        if not np.any(keep):
            return 0

        o_k = origs[keep]
        p_k = pts[keep]
        r_k = ranges[keep]
        d_k = (p_k - o_k) / r_k[:, None]
        # 额外退回半个体素以确保采样不触碰终点表面体素。
        end_k = np.minimum(sfe[keep], np.maximum(0.0, r_k - self.voxel_size))
        ep_keys = self._keys_for_points(p_k)

        # 当前帧所有有效静态终点所在体素视为本帧被占据，严禁被相邻掠射射线误标为 free。
        occ_base = np.isfinite(pts).all(axis=1)
        if valid_mask is not None:
            occ_base &= np.asarray(valid_mask, dtype=bool)
        occ_keys = np.unique(self._keys_for_points(pts[occ_base])) if np.any(occ_base) else np.empty(0, dtype=np.int64)
        occ_keys = occ_keys[occ_keys >= 0]

        frame_chunks: list[np.ndarray] = []
        max_end = float(end_k.max())
        n_steps = int(math.floor(max_end / step))
        # 按步进切片向量化生成全部安全自由段采样体素键，并剔除终点自身及当帧静态占据体素键。
        t_vals = np.arange(0, n_steps + 1, dtype=np.float64) * step
        # 分块处理避免极端大点云瞬时分配过高内存。
        chunk_rays = 4096
        for start in range(0, o_k.shape[0], chunk_rays):
            sl = slice(start, start + chunk_rays)
            oc = o_k[sl]
            dc = d_k[sl]
            ec = end_k[sl]
            epc = ep_keys[sl]
            t_local_max = float(ec.max())
            t_use = t_vals[t_vals <= t_local_max]
            if t_use.size == 0:
                continue
            active = t_use[None, :] <= ec[:, None]
            ray_idx, step_idx = np.nonzero(active)
            if ray_idx.size == 0:
                continue
            sampled = oc[ray_idx] + dc[ray_idx] * t_use[step_idx, None]
            keys = self._keys_for_points(sampled)
            good = (keys >= 0) & (keys != epc[ray_idx])
            if np.any(good):
                uk = np.unique(keys[good])
                if occ_keys.size > 0:
                    pos = np.searchsorted(occ_keys, uk)
                    is_occ = (pos < occ_keys.size) & (
                        occ_keys[np.minimum(pos, occ_keys.size - 1)] == uk
                    )
                    uk = uk[~is_occ]
                if uk.size > 0:
                    frame_chunks.append(uk)

        if not frame_chunks:
            # 即使没有新自由段，也需记录当前帧静态占据计数以防后续掠射误标。
            if occ_keys.size > 0:
                for key_val in occ_keys.tolist():
                    self._occ_counts[key_val] = self._occ_counts.get(key_val, 0) + 1
                    if key_val in self._ever_free_set and self._counts.get(key_val, 0) <= self._occ_counts[key_val]:
                        self._ever_free_set.discard(key_val)
                        self._dirty = True
            return 0
        unique_keys = np.unique(np.concatenate(frame_chunks))
        newly_free = 0
        for key_val in occ_keys.tolist():
            self._occ_counts[key_val] = self._occ_counts.get(key_val, 0) + 1
            if key_val in self._ever_free_set and self._counts.get(key_val, 0) <= self._occ_counts[key_val]:
                self._ever_free_set.discard(key_val)
                self._dirty = True
        for key_val in unique_keys.tolist():
            cnt = self._counts.get(key_val, 0) + 1
            self._counts[key_val] = cnt
            occ_cnt = self._occ_counts.get(key_val, 0)
            if cnt >= self.ever_free_min_count and cnt > occ_cnt and key_val not in self._ever_free_set:
                self._ever_free_set.add(key_val)
                self._dirty = True
                newly_free += 1
        return newly_free

    def is_ever_free(self, points_submap: np.ndarray) -> np.ndarray:
        """批量查询点是否落入已确认的 ever-free 自由体素。"""
        pts = np.asarray(points_submap, dtype=np.float64)
        out = np.zeros(pts.shape[0], dtype=bool)
        if pts.shape[0] == 0:
            return out
        self._sync_sorted()
        if self._ever_free_sorted.size == 0:
            return out
        finite = np.isfinite(pts).all(axis=1)
        if not np.any(finite):
            return out
        keys = self._keys_for_points(pts[finite])
        valid = keys >= 0
        if not np.any(valid):
            return out
        vk = keys[valid]
        idx = np.searchsorted(self._ever_free_sorted, vk)
        hit = (idx < self._ever_free_sorted.size) & (
            self._ever_free_sorted[np.minimum(idx, self._ever_free_sorted.size - 1)] == vk
        )
        res_fin = np.zeros(int(finite.sum()), dtype=bool)
        res_fin[valid] = hit
        out[finite] = res_fin
        return out


class RangeImageOcclusionDetector:
    """基于上一帧子图点云球面距离图重投影的迎面遮挡检测器（M-Detector Case-1 思路）。"""

    def __init__(self, config: DynamicOccupancyConfig) -> None:
        self.config = config
        self._prev_points_submap: np.ndarray = np.zeros((0, 3), dtype=np.float64)

    def _project(self, points_lidar: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """将雷达系点云投影为 (az_idx, el_idx, ranges, valid_mask)。"""
        pts = np.asarray(points_lidar, dtype=np.float64)
        n = pts.shape[0]
        if n == 0:
            empty_i = np.zeros(0, dtype=np.int64)
            empty_f = np.zeros(0, dtype=np.float64)
            empty_b = np.zeros(0, dtype=bool)
            return empty_i, empty_i, empty_f, empty_b

        finite = np.isfinite(pts).all(axis=1)
        ranges = np.zeros(n, dtype=np.float64)
        ranges[finite] = np.linalg.norm(pts[finite], axis=1)
        valid = finite & (ranges > 1e-3) & (ranges <= self.config.max_range)

        az_idx = np.zeros(n, dtype=np.int64)
        el_idx = np.zeros(n, dtype=np.int64)
        if np.any(valid):
            vp = pts[valid]
            vr = ranges[valid]
            el_deg = np.degrees(np.arcsin(np.clip(vp[:, 2] / vr, -1.0, 1.0)))
            in_fov = (el_deg >= self.config.el_min_deg) & (el_deg <= self.config.el_max_deg)

            valid_indices = np.flatnonzero(valid)
            valid[valid_indices[~in_fov]] = False

            vp_in = vp[in_fov]
            vr_in = vr[in_fov]
            az_in = np.arctan2(vp_in[:, 1], vp_in[:, 0])
            el_in = np.degrees(np.arcsin(np.clip(vp_in[:, 2] / vr_in, -1.0, 1.0)))

            az_bins = int(self.config.az_bins)
            el_bins = int(self.config.el_bins)
            ai = np.floor((az_in + math.pi) / (2.0 * math.pi) * az_bins).astype(np.int64) % az_bins
            ei = np.floor(
                (el_in - self.config.el_min_deg)
                / (self.config.el_max_deg - self.config.el_min_deg)
                * el_bins
            ).astype(np.int64)
            ei = np.clip(ei, 0, el_bins - 1)
            az_idx[valid] = ai
            el_idx[valid] = ei
        return az_idx, el_idx, ranges, valid

    def detect(
        self,
        points_submap: np.ndarray,
        T_submap_lidar: np.ndarray,
        *,
        valid_mask: np.ndarray | None = None,
        support_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """检测当前帧中比上一帧同/邻近像素明显更近的迎面遮挡动态候选点。"""
        pts = np.asarray(points_submap, dtype=np.float64)
        out = np.zeros(pts.shape[0], dtype=bool)
        if pts.shape[0] == 0 or self._prev_points_submap.shape[0] == 0:
            return out

        T_lidar_submap = np.linalg.inv(T_submap_lidar)
        prev_lidar = _transform_points(T_lidar_submap, self._prev_points_submap)
        curr_lidar = _transform_points(T_lidar_submap, pts)

        p_az, p_el, p_r, p_valid = self._project(prev_lidar)
        if not np.any(p_valid):
            return out

        az_bins = int(self.config.az_bins)
        el_bins = int(self.config.el_bins)
        prev_img = np.full((el_bins, az_bins), np.inf, dtype=np.float64)
        np.minimum.at(prev_img, (p_el[p_valid], p_az[p_valid]), p_r[p_valid])

        # 对上一帧距离图做邻域最小值膨胀（方位角环绕），抑制静态物体边缘与线号量化伪影。
        radius = max(0, int(self.config.occlusion_neighbor_radius))
        if radius > 0:
            min_prev = prev_img.copy()
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if dx == 0 and dy == 0:
                        continue
                    shifted = np.roll(prev_img, shift=dx, axis=1)
                    if dy > 0:
                        padded = np.full_like(shifted, np.inf)
                        padded[dy:, :] = shifted[:-dy, :]
                        shifted = padded
                    elif dy < 0:
                        padded = np.full_like(shifted, np.inf)
                        padded[:dy, :] = shifted[-dy:, :]
                        shifted = padded
                    np.minimum(min_prev, shifted, out=min_prev)
        else:
            min_prev = prev_img

        c_az, c_el, c_r, c_valid = self._project(curr_lidar)
        cand = c_valid
        if valid_mask is not None:
            cand &= np.asarray(valid_mask, dtype=bool)
        if support_mask is not None:
            cand &= ~np.asarray(support_mask, dtype=bool)
        if not np.any(cand):
            return out

        prev_depth = min_prev[c_el[cand], c_az[cand]]
        occluded = np.isfinite(prev_depth) & ((prev_depth - c_r[cand]) > float(self.config.depth_jump_thresh))
        out[cand] = occluded
        return out

    def update(self, points_submap: np.ndarray, valid_mask: np.ndarray | None = None) -> None:
        """缓存本帧有效子图系点云作为下一帧距离图重投影参考。"""
        pts = np.asarray(points_submap, dtype=np.float64)
        if pts.shape[0] == 0:
            self._prev_points_submap = np.zeros((0, 3), dtype=np.float64)
            return
        keep = np.isfinite(pts).all(axis=1)
        if valid_mask is not None:
            keep &= np.asarray(valid_mask, dtype=bool)
        self._prev_points_submap = pts[keep].copy()


def retire_split_surface(
    map_store: MidtermSpatialMap,
    parent: SurfaceElement,
    kept: SurfaceElement,
    removed: SurfaceElement,
    *,
    confirm_free: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[int, ...]:
    """按子面支撑域重绑视觉点，仅清退有独占穿空证据的点。"""
    map_store.upsert_surface(removed)
    refs = [
        ref for vid in parent.visual_point_ids
        if (ref := map_store.get_visual_patch(vid)) is not None
        and ref.valid and ref.surface_id == parent.surface_id
    ]
    if refs:
        positions = np.stack([ref.local_pos for ref in refs])
        # 重叠区与两个子面都未覆盖的点缺乏充分证据，随保留面迁移。
        moving = (
            (np.linalg.norm(positions - removed.center, axis=1) <= removed.radius)
            & (np.linalg.norm(positions - kept.center, axis=1) > kept.radius)
        )
        if confirm_free is not None and np.any(moving):
            moving[moving] = confirm_free(positions[moving])
        for ref, is_moving in zip(refs, moving):
            target = removed if is_moving else kept
            if target.surface_id != ref.surface_id:
                map_store.bind_visual_patch(replace(ref, surface_id=target.surface_id))
    return map_store.retire_surface(removed.surface_id)


class MidtermDynamicOccupancyEngine:
    """中端双向占据动态分割引擎：维护表面生命周期、矛盾区拆分与双缓冲输出。"""

    def __init__(
        self,
        map_store: MidtermSpatialMap,
        config: DynamicOccupancyConfig | None = None,
    ) -> None:
        self.map_store = map_store
        self.config = config if config is not None else DynamicOccupancyConfig()
        self.free_grid = FreeSpaceGrid(
            voxel_size=self.config.free_voxel_size,
            ever_free_min_count=self.config.ever_free_min_count,
        )
        self.occlusion_detector = RangeImageOcclusionDetector(self.config)
        self._states: dict[int, SurfaceLifecycleState] = {}
        point_history = partial(deque, maxlen=64)
        self._hit_points: dict[int, deque[np.ndarray]] = defaultdict(point_history)
        self._free_points: dict[int, deque[np.ndarray]] = defaultdict(point_history)
        self._post_freeze_free_count: dict[int, int] = {}
        self._post_freeze_last_hit_ns: dict[int, int] = {}
        self._next_surface_id: int = 100000

    def get_surface_state(self, surface_id: int) -> SurfaceLifecycleState | None:
        """查询指定表面的当前生命周期状态。"""
        return self._states.get(int(surface_id))

    def _allocate_surface_id(self) -> int:
        while self.map_store.get_surface(self._next_surface_id) is not None:
            self._next_surface_id += 1
        sid = self._next_surface_id
        self._next_surface_id += 1
        return sid

    def _ensure_state(self, surf: SurfaceElement) -> SurfaceLifecycleState:
        sid = surf.surface_id
        if sid not in self._states:
            if not surf.active:
                self._states[sid] = SurfaceLifecycleState.EVICTED
            elif surf.frozen or surf.hit_count >= self.config.verify_hit_count:
                self._states[sid] = SurfaceLifecycleState.VERIFIED
            elif surf.hit_count >= 1:
                self._states[sid] = SurfaceLifecycleState.ACTIVE
            else:
                self._states[sid] = SurfaceLifecycleState.CANDIDATE
        return self._states[sid]

    def _try_split_mixed_surface(
        self,
        surf: SurfaceElement,
        stamp_ns: int,
    ) -> tuple[int, int, tuple[int, ...], np.ndarray, float] | None:
        """对同时存在强命中与局域穿空的矛盾表面执行静态/动态子面局部拆分。"""
        hits = self._hit_points.get(surf.surface_id)
        frees = self._free_points.get(surf.surface_id)
        if not hits or not frees:
            return None
        if len(hits) < self.config.mixed_cell_min_hit or len(frees) < self.config.mixed_cell_min_free:
            return None

        hit_arr = np.asarray(hits, dtype=np.float64)
        free_arr = np.asarray(frees, dtype=np.float64)
        hit_center = hit_arr.mean(axis=0)
        free_center = free_arr.mean(axis=0)
        sep = float(np.linalg.norm(hit_center - free_center))
        if sep < self.config.mixed_split_min_sep_m:
            return None

        hit_spread = float(np.max(np.linalg.norm(hit_arr - hit_center, axis=1)))
        free_spread = float(np.max(np.linalg.norm(free_arr - free_center, axis=1)))
        # 收紧静态与动态子面半径，避免拆分后仍互相覆盖导致鬼影残留。
        static_radius = max(0.08, min(surf.radius, max(hit_spread + 0.03, 0.5 * sep - 0.02)))
        dyn_radius = max(0.08, min(surf.radius, max(free_spread + 0.03, 0.5 * sep - 0.02)))

        dyn_sid = self._allocate_surface_id()
        dyn_surface = SurfaceElement(
            surface_id=dyn_sid,
            submap_id=surf.submap_id,
            center=free_center,
            normal=surf.normal,
            radius=dyn_radius,
            covariance=surf.covariance,
            point_count=max(1, len(frees)),
            frozen=False,
            first_hit_ns=surf.first_hit_ns,
            last_hit_ns=surf.last_hit_ns,
            last_free_ns=stamp_ns,
            hit_count=0,
            free_count=len(frees),
            source_frames=surf.source_frames,
            active=True,
        )
        if surf.frozen:
            # 冻结面禁止原地改几何，因此新建静态子面并清退原混合表面。
            static_sid = self._allocate_surface_id()
            static_surface = SurfaceElement(
                surface_id=static_sid,
                submap_id=surf.submap_id,
                center=hit_center,
                normal=surf.normal,
                radius=static_radius,
                covariance=surf.covariance,
                point_count=max(1, len(hits)),
                frozen=False,
                first_hit_ns=surf.first_hit_ns,
                last_hit_ns=stamp_ns,
                last_free_ns=0,
                hit_count=len(hits),
                free_count=0,
                source_frames=surf.source_frames,
                active=True,
            )
        else:
            static_sid = surf.surface_id
            static_surface = replace(
                surf,
                center=hit_center,
                radius=static_radius,
                point_count=max(1, len(hits)),
                last_hit_ns=max(surf.last_hit_ns, stamp_ns),
                hit_count=max(surf.hit_count, len(hits)),
                free_count=0,
                active=True,
            )

        self.map_store.upsert_surface(static_surface)
        invalidated = retire_split_surface(self.map_store, surf, static_surface, dyn_surface)
        self._states[dyn_sid] = SurfaceLifecycleState.EVICTED
        self._states[static_sid] = (
            SurfaceLifecycleState.VERIFIED
            if static_surface.hit_count >= self.config.verify_hit_count
            else SurfaceLifecycleState.ACTIVE
        )
        if surf.frozen:
            # 旧面必须在迁移完成后清退，避免把静态图块一并失效。
            self.map_store.retire_surface(surf.surface_id)
            self._states[surf.surface_id] = SurfaceLifecycleState.EVICTED
            self._hit_points[static_sid] = self._hit_points.pop(surf.surface_id)
            self._free_points.pop(surf.surface_id, None)
            self._post_freeze_free_count.pop(surf.surface_id, None)
            self._post_freeze_last_hit_ns.pop(surf.surface_id, None)
        else:
            self._free_points[surf.surface_id].clear()
        return static_sid, dyn_sid, invalidated, free_center, dyn_radius

    def process_frame(
        self,
        frame: RawRayFrame,
        *,
        tracker: MidtermDynamicTracker | None = None,
    ) -> DynamicSegmentationResult:
        """执行单帧双向占据动态分割、表面演进、可选 Track 更新与热补丁发布。"""
        cfg = self.config
        if frame.submap_id not in self.map_store._submaps:
            self.map_store.register_submap(frame.submap_id)

        T_submap_lidar = frame.T_odom_body @ frame.T_body_lidar
        points_submap = _transform_points(T_submap_lidar, frame.points_lidar)
        n_pts = points_submap.shape[0]
        if frame.ray_origins_lidar.shape == (3,):
            origin_single = _transform_points(T_submap_lidar, frame.ray_origins_lidar[None, :])[0]
            origins_submap = np.broadcast_to(origin_single, (n_pts, 3))
        else:
            origins_submap = _transform_points(T_submap_lidar, frame.ray_origins_lidar)

        vecs = points_submap - origins_submap
        ranges = np.full(n_pts, np.nan, dtype=np.float64)
        finite_pts = np.isfinite(points_submap).all(axis=1) & np.isfinite(origins_submap).all(axis=1)
        if np.any(finite_pts):
            ranges[finite_pts] = np.linalg.norm(vecs[finite_pts], axis=1)
        valid_mask = finite_pts & (ranges > 0.0) & (ranges <= cfg.max_range)

        # 2. 估计局部支撑面（斜坡/地面/楼梯），不写死 z==0。
        support_mask = estimate_local_support_mask(points_submap, cfg) & valid_mask

        # 3. 过滤前执行有序射线遍历（无活跃表面时走向量化 safe_free_end 等价路径）。
        base_sigma = math.hypot(cfg.sigma_r, cfg.sigma_pose)
        safe_free_ends = np.zeros(n_pts, dtype=np.float64)
        safe_free_ends[valid_mask] = np.maximum(
            0.0, ranges[valid_mask] - (cfg.k_free * base_sigma + cfg.free_margin)
        )

        free_ray_mask = valid_mask.copy()
        free_endpoints = points_submap
        touched_surface_ids: set[int] = set()
        hit_stable_mask = np.zeros(n_pts, dtype=bool)
        if n_pts > 0 and self.map_store._cells:
            dirs = np.zeros((n_pts, 3), dtype=np.float64)
            dirs[:, 0] = 1.0
            valid_dir = finite_pts & (ranges > 1e-6)
            dirs[valid_dir] = vecs[valid_dir] / ranges[valid_dir, None]
            # 对无效射线传 NaN 距离，保证 trace_ordered_rays 输出 UNKNOWN 且零投票。
            trace_ranges = np.where(valid_mask, ranges, np.nan)
            outcomes = trace_ordered_rays(
                self.map_store,
                origins_submap,
                dirs,
                trace_ranges,
                submap_id=frame.submap_id,
                sigma_r=cfg.sigma_r,
                sigma_pose=cfg.sigma_pose,
                k_hit=cfg.k_hit,
                k_free=cfg.k_free,
                free_margin=cfg.free_margin,
                min_incidence_cos=cfg.min_incidence_cos,
                max_range=cfg.max_range,
            )
            # 4. 对 HIT/FREE 记证（冻结面仍记 FREE），UNKNOWN/OCCLUDED 严格零投票。
            for out in outcomes:
                r_idx = out.ray_index
                safe_free_ends[r_idx] = out.safe_free_end
                if out.optical_depth is not None:
                    # 粗体素里仅缩短采样距离仍可能穿空首交所在格。保留近面终点供栅格排除。
                    if free_endpoints is points_submap:
                        free_endpoints = points_submap.copy()
                    free_endpoints[r_idx] = origins_submap[r_idx] + dirs[r_idx] * out.optical_depth
                if out.beyond_optical_boundary:
                    # 原点到边界前仍可记空，后层端点不进入运动分类或下一帧遮挡参考。
                    valid_mask[r_idx] = False
                    support_mask[r_idx] = False
                o = origins_submap[r_idx]
                d = dirs[r_idx]
                for v in out.verdicts:
                    if v.verdict is RayVerdict.UNKNOWN or v.verdict is RayVerdict.OCCLUDED:
                        continue
                    surf = self.map_store.get_surface(v.surface_id)
                    # 体素索引共享，但本帧射线只在所属子图的局部坐标系下成立。
                    if surf is None or not surf.active or surf.submap_id != frame.submap_id:
                        continue
                    self._ensure_state(surf)
                    touched_surface_ids.add(v.surface_id)
                    inter_pt = o + v.depth * d
                    if v.verdict is RayVerdict.HIT:
                        self.map_store.record_surface_evidence(v.surface_id, frame.stamp_ns, is_hit=True)
                        self._hit_points[v.surface_id].append(inter_pt)
                        if surf.frozen:
                            self._post_freeze_last_hit_ns[v.surface_id] = max(
                                self._post_freeze_last_hit_ns.get(v.surface_id, 0),
                                frame.stamp_ns,
                            )
                        state = self._states.get(v.surface_id)
                        if state in (SurfaceLifecycleState.ACTIVE, SurfaceLifecycleState.VERIFIED):
                            hit_stable_mask[r_idx] = True
                    elif v.verdict is RayVerdict.FREE:
                        self.map_store.record_surface_evidence(v.surface_id, frame.stamp_ns, is_hit=False)
                        self._free_points[v.surface_id].append(inter_pt)
                        if surf.frozen:
                            self._post_freeze_free_count[v.surface_id] = (
                                self._post_freeze_free_count.get(v.surface_id, 0) + 1
                            )

        # 5. 表面生命周期演进与矛盾区局部细分。
        evicted_surface_ids: list[int] = []
        split_surface_ids: list[int] = []
        invalidated_visual_ids: list[int] = []
        evicted_regions: list[tuple[np.ndarray, float]] = []

        for sid in sorted(touched_surface_ids):
            surf = self.map_store.get_surface(sid)
            if surf is None or not surf.active:
                continue

            split_res = self._try_split_mixed_surface(surf, frame.stamp_ns)
            if split_res is not None:
                static_sid, dyn_sid, inv, free_center, dyn_radius = split_res
                split_surface_ids.append(static_sid)
                evicted_surface_ids.append(dyn_sid)
                invalidated_visual_ids.extend(inv)
                evicted_regions.append((free_center, dyn_radius))
                continue

            total = surf.hit_count + surf.free_count
            free_ratio = (surf.free_count / total) if total > 0 else 0.0
            retire_normal = (
                surf.free_count >= cfg.retire_free_count
                and free_ratio >= cfg.retire_free_ratio
            )
            retire_frozen = (
                surf.frozen
                and self._post_freeze_free_count.get(sid, 0) >= cfg.post_freeze_retire_free_count
                and self._post_freeze_last_hit_ns.get(sid, 0) < surf.last_free_ns
            )
            if retire_normal or retire_frozen:
                inv = self.map_store.retire_surface(sid)
                self._states[sid] = SurfaceLifecycleState.EVICTED
                evicted_surface_ids.append(sid)
                invalidated_visual_ids.extend(inv)
                evicted_regions.append((surf.center, surf.radius))
            elif surf.free_count >= cfg.dispute_free_count and surf.last_free_ns >= surf.last_hit_ns:
                self._states[sid] = SurfaceLifecycleState.DISPUTED
            elif surf.hit_count >= cfg.verify_hit_count:
                self._states[sid] = SurfaceLifecycleState.VERIFIED
            elif surf.hit_count >= 1:
                self._states[sid] = SurfaceLifecycleState.ACTIVE

        # 6. 逐点动态分类：已清退面残影 + ever-free + 距离图迎面遮挡 + 可选 Track 先验。
        point_classes = np.full(n_pts, PointDynamicClass.UNKNOWN, dtype=object)
        point_classes[valid_mask] = PointDynamicClass.STATIC

        ever_free_mask = (
            self.free_grid.is_ever_free(points_submap)
            & valid_mask
            & (~support_mask)
            & (~hit_stable_mask)
        )
        occ_mask = (
            self.occlusion_detector.detect(
                points_submap,
                T_submap_lidar,
                valid_mask=valid_mask,
                support_mask=support_mask,
            )
            & (~hit_stable_mask)
        )

        evicted_pt_mask = np.zeros(n_pts, dtype=bool)
        if evicted_regions and np.any(valid_mask):
            vp = points_submap[valid_mask]
            hit_ev = np.zeros(vp.shape[0], dtype=bool)
            for center, radius in evicted_regions:
                hit_ev |= np.linalg.norm(vp - center, axis=1) <= (radius + 0.15)
            evicted_pt_mask[valid_mask] = hit_ev
            evicted_pt_mask &= ~support_mask

        prior_mask = np.zeros(n_pts, dtype=bool)
        if tracker is not None and tracker.config.enabled:
            prior_mask = (
                tracker.predict_prior_mask(points_submap, frame.stamp_ns)
                & valid_mask
                & (~support_mask)
                & (~hit_stable_mask)
            )

        # 按证据确定性从弱到强写入，确保支撑面绝不被误标为动态。
        point_classes[occ_mask | prior_mask] = PointDynamicClass.DYNAMIC_OCCLUSION
        point_classes[ever_free_mask] = PointDynamicClass.DYNAMIC_FREE_SPACE
        point_classes[evicted_pt_mask] = PointDynamicClass.DYNAMIC_SURFACE_EVICTED
        point_classes[support_mask] = PointDynamicClass.STATIC

        base_dynamic_mask = valid_mask & (evicted_pt_mask | ever_free_mask | occ_mask) & (~support_mask)
        dynamic_mask = base_dynamic_mask | (prior_mask & valid_mask & (~support_mask))

        # 7. 可选 Wave 2A-2 动态目标跟踪（仅接收观测动态掩码，严防先验框回馈自身导致膨胀失控）。
        track_snapshots: tuple[DynamicTrackSnapshot, ...] = ()
        if tracker is not None and tracker.config.enabled:
            track_snapshots = tracker.update(
                points_submap,
                base_dynamic_mask,
                support_mask,
                frame.stamp_ns,
                point_time_offsets_ns=frame.beam_offsets_ns,
            )
            self.map_store.update_dynamic_tracks(track_snapshots)

        # 8. 判定完成后更新 free_grid（跳过本帧判为动态的射线）与上一帧距离图参考。
        self.free_grid.update(
            origins_submap,
            free_endpoints,
            safe_free_ends,
            valid_mask=free_ray_mask & (~dynamic_mask),
        )
        self.occlusion_detector.update(points_submap, valid_mask=valid_mask)
        hot_patch = self.map_store.publish_pending_hot_patch(frame.submap_id)

        return DynamicSegmentationResult(
            frame_id=frame.frame_id,
            stamp_ns=frame.stamp_ns,
            point_classes=point_classes,
            dynamic_mask=dynamic_mask,
            support_mask=support_mask,
            evicted_surface_ids=tuple(evicted_surface_ids),
            split_surface_ids=tuple(split_surface_ids),
            invalidated_visual_ids=tuple(dict.fromkeys(invalidated_visual_ids)),
            track_snapshots=track_snapshots,
            hot_patch=hot_patch,
        )
