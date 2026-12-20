"""Wave 2A Step 3A：中端充分观测稀疏 VoidGrid（欧拉空域记忆，不污染原生 VoxelOctoTree）。

严格遵循充分观测、邻域支持、时序三态（曾经为空 / 最近为空 / 当前为空）与空间/内存硬上限：
1. 使用球面深度图 3x3 保守最小深度推进空域射线，天然避免单束穿过缝隙误判空域；
2. 仅在 >=3 个独立帧、跨度 >=0.30 s、零历史静态命中且 6-邻域充分支持时确认空域；
3. 连续命中超过停车预算或超过空域时效上限后自动退出“当前空域”，防止停车物体被永久判动。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

_AXIS_BITS = 21
_AXIS_OFFSET = 1 << (_AXIS_BITS - 1)
_AXIS_MASK = (1 << _AXIS_BITS) - 1
_NEIGHBORS_6 = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)


def _pack_voxel_keys(coords: np.ndarray) -> np.ndarray:
    """将 (N, 3) 整数体素坐标打包为唯一 int64 键（21 位/轴）。"""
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


def _unpack_voxel_key(key: int) -> tuple[int, int, int]:
    """将打包的 int64 键解码回 (vx, vy, vz) 整数坐标。"""
    vx = ((key >> (2 * _AXIS_BITS)) & _AXIS_MASK) - _AXIS_OFFSET
    vy = ((key >> _AXIS_BITS) & _AXIS_MASK) - _AXIS_OFFSET
    vz = (key & _AXIS_MASK) - _AXIS_OFFSET
    return int(vx), int(vy), int(vz)


def _pack_single(vx: int, vy: int, vz: int) -> int:
    sx, sy, sz = vx + _AXIS_OFFSET, vy + _AXIS_OFFSET, vz + _AXIS_OFFSET
    if sx < 0 or sx > _AXIS_MASK or sy < 0 or sy > _AXIS_MASK or sz < 0 or sz > _AXIS_MASK:
        return -1
    return (sx << (2 * _AXIS_BITS)) | (sy << _AXIS_BITS) | sz


@dataclass(frozen=True)
class VoidGridConfig:
    """中端稀疏 VoidGrid 配置（含充分观测与空间/时间/内存四重护栏）。"""

    voxel_size_m: float = 0.25
    max_voxels: int = 120_000
    min_void_obs: int = 3
    min_void_span_s: float = 0.30
    min_neighbor_support: int = 4
    min_neighbor_void_obs: int = 2
    max_void_age_s: float = 30.0
    continuous_hit_parked_s: float = 10.0
    min_kf_update_dt_s: float = 0.20
    spatial_radius_pad_m: float = 5.0
    min_valid_neighbors_3x3: int = 3
    pose_drift_pad_m: float = 0.15
    min_ray_start_m: float = 0.75
    ray_stride_u: int = 2
    prune_interval_updates: int = 10


@dataclass
class VoidCell:
    """单个体素的时序空域证据状态（时间戳 -1 表示未记录，兼容 stamp_ns=0 首帧）。"""

    void_obs_count: int = 0
    first_void_ns: int = -1
    last_void_ns: int = -1
    hit_obs_count: int = 0
    last_hit_ns: int = -1
    first_hit_after_void_ns: int = -1
    confirmed_void: bool = False
    static_locked: bool = False


class SparseVoidGrid:
    """中端轻量稀疏哈希空域表：O(1) 前向查空 + 充分观测确认 + 空间滑窗回收。"""

    def __init__(self, config: VoidGridConfig | None = None) -> None:
        self.config = config if config is not None else VoidGridConfig()
        self._cells: dict[int, VoidCell] = {}
        self._last_update_ns: int = -1
        self._update_steps: int = 0
        self.peak_voxels: int = 0

    @property
    def voxel_count(self) -> int:
        return len(self._cells)

    def get_cell(self, xyz: np.ndarray) -> VoidCell | None:
        coords = np.floor(np.asarray(xyz, dtype=np.float64).reshape(1, 3) / self.config.voxel_size_m).astype(np.int64)
        k = int(_pack_voxel_keys(coords)[0])
        return self._cells.get(k) if k >= 0 else None

    def update_from_keyframe(
        self,
        kf: Any,
        pts_submap: np.ndarray,
        profile: Any,
        occ_cfg: Any,
        *,
        dynamic_mask: np.ndarray | None = None,
    ) -> int:
        """从独立球面关键帧向量化更新命中与保守空域，返回本帧新确认的空域体素数。"""
        cfg = self.config
        ts = int(kf.stamp_ns)
        min_dt_ns = int(cfg.min_kf_update_dt_s * 1e9)
        if self._last_update_ns >= 0 and (ts - self._last_update_ns) < min_dt_ns:
            return 0
        self._last_update_ns = ts
        self._update_steps += 1

        vox_m = float(cfg.voxel_size_m)
        # 1. 先记录当前帧非动态点的命中证据（保护静态结构、检测长期停车退出当前空域）。
        pts = np.asarray(pts_submap, dtype=np.float64)
        if pts.shape[0] > 0:
            fin = np.isfinite(pts).all(axis=1)
            if dynamic_mask is not None and dynamic_mask.shape[0] == pts.shape[0]:
                fin = fin & (~np.asarray(dynamic_mask, dtype=bool))
            if np.any(fin):
                h_coords = np.floor(pts[fin] / vox_m).astype(np.int64)
                h_keys = _pack_voxel_keys(h_coords)
                h_keys = np.unique(h_keys[h_keys >= 0])
                for k in h_keys.tolist():
                    cell = self._cells.get(k)
                    if cell is None:
                        cell = VoidCell(hit_obs_count=1, last_hit_ns=ts)
                        self._cells[k] = cell
                    else:
                        cell.hit_obs_count += 1
                        cell.last_hit_ns = ts
                        if cell.confirmed_void:
                            if cell.first_hit_after_void_ns < 0:
                                cell.first_hit_after_void_ns = ts
                        elif cell.hit_obs_count >= 2:
                            cell.static_locked = True

        # 2. 用 3x3 保守最小深度推进空域射线，自然满足角邻域充分性（零单束漏缝误空）。
        free_keys = self._sample_conservative_free_voxels(kf, profile, occ_cfg)
        newly_confirmed = 0
        span_ns_req = int(cfg.min_void_span_s * 1e9)
        touched_candidates: list[int] = []
        for k in free_keys.tolist():
            cell = self._cells.get(k)
            if cell is None:
                cell = VoidCell(void_obs_count=1, first_void_ns=ts, last_void_ns=ts)
                self._cells[k] = cell
                continue
            if cell.static_locked:
                continue
            cell.void_obs_count += 1
            if cell.first_void_ns < 0:
                cell.first_void_ns = ts
            cell.last_void_ns = ts
            # 仅当本帧未命中该体素却被安全穿空时，才重置停车计时器。
            if cell.last_hit_ns < ts:
                cell.first_hit_after_void_ns = -1
            if (
                not cell.confirmed_void
                and cell.hit_obs_count == 0
                and cell.void_obs_count >= cfg.min_void_obs
                and (ts - cell.first_void_ns) >= span_ns_req
            ):
                touched_candidates.append(k)

        # 3. 仅对 6-邻域充分支持的候选体素确认空域，抑制薄墙/细柱边缘单格假空。
        for k in touched_candidates:
            vx, vy, vz = _unpack_voxel_key(k)
            sup = 0
            for dx, dy, dz in _NEIGHBORS_6:
                nk = _pack_single(vx + dx, vy + dy, vz + dz)
                nc = self._cells.get(nk)
                if nc is not None and (not nc.static_locked) and nc.void_obs_count >= cfg.min_neighbor_void_obs:
                    sup += 1
            if sup >= cfg.min_neighbor_support:
                self._cells[k].confirmed_void = True
                newly_confirmed += 1

        # 4. 定期执行空间滑窗、时效与硬容量裁剪。
        if self._update_steps % max(1, cfg.prune_interval_updates) == 0 or len(self._cells) > cfg.max_voxels:
            self.prune(kf.t_submap_lidar, ts, float(profile.max_range))
        self.peak_voxels = max(self.peak_voxels, len(self._cells))
        return newly_confirmed

    def _sample_conservative_free_voxels(
        self,
        kf: Any,
        profile: Any,
        occ_cfg: Any,
    ) -> np.ndarray:
        """从球面深度图 3x3 有效像素沿保守自由段向量化采样唯一体素键。"""
        cfg = self.config
        h, w = profile.el_bins, profile.az_bins
        stride = max(1, int(cfg.ray_stride_u))
        cnt3 = kf.valid_count_3x3[:, ::stride]
        min3 = kf.min_depth_3x3[:, ::stride]
        valid = (cnt3 >= cfg.min_valid_neighbors_3x3) & np.isfinite(min3) & (min3 > cfg.min_ray_start_m)
        if not np.any(valid):
            return np.zeros(0, dtype=np.int64)

        vs, us_sub = np.nonzero(valid)
        us = us_sub * stride
        r_min = min3[vs, us_sub].astype(np.float64)

        # 与前向一致的物理死区 + 额外位姿漂移保护垫片。
        d_az = math.radians((profile.az_max_deg - profile.az_min_deg) / max(1, w))
        d_el = math.radians((profile.el_max_deg - profile.el_min_deg) / max(1, h))
        d_eff = min(max(d_az, d_el), 0.025)
        base_sq = occ_cfg.sigma_r_m ** 2 + occ_cfg.sigma_pose_m ** 2
        proj = r_min * math.tan(d_eff) * occ_cfg.grazing_tan
        margin = (
            0.5 * math.sqrt(3.0) * occ_cfg.voxel_downsample_m
            + occ_cfg.k_sigma * np.sqrt(base_sq + (r_min * occ_cfg.sigma_beam_rad) ** 2 + proj * proj)
        )
        r_safe = np.minimum(r_min - margin - cfg.pose_drift_pad_m, float(profile.max_range) - cfg.voxel_size_m)
        keep = r_safe > cfg.min_ray_start_m
        if not np.any(keep):
            return np.zeros(0, dtype=np.int64)

        vs, us, r_safe = vs[keep], us[keep], r_safe[keep]
        el_rad = np.radians(profile.el_min_deg + (vs + 0.5) / h * (profile.el_max_deg - profile.el_min_deg))
        az_rad = np.radians(profile.az_min_deg + (us + 0.5) / w * (profile.az_max_deg - profile.az_min_deg))
        cos_el = np.cos(el_rad)
        dirs_l = np.column_stack((cos_el * np.cos(az_rad), cos_el * np.sin(az_rad), np.sin(el_rad)))
        # R_lidar_submap = R_submap_lidar^T，故 dirs_s = dirs_l @ R_submap_lidar^T = dirs_l @ R_lidar_submap。
        dirs_s = dirs_l @ kf.R_lidar_submap
        origin = kf.t_submap_lidar

        # 按距离分桶批量步进，避免大广播矩阵分配峰值内存。
        step = float(cfg.voxel_size_m)
        max_steps = int(math.floor((float(np.max(r_safe)) - cfg.min_ray_start_m) / step)) + 1
        key_chunks: list[np.ndarray] = []
        for s_i in range(max_steps):
            dist = cfg.min_ray_start_m + s_i * step
            m = r_safe >= dist
            if not np.any(m):
                break
            p_s = origin[None, :] + dirs_s[m] * dist
            coords = np.floor(p_s / step).astype(np.int64)
            ks = _pack_voxel_keys(coords)
            ks = ks[ks >= 0]
            if ks.size > 0:
                key_chunks.append(np.unique(ks))
        if not key_chunks:
            return np.zeros(0, dtype=np.int64)
        return np.unique(np.concatenate(key_chunks))

    def query_void_mask(self, pts_submap: np.ndarray, stamp_ns: int) -> np.ndarray:
        """O(1) 哈希前向查空：仅返回当前有效、未过期且未长期停车的已确认空域点掩码。"""
        pts = np.asarray(pts_submap, dtype=np.float64)
        n = pts.shape[0]
        out = np.zeros(n, dtype=bool)
        if n == 0 or not self._cells:
            return out
        cfg = self.config
        ts = int(stamp_ns)
        max_age_ns = int(cfg.max_void_age_s * 1e9)
        parked_ns = int(cfg.continuous_hit_parked_s * 1e9)

        fin = np.isfinite(pts).all(axis=1)
        idx = np.flatnonzero(fin)
        if idx.size == 0:
            return out
        coords = np.floor(pts[idx] / cfg.voxel_size_m).astype(np.int64)
        keys = _pack_voxel_keys(coords)
        uniq_k, inv = np.unique(keys, return_inverse=True)
        uniq_hit = np.zeros(uniq_k.size, dtype=bool)
        cells = self._cells
        for ui, k in enumerate(uniq_k.tolist()):
            if k < 0:
                continue
            cell = cells.get(k)
            if cell is None or not cell.confirmed_void or cell.static_locked:
                continue
            if (ts - cell.last_void_ns) > max_age_ns:
                continue
            if cell.first_hit_after_void_ns >= 0 and (ts - cell.first_hit_after_void_ns) >= parked_ns:
                continue
            uniq_hit[ui] = True
        out[idx] = uniq_hit[inv]
        return out

    def prune(self, sensor_origin: np.ndarray, stamp_ns: int, max_range: float) -> int:
        """裁剪滑出空间活跃窗、超过时效或超出硬容量上限的体素。"""
        if not self._cells:
            return 0
        cfg = self.config
        ts = int(stamp_ns)
        vox_m = float(cfg.voxel_size_m)
        rad_sq = (float(max_range) + float(cfg.spatial_radius_pad_m)) ** 2
        max_age_ns = int(cfg.max_void_age_s * 1e9)
        ox, oy, oz = float(sensor_origin[0]), float(sensor_origin[1]), float(sensor_origin[2])

        to_del: list[int] = []
        for k, cell in self._cells.items():
            last_t = max(cell.last_void_ns, cell.last_hit_ns)
            if last_t >= 0 and (ts - last_t) > max_age_ns:
                to_del.append(k)
                continue
            vx, vy, vz = _unpack_voxel_key(k)
            dx = (vx + 0.5) * vox_m - ox
            dy = (vy + 0.5) * vox_m - oy
            dz = (vz + 0.5) * vox_m - oz
            if (dx * dx + dy * dy + dz * dz) > rad_sq:
                to_del.append(k)
        for k in to_del:
            del self._cells[k]
        removed = len(to_del)

        if len(self._cells) > cfg.max_voxels:
            excess = len(self._cells) - cfg.max_voxels
            ranked = sorted(
                self._cells.items(),
                key=lambda kv: (kv[1].confirmed_void, max(kv[1].last_void_ns, kv[1].last_hit_ns)),
            )
            for k, _ in ranked[:excess]:
                del self._cells[k]
                removed += 1
        return removed
