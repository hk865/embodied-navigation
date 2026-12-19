"""Wave 2A 淘汰赛对照基线（已从 src 移出存档）：Arm 0（OctoMap）与 Arm 1（修复 3D 自由空间体素）。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig,
    DynamicSegmentationResult,
    MidtermSpatialMap,
    PointDynamicClass,
    RawRayFrame,
    SurfaceLifecycleState,
    estimate_local_support_mask,
)

_AXIS_BITS = 21
_AXIS_OFFSET = 1 << (_AXIS_BITS - 1)
_AXIS_MASK = (1 << _AXIS_BITS) - 1


def _pack_keys(coords: np.ndarray) -> np.ndarray:
    """将 (N, 3) int64 体素坐标向量化打包为唯一 int64 键。"""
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


def _transform_pts(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """用 4x4 刚体变换矩阵批量变换 (N, 3) 点云。"""
    pts64 = np.asarray(pts, dtype=np.float64)
    if pts64.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return pts64 @ T[:3, :3].T + T[:3, 3]


def _sample_free_ray_keys(
    origin: np.ndarray, points_submap: np.ndarray, valid_mask: np.ndarray,
    voxel_size: float, margin: float, step_size: float,
) -> np.ndarray:
    """向量化沿有效射线采样安全自由段 [step, r - margin] 并返回打包 int64 体素键。"""
    if not np.any(valid_mask):
        return np.zeros(0, dtype=np.int64)
    deltas = points_submap[valid_mask] - origin
    ranges = np.linalg.norm(deltas, axis=1)
    safe_end = ranges - margin
    keep = safe_end > step_size
    if not np.any(keep):
        return np.zeros(0, dtype=np.int64)
    deltas, ranges, safe_end = deltas[keep], ranges[keep], safe_end[keep]
    dirs = deltas / ranges[:, None]
    t_vals = np.arange(1, int(math.ceil(float(np.max(safe_end)) / step_size)) + 1, dtype=np.float64) * step_size
    parts: list[np.ndarray] = []
    for s in range(0, deltas.shape[0], 4096):
        e = min(deltas.shape[0], s + 4096)
        end_c = safe_end[s:e]
        t_c = t_vals[: int(math.ceil(float(np.max(end_c)) / step_size))]
        ri, ti = np.nonzero(t_c[None, :] <= end_c[:, None])
        if ri.size:
            coords = np.floor((origin + dirs[s:e][ri] * t_c[ti, None]) / voxel_size).astype(np.int64)
            parts.append(np.unique(_pack_keys(coords)))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def _pack_result(
    frame: RawRayFrame, map_store: MidtermSpatialMap, valid: np.ndarray,
    dyn_mask: np.ndarray, support_mask: np.ndarray, evicted: list[int], invalidated: list[int],
) -> DynamicSegmentationResult:
    classes = np.full(valid.shape[0], PointDynamicClass.STATIC, dtype=object)
    classes[~valid] = PointDynamicClass.UNKNOWN
    classes[dyn_mask] = PointDynamicClass.DYNAMIC_FREE_SPACE
    patch = map_store.publish_pending_hot_patch(frame.submap_id)
    return DynamicSegmentationResult(
        frame_id=frame.frame_id, stamp_ns=frame.stamp_ns, point_classes=classes,
        dynamic_mask=dyn_mask, support_mask=support_mask,
        evicted_surface_ids=tuple(evicted), split_surface_ids=(),
        invalidated_visual_ids=tuple(invalidated), track_snapshots=(), hot_patch=patch,
    )


@dataclass
class OctoMapConfig:
    """Arm 0 经典 OctoMap 截断 Log-Odds 参数（参照默认传感器模型）。"""

    voxel_size: float = 0.25
    max_range: float = 30.0
    l_hit: float = 0.85
    l_miss: float = -0.40
    l_min: float = -2.0
    l_max: float = 3.5
    occ_thresh: float = 0.0
    free_thresh: float = -0.8
    free_margin: float = 0.20
    support_cell_size: float = 0.8
    support_plane_tol_m: float = 0.08


class OctoMapBaselineEngine:
    """Arm 0：经典 OctoMap 截断 Log-Odds 占用栅格（同帧命中覆盖穿空）。"""

    def __init__(self, map_store: MidtermSpatialMap, config: OctoMapConfig | None = None) -> None:
        self.map_store = map_store
        self.config = config or OctoMapConfig()
        self._log_odds: dict[int, float] = {}
        self._states: dict[int, SurfaceLifecycleState] = {}
        self._support_cfg = DynamicOccupancyConfig(
            max_range=self.config.max_range, support_cell_size=self.config.support_cell_size,
            support_plane_tol_m=self.config.support_plane_tol_m,
        )

    def get_surface_state(self, surface_id: int) -> SurfaceLifecycleState | None:
        return self._states.get(int(surface_id))

    def process_frame(self, frame: RawRayFrame) -> DynamicSegmentationResult:
        """先按当前 log-odds 判动静，再用同帧命中覆盖穿空规则更新 log-odds 与面元。"""
        cfg = self.config
        T = frame.T_odom_body @ frame.T_body_lidar
        pts_s = _transform_pts(T, frame.points_lidar)
        origin = _transform_pts(T, np.asarray(frame.ray_origins_lidar, dtype=np.float64).reshape(-1, 3))[0]
        ranges = np.linalg.norm(pts_s - origin, axis=1)
        valid = np.isfinite(pts_s).all(axis=1) & (ranges > 0.5) & (ranges <= cfg.max_range)
        support_mask = estimate_local_support_mask(pts_s, self._support_cfg)
        dyn_mask = np.zeros(pts_s.shape[0], dtype=bool)
        pt_keys = np.full(pts_s.shape[0], -1, dtype=np.int64)
        if np.any(valid):
            pt_keys[valid] = _pack_keys(np.floor(pts_s[valid] / cfg.voxel_size).astype(np.int64))
            v_idx = np.flatnonzero(valid & (~support_mask))
            lo_vals = np.fromiter((self._log_odds.get(int(k), 0.0) for k in pt_keys[v_idx]), dtype=np.float64, count=v_idx.size)
            dyn_mask[v_idx[lo_vals <= cfg.free_thresh]] = True
        occ_keys = np.unique(pt_keys[valid]) if np.any(valid) else np.zeros(0, dtype=np.int64)
        free_keys = _sample_free_ray_keys(origin, pts_s, valid, cfg.voxel_size, cfg.free_margin, max(cfg.voxel_size * 0.9, 0.25))
        occ_set = set(occ_keys.tolist())
        for k in free_keys.tolist():
            if k not in occ_set:
                self._log_odds[k] = max(cfg.l_min, min(cfg.l_max, self._log_odds.get(k, 0.0) + cfg.l_miss))
        for k in occ_keys.tolist():
            self._log_odds[k] = max(cfg.l_min, min(cfg.l_max, self._log_odds.get(k, 0.0) + cfg.l_hit))
        evicted: list[int] = []
        invalidated: list[int] = []
        for surf in list(self.map_store._surfaces.values()):
            if not surf.active or surf.submap_id != frame.submap_id:
                continue
            ck = int(_pack_keys(np.floor(surf.center[None, :] / cfg.voxel_size).astype(np.int64))[0])
            if ck not in self._log_odds:
                continue
            if self._log_odds[ck] < cfg.occ_thresh:
                invalidated.extend(self.map_store.retire_surface(surf.surface_id))
                evicted.append(surf.surface_id)
                self._states[surf.surface_id] = SurfaceLifecycleState.EVICTED
            else:
                self._states[surf.surface_id] = SurfaceLifecycleState.ACTIVE
        return _pack_result(frame, self.map_store, valid, dyn_mask, support_mask, evicted, invalidated)


@dataclass
class FixedFreeSpaceConfig:
    """Arm 1 修复死锁/去重/邻格查询后的轻量 3D 自由空间基线参数。"""

    voxel_size: float = 0.25
    max_range: float = 30.0
    free_margin: float = 0.25
    ever_free_min_frames: int = 3
    min_free_ratio: float = 0.70
    retire_free_streak: int = 4
    retire_min_span_ns: int = 300_000_000
    support_cell_size: float = 0.8
    support_plane_tol_m: float = 0.08


class FixedFreeSpaceBaselineEngine:
    """Arm 1：修复 ~dynamic_mask 死锁、逐帧去重与跨格面元索引后的 3D 自由空间基线。"""

    def __init__(self, map_store: MidtermSpatialMap, config: FixedFreeSpaceConfig | None = None) -> None:
        self.map_store = map_store
        self.config = config or FixedFreeSpaceConfig()
        self._free_counts: dict[int, int] = {}
        self._occ_counts: dict[int, int] = {}
        self._surf_free_streak: dict[int, int] = {}
        self._surf_first_free: dict[int, int] = {}
        self._surf_last_hit: dict[int, int] = {}
        self._states: dict[int, SurfaceLifecycleState] = {}
        self._support_cfg = DynamicOccupancyConfig(
            max_range=self.config.max_range, support_cell_size=self.config.support_cell_size,
            support_plane_tol_m=self.config.support_plane_tol_m,
        )

    def get_surface_state(self, surface_id: int) -> SurfaceLifecycleState | None:
        return self._states.get(int(surface_id))

    def process_frame(self, frame: RawRayFrame) -> DynamicSegmentationResult:
        """独立更新全部有效点的 occ_count（打破 ~dynamic_mask 死锁），并逐帧去重更新面元。"""
        cfg = self.config
        T = frame.T_odom_body @ frame.T_body_lidar
        pts_s = _transform_pts(T, frame.points_lidar)
        origin = _transform_pts(T, np.asarray(frame.ray_origins_lidar, dtype=np.float64).reshape(-1, 3))[0]
        ranges = np.linalg.norm(pts_s - origin, axis=1)
        valid = np.isfinite(pts_s).all(axis=1) & (ranges > 0.5) & (ranges <= cfg.max_range)
        support_mask = estimate_local_support_mask(pts_s, self._support_cfg)
        dyn_mask = np.zeros(pts_s.shape[0], dtype=bool)
        pt_keys = np.full(pts_s.shape[0], -1, dtype=np.int64)
        if np.any(valid):
            pt_keys[valid] = _pack_keys(np.floor(pts_s[valid] / cfg.voxel_size).astype(np.int64))
            for i in np.flatnonzero(valid & (~support_mask)):
                k = int(pt_keys[i])
                fc, oc = self._free_counts.get(k, 0), self._occ_counts.get(k, 0)
                if fc >= cfg.ever_free_min_frames and (fc / float(fc + oc)) >= cfg.min_free_ratio:
                    dyn_mask[i] = True
        occ_keys = np.unique(pt_keys[valid]) if np.any(valid) else np.zeros(0, dtype=np.int64)
        free_keys = _sample_free_ray_keys(origin, pts_s, valid, cfg.voxel_size, cfg.free_margin, max(cfg.voxel_size * 0.9, 0.25))
        occ_set, free_set = set(occ_keys.tolist()), set(free_keys.tolist())
        for k in occ_set:
            self._occ_counts[k] = self._occ_counts.get(k, 0) + 1
        for k in free_set:
            if k not in occ_set:
                self._free_counts[k] = self._free_counts.get(k, 0) + 1
        evicted: list[int] = []
        invalidated: list[int] = []
        for surf in list(self.map_store._surfaces.values()):
            if not surf.active or surf.submap_id != frame.submap_id:
                continue
            sid = surf.surface_id
            ck = int(_pack_keys(np.floor(surf.center / cfg.voxel_size).astype(np.int64)[None, :])[0])
            if ck in occ_set:
                self._surf_free_streak[sid] = 0
                self._surf_last_hit[sid] = frame.stamp_ns
                self._states[sid] = SurfaceLifecycleState.VERIFIED
                continue
            if ck in free_set:
                st_streak = self._surf_free_streak.get(sid, 0) + 1
                self._surf_free_streak[sid] = st_streak
                first_f = self._surf_first_free.setdefault(sid, frame.stamp_ns)
                self._states[sid] = SurfaceLifecycleState.DISPUTED if st_streak >= 2 else SurfaceLifecycleState.ACTIVE
                last_h = self._surf_last_hit.get(sid, surf.last_hit_ns)
                if st_streak >= cfg.retire_free_streak and (frame.stamp_ns - first_f) >= cfg.retire_min_span_ns and frame.stamp_ns > last_h:
                    invalidated.extend(self.map_store.retire_surface(sid))
                    evicted.append(sid)
                    self._states[sid] = SurfaceLifecycleState.EVICTED
        return _pack_result(frame, self.map_store, valid, dyn_mask, support_mask, evicted, invalidated)
