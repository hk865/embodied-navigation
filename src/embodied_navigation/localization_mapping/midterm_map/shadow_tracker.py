"""Wave 2A Step 2：早期旁路 Track（Shadow Mode）与可观测子空间刚体运动检验。

本模块仅提供只读旁路跟踪与结构化多维证据累积，不修改任何前端定位、
地图冻结、表面清退或默认 dynamic_mask 输出。
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .spherical_occupancy import SphericalCandidateEvidence
from .types import readonly_array


class MotionObservabilityVerdict(Enum):
    """共同可见区域下的刚体运动可观测性裁决。"""

    OBSERVABLE_MOVING = "observable_moving"
    OBSERVABLE_STATIC = "observable_static"
    INDETERMINATE = "indeterminate"


class ShadowTrackLifecycle(Enum):
    """旁路 Track 独立生命周期（与地图破坏性操作资格解耦）。"""

    SUSPECT = "suspect"
    MOVING = "moving"
    STOPPED = "stopped"
    COASTING = "coasting"
    DORMANT = "dormant"
    EXITED = "exited"


@dataclass(frozen=True)
class ShadowMotionEstimate:
    """单次可观测子空间刚体运动检验结果。"""

    verdict: MotionObservabilityVerdict
    delta_raw: np.ndarray
    delta_obs: np.ndarray
    obs_rank: int
    rmse_static: float
    rmse_moving: float
    rmse_obs: float
    overlap_ratio: float


@dataclass(frozen=True)
class ShadowClusterCandidate:
    """早期旁路 Track 接收的几何候选簇（区分关联几何与可消除点）。"""

    points: np.ndarray
    center: np.ndarray
    extent_xyz: np.ndarray
    point_indices: np.ndarray
    deletable_mask: np.ndarray
    seed_count: int
    weak_free_count: int
    point_count: int
    void_ratio: float
    surface_refs: tuple[tuple[int, int], ...] = ()
    continuation_only: bool = False


@dataclass(frozen=True)
class ShadowEvidence:
    """结构化多维证据向量（避免单标量遗忘 LLR 与未校准卡方确认）。"""

    void_frames: int = 0
    peak_void_ratio: float = 0.0
    last_void_ns: int = 0
    motion_frames: int = 0
    consistent_motion_streak: int = 0
    cumulative_obs_disp_m: float = 0.0
    static_frames: int = 0
    static_streak: int = 0
    obs_rank: int = 0
    assoc_quality: float = 0.0
    n_eff: float = 0.0
    ever_confirmed_moving: bool = False
    stopped_since_ns: int | None = None
    birth_surface_refs: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        """跨帧共享的证据只接受不可变的面元引用。"""
        object.__setattr__(self, "birth_surface_refs", tuple(map(tuple, self.birth_surface_refs)))


@dataclass(frozen=True)
class ShadowTrackConfig:
    """早期旁路 Track 配置与五重有界硬上限。"""

    max_active_tracks: int = 64
    max_dormant_tracks: int = 64
    max_anchor_points: int = 32
    max_birth_refs: int = 16
    max_coast_s: float = 1.5
    max_dormant_s: float = 10.0
    rebirth_suppress_s: float = 2.0
    rebirth_suppress_radius_m: float = 1.2
    sigma_r_m: float = 0.02
    sigma_pose_m: float = 0.015
    min_eff_dt_s: float = 0.15
    assoc_max_dist_m: float = 1.5
    assoc_size_weight: float = 0.5
    dormant_revive_dist_m: float = 1.8
    suspect_budget_n_eff: float = 6.0
    confirm_min_motion_obs: int = 2
    confirm_min_void_frames: int = 1
    exit_static_streak: int = 3
    stop_static_streak: int = 3
    icp_max_iters: int = 8
    icp_trim_ratio: float = 0.8
    min_obs_eig_ratio: float = 0.10
    min_static_rmse_m: float = 0.06
    min_rmse_drop_m: float = 0.03
    min_rmse_drop_ratio: float = 0.35
    min_obs_disp_m: float = 0.08
    min_motion_cos: float = 0.5
    max_speed_mps: float = 35.0
    max_cov_trace_m2: float = 25.0
    # Step 3B：安全跨窗 MOVING 续跟开关与防吞墙尺寸一致性护栏（默认关闭兼容 Step 2）。
    enable_moving_continuation: bool = False
    continuation_max_ext_ratio: float = 0.45
    continuation_max_xy_scale: float = 1.35
    continuation_min_xy_cap_m: float = 6.0
    # 实例占据空间导出的 3D 体素分辨率（米）。
    occupancy_voxel_m: float = 0.20


@dataclass(frozen=True)
class ShadowTrackSnapshot:
    """单帧旁路 Track 对外只读快照（含当前帧点索引与 3D 占据体素键）。"""

    track_id: int
    stamp_ns: int
    lifecycle: ShadowTrackLifecycle
    center: tuple[float, float, float]
    velocity: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    ever_confirmed_moving: bool
    emits_delete_mask: bool
    evidence: ShadowEvidence
    point_indices: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    occupied_voxel_keys: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self) -> None:
        """冻结点序和几何量，不持有输入点列或活动轨迹上的可写数组。"""
        object.__setattr__(self, "point_indices", readonly_array(self.point_indices, np.int64))
        for name in ("center", "velocity", "extent_xyz"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "occupied_voxel_keys", tuple(map(tuple, self.occupied_voxel_keys)))


@dataclass(frozen=True)
class ShadowStepOutput:
    """旁路 Track 单帧输出：含逐点实例 ID 掩码（-1 为未跟踪/静态，>=1 为 Track ID）。"""

    candidate_mask: np.ndarray
    confirmed_delete_mask: np.ndarray
    active_snapshots: tuple[ShadowTrackSnapshot, ...]
    dormant_count: int
    exited_count: int
    suppressed_rebirths: int
    point_track_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    candidate_track_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int32))
    stamp_ns: int | None = None

    def __post_init__(self) -> None:
        """冻结完整点序。空轨迹帧仍保留时戳，不能借用别帧的逐点实例号。"""
        object.__setattr__(self, "active_snapshots", tuple(self.active_snapshots))
        for name in ("candidate_mask", "confirmed_delete_mask"):
            object.__setattr__(self, name, readonly_array(getattr(self, name), bool))
        for name in ("point_track_ids", "candidate_track_ids"):
            object.__setattr__(self, name, readonly_array(getattr(self, name), np.int32))


def _uniform_subsample(pts: np.ndarray, max_points: int) -> np.ndarray:
    """确定性均匀降采样点云至不超过 max_points 点。"""
    arr = np.asarray(pts, dtype=np.float64)
    if arr.shape[0] <= max_points or max_points <= 0:
        return arr.copy()
    idx = np.linspace(0, arr.shape[0] - 1, max_points, dtype=np.int64)
    return arr[idx].copy()


def _common_fov_crop(
    ref_pts: np.ndarray,
    curr_pts: np.ndarray,
    ref_origin: np.ndarray | None,
    curr_origin: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """按前后两帧观测角域做轻量共同可见裁剪，削弱视场边缘截断引起的伪位移。"""
    if ref_origin is None or curr_origin is None or ref_pts.shape[0] < 6 or curr_pts.shape[0] < 6:
        return ref_pts, curr_pts

    def _angles(pts: np.ndarray, orig: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = pts - orig[None, :]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        az = np.arctan2(d[:, 1], d[:, 0])
        el = np.arcsin(np.clip(d[:, 2] / r, -1.0, 1.0))
        return az, el

    # 以参考系视角下两簇共同覆盖的角度范围筛选当前点（反之亦然），容忍小角误差。
    pad = math.radians(1.5)
    az_r, el_r = _angles(ref_pts, ref_origin)
    az_c_in_r, el_c_in_r = _angles(curr_pts, ref_origin)
    # 若方位角跨 +-pi 则跳过方位裁剪避免回绕误裁。
    span_r = float(np.max(az_r) - np.min(az_r))
    if span_r < math.pi:
        az_lo = max(float(np.min(az_r)), float(np.min(az_c_in_r))) - pad
        az_hi = min(float(np.max(az_r)), float(np.max(az_c_in_r))) + pad
        el_lo = max(float(np.min(el_r)), float(np.min(el_c_in_r))) - pad
        el_hi = min(float(np.max(el_r)), float(np.max(el_c_in_r))) + pad
        keep_r = (az_r >= az_lo) & (az_r <= az_hi) & (el_r >= el_lo) & (el_r <= el_hi)
        keep_c = (az_c_in_r >= az_lo) & (az_c_in_r <= az_hi) & (el_c_in_r >= el_lo) & (el_c_in_r <= el_hi)
        if int(np.sum(keep_r)) >= 6 and int(np.sum(keep_c)) >= 6:
            return ref_pts[keep_r], curr_pts[keep_c]
    return ref_pts, curr_pts


def _trimmed_nn_rmse(
    src: np.ndarray,
    tree: cKDTree,
    delta: np.ndarray,
    trim_ratio: float,
) -> tuple[float, float]:
    """计算平移 delta 后 trimmed 最近邻 RMSE 与 <= 0.15 m 内点重叠率。"""
    shifted = src + delta[None, :]
    dists, _ = tree.query(shifted)
    k = max(3, min(dists.size, int(math.ceil(dists.size * float(np.clip(trim_ratio, 0.2, 1.0))))))
    sel = np.argpartition(dists, k - 1)[:k] if k < dists.size else np.arange(dists.size)
    rmse = float(np.sqrt(np.mean(dists[sel] ** 2)))
    overlap = float(np.mean(dists <= 0.15))
    return rmse, overlap


def _trimmed_translation_icp(
    src: np.ndarray,
    dst: np.ndarray,
    tree: cKDTree,
    init_delta: np.ndarray,
    max_iters: int,
    trim_ratio: float,
) -> tuple[np.ndarray, float]:
    """从给定初值运行 trimmed 平移 ICP，返回 (delta, rmse)。"""
    delta = np.array(init_delta, dtype=np.float64, copy=True)
    keep_ratio = float(np.clip(trim_ratio, 0.2, 1.0))
    rmse = math.inf
    for _ in range(max(1, int(max_iters))):
        shifted = src + delta[None, :]
        dists, nn_idx = tree.query(shifted)
        k = max(3, min(dists.size, int(math.ceil(dists.size * keep_ratio))))
        sel = np.argpartition(dists, k - 1)[:k] if k < dists.size else np.arange(dists.size)
        step = np.mean(dst[nn_idx[sel]] - shifted[sel], axis=0)
        delta += step
        rmse = float(np.sqrt(np.mean(dists[sel] ** 2)))
        if float(np.linalg.norm(step)) < 1e-4:
            break
    return delta, rmse


def _observable_subspace(
    pts: np.ndarray,
    min_eig_ratio: float,
) -> tuple[int, np.ndarray]:
    """由局部点云法向信息矩阵 H_obs = sum n_i n_i^T 提取可观测子空间投影阵。"""
    n = pts.shape[0]
    if n < 6:
        return 0, np.zeros((3, 3), dtype=np.float64)
    tree = cKDTree(pts)
    k = min(8, n)
    _, nn_idx = tree.query(pts, k=k)
    H = np.zeros((3, 3), dtype=np.float64)
    used = 0
    for i in range(n):
        nb = pts[nn_idx[i]]
        c = nb - nb.mean(axis=0)
        cov = (c.T @ c) / float(max(1, k))
        vals, vecs = np.linalg.eigh(cov)
        tr = float(np.sum(vals))
        if tr <= 1e-9:
            continue
        # 仅吸收局部具明确平面法向的点，排除无结构的散乱噪点。
        if float(vals[0]) / tr <= 0.12:
            n_vec = vecs[:, 0]
            H += np.outer(n_vec, n_vec)
            used += 1
    if used < 3:
        return 0, np.zeros((3, 3), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(H)
    l_max = float(eigvals[-1])
    if l_max <= 1e-6:
        return 0, np.zeros((3, 3), dtype=np.float64)
    keep = eigvals >= float(min_eig_ratio) * l_max
    rank = int(np.sum(keep))
    basis = eigvecs[:, keep]
    return rank, basis @ basis.T


def estimate_observable_cluster_motion(
    ref_pts: np.ndarray,
    curr_pts: np.ndarray,
    ref_origin: np.ndarray | None = None,
    curr_origin: np.ndarray | None = None,
    *,
    cfg: ShadowTrackConfig | None = None,
) -> ShadowMotionEstimate:
    """在共同可见子空间上执行静止 vs 运动双假设对照，抵御滑动静墙伪位移。"""
    c = cfg if cfg is not None else ShadowTrackConfig()
    z3 = np.zeros(3, dtype=np.float64)
    p_ref = np.asarray(ref_pts, dtype=np.float64)
    p_cur = np.asarray(curr_pts, dtype=np.float64)
    if p_ref.shape[0] < 6 or p_cur.shape[0] < 6:
        return ShadowMotionEstimate(MotionObservabilityVerdict.INDETERMINATE, z3, z3, 0, math.inf, math.inf, math.inf, 0.0)

    r_crop, c_crop = _common_fov_crop(p_ref, p_cur, ref_origin, curr_origin)
    # 目标树保留更多点（最多 512 点）防止规律点阵降采样错位制造伪静态残差。
    r_sub = _uniform_subsample(r_crop, max(c.max_anchor_points, 96))
    c_sub = _uniform_subsample(c_crop, max(c.max_anchor_points, 512))
    tree = cKDTree(c_sub)

    rmse_static, overlap_static = _trimmed_nn_rmse(r_sub, tree, z3, c.icp_trim_ratio)
    static_tol = max(c.min_static_rmse_m, 1.5 * c.sigma_r_m)
    obs_rank, P_obs = _observable_subspace(r_sub, c.min_obs_eig_ratio)

    # 守卫 1：静止假设残差已足够小（含 Astra 静墙 [0,8]->[1,9] 零残差反例）。
    if rmse_static <= static_tol:
        verdict = (
            MotionObservabilityVerdict.OBSERVABLE_STATIC
            if (obs_rank == 3 and overlap_static >= 0.70)
            else MotionObservabilityVerdict.INDETERMINATE
        )
        return ShadowMotionEstimate(verdict, z3, z3, obs_rank, rmse_static, rmse_static, rmse_static, overlap_static)

    # 分别从 0 与质心差初始化 trimmed ICP，取残差更小者。
    d0, rmse0 = _trimmed_translation_icp(r_sub, c_sub, tree, z3, c.icp_max_iters, c.icp_trim_ratio)
    d_mean_init = c_sub.mean(axis=0) - r_sub.mean(axis=0)
    d1, rmse1 = _trimmed_translation_icp(r_sub, c_sub, tree, d_mean_init, c.icp_max_iters, c.icp_trim_ratio)
    if rmse1 < rmse0:
        delta_icp, rmse_moving = d1, rmse1
    else:
        delta_icp, rmse_moving = d0, rmse0

    min_drop = max(c.min_rmse_drop_m, c.min_rmse_drop_ratio * rmse_static)
    if (rmse_static - rmse_moving) < min_drop:
        verdict = (
            MotionObservabilityVerdict.OBSERVABLE_STATIC
            if (obs_rank >= 2 and overlap_static >= 0.65 and rmse_static <= 2.5 * static_tol)
            else MotionObservabilityVerdict.INDETERMINATE
        )
        return ShadowMotionEstimate(verdict, delta_icp, z3, obs_rank, rmse_static, rmse_moving, rmse_static, overlap_static)

    # 守卫 2：投影至可观测法向子空间，并强制核验“仅用可观测分量”也能大幅降残差。
    delta_obs = P_obs @ delta_icp if obs_rank > 0 else z3
    obs_disp = float(np.linalg.norm(delta_obs))
    disp_tol = max(c.min_obs_disp_m, 3.0 * math.hypot(c.sigma_r_m, c.sigma_pose_m))
    if obs_rank == 0 or obs_disp < disp_tol:
        return ShadowMotionEstimate(
            MotionObservabilityVerdict.INDETERMINATE, delta_icp, delta_obs,
            obs_rank, rmse_static, rmse_moving, rmse_static, overlap_static,
        )

    rmse_obs, overlap_obs = _trimmed_nn_rmse(r_sub, tree, delta_obs, c.icp_trim_ratio)
    if (rmse_static - rmse_obs) < min_drop:
        return ShadowMotionEstimate(
            MotionObservabilityVerdict.INDETERMINATE, delta_icp, delta_obs,
            obs_rank, rmse_static, rmse_moving, rmse_obs, overlap_obs,
        )
    return ShadowMotionEstimate(
        MotionObservabilityVerdict.OBSERVABLE_MOVING, delta_icp, delta_obs,
        obs_rank, rmse_static, rmse_moving, rmse_obs, overlap_obs,
    )


@dataclass
class _ActiveShadowTrack:
    """保存活跃旁路轨迹的运动状态、锚点云和近期观测证据。"""

    track_id: int
    lifecycle: ShadowTrackLifecycle
    center: np.ndarray
    velocity: np.ndarray
    extent_xyz: np.ndarray
    anchor_pts: np.ndarray
    anchor_origin: np.ndarray | None
    anchor_stamp_ns: int
    prev_eff_pts: np.ndarray
    prev_eff_origin: np.ndarray | None
    last_stamp_ns: int
    last_eff_obs_ns: int
    last_seen_ns: int
    cov_pos_trace: float
    evidence: ShadowEvidence
    recent_motion: deque[tuple[bool, np.ndarray]] = field(default_factory=lambda: deque(maxlen=3))
    coast_since_ns: int | None = None


@dataclass(frozen=True)
class _DormantSummary:
    """休眠期紧凑摘要：绝不保存原始点云，复活时不得直接继承删除授权。"""

    track_id: int
    center: np.ndarray
    velocity: np.ndarray
    extent_xyz: np.ndarray
    last_seen_ns: int
    cov_pos_trace: float
    ever_confirmed_moving: bool
    stopped_since_ns: int | None
    birth_surface_refs: tuple[tuple[int, int], ...]


class ShadowMidtermTracker:
    """旁路早期多维证据跟踪器：独立生命周期、可观测运动校验与五重硬上限。"""

    def __init__(self, config: ShadowTrackConfig | None = None) -> None:
        self.config = config if config is not None else ShadowTrackConfig()
        self._active: dict[int, _ActiveShadowTrack] = {}
        self._dormant: dict[int, _DormantSummary] = {}
        self._suppress_zones: list[tuple[np.ndarray, int]] = []
        self._next_track_id = 1
        self._exited_total = 0
        self._suppressed_rebirths = 0

    @property
    def active_count(self) -> int:
        """返回当前活跃轨迹数。"""
        return len(self._active)

    @property
    def dormant_count(self) -> int:
        """返回仍在保留期内的休眠轨迹数。"""
        return len(self._dormant)

    @property
    def dormant_summaries(self) -> tuple[_DormantSummary, ...]:
        """按当前顺序取出供重识别使用的休眠轨迹摘要。"""
        return tuple(self._dormant.values())

    def moving_predictions(self, stamp_ns: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """返回当前已确认 MOVING 轨迹的预测中心、速度与尺寸，供安全续跟局部采样。"""
        ts = int(stamp_ns)
        out: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for tid, rec in sorted(self._active.items()):
            if rec.lifecycle != ShadowTrackLifecycle.MOVING:
                continue
            dt_s = max(0.0, (ts - rec.last_stamp_ns) * 1e-9)
            pred_c = rec.center + rec.velocity * dt_s
            out.append((tid, pred_c, rec.velocity.copy(), rec.extent_xyz.copy()))
        return out

    def _prune_suppress_zones(self, ts: int) -> None:
        keep_ns = int(self.config.rebirth_suppress_s * 1e9)
        self._suppress_zones = [(c, t0) for c, t0 in self._suppress_zones if ts - t0 <= keep_ns]

    def _is_suppressed(self, center: np.ndarray, ts: int) -> bool:
        rad = self.config.rebirth_suppress_radius_m
        for c, _ in self._suppress_zones:
            if float(np.linalg.norm(center - c)) <= rad:
                return True
        return False

    def _enforce_dormant_cap(self) -> None:
        while len(self._dormant) > self.config.max_dormant_tracks:
            oldest_id = min(self._dormant, key=lambda k: self._dormant[k].last_seen_ns)
            del self._dormant[oldest_id]
            self._exited_total += 1

    def _move_to_dormant(self, rec: _ActiveShadowTrack) -> None:
        self._dormant[rec.track_id] = _DormantSummary(
            track_id=rec.track_id,
            center=readonly_array(rec.center, np.float64),
            velocity=readonly_array(rec.velocity, np.float64),
            extent_xyz=readonly_array(rec.extent_xyz, np.float64),
            last_seen_ns=rec.last_seen_ns,
            cov_pos_trace=rec.cov_pos_trace,
            ever_confirmed_moving=rec.evidence.ever_confirmed_moving,
            stopped_since_ns=rec.evidence.stopped_since_ns,
            birth_surface_refs=tuple(rec.evidence.birth_surface_refs[-self.config.max_birth_refs :]),
        )
        self._enforce_dormant_cap()

    def _merged_refs(
        self, prior: tuple[tuple[int, int], ...], refs: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], ...]:
        """保留首次出现顺序及最新的有界引用，历史快照继续持有旧值。"""
        cap = self.config.max_birth_refs
        return tuple(dict.fromkeys(prior + refs))[-cap:] if cap else ()

    def _is_motion_consistent(self, rec: _ActiveShadowTrack, unit_dir: np.ndarray) -> bool:
        aligned = 0
        for ok, d in rec.recent_motion:
            if ok and float(np.dot(d, unit_dir)) >= self.config.min_motion_cos:
                aligned += 1
        return aligned >= self.config.confirm_min_motion_obs

    def update(
        self,
        candidates: Sequence[ShadowClusterCandidate],
        stamp_ns: int,
        n_pts: int,
        sensor_origin: np.ndarray | None = None,
    ) -> ShadowStepOutput:
        """执行单帧旁路关联、可观测运动校验、生命周期转移与有界回收。"""
        ts = int(stamp_ns)
        cfg = self.config
        self._prune_suppress_zones(ts)
        orig = None if sensor_origin is None else np.asarray(sensor_origin, dtype=np.float64).reshape(3)

        # 清理超时或不确定度发散的休眠摘要。
        max_dormant_ns = int(cfg.max_dormant_s * 1e9)
        for tid in list(self._dormant.keys()):
            d = self._dormant[tid]
            if (ts - d.last_seen_ns) > max_dormant_ns or d.cov_pos_trace > cfg.max_cov_trace_m2:
                del self._dormant[tid]
                self._exited_total += 1

        # 活跃轨迹预测。
        act_ids = sorted(self._active.keys())
        pred_centers: dict[int, np.ndarray] = {}
        for tid in act_ids:
            rec = self._active[tid]
            dt_s = max(0.0, (ts - rec.last_stamp_ns) * 1e-9)
            if rec.lifecycle in (ShadowTrackLifecycle.MOVING, ShadowTrackLifecycle.COASTING):
                pred_centers[tid] = rec.center + rec.velocity * dt_s
                rec.cov_pos_trace = min(cfg.max_cov_trace_m2 + 1.0, rec.cov_pos_trace + 0.5 * dt_s)
            else:
                pred_centers[tid] = rec.center.copy()
                rec.cov_pos_trace = min(cfg.max_cov_trace_m2 + 1.0, rec.cov_pos_trace + 0.08 * dt_s)

        matched_tids: set[int] = set()
        matched_cids: set[int] = set()
        tid_to_cid: dict[int, int] = {}
        sentinel = 1e6
        if act_ids and candidates:
            cost = np.full((len(act_ids), len(candidates)), sentinel, dtype=np.float64)
            for ti, tid in enumerate(act_ids):
                rec = self._active[tid]
                pc = pred_centers[tid]
                norm_e = max(0.5, float(np.linalg.norm(rec.extent_xyz)))
                gate = cfg.assoc_max_dist_m + 0.3 * float(np.linalg.norm(rec.velocity))
                for ci, cl in enumerate(candidates):
                    if cl.continuation_only and (not cfg.enable_moving_continuation or rec.lifecycle != ShadowTrackLifecycle.MOVING):
                        continue
                    dist = float(np.linalg.norm(cl.center - pc))
                    if dist > gate:
                        continue
                    s_diff = float(np.linalg.norm(rec.extent_xyz - cl.extent_xyz)) / norm_e
                    if cl.continuation_only:
                        # 防吞墙护栏：续跟簇尺寸膨胀超限（贴墙粘连）直接拒绝吸收。
                        max_xy_c = max(float(cl.extent_xyz[0]), float(cl.extent_xyz[1]))
                        max_xy_t = max(float(rec.extent_xyz[0]), float(rec.extent_xyz[1]))
                        if s_diff > cfg.continuation_max_ext_ratio or max_xy_c > max(max_xy_t * cfg.continuation_max_xy_scale, cfg.continuation_min_xy_cap_m):
                            continue
                    cost[ti, ci] = dist + cfg.assoc_size_weight * s_diff
            ri_arr, ci_arr = linear_sum_assignment(cost)
            for ti, ci in zip(ri_arr.tolist(), ci_arr.tolist()):
                if cost[ti, ci] >= sentinel * 0.5:
                    continue
                tid, cl = act_ids[ti], candidates[ci]
                matched_tids.add(tid)
                matched_cids.add(ci)
                tid_to_cid[tid] = ci
                self._update_matched(self._active[tid], cl, ts, orig, float(cost[ti, ci]))

        # 未匹配活跃轨迹转入 COASTING -> DORMANT -> EXITED。
        max_coast_ns = int(cfg.max_coast_s * 1e9)
        for tid in act_ids:
            if tid in matched_tids:
                continue
            rec = self._active[tid]
            if rec.coast_since_ns is None:
                rec.coast_since_ns = ts
            rec.lifecycle = ShadowTrackLifecycle.COASTING
            rec.last_stamp_ns = ts
            if (ts - rec.coast_since_ns) > max_coast_ns or rec.cov_pos_trace > cfg.max_cov_trace_m2:
                del self._active[tid]
                if rec.evidence.ever_confirmed_moving:
                    self._move_to_dormant(rec)
                else:
                    self._exited_total += 1

        # 未匹配候选优先尝试与休眠摘要重关联（复活红线：不直接继承删除授权；续跟簇绝不建新轨）。
        for ci, cl in enumerate(candidates):
            if ci in matched_cids or cl.continuation_only:
                continue
            revived_tid = self._try_revive_dormant(cl, ts, orig)
            if revived_tid is not None:
                tid_to_cid[revived_tid] = ci
                continue
            if self._is_suppressed(cl.center, ts) and cl.void_ratio < 0.25:
                self._suppressed_rebirths += 1
                continue
            if len(self._active) >= cfg.max_active_tracks:
                # 超上限仅淘汰证据最弱的 SUSPECT 轨迹，保护 MOVING / STOPPED。
                suspects = [k for k, v in self._active.items() if v.lifecycle == ShadowTrackLifecycle.SUSPECT]
                if not suspects:
                    continue
                victim = min(suspects, key=lambda k: (self._active[k].evidence.void_frames, self._active[k].last_seen_ns))
                del self._active[victim]
                self._exited_total += 1
            tid = self._next_track_id
            self._next_track_id += 1
            ev = ShadowEvidence(
                void_frames=1 if cl.void_ratio > 0.0 else 0,
                peak_void_ratio=cl.void_ratio,
                last_void_ns=ts if cl.void_ratio > 0.0 else 0,
                n_eff=1.0,
                birth_surface_refs=self._merged_refs((), cl.surface_refs),
            )
            self._active[tid] = _ActiveShadowTrack(
                track_id=tid,
                lifecycle=ShadowTrackLifecycle.SUSPECT,
                center=cl.center.copy(),
                velocity=np.zeros(3, dtype=np.float64),
                extent_xyz=cl.extent_xyz.copy(),
                anchor_pts=_uniform_subsample(cl.points, cfg.max_anchor_points),
                anchor_origin=None if orig is None else orig.copy(),
                anchor_stamp_ns=ts,
                prev_eff_pts=_uniform_subsample(cl.points, cfg.max_anchor_points),
                prev_eff_origin=None if orig is None else orig.copy(),
                last_stamp_ns=ts,
                last_eff_obs_ns=ts,
                last_seen_ns=ts,
                cov_pos_trace=0.1,
                evidence=ev,
            )
            tid_to_cid[tid] = ci

        # 生成逐点掩码与实例 ID 映射（point_track_ids 仅含确认 MOVING 点，candidate_track_ids 含全部活跃观测簇）。
        cand_mask = np.zeros(n_pts, dtype=bool)
        del_mask = np.zeros(n_pts, dtype=bool)
        point_track_ids = np.full(n_pts, -1, dtype=np.int32)
        candidate_track_ids = np.full(n_pts, -1, dtype=np.int32)
        for cl in candidates:
            cand_mask[cl.point_indices] = True
        vox_m = max(0.05, float(cfg.occupancy_voxel_m))
        tid_pts_idx: dict[int, np.ndarray] = {}
        tid_voxels: dict[int, tuple[tuple[int, int, int], ...]] = {}
        for tid, ci in tid_to_cid.items():
            rec = self._active.get(tid)
            if rec is None:
                continue
            cl = candidates[ci]
            candidate_track_ids[cl.point_indices] = tid
            tid_pts_idx[tid] = cl.point_indices
            if cl.points.shape[0] > 0:
                vc = np.unique(np.floor(cl.points / vox_m).astype(np.int64), axis=0)
                tid_voxels[tid] = tuple((int(r[0]), int(r[1]), int(r[2])) for r in vc.tolist())
            if rec.lifecycle == ShadowTrackLifecycle.MOVING:
                del_idx = cl.point_indices[cl.deletable_mask]
                del_mask[del_idx] = True
                point_track_ids[del_idx] = tid

        empty_idx = np.zeros(0, dtype=np.int64)
        snaps = tuple(
            ShadowTrackSnapshot(
                track_id=tid,
                stamp_ns=ts,
                lifecycle=rec.lifecycle,
                center=(float(rec.center[0]), float(rec.center[1]), float(rec.center[2])),
                velocity=(float(rec.velocity[0]), float(rec.velocity[1]), float(rec.velocity[2])),
                extent_xyz=(float(rec.extent_xyz[0]), float(rec.extent_xyz[1]), float(rec.extent_xyz[2])),
                ever_confirmed_moving=rec.evidence.ever_confirmed_moving,
                emits_delete_mask=(rec.lifecycle == ShadowTrackLifecycle.MOVING),
                evidence=rec.evidence,
                point_indices=tid_pts_idx.get(tid, empty_idx),
                occupied_voxel_keys=tid_voxels.get(tid, ()),
            )
            for tid, rec in sorted(self._active.items())
        )
        return ShadowStepOutput(
            cand_mask,
            del_mask,
            snaps,
            len(self._dormant),
            self._exited_total,
            self._suppressed_rebirths,
            point_track_ids=point_track_ids,
            candidate_track_ids=candidate_track_ids,
            stamp_ns=ts,
        )

    def _try_revive_dormant(
        self,
        cl: ShadowClusterCandidate,
        ts: int,
        orig: np.ndarray | None,
    ) -> int | None:
        best_tid, best_d = None, self.config.dormant_revive_dist_m
        for tid, d in self._dormant.items():
            dist = float(np.linalg.norm(cl.center - d.center))
            if dist <= best_d:
                best_d, best_tid = dist, tid
        if best_tid is None:
            return None
        d = self._dormant.pop(best_tid)
        if len(self._active) >= self.config.max_active_tracks:
            self._exited_total += 1
            return None
        # 复活红线：保留身份与 ever_confirmed_moving，但强制退回 SUSPECT，需新鲜观测再授权。
        ev = ShadowEvidence(
            void_frames=1 if cl.void_ratio > 0.0 else 0,
            peak_void_ratio=cl.void_ratio,
            last_void_ns=ts if cl.void_ratio > 0.0 else 0,
            n_eff=1.0,
            ever_confirmed_moving=d.ever_confirmed_moving,
            stopped_since_ns=d.stopped_since_ns,
            birth_surface_refs=self._merged_refs(d.birth_surface_refs, cl.surface_refs),
        )
        self._active[best_tid] = _ActiveShadowTrack(
            track_id=best_tid,
            lifecycle=ShadowTrackLifecycle.SUSPECT,
            center=cl.center.copy(),
            velocity=np.zeros(3, dtype=np.float64),
            extent_xyz=0.5 * d.extent_xyz + 0.5 * cl.extent_xyz,
            anchor_pts=_uniform_subsample(cl.points, self.config.max_anchor_points),
            anchor_origin=None if orig is None else orig.copy(),
            anchor_stamp_ns=ts,
            prev_eff_pts=_uniform_subsample(cl.points, self.config.max_anchor_points),
            prev_eff_origin=None if orig is None else orig.copy(),
            last_stamp_ns=ts,
            last_eff_obs_ns=ts,
            last_seen_ns=ts,
            cov_pos_trace=0.2,
            evidence=ev,
        )
        return best_tid

    def _update_matched(
        self,
        rec: _ActiveShadowTrack,
        cl: ShadowClusterCandidate,
        ts: int,
        orig: np.ndarray | None,
        match_cost: float,
    ) -> None:
        cfg = self.config
        ev = rec.evidence
        dt_anchor_s = max(0.0, (ts - rec.anchor_stamp_ns) * 1e-9)
        dt_eff_s = max(0.0, (ts - rec.last_eff_obs_ns) * 1e-9)

        # 去重有效观测量：间隔达 min_eff_dt_s 才计 1 次独立观测。
        is_eff_obs = dt_eff_s >= cfg.min_eff_dt_s
        if is_eff_obs:
            rec.last_eff_obs_ns = ts
        new_void = cl.void_ratio > 0.0 and ts > ev.last_void_ns
        est = estimate_observable_cluster_motion(rec.anchor_pts, cl.points, rec.anchor_origin, orig, cfg=cfg)
        ev = replace(
            ev, n_eff=ev.n_eff + float(is_eff_obs), obs_rank=est.obs_rank,
            void_frames=ev.void_frames + int(new_void),
            last_void_ns=ts if new_void else ev.last_void_ns,
            peak_void_ratio=max(ev.peak_void_ratio, cl.void_ratio) if new_void else ev.peak_void_ratio,
            assoc_quality=1.0 / (1.0 + match_cost),
            birth_surface_refs=self._merged_refs(ev.birth_surface_refs, cl.surface_refs),
        )
        # 停车检测独立使用最近一次有效观测点集，避免锚点滞后一步导致误判未停稳。
        est_prev = (
            estimate_observable_cluster_motion(rec.prev_eff_pts, cl.points, rec.prev_eff_origin, orig, cfg=cfg)
            if (is_eff_obs and rec.lifecycle == ShadowTrackLifecycle.MOVING)
            else None
        )
        if est.verdict == MotionObservabilityVerdict.OBSERVABLE_MOVING and dt_anchor_s > 1e-3:
            disp = float(np.linalg.norm(est.delta_obs))
            speed = disp / dt_anchor_s
            if speed <= cfg.max_speed_mps:
                unit_d = est.delta_obs / max(disp, 1e-9)
                rec.recent_motion.append((True, unit_d))
                ev = replace(
                    ev, motion_frames=ev.motion_frames + 1, static_streak=0,
                    consistent_motion_streak=ev.consistent_motion_streak + 1,
                    cumulative_obs_disp_m=ev.cumulative_obs_disp_m + disp,
                )
                rec.velocity = 0.5 * rec.velocity + 0.5 * (est.delta_obs / dt_anchor_s)
                if self._is_motion_consistent(rec, unit_d) and ev.void_frames >= cfg.confirm_min_void_frames:
                    rec.lifecycle = ShadowTrackLifecycle.MOVING
                    ev = replace(ev, ever_confirmed_moving=True, stopped_since_ns=None)
                # 确认运动后刷新锚点，防止长车形变累积导致锚点失配。
                rec.anchor_pts = _uniform_subsample(cl.points, cfg.max_anchor_points)
                rec.anchor_origin = None if orig is None else orig.copy()
                rec.anchor_stamp_ns = ts
        elif (
            est.verdict == MotionObservabilityVerdict.OBSERVABLE_STATIC
            or (est_prev is not None and est_prev.verdict == MotionObservabilityVerdict.OBSERVABLE_STATIC)
        ):
            rec.recent_motion.append((False, np.zeros(3, dtype=np.float64)))
            if is_eff_obs:
                ev = replace(ev, static_frames=ev.static_frames + 1,
                             static_streak=ev.static_streak + 1, consistent_motion_streak=0)
            if rec.lifecycle == ShadowTrackLifecycle.MOVING and ev.static_streak >= cfg.stop_static_streak:
                rec.lifecycle = ShadowTrackLifecycle.STOPPED
                rec.velocity = np.zeros(3, dtype=np.float64)
                ev = replace(ev, stopped_since_ns=ts)
                rec.anchor_pts = _uniform_subsample(cl.points, cfg.max_anchor_points)
                rec.anchor_origin = None if orig is None else orig.copy()
                rec.anchor_stamp_ns = ts
            elif rec.lifecycle == ShadowTrackLifecycle.SUSPECT and ev.static_streak >= cfg.exit_static_streak and cl.void_ratio == 0.0:
                rec.lifecycle = ShadowTrackLifecycle.EXITED
                self._suppress_zones.append((rec.center.copy(), ts))
                del self._active[rec.track_id]
                self._exited_total += 1
                return
        else:
            # INDETERMINATE 保持原状并推进观察计数，但绝不凭不可观方向确认运动。
            if rec.lifecycle == ShadowTrackLifecycle.SUSPECT and ev.n_eff >= cfg.suspect_budget_n_eff:
                rec.lifecycle = ShadowTrackLifecycle.EXITED
                self._suppress_zones.append((rec.center.copy(), ts))
                del self._active[rec.track_id]
                self._exited_total += 1
                return

        # 换入新证据，不回写已交付给读者的实例快照。
        rec.evidence = ev
        if is_eff_obs:
            rec.prev_eff_pts = _uniform_subsample(cl.points, cfg.max_anchor_points)
            rec.prev_eff_origin = None if orig is None else orig.copy()

        if rec.lifecycle == ShadowTrackLifecycle.COASTING:
            # 失联重连回到保守状态：曾确认运动则先回 STOPPED，待新鲜运动证据再升 MOVING。
            rec.lifecycle = ShadowTrackLifecycle.STOPPED if ev.ever_confirmed_moving else ShadowTrackLifecycle.SUSPECT
        rec.coast_since_ns = None
        rec.center = cl.center.copy()
        rec.extent_xyz = 0.7 * rec.extent_xyz + 0.3 * cl.extent_xyz
        rec.last_stamp_ns = ts
        rec.last_seen_ns = ts
        rec.cov_pos_trace = max(0.05, rec.cov_pos_trace * 0.5)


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


def _association_mask(
    evidence: SphericalCandidateEvidence | dict[str, object],
    long_static_hit_age_s: float | None,
) -> np.ndarray:
    """常规关联排除全部静态屏障，续跟仅排除长期静态屏障。兼容历史离线输入。"""
    if isinstance(evidence, SphericalCandidateEvidence):
        valid = evidence.in_range
        ground = evidence.true_ground
        barrier = evidence.barrier_mask
        free = evidence.free_votes
        if long_static_hit_age_s is not None:
            old = evidence.oldest_hit_age_s >= long_static_hit_age_s
    else:
        valid = np.asarray(evidence.get("in_range", evidence["cur_valid"]), dtype=bool)
        ground = np.asarray(evidence["true_ground"], dtype=bool)
        barrier = np.asarray(evidence["barrier_mask"], dtype=bool)
        free = np.asarray(evidence["free_votes"], dtype=np.int16)
        if long_static_hit_age_s is not None:
            if "oldest_hit_age_s" in evidence:
                old = np.asarray(evidence["oldest_hit_age_s"], dtype=np.float32) >= long_static_hit_age_s
            else:
                old = np.asarray(evidence["hit_votes"], dtype=np.int16) >= 5
    if long_static_hit_age_s is not None:
        barrier = barrier & (free == 0) & old
    return valid & (~ground) & (~barrier)


def extract_shadow_candidates(
    pts_submap: np.ndarray,
    diag: SphericalCandidateEvidence | dict[str, object],
    *,
    mode: str = "2a",
    cluster_voxel_m: float = 0.20,
    min_points: int = 6,
    min_seeds: int = 3,
    min_weak_free_pts: int = 6,
    long_static_hit_age_s: float = 1.5,
) -> list[ShadowClusterCandidate]:
    """从同帧证据提取早期候选簇，保留历史离线脚本的字典参数。"""
    if isinstance(diag, SphericalCandidateEvidence):
        seed, free_votes, llr = diag.seed_mask, diag.free_votes, diag.llr
    else:
        seed = np.asarray(diag["seed_mask"], dtype=bool)
        free_votes = np.asarray(diag["free_votes"], dtype=np.int16)
        llr = np.asarray(diag["llr"], dtype=np.float32)

    weak_free = (free_votes >= 2) & (llr > 0.0)
    if mode == "2a":
        assoc_mask = _association_mask(diag, None)
        max_xy, max_z = 16.0, 5.0
    elif mode == "2b":
        assoc_mask = _association_mask(diag, long_static_hit_age_s)
        max_xy, max_z = 14.0, 4.5
    else:
        raise ValueError(f"未知旁路候选模式: {mode}")

    # 仅在存在至少一点弱异常时才切簇，降低纯静区开销。
    if not (np.any(seed & assoc_mask) or int(np.sum(weak_free & assoc_mask)) >= min_weak_free_pts):
        return []
    cand_idx = np.flatnonzero(assoc_mask)
    if cand_idx.size < min_points:
        return []

    coords = np.floor(pts_submap[cand_idx] / max(0.05, float(cluster_voxel_m))).astype(np.int64)
    shifted = coords + _AXIS_OFFSET
    in_b = (
        (shifted[:, 0] >= 0) & (shifted[:, 0] <= _AXIS_MASK)
        & (shifted[:, 1] >= 0) & (shifted[:, 1] <= _AXIS_MASK)
        & (shifted[:, 2] >= 0) & (shifted[:, 2] <= _AXIS_MASK)
    )
    cand_idx, coords, shifted = cand_idx[in_b], coords[in_b], shifted[in_b]
    if cand_idx.size < min_points:
        return []
    keys = (shifted[:, 0] << (2 * _AXIS_BITS)) | (shifted[:, 1] << _AXIS_BITS) | shifted[:, 2]
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_vox = uniq_keys.size
    key_to_id = {int(k): i for i, k in enumerate(uniq_keys.tolist())}
    parent = list(range(n_vox))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_pos = np.empty(n_vox, dtype=np.int64)
    first_pos[inv[::-1]] = np.arange(inv.size - 1, -1, -1)
    uc = coords[first_pos]
    for vi in range(n_vox):
        vx, vy, vz = int(uc[vi, 0]), int(uc[vi, 1]), int(uc[vi, 2])
        for dx, dy, dz in _HALF_OFFSETS_26:
            nx, ny, nz = vx + dx + _AXIS_OFFSET, vy + dy + _AXIS_OFFSET, vz + dz + _AXIS_OFFSET
            if nx < 0 or nx > _AXIS_MASK or ny < 0 or ny > _AXIS_MASK or nz < 0 or nz > _AXIS_MASK:
                continue
            ni = key_to_id.get((nx << (2 * _AXIS_BITS)) | (ny << _AXIS_BITS) | nz)
            if ni is not None:
                ra, rb = _find(vi), _find(ni)
                if ra != rb:
                    parent[rb] = ra

    roots = np.fromiter((_find(int(v)) for v in inv.tolist()), dtype=np.int64, count=inv.size)
    order = np.argsort(roots, kind="mergesort")
    sr = roots[order]
    splits = np.flatnonzero(np.diff(sr)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [sr.size]))

    out: list[ShadowClusterCandidate] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        grp = cand_idx[order[s:e]]
        n_c = int(grp.size)
        if n_c < min_points:
            continue
        n_seed = int(np.sum(seed[grp]))
        n_wf = int(np.sum(weak_free[grp]))
        if n_seed < min_seeds and n_wf < min_weak_free_pts:
            continue
        p_c = pts_submap[grp]
        ext = p_c.max(axis=0) - p_c.min(axis=0)
        if max(float(ext[0]), float(ext[1])) > max_xy or float(ext[2]) > max_z:
            continue
        void_ratio = float(n_seed + n_wf) / float(max(1, n_c))
        out.append(
            ShadowClusterCandidate(
                points=p_c,
                center=p_c.mean(axis=0),
                extent_xyz=np.maximum(ext, 0.15),
                point_indices=grp,
                deletable_mask=assoc_mask[grp],
                seed_count=n_seed,
                weak_free_count=n_wf,
                point_count=n_c,
                void_ratio=void_ratio,
            )
        )
    out.sort(key=lambda c: (-c.point_count, int(c.point_indices[0])))
    return out


def moving_prediction_radius(velocity: np.ndarray, extent: np.ndarray, cfg: ShadowTrackConfig) -> float:
    """以同一预测球限定续跟和关联前的视觉查询范围，单位为米。"""
    return max(cfg.assoc_max_dist_m, 0.5 * float(np.linalg.norm(extent)) + 0.8) + 0.35 * float(np.linalg.norm(velocity))


def extract_continuation_candidates(
    pts_submap: np.ndarray,
    diag: SphericalCandidateEvidence | dict[str, object],
    moving_preds: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    existing_candidates: Sequence[ShadowClusterCandidate],
    *,
    cfg: ShadowTrackConfig | None = None,
    cluster_voxel_m: float = 0.20,
    min_points: int = 6,
    long_static_hit_age_s: float = 1.5,
) -> list[ShadowClusterCandidate]:
    """仅在已确认 MOVING 轨迹预测门限内提取低开销续跟簇（剔除地面与长期静态屏障）。"""
    if not moving_preds or pts_submap.shape[0] == 0:
        return []
    c = cfg if cfg is not None else ShadowTrackConfig()
    # 只在已确认目标附近续跟，排除地面和长期静态结构。
    base_ok = _association_mask(diag, long_static_hit_age_s)
    if existing_candidates:
        used = np.zeros(pts_submap.shape[0], dtype=bool)
        for ec in existing_candidates:
            used[ec.point_indices] = True
        base_ok = base_ok & (~used)
    base_idx = np.flatnonzero(base_ok)
    if base_idx.size < min_points:
        return []
    bp = pts_submap[base_idx]
    near = np.zeros(base_idx.size, dtype=bool)
    for _, pred_c, vel, ext in moving_preds:
        rad = moving_prediction_radius(vel, ext, c)
        d2 = np.sum((bp - pred_c[None, :]) ** 2, axis=1)
        near |= d2 <= (rad * rad)
    cand_idx = base_idx[near]
    if cand_idx.size < min_points:
        return []

    coords = np.floor(pts_submap[cand_idx] / max(0.05, float(cluster_voxel_m))).astype(np.int64)
    shifted = coords + _AXIS_OFFSET
    in_b = (
        (shifted[:, 0] >= 0) & (shifted[:, 0] <= _AXIS_MASK)
        & (shifted[:, 1] >= 0) & (shifted[:, 1] <= _AXIS_MASK)
        & (shifted[:, 2] >= 0) & (shifted[:, 2] <= _AXIS_MASK)
    )
    cand_idx, coords, shifted = cand_idx[in_b], coords[in_b], shifted[in_b]
    if cand_idx.size < min_points:
        return []
    keys = (shifted[:, 0] << (2 * _AXIS_BITS)) | (shifted[:, 1] << _AXIS_BITS) | shifted[:, 2]
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_vox = uniq_keys.size
    key_to_id = {int(k): i for i, k in enumerate(uniq_keys.tolist())}
    parent = list(range(n_vox))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first_pos = np.empty(n_vox, dtype=np.int64)
    first_pos[inv[::-1]] = np.arange(inv.size - 1, -1, -1)
    uc = coords[first_pos]
    for vi in range(n_vox):
        vx, vy, vz = int(uc[vi, 0]), int(uc[vi, 1]), int(uc[vi, 2])
        for dx, dy, dz in _HALF_OFFSETS_26:
            nx, ny, nz = vx + dx + _AXIS_OFFSET, vy + dy + _AXIS_OFFSET, vz + dz + _AXIS_OFFSET
            if nx < 0 or nx > _AXIS_MASK or ny < 0 or ny > _AXIS_MASK or nz < 0 or nz > _AXIS_MASK:
                continue
            ni = key_to_id.get((nx << (2 * _AXIS_BITS)) | (ny << _AXIS_BITS) | nz)
            if ni is not None:
                ra, rb = _find(vi), _find(ni)
                if ra != rb:
                    parent[rb] = ra

    roots = np.fromiter((_find(int(v)) for v in inv.tolist()), dtype=np.int64, count=inv.size)
    order = np.argsort(roots, kind="mergesort")
    sr = roots[order]
    splits = np.flatnonzero(np.diff(sr)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [sr.size]))

    out: list[ShadowClusterCandidate] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        grp = cand_idx[order[s:e]]
        n_c = int(grp.size)
        if n_c < min_points:
            continue
        p_c = pts_submap[grp]
        ext = p_c.max(axis=0) - p_c.min(axis=0)
        if max(float(ext[0]), float(ext[1])) > 14.0 or float(ext[2]) > 4.5:
            continue
        out.append(
            ShadowClusterCandidate(
                points=p_c,
                center=p_c.mean(axis=0),
                extent_xyz=np.maximum(ext, 0.15),
                point_indices=grp,
                deletable_mask=np.ones(n_c, dtype=bool),
                seed_count=0,
                weak_free_count=0,
                point_count=n_c,
                void_ratio=0.0,
                continuation_only=True,
            )
        )
    return out


def prepare_shadow_candidates(
    evidence: SphericalCandidateEvidence,
    tracker: ShadowMidtermTracker,
    *,
    mode: str = "2a",
    predictions: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[list[ShadowClusterCandidate], list[ShadowClusterCandidate]]:
    """在关联前分开准备常规簇和续跟簇，供同帧观测共享，不推进轨迹状态。"""
    points = evidence.points_submap
    candidates = extract_shadow_candidates(points, evidence, mode=mode)
    if not tracker.config.enable_moving_continuation:
        return candidates, []
    if predictions is None:
        predictions = tracker.moving_predictions(evidence.stamp_ns)
    continuation = extract_continuation_candidates(
        points, evidence, predictions, candidates, cfg=tracker.config,
    )
    return candidates, continuation
