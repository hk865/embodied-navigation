"""Wave 2C：DALIO 退化护栏、子空间止损、定向视觉补全、本体兜底与细结构保护。

统一坐标系与尺度约定：
- 位姿切向量顺序为 ``[d_theta (3,), d_t (3,)]``（旋转在前、平移在后）。
- 白化尺度矩阵为 ``D = diag(1/L0, 1/L0, 1/L0, 1, 1, 1)``，其中 ``L0 = scale_l0_m``。
- 原位姿扰动与白化坐标满足 ``dx = D @ dy``，故测量雅可比满足 ``J_w = J @ D``，
  信息阵与梯度满足 ``H_w = D @ H @ D``、``g_w = D @ g``。
- 高斯-牛顿步长为 ``dx = -solve(prior_info + H_proj, g_proj)``，即目标函数
  ``0.5 * dx^T * (prior_info + H_proj) * dx + g_proj^T * dx`` 的极小解。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import math

import numpy as np

from ..proprio_observer.joint_ekf import velocity_to_displacement
from .store import MidtermSpatialMap
from .dynamic_occupancy import DynamicSegmentationResult
from .shadow_tracker import ShadowStepOutput
from .types import DegeneracyStatus, SurfaceElement


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    """强制对称化，消除浮点舍入导致的微小非对称性。"""
    return 0.5 * (matrix + matrix.T)


def _scale_diag(scale_l0_m: float) -> np.ndarray:
    """返回白化尺度阵对角元素 ``(1/L0, 1/L0, 1/L0, 1, 1, 1)``。"""
    inv_l0 = 1.0 / float(scale_l0_m)
    return np.array([inv_l0, inv_l0, inv_l0, 1.0, 1.0, 1.0], dtype=np.float64)


def _normalize_vec3(vec: np.ndarray) -> np.ndarray | None:
    """安全归一化三维向量；零向量或非有限值返回 None。"""
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-12:
        return None
    return vec / norm


def _whiten_visual_block(
    jacobian: np.ndarray,
    variance: float | np.ndarray,
    scale_d: np.ndarray,
) -> np.ndarray | None:
    """将视觉 Patch 雅可比与观测方差白化为 ``R^{-1/2} J D``。"""
    j_mat = np.asarray(jacobian, dtype=np.float64)
    if j_mat.ndim == 1:
        if j_mat.shape != (6,):
            raise ValueError(f"视觉雅可比形状必须为 (6,) 或 (m, 6)，实际为 {j_mat.shape}")
        j_mat = j_mat[None, :]
    elif j_mat.ndim != 2 or j_mat.shape[1] != 6:
        raise ValueError(f"视觉雅可比形状必须为 (m, 6)，实际为 {j_mat.shape}")
    if not np.isfinite(j_mat).all():
        return None
    m = j_mat.shape[0]
    j_w = j_mat * scale_d[None, :]

    var = np.asarray(variance, dtype=np.float64)
    if var.ndim == 0:
        v = float(var)
        if not math.isfinite(v) or v <= 0.0:
            return None
        return j_w / math.sqrt(v)
    if var.ndim == 1:
        if var.shape != (m,) or not np.isfinite(var).all() or np.any(var <= 0.0):
            return None
        return j_w / np.sqrt(var)[:, None]
    if var.ndim == 2 and var.shape == (m, m):
        if not np.isfinite(var).all():
            return None
        sym_var = _symmetric(var)
        eigvals, eigvecs = np.linalg.eigh(sym_var)
        if float(eigvals[0]) <= 0.0:
            return None
        r_inv_sqrt = (eigvecs / np.sqrt(eigvals)[None, :]) @ eigvecs.T
        return r_inv_sqrt @ j_w
    raise ValueError(f"视觉方差形状不合法: {var.shape}（期望标量、({m},) 或 ({m}, {m})）")


# 13 个覆盖半球表面的规范化方向（轴向、面对角与体对角），用于法向分布统计。
_HEMISPHERE_DIRS: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_HEMISPHERE_DIRS /= np.linalg.norm(_HEMISPHERE_DIRS, axis=1, keepdims=True)


@dataclass(frozen=True)
class DegeneracyGuardConfig:
    """DALIO 退化护栏、子空间止损、视觉补全与细结构保护统一参数。"""

    scale_l0_m: float = 2.0
    batch_size: int = 64
    lambda_early_stop: float = 180.0
    lambda_degenerate: float = 45.0
    lambda_recover: float = 65.0
    base_visual_budget: int = 16
    degenerate_visual_budget: int = 48
    min_patch_quality: float = 0.35
    min_weak_sensitivity: float = 1e-3
    spatial_dedup_radius_m: float = 0.35
    proprio_dual_degeneracy_gain_min: float = 5.0
    fine_voxel_size: float = 0.125
    scarce_normal_ratio_max: float = 0.15
    # 旧接口只给雅可比，显式选择归一化模式后可再传入同序测距自适应白化。
    normalized: bool = False
    ratio_enter: float = 0.008
    ratio_recover: float = 0.012
    ratio_early: float = 0.05
    prior_strength: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.ratio_enter <= self.ratio_recover <= self.ratio_early <= 1:
            raise ValueError("归一化阈值应在 (0, 1] 内按进入、恢复、早停排列")
        if self.prior_strength is not None and (not math.isfinite(self.prior_strength) or self.prior_strength < 0):
            raise ValueError("方向性先验强度必须为非负有限数")
        if not math.isfinite(self.scale_l0_m) or self.scale_l0_m <= 0.0:
            raise ValueError("scale_l0_m 必须为有限正数")
        if isinstance(self.batch_size, bool) or self.batch_size <= 0:
            raise ValueError("batch_size 必须为正整数")
        for name in ("lambda_early_stop", "lambda_degenerate", "lambda_recover"):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} 必须为有限正数")
        if self.lambda_recover < self.lambda_degenerate:
            raise ValueError("lambda_recover 不能小于 lambda_degenerate")
        if self.base_visual_budget < 0 or self.degenerate_visual_budget < 0:
            raise ValueError("视觉预算不能为负数")
        if not (0.0 <= self.min_patch_quality <= 1.0):
            raise ValueError("min_patch_quality 必须在 [0, 1] 内")
        if not math.isfinite(self.min_weak_sensitivity) or self.min_weak_sensitivity < 0.0:
            raise ValueError("min_weak_sensitivity 必须为非负有限数")
        if not math.isfinite(self.spatial_dedup_radius_m) or self.spatial_dedup_radius_m < 0.0:
            raise ValueError("spatial_dedup_radius_m 必须为非负有限数")
        if not math.isfinite(self.proprio_dual_degeneracy_gain_min) or self.proprio_dual_degeneracy_gain_min < 0.0:
            raise ValueError("proprio_dual_degeneracy_gain_min 必须为非负有限数")
        if not math.isfinite(self.fine_voxel_size) or self.fine_voxel_size <= 0.0:
            raise ValueError("fine_voxel_size 必须为有限正数")
        if not (0.0 < self.scarce_normal_ratio_max <= 1.0):
            raise ValueError("scarce_normal_ratio_max 必须在 (0, 1] 内")


@dataclass(frozen=True)
class DegeneracyAnalysis:
    """单帧白化信息阵谱分解与退化/预算饥饿判定结果。"""

    H_candidate: np.ndarray
    H_selected: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    weak_basis_Uw: np.ndarray
    observable_basis_Vf: np.ndarray
    is_degenerate: bool
    is_budget_starved: bool
    used_batches: int
    selected_count: int
    total_count: int
    early_stopped: bool
    scale_l0_m: float = 2.0
    onset: float = 0.0
    prior_strength: float = 1.0
    spectral_ratio: float | None = None

    def to_degeneracy_status(
        self,
        stamp_ns: int,
        R_odom_body: np.ndarray | None = None,
    ) -> DegeneracyStatus:
        """导出供中端地图与上层规划消费的只读退化状态快照。"""
        if not np.any(self.H_candidate):
            return DegeneracyStatus(int(stamp_ns), 0.0, (0.0, 0.0, 0.0), True)
        weakest = self.eigenvectors[:, 0]
        direction = _normalize_vec3(weakest[3:6])
        if direction is None:
            # 纯旋转退化时安全回退到旋转弱轴或默认 +x 轴，保证输出为单位向量。
            direction = _normalize_vec3(weakest[:3])
        if direction is None:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if R_odom_body is not None:
            rot = np.asarray(R_odom_body, dtype=np.float64)
            if rot.shape != (3, 3):
                raise ValueError(f"R_odom_body 形状必须为 (3, 3)，实际为 {rot.shape}")
            rotated = _normalize_vec3(rot @ direction)
            if rotated is not None:
                direction = rotated
        return DegeneracyStatus(
            stamp_ns=int(stamp_ns),
            min_eigenvalue=float(self.eigenvalues[0]),
            weak_direction_odom=(float(direction[0]), float(direction[1]), float(direction[2])),
            is_degenerate=bool(self.is_degenerate),
        )


def dalio_incremental_select(
    jacobians_6: np.ndarray,
    residuals: np.ndarray | None,
    variances: float | np.ndarray,
    config: DegeneracyGuardConfig,
    *,
    prev_degenerate: bool = False,
    max_selected_count: int | None = None,
    compute_full_candidate: bool = True,
    point_ranges_m: np.ndarray | None = None,
    static_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, DegeneracyAnalysis]:
    """按批增量累加白化信息阵：良态早停省算力，退化则吃满全部有效候选点。

    可传入与行一一对应的静态支撑掩码，在距离统计、加权及构造候选阵前过滤。
    归一化时以全量谱固定阈值，令强弱判断对重复点和统一方差缩放保持不变。
    若显式提供 ``max_selected_count`` 且出现 ``H_candidate`` 强而 ``H_selected`` 弱，
    将置位 ``is_budget_starved=True`` 且保持 ``is_degenerate=False``，防止把预算饥饿
    误报为场景几何退化。
    """
    j_raw = np.asarray(jacobians_6, dtype=np.float64)
    if j_raw.ndim != 2 or j_raw.shape[1] != 6:
        raise ValueError(f"jacobians_6 形状必须为 (N, 6)，实际为 {j_raw.shape}")
    total_n = int(j_raw.shape[0])
    if residuals is not None:
        res_arr = np.asarray(residuals, dtype=np.float64)
        if res_arr.shape != (total_n,):
            raise ValueError(f"residuals 形状必须为 ({total_n},)，实际为 {res_arr.shape}")
        res_valid = np.isfinite(res_arr)
    else:
        res_valid = np.ones(total_n, dtype=bool)

    var_arr = np.asarray(variances, dtype=np.float64)
    if var_arr.ndim == 0:
        v_scalar = float(var_arr)
        var_valid = math.isfinite(v_scalar) and v_scalar > 0.0
        var_vec = np.full(total_n, v_scalar, dtype=np.float64) if var_valid else np.zeros(total_n, dtype=np.float64)
        row_var_ok = np.full(total_n, var_valid, dtype=bool)
    elif var_arr.shape == (total_n,):
        row_var_ok = np.isfinite(var_arr) & (var_arr > 0.0)
        var_vec = var_arr
    else:
        raise ValueError(f"variances 必须为标量或长度为 {total_n} 的一维数组")

    valid_mask = np.isfinite(j_raw).all(axis=1) & res_valid & row_var_ok
    if static_mask is not None:
        keep = np.asarray(static_mask)
        if keep.shape != (total_n,) or keep.dtype != np.bool_:
            raise ValueError("静态支撑掩码必须与雅可比逐行对应且为布尔量")
        valid_mask &= keep
    length = config.scale_l0_m
    if point_ranges_m is not None:
        ranges = np.asarray(point_ranges_m, dtype=np.float64)
        if ranges.shape != (total_n,):
            raise ValueError("测距必须与雅可比逐行对应")
        valid_mask &= np.isfinite(ranges) & (ranges > 0)
        if valid_mask.any():
            length = float(np.median(ranges[valid_mask]))
    valid_indices = np.flatnonzero(valid_mask)
    selected_mask = np.zeros(total_n, dtype=bool)

    scale_d = _scale_diag(length)
    if valid_indices.size > 0:
        j_valid_w = (j_raw[valid_indices] * scale_d[None, :]) / np.sqrt(var_vec[valid_indices])[:, None]
    else:
        j_valid_w = np.zeros((0, 6), dtype=np.float64)

    limit = int(j_valid_w.shape[0])
    if max_selected_count is not None:
        if max_selected_count < 0:
            raise ValueError("max_selected_count 不能为负数")
        limit = min(limit, int(max_selected_count))

    h_selected = np.zeros((6, 6), dtype=np.float64)
    used_batches = 0
    selected_count = 0
    early_stopped = False
    batch_sz = int(config.batch_size)
    onset, recover, early = config.lambda_degenerate, config.lambda_recover, config.lambda_early_stop
    candidate = None
    ratio = None
    if config.normalized:
        candidate = _symmetric(j_valid_w.T @ j_valid_w)
        full_eig, full_vec = np.linalg.eigh(candidate)
        full_eig = np.maximum(full_eig, 0.0)
        reference = max(float(np.sum(1.0 / var_vec[valid_indices])), float(full_eig[-1]))
        ratio = float(full_eig[0] / reference) if reference else 0.0
        if reference > 0:
            onset = config.ratio_enter * reference
            recover = config.ratio_recover * reference
            early = config.ratio_early * reference
    active_thresh = recover if prev_degenerate else onset

    for start in range(0, limit, batch_sz):
        end = min(start + batch_sz, limit)
        chunk = j_valid_w[start:end]
        h_selected += chunk.T @ chunk
        selected_mask[valid_indices[start:end]] = True
        selected_count = end
        used_batches += 1
        h_sym = _symmetric(h_selected)
        min_eig = float(np.linalg.eigvalsh(h_sym)[0])
        if min_eig >= max(early, active_thresh):
            early_stopped = end < len(j_valid_w)
            break

    h_selected = _symmetric(h_selected)
    # 预算截断会隐藏有效约束，即使省略常规全量谱也要排除预算不足。
    if candidate is not None:
        h_candidate = candidate
    elif selected_count < len(j_valid_w) and (compute_full_candidate or limit < len(j_valid_w)):
        h_candidate = _symmetric(j_valid_w.T @ j_valid_w)
    else:
        h_candidate = h_selected.copy()

    eigvals, eigvecs = np.linalg.eigh(h_selected)
    eigvals = np.maximum(eigvals, 0.0)
    sel_weak = float(eigvals[0]) < active_thresh
    cand_min_eig = float(np.linalg.eigvalsh(h_candidate)[0]) if j_valid_w.shape[0] > 0 else 0.0
    cand_strong = cand_min_eig >= active_thresh

    is_budget_starved = bool(sel_weak and cand_strong)
    is_degenerate = bool(sel_weak and not cand_strong)
    if config.normalized and not is_budget_starved:
        # 选择数量保留为判别成本。对外发布的弱轴取全量谱，避免把前缀谱当作环境状态。
        eigvals, eigvecs = full_eig, full_vec

    if is_degenerate:
        weak_mask = eigvals < active_thresh
        weak_basis = eigvecs[:, weak_mask]
        obs_basis = eigvecs[:, ~weak_mask]
    else:
        # 良态或仅预算饥饿时不裁切可观方向，防止误触发子空间零化。
        weak_basis = eigvecs[:, :0]
        obs_basis = eigvecs

    return selected_mask, DegeneracyAnalysis(
        H_candidate=h_candidate,
        H_selected=h_selected,
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        weak_basis_Uw=weak_basis,
        observable_basis_Vf=obs_basis,
        is_degenerate=is_degenerate,
        is_budget_starved=is_budget_starved,
        used_batches=used_batches,
        selected_count=selected_count,
        total_count=total_n,
        early_stopped=early_stopped,
        scale_l0_m=float(length),
        onset=onset,
        prior_strength=(0.05 if config.normalized else 1.0) if config.prior_strength is None else config.prior_strength,
        spectral_ratio=ratio,
    )


def project_observable_subspace_update(
    H_pose: np.ndarray,
    g_pose: np.ndarray,
    prior_info: np.ndarray,
    analysis: DegeneracyAnalysis,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在白化坐标给弱方向加入以零增量为中心的先验，保留激光梯度。

    延续原函数名和返回值，信息阵包含方向性正则项。原生迭代以传播点为中心，
    此处输入的增量已经相对先验，故无需再次平移梯度。
    """
    h_in = _symmetric(np.asarray(H_pose, dtype=np.float64))
    g_in = np.asarray(g_pose, dtype=np.float64)
    p_in = _symmetric(np.asarray(prior_info, dtype=np.float64))
    if h_in.shape != (6, 6) or p_in.shape != (6, 6) or g_in.shape != (6,):
        raise ValueError("H_pose/prior_info 必须为 (6, 6)，g_pose 必须为 (6,)")

    if not analysis.is_degenerate or analysis.weak_basis_Uw.shape[1] == 0:
        dx = -np.linalg.solve(p_in + h_in, g_in)
        return h_in.copy(), g_in.copy(), dx

    basis = analysis.weak_basis_Uw / _scale_diag(analysis.scale_l0_m)[:, None]
    weights = np.zeros(basis.shape[1])
    if analysis.onset > 0 and analysis.selected_count:
        u = np.clip(1.0 - analysis.eigenvalues[:basis.shape[1]] / analysis.onset, 0.0, 1.0)
        weights = analysis.prior_strength * analysis.onset * u**2 * (3.0 - 2.0 * u)
    h_regularized = _symmetric(h_in + (basis * weights) @ basis.T)
    return h_regularized, g_in.copy(), -np.linalg.solve(p_in + h_regularized, g_in)


@dataclass(frozen=True)
class VisualPatchCandidate:
    """待筛选的视觉 Patch 候选及其位姿雅可比与观测质量。"""

    patch_id: int
    position: np.ndarray
    jacobian_pose: np.ndarray
    variance: float | np.ndarray
    quality_score: float

    def __post_init__(self) -> None:
        pos = np.array(self.position, dtype=np.float64, copy=True)
        if pos.shape != (3,):
            raise ValueError(f"position 形状必须为 (3,)，实际为 {pos.shape}")
        object.__setattr__(self, "position", pos)


def score_and_select_visual_patches(
    candidates: Iterable[VisualPatchCandidate],
    analysis: DegeneracyAnalysis,
    config: DegeneracyGuardConfig,
    *,
    map_store: MidtermSpatialMap | None = None,
    submap_id: str | None = None,
    camera_origin: np.ndarray | None = None,
) -> tuple[tuple[VisualPatchCandidate, ...], float]:
    """按完整弱方向灵敏度评分筛选视觉 Patch，拒收低质量并执行空间去重。

    评分公式：``s_j = || R_{V,j}^{-1/2} J_{V,j} D U_w ||_F^2``。
    若全部候选质量低于 ``min_patch_quality`` 或灵敏度不足，允许返回空集。
    提供地图时，候选位置与光心应属于同一子图。打分前复核宿主、当前视线和位置，
    不让隔着镜面或透射边界的旧锚占用预算。无图时只评估临时视觉观测的灵敏度。
    """
    scale_d = _scale_diag(config.scale_l0_m)
    u_w = analysis.weak_basis_Uw
    is_deg = bool(analysis.is_degenerate and u_w.shape[1] > 0)
    budget = config.degenerate_visual_budget if is_deg else config.base_visual_budget
    if budget <= 0:
        return (), 0.0

    if map_store is not None:
        if submap_id is None or camera_origin is None:
            raise ValueError("复核视觉锚需要子图标识和相机光心")
        rows = tuple(candidates)
        refs = map_store.visual_anchors(
            (c.patch_id for c in rows), submap_id=submap_id, camera_origin=camera_origin,
        )
        # 热换后同一编号可能重新绑定到另一个位置，旧雅可比不能继承新点的资格。
        positions = {ref.visual_point_id: ref.local_pos for ref in refs}
        candidates = (c for c in rows if c.patch_id in positions
                      and np.array_equal(c.position, positions[c.patch_id]))

    scored: list[tuple[float, float, VisualPatchCandidate]] = []
    for cand in candidates:
        if not math.isfinite(cand.quality_score) or cand.quality_score < config.min_patch_quality:
            continue
        if not np.isfinite(cand.position).all():
            continue
        j_tilde = _whiten_visual_block(cand.jacobian_pose, cand.variance, scale_d)
        if j_tilde is None:
            continue
        if is_deg:
            sens = j_tilde @ u_w
            score = float(np.sum(sens * sens))
            if score < config.min_weak_sensitivity:
                continue
        else:
            score = float(np.sum(j_tilde * j_tilde))
        scored.append((score, float(cand.quality_score), cand))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2].patch_id))

    selected: list[VisualPatchCandidate] = []
    total_weak_gain = 0.0
    radius = float(config.spatial_dedup_radius_m)
    for score, _, cand in scored:
        if radius > 0.0 and any(float(np.linalg.norm(cand.position - prev.position)) < radius for prev in selected):
            continue
        selected.append(cand)
        if is_deg:
            total_weak_gain += score
        if len(selected) >= budget:
            break
    return tuple(selected), float(total_weak_gain)


def fuse_proprio_velocity_fallback(
    H_combined: np.ndarray,
    g_combined: np.ndarray,
    analysis: DegeneracyAnalysis,
    visual_weak_gain: float,
    proprio_vel_residual_3: np.ndarray,
    proprio_vel_cov_3x3: np.ndarray,
    config: DegeneracyGuardConfig,
    *,
    dt_s: float = 1.0,
    rot_target_source: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """双退化（激光退化且视觉弱方向增益不足）时融合本体速度先验至剩余不可观平移子空间。

    时间窗以秒计，同系一秒为兼容值。若输入来自世界系而平移块在机体系，
    传入 R_wb.T，反向则传 R_wb。位移残差为 dt·R·r，协方差为 dt²·RΣRᵀ。
    不覆盖已可观的平移轴与旋转轴，返回 ``(H_out, g_out, fused)``。
    """
    h_out = _symmetric(np.asarray(H_combined, dtype=np.float64)).copy()
    g_out = np.asarray(g_combined, dtype=np.float64).copy()
    if h_out.shape != (6, 6) or g_out.shape != (6,):
        raise ValueError("H_combined 必须为 (6, 6)，g_combined 必须为 (6,)")
    if not analysis.is_degenerate or analysis.weak_basis_Uw.shape[1] == 0:
        return h_out, g_out, False
    if float(visual_weak_gain) >= config.proprio_dual_degeneracy_gain_min:
        return h_out, g_out, False

    res_v = np.asarray(proprio_vel_residual_3, dtype=np.float64)
    cov_v = np.asarray(proprio_vel_cov_3x3, dtype=np.float64)
    if res_v.shape != (3,) or cov_v.shape != (3, 3):
        raise ValueError("本体速度残差必须为 (3,)，协方差必须为 (3, 3)")
    if not np.isfinite(res_v).all() or not np.isfinite(cov_v).all():
        return h_out, g_out, False

    # 从白化弱基的平移块提取正交基，确保仅约束真正不可观的平移方向。
    u_wt_raw = analysis.weak_basis_Uw[3:6, :]
    u_left, s_vals, _ = np.linalg.svd(u_wt_raw, full_matrices=False)
    keep = s_vals > 1e-6
    if not np.any(keep):
        return h_out, g_out, False
    u_wt = u_left[:, keep]

    displacement, sym_cov = velocity_to_displacement(
        res_v, cov_v, dt_s, np.eye(3) if rot_target_source is None else rot_target_source,
    )
    if float(np.linalg.eigvalsh(sym_cov)[0]) <= 0.0:
        return h_out, g_out, False
    # 先边缘化可观分量再求逆，防止非对角速度协方差把强轴误差带入弱轴。
    weak_cov = u_wt.T @ sym_cov @ u_wt
    info_proj = _symmetric(u_wt @ np.linalg.solve(weak_cov, u_wt.T))
    g_proj = info_proj @ displacement

    h_out[3:6, 3:6] = _symmetric(h_out[3:6, 3:6] + info_proj)
    g_out[3:6] = g_out[3:6] + g_proj
    return h_out, g_out, True


@dataclass(frozen=True)
class FineStructureProtectionResult:
    """细结构保护分析结果，含受保护面元 ID、细体素键与钉住锚点帧。"""

    protected_surface_ids: tuple[int, ...]
    pinned_anchor_frame_ids: tuple[int, ...]
    fine_voxel_keys: tuple[tuple[int, int, int], ...]
    scarce_surface_ids: tuple[int, ...]
    weak_sensitive_surface_ids: tuple[int, ...]
    normal_ratios: dict[int, float]
    survival_counts: dict[int, int] = field(default_factory=dict)


class FineStructureProtector:
    """统计局部窗口表面法向分布，保护门框/拐角/柱体稀缺面元与走廊入口良态锚点帧。"""

    def __init__(
        self,
        config: DegeneracyGuardConfig | None = None,
        *,
        weak_normal_sensitivity_min: float = 0.25,
        min_survival_keyframes: int = 2,
    ) -> None:
        """指定时序保护所需的连续观测关键帧数。"""
        if type(min_survival_keyframes) is not int or min_survival_keyframes < 1:
            raise ValueError("min_survival_keyframes 必须为正整数")
        self.min_survival_keyframes = min_survival_keyframes
        self._keyframe_id: int | None = None
        self._previous: dict[int, tuple[SurfaceElement, int]] = {}
        self._current: dict[int, tuple[SurfaceElement, int]] = {}
        self.config = DegeneracyGuardConfig() if config is None else config
        self.weak_normal_sensitivity_min = float(weak_normal_sensitivity_min)
        self._last_healthy_frame_id: int | None = None
        self._pinned_anchor_frame_ids: tuple[int, ...] = ()

    @property
    def pinned_anchor_frame_ids(self) -> tuple[int, ...]:
        """当前退化段需要钉住的走廊入口良态锚点帧 ID。"""
        return self._pinned_anchor_frame_ids

    def update_frame_health(
        self,
        frame_id: int,
        is_degenerate: bool,
        *,
        is_budget_starved: bool = False,
    ) -> tuple[int, ...]:
        """根据帧健康状态维护退化走廊入口最后一帧良态关键帧。"""
        fid = int(frame_id)
        if not is_degenerate and not is_budget_starved:
            self._last_healthy_frame_id = fid
            self._pinned_anchor_frame_ids = ()
        elif is_degenerate and not self._pinned_anchor_frame_ids and self._last_healthy_frame_id is not None:
            self._pinned_anchor_frame_ids = (self._last_healthy_frame_id,)
        return self._pinned_anchor_frame_ids

    def _fine_voxel_key(self, point: np.ndarray) -> tuple[int, int, int]:
        inv_v = 1.0 / self.config.fine_voxel_size
        return (
            int(math.floor(float(point[0]) * inv_v)),
            int(math.floor(float(point[1]) * inv_v)),
            int(math.floor(float(point[2]) * inv_v)),
        )

    @staticmethod
    def _normal_bin(normal: np.ndarray) -> int:
        dots = np.abs(_HEMISPHERE_DIRS @ normal)
        return int(np.argmax(dots))

    def _update_survival(self, keyframe_id: int, active: list[SurfaceElement]) -> dict[int, int]:
        """按当前关键帧的完整观测重算计数，同帧重试不累加，回放倒退时重置。"""
        if self._keyframe_id != keyframe_id:
            advancing = self._keyframe_id is not None and keyframe_id > self._keyframe_id
            self._previous = self._current if advancing else {}
            self._keyframe_id = keyframe_id
        self._current = {}
        counts = {}
        for surf in active:
            sid = surf.surface_id
            if keyframe_id not in surf.source_frames or surf.last_free_ns > surf.last_hit_ns:
                counts[sid] = 0
                continue
            anchor, count = self._previous.get(sid, (surf, 0))
            # 对照首次命中位置，防止逐帧微移的边缘借相邻帧相似性长期累积。
            if count and (
                anchor.submap_id != surf.submap_id
                or np.linalg.norm(anchor.center - surf.center) > self.config.fine_voxel_size / 2
                or self._normal_bin(anchor.normal) != self._normal_bin(surf.normal)
            ):
                anchor, count = surf, 0
            counts[sid] = count + 1
            self._current[sid] = (anchor, count + 1)
        return counts

    def static_candidate_mask(
        self, surface_ids: np.ndarray, *, dynamic_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """把上一轮完整关键帧的生存计数映射到当前匹配行，另行剔除动态簇。

        仅依赖已提交的观测，可在当前帧组装候选信息阵前调用。未建档或短命面元
        不贡献可观测性。动态掩码按匹配行给出，避免同一面元上的行人被当作墙。
        """
        ids = np.asarray(surface_ids)
        if ids.ndim != 1:
            raise ValueError("面元编号必须为一维数组")
        keep = np.fromiter((sid in self._current and self._current[sid][1] >= self.min_survival_keyframes
                            for sid in ids), dtype=bool, count=len(ids))
        if dynamic_mask is not None:
            dynamic = np.asarray(dynamic_mask)
            if dynamic.shape != ids.shape or dynamic.dtype != np.bool_:
                raise ValueError("动态簇掩码必须与面元编号逐行对应且为布尔量")
            keep &= ~dynamic
        return keep

    def select_static_matches(
        self,
        jacobians_6: np.ndarray,
        residuals: np.ndarray | None,
        variances: float | np.ndarray,
        *,
        segmentation: DynamicSegmentationResult,
        surface_ids: np.ndarray,
        point_indices: np.ndarray,
        tracking: ShadowStepOutput | None = None,
        point_ranges_m: np.ndarray | None = None,
        prev_degenerate: bool = False,
    ) -> tuple[np.ndarray, DegeneracyAnalysis]:
        """按关联前的点序读取本帧占据与确认移动掩码，按匹配行返回选点结果。

        point_indices 指向送入球面占据引擎的点列。遮挡、丢配和重排都会打破
        点列与残差行的一一对应。候选实例号及原始光流都不参与动静裁决。
        """
        indices = np.asarray(point_indices)
        if (indices.dtype.kind not in "iu" or indices.shape != (len(jacobians_6),)
                or np.any(indices < 0) or np.any(indices >= len(segmentation.dynamic_mask))):
            raise ValueError("每一行匹配必须提供本帧有效的源点下标")
        dynamic = segmentation.dynamic_mask[indices]
        if tracking is not None:
            # 固定线数的扫描可能连续多帧等长，异步到达的上一帧掩码不能按下标复用。
            if tracking.stamp_ns is not None and tracking.stamp_ns != segmentation.stamp_ns:
                raise ValueError("确认移动掩码与占据分割必须同戳")
            if tracking.confirmed_delete_mask.shape != segmentation.dynamic_mask.shape:
                raise ValueError("确认移动掩码与占据分割必须对应同一帧点序")
            dynamic |= tracking.confirmed_delete_mask[indices]
        if segmentation.evicted_surface_ids:
            dynamic |= np.isin(surface_ids, segmentation.evicted_surface_ids)
        keep = self.static_candidate_mask(surface_ids, dynamic_mask=dynamic)
        return dalio_incremental_select(
            jacobians_6, residuals, variances, self.config, static_mask=keep,
            point_ranges_m=point_ranges_m, prev_degenerate=prev_degenerate,
        )

    def protect_surfaces(
        self,
        surfaces: Iterable[SurfaceElement],
        analysis: DegeneracyAnalysis,
        *,
        extra_pinned_frame_ids: Iterable[int] = (),
        keyframe_id: int | None = None,
    ) -> FineStructureProtectionResult:
        """识别稀缺或弱轴敏感的面元，返回保护名单与锚点帧。

        传入关键帧编号时，每帧提交一次完整列表（含空帧），面元需有稳定身份，
        且 source_frames 包含当帧才能续计。省略编号时仅做单帧分析，不改变生存计数。
        """
        active = [s for s in surfaces if s.active]
        counts = {}
        if keyframe_id is not None:
            counts = self._update_survival(keyframe_id, active)
            active = [s for s in active if counts[s.surface_id] >= self.min_survival_keyframes]
        pinned = tuple(dict.fromkeys((*self._pinned_anchor_frame_ids, *(int(f) for f in extra_pinned_frame_ids))))
        if not active:
            return FineStructureProtectionResult((), pinned, (), (), (), {}, counts)

        bins: dict[int, int] = {}
        surf_bin: dict[int, int] = {}
        for surf in active:
            b = self._normal_bin(surf.normal)
            surf_bin[surf.surface_id] = b
            bins[b] = bins.get(b, 0) + 1
        total = float(len(active))

        u_wt = analysis.weak_basis_Uw[3:6, :] if (analysis.is_degenerate and analysis.weak_basis_Uw.shape[1] > 0) else None
        scarce_ids: list[int] = []
        weak_ids: list[int] = []
        protected_ids: set[int] = set()
        fine_keys: set[tuple[int, int, int]] = set()
        normal_ratios: dict[int, float] = {}

        for surf in sorted(active, key=lambda s: s.surface_id):
            ratio = bins[surf_bin[surf.surface_id]] / total
            normal_ratios[surf.surface_id] = ratio
            is_scarce = ratio < self.config.scarce_normal_ratio_max
            is_weak_sens = False
            if u_wt is not None:
                proj = u_wt.T @ surf.normal
                is_weak_sens = float(np.dot(proj, proj)) >= self.weak_normal_sensitivity_min
            if is_scarce:
                scarce_ids.append(surf.surface_id)
            if is_weak_sens:
                weak_ids.append(surf.surface_id)
            if is_scarce or is_weak_sens:
                protected_ids.add(surf.surface_id)
                fine_keys.add(self._fine_voxel_key(surf.center))

        return FineStructureProtectionResult(
            protected_surface_ids=tuple(sorted(protected_ids)),
            pinned_anchor_frame_ids=pinned,
            fine_voxel_keys=tuple(sorted(fine_keys)),
            scarce_surface_ids=tuple(scarce_ids),
            weak_sensitive_surface_ids=tuple(weak_ids),
            normal_ratios=normal_ratios,
            survival_counts=counts,
        )
