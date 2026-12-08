"""Pure CPU geometry & kinematics: background shift, 3D Slab rays, Kabsch, articulation, skeleton."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.pose_graph import (
    hat,
    invert,
    project_so3,
)

from ..core import validate_rigid_pose
from .types import (
    ArticulatedJointModel,
    BackgroundShiftEstimate,
    FourDTrackingConfig,
    PersonSegmentedSkeleton,
    RayClearingEvidence,
    RigidBodyModel,
    _aabb_corners_local,
    _finite_vec3,
    _normalize_vec3,
    _positive_vec3,
)

# ---------------------------------------------------------------------------
# Pure Geometry: Static Background Shift, Slab Ray-AABB, Kabsch, Articulation
# ---------------------------------------------------------------------------


def estimate_background_shift(
    prev_world_points: np.ndarray,
    curr_world_points: np.ndarray,
    *,
    pose_revision: int = 0,
    outlier_mad_scale: float = 3.0,
) -> BackgroundShiftEstimate:
    """Estimate common static background translation ``delta_t_bg = median(curr - prev)``."""
    p0 = np.asarray(prev_world_points, dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(curr_world_points, dtype=np.float64).reshape(-1, 3)
    if p0.shape != p1.shape or len(p0) == 0:
        return BackgroundShiftEstimate(
            translation_xyz=(0.0, 0.0, 0.0),
            residual_rms_m=0.0,
            num_anchors=0,
            pose_revision=int(pose_revision),
            is_valid=False,
        )
    diffs = p1 - p0
    med = np.median(diffs, axis=0)
    err_norms = np.linalg.norm(diffs - med[None, :], axis=1)
    mad = float(np.median(err_norms))
    if mad > 1e-6 and len(diffs) >= 4:
        inliers = err_norms <= max(0.05, outlier_mad_scale * mad)
        if np.any(inliers):
            shift = np.median(diffs[inliers], axis=0)
            rms = float(np.sqrt(np.mean(np.sum((diffs[inliers] - shift[None, :]) ** 2, axis=1))))
            return BackgroundShiftEstimate(
                translation_xyz=(float(shift[0]), float(shift[1]), float(shift[2])),
                residual_rms_m=rms,
                num_anchors=int(np.count_nonzero(inliers)),
                pose_revision=int(pose_revision),
                is_valid=True,
            )
    rms = float(np.sqrt(np.mean(np.sum((diffs - med[None, :]) ** 2, axis=1))))
    return BackgroundShiftEstimate(
        translation_xyz=(float(med[0]), float(med[1]), float(med[2])),
        residual_rms_m=rms,
        num_anchors=int(len(diffs)),
        pose_revision=int(pose_revision),
        is_valid=True,
    )


def ray_aabb_slab_intersect(
    origins: np.ndarray,
    directions: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 3D Ray-AABB intersection via Kay-Kajiya Slab algorithm.

    Returns ``(hit_mask, t_enter, t_exit)`` with ``t_enter >= 0.0`` for forward hits.
    """
    orig = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    bmin = np.asarray(box_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(box_max, dtype=np.float64).reshape(3)
    n = len(orig)
    if n == 0:
        empty_b = np.zeros((0,), dtype=bool)
        empty_f = np.zeros((0,), dtype=np.float64)
        return empty_b, empty_f, empty_f

    t_min = np.zeros((n,), dtype=np.float64)
    t_max = np.full((n,), np.inf, dtype=np.float64)
    valid = np.ones((n,), dtype=bool)

    for axis in range(3):
        d = dirs[:, axis]
        o = orig[:, axis]
        parallel = np.abs(d) <= 1e-12
        outside_slab = parallel & ((o < bmin[axis]) | (o > bmax[axis]))
        valid &= ~outside_slab

        non_p = ~parallel
        if np.any(non_p):
            inv_d = np.zeros((n,), dtype=np.float64)
            inv_d[non_p] = 1.0 / d[non_p]
            t1 = (bmin[axis] - o) * inv_d
            t2 = (bmax[axis] - o) * inv_d
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            t_min[non_p] = np.maximum(t_min[non_p], t_lo[non_p])
            t_max[non_p] = np.minimum(t_max[non_p], t_hi[non_p])

    hit_mask = valid & (t_max >= np.maximum(0.0, t_min)) & (t_max > 0.0)
    t_enter = np.where(hit_mask, np.maximum(0.0, t_min), np.nan)
    t_exit = np.where(hit_mask, t_max, np.nan)
    return hit_mask, t_enter, t_exit


def evaluate_free_ray_visibility(
    *,
    instance_id: str,
    observation_id: str,
    observation_time_ns: int,
    system_learned_ns: int,
    pose_revision: int,
    box_center_world: Sequence[float],
    box_extent_xyz: Sequence[float],
    ray_origins_world: np.ndarray,
    ray_hits_world: np.ndarray,
    box_rotation_world: np.ndarray | None = None,
    config: FourDTrackingConfig | None = None,
    frustum: Mapping[str, Any] | None = None,
) -> RayClearingEvidence:
    """Determine ``present_measured | not_visible | observed_empty_at_old_pose`` via oriented Slab."""
    cfg = config or FourDTrackingConfig()
    center = np.asarray(_finite_vec3(box_center_world, "box_center_world"), dtype=np.float64)
    extent = np.asarray(_positive_vec3(box_extent_xyz, "box_extent_xyz"), dtype=np.float64)
    if box_rotation_world is not None:
        R_wo = project_so3(np.asarray(box_rotation_world, dtype=np.float64).reshape(3, 3))
    else:
        R_wo = np.eye(3, dtype=np.float64)

    full_half = 0.5 * extent
    core_half = np.maximum(cfg.min_core_half_m, full_half * cfg.core_box_scale)
    core_half = np.minimum(core_half, full_half)
    full_min, full_max = -full_half, full_half
    core_min, core_max = -core_half, core_half

    in_fov = True
    within_range = True
    if frustum is not None:
        cam_pos = np.asarray(frustum["origin_world"], dtype=np.float64).reshape(3)
        cam_fwd = _normalize_vec3(frustum["forward_world"], "frustum.forward_world")
        hfov_rad = math.radians(float(frustum.get("hfov_deg", 90.0)))
        max_range = float(frustum.get("max_range_m", 15.0))
        delta = center - cam_pos
        dist = float(np.linalg.norm(delta))
        within_range = dist <= max_range
        if dist > 1e-6:
            cos_ang = float(np.clip(np.dot(delta / dist, cam_fwd), -1.0, 1.0))
            in_fov = math.acos(cos_ang) <= 0.5 * hfov_rad + 0.05

    orig = np.asarray(ray_origins_world, dtype=np.float64).reshape(-1, 3)
    hits = np.asarray(ray_hits_world, dtype=np.float64).reshape(-1, 3)
    if len(orig) == 1 and len(hits) > 1:
        orig = np.repeat(orig, len(hits), axis=0)
    if orig.shape != hits.shape or len(hits) == 0 or not in_fov or not within_range:
        return RayClearingEvidence(
            instance_id=instance_id,
            observation_id=observation_id,
            observation_time_ns=observation_time_ns,
            system_learned_ns=system_learned_ns,
            pose_revision=pose_revision,
            total_rays_cast=int(len(hits)),
            hitting_rays=0,
            clearing_rays=0,
            occluded_before_box_rays=0,
            in_fov=in_fov,
            within_range=within_range,
            outcome="not_visible",
        )

    vecs = hits - orig
    ranges = np.linalg.norm(vecs, axis=1)
    valid_r = np.isfinite(ranges) & (ranges > cfg.ray_start_skip_m)
    if not np.any(valid_r):
        return RayClearingEvidence(
            instance_id=instance_id,
            observation_id=observation_id,
            observation_time_ns=observation_time_ns,
            system_learned_ns=system_learned_ns,
            pose_revision=pose_revision,
            total_rays_cast=int(len(hits)),
            hitting_rays=0,
            clearing_rays=0,
            occluded_before_box_rays=0,
            in_fov=in_fov,
            within_range=within_range,
            outcome="not_visible",
        )

    orig_v = orig[valid_r]
    hits_v = hits[valid_r]
    ranges_v = ranges[valid_r]
    # Transform rays into object-centered local frame so rotated OBBs align with axes
    orig_local = (orig_v - center[None, :]) @ R_wo
    hits_local = (hits_v - center[None, :]) @ R_wo
    dirs_local = (hits_local - orig_local) / ranges_v[:, None]

    hit_full, t_en_full, t_ex_full = ray_aabb_slab_intersect(orig_local, dirs_local, full_min, full_max)
    hit_core, t_en_core, t_ex_core = ray_aabb_slab_intersect(orig_local, dirs_local, core_min, core_max)

    tol = cfg.ray_surface_tolerance_m
    hitting_rays = 0
    clearing_rays = 0
    occluded_rays = 0

    for i in range(len(orig_v)):
        r = float(ranges_v[i])
        if hit_full[i]:
            te_f = float(t_en_full[i])
            tx_f = float(t_ex_full[i])
            if te_f - tol <= r <= tx_f + tol:
                hitting_rays += 1
                continue
        if hit_core[i]:
            te_c = float(t_en_core[i])
            tx_c = float(t_ex_core[i])
            if tx_c <= cfg.ray_start_skip_m:
                continue
            if r < te_c - tol:
                occluded_rays += 1
            elif (r - tol) >= tx_c:
                clearing_rays += 1

    if hitting_rays >= cfg.min_hitting_rays:
        outcome = "present_measured"
    elif clearing_rays >= cfg.min_clearing_rays and hitting_rays == 0:
        outcome = "observed_empty_at_old_pose"
    else:
        outcome = "not_visible"

    return RayClearingEvidence(
        instance_id=instance_id,
        observation_id=observation_id,
        observation_time_ns=observation_time_ns,
        system_learned_ns=system_learned_ns,
        pose_revision=pose_revision,
        total_rays_cast=int(len(orig_v)),
        hitting_rays=hitting_rays,
        clearing_rays=clearing_rays,
        occluded_before_box_rays=occluded_rays,
        in_fov=in_fov,
        within_range=within_range,
        outcome=outcome,
    )


def fit_rigid_se3_kabsch(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit exact 3D rigid ``T_dst_src in SE(3)`` via Kabsch SVD; returns ``(T, rms_m)``."""
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 3)
    if src.shape != dst.shape or len(src) < 3:
        raise ValueError("Kabsch SE(3) requires >= 3 corresponding 3D points")
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt_fix = Vt.copy()
        Vt_fix[-1, :] *= -1.0
        R = Vt_fix.T @ U.T
    R = project_so3(R)
    t = mu_d - R @ mu_s
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = src @ R.T + t[None, :]
    rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return T, rms


def _pose_points_rmse(
    poses_pred: Sequence[np.ndarray],
    poses_gt: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
) -> float:
    sq_errs: list[np.ndarray] = []
    for T_p, T_g in zip(poses_pred, poses_gt):
        pts_p = sample_points_local @ T_p[:3, :3].T + T_p[:3, 3]
        pts_g = sample_points_local @ T_g[:3, :3].T + T_g[:3, 3]
        sq_errs.append(np.sum((pts_p - pts_g) ** 2, axis=1))
    if not sq_errs:
        return 0.0
    return float(np.sqrt(np.mean(np.concatenate(sq_errs))))


def fit_rigid_body_model(
    timestamps_ns: Sequence[int],
    poses_world: Sequence[np.ndarray],
    *,
    sample_points_local: np.ndarray | None = None,
) -> RigidBodyModel:
    """Estimate constant-twist SE(3) rigid velocity model from timestamped poses."""
    if len(timestamps_ns) != len(poses_world) or len(timestamps_ns) == 0:
        raise ValueError("timestamps_ns and poses_world must have equal non-zero length")
    pts = sample_points_local if sample_points_local is not None else _aabb_corners_local((0.6, 0.6, 0.8))
    if len(timestamps_ns) == 1:
        T0 = validate_rigid_pose(poses_world[0])
        return RigidBodyModel(
            ref_time_ns=int(timestamps_ns[0]),
            T_world_ref=T0,
            linear_velocity_mps=(0.0, 0.0, 0.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
            fit_rms_m=0.0,
        )

    order = sorted(range(len(timestamps_ns)), key=lambda i: int(timestamps_ns[i]))
    ts = [int(timestamps_ns[i]) for i in order]
    Ps = [validate_rigid_pose(poses_world[i]) for i in order]
    t_ref = ts[-1]
    dt_arr = np.asarray([(t - t_ref) * 1e-9 for t in ts], dtype=np.float64)
    centers = np.vstack([P[:3, 3] for P in Ps])

    A = np.column_stack([np.ones(len(dt_arr)), dt_arr])
    coef, _, _, _ = np.linalg.lstsq(A, centers, rcond=None)
    p_ref = coef[0]
    v_lin = coef[1]

    omega_accum = np.zeros(3, dtype=np.float64)
    dt_total = 0.0
    for k in range(len(Ps) - 1):
        dt_k = (ts[k + 1] - ts[k]) * 1e-9
        if dt_k <= 1e-6:
            continue
        dR = Ps[k + 1][:3, :3] @ Ps[k][:3, :3].T
        rotvec = Rotation.from_matrix(dR).as_rotvec()
        omega_accum += rotvec
        dt_total += dt_k
    omega = omega_accum / dt_total if dt_total > 1e-6 else np.zeros(3, dtype=np.float64)

    T_ref = Ps[-1].copy()
    T_ref[:3, 3] = p_ref
    model = RigidBodyModel(
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        linear_velocity_mps=(float(v_lin[0]), float(v_lin[1]), float(v_lin[2])),
        angular_velocity_rad_s=(float(omega[0]), float(omega[1]), float(omega[2])),
        fit_rms_m=0.0,
    )
    preds = [model.predict_pose(t) for t in ts]
    rms = _pose_points_rmse(preds, Ps, pts)
    return RigidBodyModel(
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        linear_velocity_mps=model.linear_velocity_mps,
        angular_velocity_rad_s=model.angular_velocity_rad_s,
        fit_rms_m=rms,
    )


def _fit_revolute_candidate(
    train_t: Sequence[int],
    train_poses: Sequence[np.ndarray],
    held_t: Sequence[int],
    held_poses: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
    static_rmse: float,
    rigid_rmse: float,
    cfg: FourDTrackingConfig,
) -> ArticulatedJointModel | None:
    T0 = train_poses[0]
    T0_inv = invert(T0)
    rels = [T @ T0_inv for T in train_poses]
    rotvecs = np.vstack([Rotation.from_matrix(Tr[:3, :3]).as_rotvec() for Tr in rels])
    rot_mags = np.linalg.norm(rotvecs, axis=1)
    if float(np.max(rot_mags)) < 0.05:
        return None

    sig_vecs = rotvecs[rot_mags > 0.03]
    _, _, Vt = np.linalg.svd(sig_vecs, full_matrices=False)
    axis = Vt[0] / max(1e-12, float(np.linalg.norm(Vt[0])))
    if float(np.sum(sig_vecs @ axis)) < 0.0:
        axis = -axis

    # Extract signed rotation angles around axis using Rodrigues trace identities
    ax_hat = hat(axis)
    proj_perp = np.eye(3, dtype=np.float64) - np.outer(axis, axis)
    angles_raw = np.zeros(len(rels), dtype=np.float64)
    for k, Tr in enumerate(rels):
        Rk = Tr[:3, :3]
        sin_th = 0.5 * float(np.trace(ax_hat.T @ Rk))
        cos_th = 0.5 * float(np.trace(proj_perp @ Rk))
        angles_raw[k] = math.atan2(sin_th, cos_th)
    angles = np.unwrap(angles_raw)
    excursion = float(np.max(angles) - np.min(angles))

    # Solve hinge origin from (I - R_k) p_axis = t_k with axial gauge at T0 center
    A_rows = []
    b_rows = []
    for Tr in rels[1:]:
        A_rows.append(np.eye(3, dtype=np.float64) - Tr[:3, :3])
        b_rows.append(Tr[:3, 3])
    A_rows.append(axis[None, :])
    b_rows.append(np.array([float(axis @ T0[:3, 3])], dtype=np.float64))
    p_axis, _, _, _ = np.linalg.lstsq(np.vstack(A_rows), np.concatenate(b_rows), rcond=None)

    t_ref = int(train_t[0])
    dt_train = np.asarray([(t - t_ref) * 1e-9 for t in train_t], dtype=np.float64)
    A_t = np.column_stack([np.ones(len(dt_train)), dt_train])
    q_coef, _, _, _ = np.linalg.lstsq(A_t, angles, rcond=None)
    q0, q_rate = float(q_coef[0]), float(q_coef[1])

    cand = ArticulatedJointModel(
        model_kind="articulated_revolute",
        ref_time_ns=t_ref,
        T_world_ref=T0,
        axis_origin_world=(float(p_axis[0]), float(p_axis[1]), float(p_axis[2])),
        axis_dir_world=(float(axis[0]), float(axis[1]), float(axis[2])),
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=0.0,
        heldout_rmse_m=0.0,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=False,
    )
    train_rmse = _pose_points_rmse([cand.predict_pose(t) for t in train_t], train_poses, sample_points_local)
    held_rmse = _pose_points_rmse([cand.predict_pose(t) for t in held_t], held_poses, sample_points_local)

    best_base = min(static_rmse, rigid_rmse)
    reason = ""
    promoted = True
    if excursion < cfg.min_revolute_excursion_rad:
        promoted = False
        reason = f"insufficient_angular_excursion:{excursion:.4f}<{cfg.min_revolute_excursion_rad:.4f}"
    elif train_rmse > cfg.max_articulation_train_rmse_m:
        promoted = False
        reason = f"high_train_rmse:{train_rmse:.4f}"
    elif held_rmse > cfg.max_articulation_heldout_rmse_m:
        promoted = False
        reason = f"high_heldout_rmse:{held_rmse:.4f}"
    elif held_rmse > (1.0 - cfg.min_heldout_improvement_ratio) * best_base or (
        best_base - held_rmse
    ) < cfg.min_heldout_abs_improvement_m:
        promoted = False
        reason = f"did_not_beat_baselines:art={held_rmse:.4f},base={best_base:.4f}"

    return ArticulatedJointModel(
        model_kind="articulated_revolute",
        ref_time_ns=t_ref,
        T_world_ref=T0,
        axis_origin_world=cand.axis_origin_world,
        axis_dir_world=cand.axis_dir_world,
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=train_rmse,
        heldout_rmse_m=held_rmse,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=promoted,
        rejection_reason=reason,
    )


def _fit_prismatic_candidate(
    train_t: Sequence[int],
    train_poses: Sequence[np.ndarray],
    held_t: Sequence[int],
    held_poses: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
    static_rmse: float,
    rigid_rmse: float,
    cfg: FourDTrackingConfig,
) -> ArticulatedJointModel | None:
    T0 = train_poses[0]
    centers = np.vstack([T[:3, 3] for T in train_poses])
    mean_center = np.mean(centers, axis=0)
    centered = centers - mean_center[None, :]
    disp_mags = np.linalg.norm(centered, axis=1)
    if float(np.max(disp_mags)) < 0.03:
        return None

    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    axis = Vt[0] / max(1e-12, float(np.linalg.norm(Vt[0])))
    if float(np.dot(centers[-1] - centers[0], axis)) < 0.0:
        axis = -axis

    rot_excursion = max(
        float(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec()))
        for T in train_poses
    )

    # Denoise reference frame across all training poses instead of anchoring on noisy frame 0
    R_mean = project_so3(np.sum([T[:3, :3] for T in train_poses], axis=0))
    proj_along = centered @ axis
    perp_anchors = centers - np.outer(proj_along, axis)
    anchor_pos = np.mean(perp_anchors, axis=0)
    perp_rms = float(np.sqrt(np.mean(np.sum((perp_anchors - anchor_pos[None, :]) ** 2, axis=1))))
    T_ref = np.eye(4, dtype=np.float64)
    T_ref[:3, :3] = R_mean
    T_ref[:3, 3] = anchor_pos

    disp = (centers - anchor_pos[None, :]) @ axis
    excursion = float(np.max(disp) - np.min(disp))

    t_ref = int(train_t[0])
    dt_train = np.asarray([(t - t_ref) * 1e-9 for t in train_t], dtype=np.float64)
    A_t = np.column_stack([np.ones(len(dt_train)), dt_train])
    q_coef, _, _, _ = np.linalg.lstsq(A_t, disp, rcond=None)
    q0, q_rate = float(q_coef[0]), float(q_coef[1])

    cand = ArticulatedJointModel(
        model_kind="articulated_prismatic",
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        axis_origin_world=(float(anchor_pos[0]), float(anchor_pos[1]), float(anchor_pos[2])),
        axis_dir_world=(float(axis[0]), float(axis[1]), float(axis[2])),
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=0.0,
        heldout_rmse_m=0.0,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=False,
    )
    train_rmse = _pose_points_rmse([cand.predict_pose(t) for t in train_t], train_poses, sample_points_local)
    held_rmse = _pose_points_rmse([cand.predict_pose(t) for t in held_t], held_poses, sample_points_local)

    reason = ""
    promoted = True
    # Prismatic promotion requires linear excursion >= threshold, negligible rotation
    # & off-axis drift, significant gain over static, and matching/beating rigid_6dof
    # (1-DoF parsimony dominates 6-DoF rigid twist on a 1D rail).
    if excursion < cfg.min_prismatic_excursion_m:
        promoted = False
        reason = f"insufficient_linear_excursion:{excursion:.4f}<{cfg.min_prismatic_excursion_m:.4f}"
    elif rot_excursion > cfg.max_prismatic_rot_rad:
        promoted = False
        reason = f"excessive_rotation_for_prismatic:{rot_excursion:.4f}>{cfg.max_prismatic_rot_rad:.4f}"
    elif perp_rms > 0.03:
        promoted = False
        reason = f"off_axis_drift_for_prismatic:{perp_rms:.4f}>0.03"
    elif train_rmse > cfg.max_articulation_train_rmse_m:
        promoted = False
        reason = f"high_train_rmse:{train_rmse:.4f}"
    elif held_rmse > cfg.max_articulation_heldout_rmse_m:
        promoted = False
        reason = f"high_heldout_rmse:{held_rmse:.4f}"
    elif held_rmse > (1.0 - cfg.min_heldout_improvement_ratio) * static_rmse or (
        static_rmse - held_rmse
    ) < cfg.min_heldout_abs_improvement_m:
        promoted = False
        reason = f"did_not_beat_static:art={held_rmse:.4f},static={static_rmse:.4f}"
    elif held_rmse > rigid_rmse + 1e-3:
        promoted = False
        reason = f"worse_than_rigid:art={held_rmse:.4f},rigid={rigid_rmse:.4f}"

    return ArticulatedJointModel(
        model_kind="articulated_prismatic",
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        axis_origin_world=cand.axis_origin_world,
        axis_dir_world=cand.axis_dir_world,
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=train_rmse,
        heldout_rmse_m=held_rmse,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=promoted,
        rejection_reason=reason,
    )


def fit_articulated_model_with_heldout_gate(
    timestamps_ns: Sequence[int],
    poses_world: Sequence[np.ndarray],
    *,
    extent_xyz: Sequence[float] = (0.9, 0.12, 2.0),
    config: FourDTrackingConfig | None = None,
) -> ArticulatedJointModel | None:
    """Fit revolute/prismatic joint models and promote ONLY if held-out gate passes."""
    cfg = config or FourDTrackingConfig()
    if len(timestamps_ns) != len(poses_world) or len(timestamps_ns) < cfg.min_articulation_samples:
        return None

    order = sorted(range(len(timestamps_ns)), key=lambda i: int(timestamps_ns[i]))
    ts = [int(timestamps_ns[i]) for i in order]
    Ps = [validate_rigid_pose(poses_world[i]) for i in order]

    n_held = max(2, len(ts) // 3)
    n_held = min(n_held, len(ts) - 3)
    n_train = len(ts) - n_held
    train_t, held_t = ts[:n_train], ts[n_train:]
    train_p, held_p = Ps[:n_train], Ps[n_train:]

    sample_pts = _aabb_corners_local(extent_xyz)
    static_rmse = _pose_points_rmse([train_p[-1]] * len(held_p), held_p, sample_pts)
    rigid_train = fit_rigid_body_model(train_t, train_p, sample_points_local=sample_pts)
    rigid_rmse = _pose_points_rmse(
        [rigid_train.predict_pose(t) for t in held_t],
        held_p,
        sample_pts,
    )

    rev = _fit_revolute_candidate(
        train_t, train_p, held_t, held_p, sample_pts, static_rmse, rigid_rmse, cfg
    )
    pri = _fit_prismatic_candidate(
        train_t, train_p, held_t, held_p, sample_pts, static_rmse, rigid_rmse, cfg
    )

    promoted_cands = [c for c in (rev, pri) if c is not None and c.promoted]
    if promoted_cands:
        promoted_cands.sort(key=lambda c: c.heldout_rmse_m)
        return promoted_cands[0]

    # Return best rejected candidate if one was fitted so callers can inspect rejection_reason
    cands = [c for c in (rev, pri) if c is not None]
    if not cands:
        return None
    cands.sort(key=lambda c: c.heldout_rmse_m)
    return cands[0]


def fit_person_segmented_skeleton(
    points_world: np.ndarray,
    *,
    observation_id: str,
    observation_time_ns: int,
    config: FourDTrackingConfig | None = None,
) -> PersonSegmentedSkeleton | None:
    """Build segmented pedestrian skeleton ONLY when full torso and lower-limb points exist."""
    cfg = config or FourDTrackingConfig()
    if not cfg.enable_articulated_person_skeleton:
        return None
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) < cfg.min_person_skeleton_points or not np.all(np.isfinite(pts)):
        return None

    z_min = float(np.min(pts[:, 2]))
    z_max = float(np.max(pts[:, 2]))
    height = z_max - z_min
    if height < cfg.min_person_height_m:
        return None

    u_z = (pts[:, 2] - z_min) / height
    head_mask = u_z >= 0.78
    torso_mask = (u_z >= 0.42) & (u_z < 0.78)
    legs_mask = u_z <= 0.38
    if (
        int(np.count_nonzero(head_mask)) < 2
        or int(np.count_nonzero(torso_mask)) < cfg.min_person_band_points
        or int(np.count_nonzero(legs_mask)) < cfg.min_person_band_points
    ):
        return None

    # Determine lateral body axis from torso/overall XY PCA
    torso_pts = pts[torso_mask]
    torso_center = np.mean(torso_pts, axis=0)
    xy_rel = pts[:, :2] - torso_center[:2]
    cov = np.cov(xy_rel.T) if len(pts) >= 4 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lateral_xy = eigvecs[:, int(np.argmax(eigvals))]
    lateral_coord = xy_rel @ lateral_xy

    def _seg_summary(mask: np.ndarray) -> dict[str, Any]:
        sub = pts[mask]
        c = np.mean(sub, axis=0)
        ext = np.maximum(0.08, np.max(sub, axis=0) - np.min(sub, axis=0))
        return {
            "center_world_xyz": [round(float(v), 5) for v in c],
            "extent_xyz": [round(float(v), 5) for v in ext],
            "point_count": int(len(sub)),
        }

    arms_band = (u_z >= 0.45) & (u_z <= 0.76)
    arm_thresh = max(0.14, 0.35 * float(np.std(lateral_coord[torso_mask])))
    left_arm_mask = arms_band & (lateral_coord > arm_thresh)
    right_arm_mask = arms_band & (lateral_coord < -arm_thresh)
    core_torso_mask = torso_mask & (~left_arm_mask) & (~right_arm_mask)
    if int(np.count_nonzero(core_torso_mask)) < 2:
        core_torso_mask = torso_mask

    left_leg_mask = legs_mask & (lateral_coord >= 0.0)
    right_leg_mask = legs_mask & (lateral_coord < 0.0)
    if int(np.count_nonzero(left_leg_mask)) == 0 or int(np.count_nonzero(right_leg_mask)) == 0:
        return None

    segments: dict[str, dict[str, Any]] = {
        "head": _seg_summary(head_mask),
        "torso": _seg_summary(core_torso_mask),
        "left_leg": _seg_summary(left_leg_mask),
        "right_leg": _seg_summary(right_leg_mask),
    }
    if int(np.count_nonzero(left_arm_mask)) > 0:
        segments["left_arm"] = _seg_summary(left_arm_mask)
    if int(np.count_nonzero(right_arm_mask)) > 0:
        segments["right_arm"] = _seg_summary(right_arm_mask)

    pelvis = np.mean(pts[(u_z >= 0.38) & (u_z <= 0.48)], axis=0) if np.any((u_z >= 0.38) & (u_z <= 0.48)) else torso_center - [0.0, 0.0, 0.15 * height]
    neck = np.mean(pts[(u_z >= 0.74) & (u_z <= 0.82)], axis=0) if np.any((u_z >= 0.74) & (u_z <= 0.82)) else torso_center + [0.0, 0.0, 0.20 * height]
    joints = {
        "neck": tuple(round(float(v), 5) for v in neck),
        "pelvis": tuple(round(float(v), 5) for v in pelvis),
        "left_hip": tuple(round(float(v), 5) for v in np.mean(pts[left_leg_mask], axis=0)),
        "right_hip": tuple(round(float(v), 5) for v in np.mean(pts[right_leg_mask], axis=0)),
    }
    return PersonSegmentedSkeleton(
        observation_id=observation_id,
        observation_time_ns=observation_time_ns,
        height_m=float(height),
        segments=segments,
        joint_centers_world=joints,
    )

