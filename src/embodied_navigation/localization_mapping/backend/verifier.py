"""以姿态、里程、几何退化与点云配准约束核验回环。"""

from __future__ import annotations

import numpy as np

from .keyframes import Keyframe
from .pose_graph import pose_difference
from .registration import IcpResult, icp_point_to_plane
from .session import MappingSession


def _block_sqrt_confidence(
    block_world: np.ndarray,
    R_world_body: np.ndarray,
    min_scale: float,
    cond_floor: float,
    saturation_ref: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """将世界系海森矩阵旋转到机体系，仅衰减信息低于饱和值的退化方向。"""
    block_body = R_world_body.T @ block_world @ R_world_body
    block_body = 0.5 * (block_body + block_body.T)
    lam, vecs = np.linalg.eigh(block_body)
    lam = np.maximum(lam, 0.0)
    lam_max = float(lam[-1])
    if lam_max <= cond_floor:
        scales = np.full(3, min_scale, dtype=np.float64)
    else:
        denom = min(lam_max, saturation_ref)
        scales = np.clip(lam / max(denom, 1e-12), min_scale, 1.0)
    sqrt_block = (vecs * np.sqrt(scales)) @ vecs.T
    return 0.5 * (sqrt_block + sqrt_block.T), scales

class LoopVerifierGate:
    def __init__(self, state: MappingSession, *, icp=icp_point_to_plane):
        self.state = state
        self.icp = icp

    def odometry_inconsistency(self, key, keyframe: Keyframe, T_world_body: np.ndarray) -> str | None:
        """按累计里程预算核验查询机体位姿与回环估计的一致性。"""
        c = self.state.config
        d = self.state.path_m[keyframe.key] - self.state.path_m[key]
        translation, rotation = pose_difference(self.state.graph.pose(keyframe.key), T_world_body)
        max_translation = c.loop_budget_translation_m + c.loop_budget_translation_per_m * d
        max_rotation = c.loop_budget_rotation_rad + c.loop_budget_rotation_per_m * d
        if translation <= max_translation and rotation <= max_rotation:
            return None
        return (
            f"odometry inconsistent with {key}: {translation:.2f} m / {rotation:.2f} rad "
            f"exceeds {max_translation:.2f} m / {max_rotation:.2f} rad over {d:.1f} m"
        )

    def verified_up_body(self, keyframe: Keyframe) -> np.ndarray:
        """返回配准、倾角门与图先验共用的机体系向上方向。"""
        vec = self.state.up_body.get(keyframe.key, keyframe.T_odom_body[2, :3])
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def tilt_rejection_reason(
        self,
        keyframe: Keyframe,
        T_world_body: np.ndarray,
        *,
        up_body: np.ndarray | None = None,
    ) -> str | None:
        limit = self.state.config.max_loop_tilt_rad
        if limit is None:
            return None
        if up_body is not None:
            vec = np.asarray(up_body, dtype=np.float64).reshape(3)
            norm = float(np.linalg.norm(vec))
            resolved_up = (vec / norm) if norm > 1e-6 else self.verified_up_body(keyframe)
        else:
            resolved_up = self.verified_up_body(keyframe)
        u_world = T_world_body[:3, :3] @ resolved_up
        g_w = self.state.gravity_world
        tilt_rad = float(np.arctan2(float(np.linalg.norm(np.cross(u_world, g_w))), float(u_world @ g_w)))
        if tilt_rad > limit:
            return f"gravity tilt {np.degrees(tilt_rad):.2f} deg exceeds {np.degrees(limit):.2f} deg"
        return None

    def degeneracy_rejection_reason(self, result: IcpResult) -> str | None:
        limit = self.state.config.min_translation_observability
        if limit is None or result.hessian is None:
            return None
        H_t = 0.5 * (result.hessian[:3, :3] + result.hessian[:3, :3].T)
        eigvals = np.linalg.eigvalsh(H_t)
        lam_max = float(eigvals[-1])
        lam_min = max(0.0, float(eigvals[0]))
        ratio = (lam_min / lam_max) if lam_max > 0.0 else 0.0
        if ratio < limit:
            return f"translation observability {ratio:.4f} below {limit:.4f}"
        return None

    def modulate_loop_information(
        self,
        I_base: np.ndarray,
        hessian: np.ndarray | None,
        R_world_body: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """在回环信息矩阵中对称衰减退化方向。"""
        if hessian is None or hessian.shape != (6, 6) or not np.isfinite(hessian).all():
            return I_base, False
        c = self.state.config
        st_half, s_t = _block_sqrt_confidence(
            hessian[:3, :3], R_world_body, c.xicp_min_scale, c.xicp_cond_floor
        )
        sr_half, _ = _block_sqrt_confidence(
            hessian[3:, 3:], R_world_body, c.xicp_min_scale, c.xicp_cond_floor
        )
        s_half = np.zeros((6, 6), dtype=np.float64)
        s_half[:3, :3] = st_half
        s_half[3:, 3:] = sr_half
        I_eff = s_half @ I_base @ s_half
        I_eff = 0.5 * (I_eff + I_eff.T)
        return I_eff, bool(np.min(s_t) < 0.35)

    def register(
        self,
        source_body,
        target_world,
        T_init,
        *,
        source_up_body: np.ndarray | None = None,
        return_hessian: bool = False,
    ) -> IcpResult | None:
        """执行由粗到精的配准，最终检查拟合率和均方根误差。"""
        c = self.state.config
        coarse = self.icp(
            source_body,
            target_world,
            T_init,
            max_correspondence_m=c.coarse_correspondence_m,
            iterations=c.icp_iterations,
            voxel_m=2 * c.icp_voxel_m,
            source_up_body=source_up_body,
            target_up_world=self.state.gravity_world,
            gravity_sigma_rad=c.icp_gravity_sigma_rad,
        )
        fine_voxel_m = c.icp_voxel_m if c.fine_icp_voxel_m is None else c.fine_icp_voxel_m
        need_hessian = return_hessian or (c.min_translation_observability is not None)
        fine = self.icp(
            source_body,
            target_world,
            coarse.T_target_source,
            max_correspondence_m=c.fine_correspondence_m,
            iterations=c.icp_iterations,
            voxel_m=fine_voxel_m,
            source_up_body=source_up_body,
            target_up_world=self.state.gravity_world,
            gravity_sigma_rad=c.icp_gravity_sigma_rad,
            return_hessian=need_hessian,
        )
        if fine.converged and fine.fitness >= c.min_fitness and fine.rmse_m <= c.max_rmse_m:
            return fine
        return None
