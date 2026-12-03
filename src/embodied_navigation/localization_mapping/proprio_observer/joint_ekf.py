"""联合位置-速度 EKF（6D）与紧耦合惯性-足式-LiDAR EKF（9D）。

对比两种无需事后魔法倍乘系数即可建模位置-速度交叉协方差 P_pv 的状态估计实现：
1) JointPvEkf6D：在 [p_w, v_w] 六维空间内保持解析交叉协方差 P_pv，并支持短窗位置复位。
2) TightCoupledEkf9D：在 [p_w, v_w, b_a] 九维空间内直接消费四条腿的原始速度/噪声、ZUPT、
   IMU 噪声以及外部低频位置量测（如 10 Hz LiDAR 位姿），同时在线辨识机体系加速度计零偏 b_a。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.proprio_observer.trajectory_eval import (
    _solve_nees_3d,
    estimate_error_corr_time,
    evaluate_trajectory_metrics,
)

GRAVITY_MPS2 = 9.81
_EYE3 = np.eye(3, dtype=np.float64)
_EYE6 = np.eye(6, dtype=np.float64)
_EYE9 = np.eye(9, dtype=np.float64)


def quat_wxyz_to_rot_wb(quat_wxyz: np.ndarray) -> np.ndarray:
    """将 [w, x, y, z] 四元数批量转换为机体系到世界系旋转矩阵 R_wb。"""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    q_xyzw = q[..., [1, 2, 3, 0]]
    norms = np.linalg.norm(q_xyzw, axis=-1, keepdims=True)
    safe_q = np.where(norms > 1e-8, q_xyzw / np.maximum(norms, 1e-8), np.array([0.0, 0.0, 0.0, 1.0]))
    return Rotation.from_quat(safe_q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def fuse_leg_and_zupt_world(
    v_leg_4x3: np.ndarray,
    dv_leg_4x3: np.ndarray,
    log_r_legs_4x3: np.ndarray,
    log_r_zupt_3: np.ndarray,
    rot_wb: np.ndarray,
    cov_scale: float = 1.0,
    meas_corr_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """将 V3 输出的四足与 ZUPT 信息融合成等价世界系速度观测 (z_w, R_w)。

    所有量测均对机体系速度 v_b 线性观测（H=I_3），其对角精度在机体系相加后再旋转到世界系，
    与逐腿串行高斯更新在数学上完全等价。
    """
    r_leg_inv = np.exp(-np.clip(np.asarray(log_r_legs_4x3, dtype=np.float64), -12.0, 10.0))
    r_zupt_inv = np.exp(-np.clip(np.asarray(log_r_zupt_3, dtype=np.float64), -12.0, 10.0))

    info_b = np.maximum(r_leg_inv.sum(axis=0) + r_zupt_inv, 1e-8)
    v_legs_corr = np.asarray(v_leg_4x3, dtype=np.float64) + np.asarray(dv_leg_4x3, dtype=np.float64)
    eta_b = (r_leg_inv * v_legs_corr).sum(axis=0)

    z_b = eta_b / info_b
    var_scale = float(cov_scale) ** 2 * float(meas_corr_scale)
    r_diag_b = np.maximum(var_scale / info_b, 1e-9)

    rot = np.asarray(rot_wb, dtype=np.float64)
    z_w = rot @ z_b
    r_w = (rot * r_diag_b[None, :]) @ rot.T
    r_w = 0.5 * (r_w + r_w.T)
    return z_w, r_w


class JointPvEkf6D:
    """做法 2：保持完整交叉协方差 P_pv 的 6 维 [p_w, v_w] 联合 EKF。"""

    def __init__(
        self,
        dt: float = 0.02,
        init_pos_var: float = 1e-8,
        init_vel_var: float = 0.25,
    ) -> None:
        self.dt = float(dt)
        self.init_pos_var = float(init_pos_var)
        self.init_vel_var = float(init_vel_var)
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.zeros((6, 6), dtype=np.float64)
        self.reset()

    def reset(
        self,
        p0: np.ndarray | None = None,
        v0: np.ndarray | None = None,
        p_vv0: np.ndarray | None = None,
    ) -> None:
        """重置 6D 状态与协方差。"""
        self.x.fill(0.0)
        if p0 is not None:
            self.x[:3] = np.asarray(p0, dtype=np.float64)
        if v0 is not None:
            self.x[3:] = np.asarray(v0, dtype=np.float64)
        self.P.fill(0.0)
        self.P[:3, :3] = self.init_pos_var * _EYE3
        if p_vv0 is not None:
            pvv = np.asarray(p_vv0, dtype=np.float64)
            self.P[3:, 3:] = 0.5 * (pvv + pvv.T)
        else:
            self.P[3:, 3:] = self.init_vel_var * _EYE3

    def reset_window_position(self, anchor_p: np.ndarray | None = None) -> None:
        """仅清零短窗相对位置及其与速度的交叉协方差，保留热启动速度与 P_vv。"""
        self.x[:3] = 0.0 if anchor_p is None else np.asarray(anchor_p, dtype=np.float64)
        self.P[:3, :3] = self.init_pos_var * _EYE3
        self.P[:3, 3:] = 0.0
        self.P[3:, :3] = 0.0

    def predict(
        self,
        accel_b: np.ndarray,
        proj_g: np.ndarray,
        da_imu_b: np.ndarray,
        log_q_imu: np.ndarray,
        rot_wb: np.ndarray,
        cov_scale: float = 1.0,
        q_corr_scale: float = 1.0,
    ) -> None:
        """按连续白噪声加速度模型推进 [p_w, v_w] 与 6x6 过程噪声 Q。"""
        dt = self.dt
        rot = np.asarray(rot_wb, dtype=np.float64)
        a_b = (
            np.asarray(accel_b, dtype=np.float64)
            + np.asarray(da_imu_b, dtype=np.float64)
            + GRAVITY_MPS2 * np.asarray(proj_g, dtype=np.float64)
        )
        a_w = rot @ a_b

        p_prev = self.x[:3].copy()
        v_prev = self.x[3:].copy()
        self.x[:3] = p_prev + v_prev * dt + 0.5 * (dt ** 2) * a_w
        self.x[3:] = v_prev + dt * a_w

        f_mat = _EYE6.copy()
        f_mat[:3, 3:] = dt * _EYE3

        # 注意与 fk_ekf_observer.py 对齐：log_q_imu 为单位时间过程噪声谱密度，离散步长需乘以 dt
        q_diag_b = (np.exp(np.clip(np.asarray(log_q_imu, dtype=np.float64), -8.0, 4.0)) * dt + 1e-6)
        q_vv_w = (rot * (q_diag_b * (float(cov_scale) ** 2) * float(q_corr_scale))[None, :]) @ rot.T
        q_vv_w = 0.5 * (q_vv_w + q_vv_w.T) + 1e-12 * _EYE3

        q_mat = np.zeros((6, 6), dtype=np.float64)
        q_mat[:3, :3] = ((dt ** 2) / 3.0) * q_vv_w
        q_mat[:3, 3:] = (0.5 * dt) * q_vv_w
        q_mat[3:, :3] = (0.5 * dt) * q_vv_w
        q_mat[3:, 3:] = q_vv_w

        self.P = f_mat @ self.P @ f_mat.T + q_mat
        self.P = 0.5 * (self.P + self.P.T)

    def update_velocity_world(self, z_v_w: np.ndarray, r_v_w: np.ndarray) -> None:
        """使用世界系融合速度观测通过 Schur 互补更新 [p_w, v_w] 与完整 6x6 协方差。"""
        p_pv = self.P[:3, 3:]
        p_vv = self.P[3:, 3:]
        s_mat = 0.5 * (p_vv + p_vv.T + r_v_w + r_v_w.T) + 1e-12 * _EYE3

        # K_6 = P[:, 3:] @ S^{-1}，用解线性方程代替显式求逆
        k_6 = np.linalg.solve(s_mat.T, self.P[:, 3:].T).T
        innov = np.asarray(z_v_w, dtype=np.float64) - self.x[3:]
        self.x = self.x + k_6 @ innov

        # Joseph 形式保持对称半正定，且严格保持 P_pv 交叉更新
        i_kh = _EYE6.copy()
        i_kh[:, 3:] -= k_6
        self.P = i_kh @ self.P @ i_kh.T + k_6 @ r_v_w @ k_6.T
        self.P = 0.5 * (self.P + self.P.T)

    def step(
        self,
        accel_b: np.ndarray,
        proj_g: np.ndarray,
        da_imu_b: np.ndarray,
        log_q_imu: np.ndarray,
        v_leg_4x3: np.ndarray,
        dv_leg_4x3: np.ndarray,
        log_r_legs_4x3: np.ndarray,
        log_r_zupt_3: np.ndarray,
        rot_wb: np.ndarray,
        cov_scale: float = 1.0,
        meas_corr_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """执行一步预测+足式融合更新，返回 (p_w, v_w, P_pp, P_vv)。"""
        self.predict(
            accel_b=accel_b,
            proj_g=proj_g,
            da_imu_b=da_imu_b,
            log_q_imu=log_q_imu,
            rot_wb=rot_wb,
            cov_scale=cov_scale,
            q_corr_scale=1.0,
        )
        z_v_w, r_v_w = fuse_leg_and_zupt_world(
            v_leg_4x3=v_leg_4x3,
            dv_leg_4x3=dv_leg_4x3,
            log_r_legs_4x3=log_r_legs_4x3,
            log_r_zupt_3=log_r_zupt_3,
            rot_wb=rot_wb,
            cov_scale=cov_scale,
            meas_corr_scale=meas_corr_scale,
        )
        self.update_velocity_world(z_v_w, r_v_w)
        return self.x[:3].copy(), self.x[3:].copy(), self.P[:3, :3].copy(), self.P[3:, 3:].copy()


class TightCoupledEkf9D:
    """做法 1：紧耦合 9 维 [p_w, v_w, b_a] EKF，显式在线辨识机体系 IMU 零偏并可融合外部位置观测。"""

    def __init__(
        self,
        dt: float = 0.02,
        init_pos_var: float = 1e-8,
        init_vel_var: float = 0.25,
        init_ba_std: float = 0.25,
        ba_rw_std: float = 0.02,
        use_da_imu_feedforward: bool = False,
    ) -> None:
        self.dt = float(dt)
        self.init_pos_var = float(init_pos_var)
        self.init_vel_var = float(init_vel_var)
        self.init_ba_var = float(init_ba_std) ** 2
        self.ba_rw_var_step = (float(ba_rw_std) ** 2) * self.dt
        self.use_da_imu_feedforward = bool(use_da_imu_feedforward)
        self.x = np.zeros(9, dtype=np.float64)
        self.P = np.zeros((9, 9), dtype=np.float64)
        self.reset()

    def reset(
        self,
        p0: np.ndarray | None = None,
        v0: np.ndarray | None = None,
        ba0: np.ndarray | None = None,
        p_vv0: np.ndarray | None = None,
    ) -> None:
        """重置 9D 状态与协方差。"""
        self.x.fill(0.0)
        if p0 is not None:
            self.x[:3] = np.asarray(p0, dtype=np.float64)
        if v0 is not None:
            self.x[3:6] = np.asarray(v0, dtype=np.float64)
        if ba0 is not None:
            self.x[6:9] = np.asarray(ba0, dtype=np.float64)

        self.P.fill(0.0)
        self.P[:3, :3] = self.init_pos_var * _EYE3
        if p_vv0 is not None:
            pvv = np.asarray(p_vv0, dtype=np.float64)
            self.P[3:6, 3:6] = 0.5 * (pvv + pvv.T)
        else:
            self.P[3:6, 3:6] = self.init_vel_var * _EYE3
        self.P[6:9, 6:9] = self.init_ba_var * _EYE3

    def reset_window_position(self, anchor_p: np.ndarray | None = None) -> None:
        """仅清零短窗位置状态与位置相关交叉协方差，保留热启动速度与 b_a 后验。"""
        self.x[:3] = 0.0 if anchor_p is None else np.asarray(anchor_p, dtype=np.float64)
        self.P[:3, :3] = self.init_pos_var * _EYE3
        self.P[:3, 3:] = 0.0
        self.P[3:, :3] = 0.0

    def predict(
        self,
        accel_b: np.ndarray,
        proj_g: np.ndarray,
        log_q_imu: np.ndarray,
        rot_wb: np.ndarray,
        da_imu_b: np.ndarray | None = None,
        cov_scale: float = 1.0,
    ) -> None:
        """使用扣除在线零偏 b_a 后的比力推进 [p_w, v_w, b_a] 与 9x9 状态转移雅可比。"""
        dt = self.dt
        rot = np.asarray(rot_wb, dtype=np.float64)
        ba = self.x[6:9].copy()
        a_b = np.asarray(accel_b, dtype=np.float64) - ba + GRAVITY_MPS2 * np.asarray(proj_g, dtype=np.float64)
        if self.use_da_imu_feedforward and da_imu_b is not None:
            a_b = a_b + np.asarray(da_imu_b, dtype=np.float64)
        a_w = rot @ a_b

        p_prev = self.x[:3].copy()
        v_prev = self.x[3:6].copy()
        self.x[:3] = p_prev + v_prev * dt + 0.5 * (dt ** 2) * a_w
        self.x[3:6] = v_prev + dt * a_w

        # accel_corr = accel_meas - b_a => 对 b_a 的导数为 -R_wb
        f_mat = _EYE9.copy()
        f_mat[:3, 3:6] = dt * _EYE3
        f_mat[:3, 6:9] = -0.5 * (dt ** 2) * rot
        f_mat[3:6, 6:9] = -dt * rot

        # 与 fk_ekf_observer.py 对齐：log_q_imu 需乘以 dt 才是单步速度方差
        q_diag_b = (np.exp(np.clip(np.asarray(log_q_imu, dtype=np.float64), -8.0, 4.0)) * dt + 1e-6)
        q_vv_w = (rot * (q_diag_b * (float(cov_scale) ** 2))[None, :]) @ rot.T
        q_vv_w = 0.5 * (q_vv_w + q_vv_w.T) + 1e-12 * _EYE3

        q_mat = np.zeros((9, 9), dtype=np.float64)
        q_mat[:3, :3] = ((dt ** 2) / 3.0) * q_vv_w
        q_mat[:3, 3:6] = (0.5 * dt) * q_vv_w
        q_mat[3:6, :3] = (0.5 * dt) * q_vv_w
        q_mat[3:6, 3:6] = q_vv_w
        q_mat[6:9, 6:9] = self.ba_rw_var_step * _EYE3

        self.P = f_mat @ self.P @ f_mat.T + q_mat
        self.P = 0.5 * (self.P + self.P.T)

    def update_velocity_world(self, z_v_w: np.ndarray, r_v_w: np.ndarray) -> None:
        """通过 H=[0, I_3, 0] 同时更新 p_w、v_w 与零偏 b_a。"""
        p_vv = self.P[3:6, 3:6]
        s_mat = 0.5 * (p_vv + p_vv.T + r_v_w + r_v_w.T) + 1e-12 * _EYE3
        k_9 = np.linalg.solve(s_mat.T, self.P[:, 3:6].T).T
        innov = np.asarray(z_v_w, dtype=np.float64) - self.x[3:6]
        self.x = self.x + k_9 @ innov

        i_kh = _EYE9.copy()
        i_kh[:, 3:6] -= k_9
        self.P = i_kh @ self.P @ i_kh.T + k_9 @ r_v_w @ k_9.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_position(
        self,
        p_meas_w: np.ndarray,
        r_pos_w: np.ndarray,
        chi2_gate: float | None = None,
    ) -> tuple[bool, float]:
        """融入外部位置观测（如 10 Hz LiDAR 位置），支持卡方离群门控。"""
        p_pp = self.P[:3, :3]
        r_pos = np.asarray(r_pos_w, dtype=np.float64)
        s_mat = 0.5 * (p_pp + p_pp.T + r_pos + r_pos.T) + 1e-12 * _EYE3
        innov = np.asarray(p_meas_w, dtype=np.float64) - self.x[:3]
        d2 = float(innov @ np.linalg.solve(s_mat, innov))
        if chi2_gate is not None and d2 > float(chi2_gate):
            return False, d2

        k_9 = np.linalg.solve(s_mat.T, self.P[:, :3].T).T
        self.x = self.x + k_9 @ innov

        i_kh = _EYE9.copy()
        i_kh[:, :3] -= k_9
        self.P = i_kh @ self.P @ i_kh.T + k_9 @ r_pos @ k_9.T
        self.P = 0.5 * (self.P + self.P.T)
        return True, d2

    def step(
        self,
        accel_b: np.ndarray,
        proj_g: np.ndarray,
        log_q_imu: np.ndarray,
        v_leg_4x3: np.ndarray,
        dv_leg_4x3: np.ndarray,
        log_r_legs_4x3: np.ndarray,
        log_r_zupt_3: np.ndarray,
        rot_wb: np.ndarray,
        da_imu_b: np.ndarray | None = None,
        cov_scale: float = 1.0,
        meas_corr_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """执行一步 9D 紧耦合预测与足式更新，返回 (p_w, v_w, b_a, P_pp, P_vv)。"""
        self.predict(
            accel_b=accel_b,
            proj_g=proj_g,
            log_q_imu=log_q_imu,
            rot_wb=rot_wb,
            da_imu_b=da_imu_b,
            cov_scale=cov_scale,
        )
        z_v_w, r_v_w = fuse_leg_and_zupt_world(
            v_leg_4x3=v_leg_4x3,
            dv_leg_4x3=dv_leg_4x3,
            log_r_legs_4x3=log_r_legs_4x3,
            log_r_zupt_3=log_r_zupt_3,
            rot_wb=rot_wb,
            cov_scale=cov_scale,
            meas_corr_scale=meas_corr_scale,
        )
        self.update_velocity_world(z_v_w, r_v_w)
        return (
            self.x[:3].copy(),
            self.x[3:6].copy(),
            self.x[6:9].copy(),
            self.P[:3, :3].copy(),
            self.P[3:6, 3:6].copy(),
        )


def _compute_direct_pos_metrics(
    ep_results: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
) -> dict[str, Any]:
    """基于滤波内部直接输出的 (p_w, v_w, P_pp, P_vv) 按与 trajectory_eval 相同口径汇总。"""
    from scipy.stats import spearmanr

    vel_errs_list: list[np.ndarray] = []
    vel_covs_list: list[np.ndarray] = []
    pos_errs_list: list[np.ndarray] = []
    pos_covs_list: list[np.ndarray] = []
    rpe_errs_list: list[np.ndarray] = []
    total_path = 0.0
    total_end_drift = 0.0
    valid_eps = 0

    step_1s = max(1, int(round(1.0 / dt)))
    chi2_95_3d = 7.814727903251179

    for ep in ep_results:
        p_hat = np.asarray(ep["pos_pred"], dtype=np.float64)[burn_in:]
        p_gt = np.asarray(ep["pos_gt"], dtype=np.float64)[burn_in:]
        p_pp = np.asarray(ep["pos_cov"], dtype=np.float64)[burn_in:]
        v_hat = np.asarray(ep["vel_pred"], dtype=np.float64)[burn_in:]
        v_gt = np.asarray(ep["vel_gt"], dtype=np.float64)[burn_in:]
        p_vv = np.asarray(ep["vel_cov"], dtype=np.float64)[burn_in:]

        if len(p_hat) <= 8:
            continue

        valid_eps += 1
        p_hat_rel = p_hat - p_hat[0:1] + p_gt[0:1]
        p_err = p_hat_rel - p_gt
        v_err = v_hat - v_gt

        vel_errs_list.append(v_err)
        vel_covs_list.append(p_vv)

        # 位置统计跳过 t=burn_in 零点（刚完成锚定）
        pos_errs_list.append(p_err[1:])
        pos_covs_list.append(p_pp[1:])

        total_path += float(np.sum(np.linalg.norm(p_gt[1:] - p_gt[:-1], axis=-1)))
        total_end_drift += float(np.linalg.norm(p_err[-1]))

        if len(p_hat) > step_1s:
            dp_hat = p_hat_rel[step_1s:] - p_hat_rel[:-step_1s]
            dp_gt = p_gt[step_1s:] - p_gt[:-step_1s]
            rpe_errs_list.append(dp_hat - dp_gt)

    if valid_eps == 0:
        return {"episodes": 0, "frames": 0}

    ve = np.concatenate(vel_errs_list, axis=0)
    vc = np.concatenate(vel_covs_list, axis=0)
    pe = np.concatenate(pos_errs_list, axis=0)
    pc = np.concatenate(pos_covs_list, axis=0)
    rpe_arr = np.concatenate(rpe_errs_list, axis=0) if rpe_errs_list else np.empty((0, 3), dtype=np.float64)

    vel_rmse = float(np.sqrt(np.mean(np.sum(ve ** 2, axis=-1))))
    vel_mae = float(np.mean(np.abs(ve)))
    vel_bias_norm = float(np.linalg.norm(np.mean(ve, axis=0)))
    vel_nees = _solve_nees_3d(ve, vc)
    vel_rms_std = float(np.sqrt(np.mean(np.trace(vc, axis1=-2, axis2=-1))))
    ve_norm = np.linalg.norm(ve, axis=-1)
    vs_norm = np.sqrt(np.maximum(np.trace(vc, axis1=-2, axis2=-1), 1e-10))
    v_spear = float(spearmanr(ve_norm, vs_norm).statistic) if np.std(ve_norm) > 1e-8 and np.std(vs_norm) > 1e-8 else 0.0

    ate_rmse = float(np.sqrt(np.mean(np.sum(pe ** 2, axis=-1))))
    ate_xy_rmse = float(np.sqrt(np.mean(np.sum(pe[:, :2] ** 2, axis=-1))))
    rpe_1s = float(np.sqrt(np.mean(np.sum(rpe_arr ** 2, axis=-1)))) if len(rpe_arr) else 0.0
    drift_pct = (100.0 * total_end_drift / total_path) if total_path > 0.1 else 0.0

    pos_nees = _solve_nees_3d(pe, pc)
    pos_rms_std = float(np.sqrt(np.mean(np.trace(pc, axis1=-2, axis2=-1))))
    pe_norm = np.linalg.norm(pe, axis=-1)
    ps_norm = np.sqrt(np.maximum(np.trace(pc, axis1=-2, axis2=-1), 1e-10))
    p_spear = float(spearmanr(pe_norm, ps_norm).statistic) if np.std(pe_norm) > 1e-8 and np.std(ps_norm) > 1e-8 else 0.0

    return {
        "episodes": valid_eps,
        "frames": int(len(ve)),
        "vel_rmse": round(vel_rmse, 5),
        "vel_mae": round(vel_mae, 5),
        "vel_bias_norm": round(vel_bias_norm, 5),
        "vel_nees_3d": round(float(np.mean(vel_nees)), 4),
        "vel_cov_95": round(float(np.mean(vel_nees <= chi2_95_3d)), 4),
        "vel_std_over_err_ratio": round(vel_rms_std / max(vel_rmse, 1e-8), 4),
        "vel_spearman": round(0.0 if np.isnan(v_spear) else v_spear, 4),
        "ate_rmse_m": round(ate_rmse, 5),
        "ate_xy_rmse_m": round(ate_xy_rmse, 5),
        "rpe_1s_m": round(rpe_1s, 5),
        "drift_pct": round(drift_pct, 4),
        "pos_nees_3d": round(float(np.mean(pos_nees)), 4),
        "pos_cov_95": round(float(np.mean(pos_nees <= chi2_95_3d)), 4),
        "pos_std_over_err_ratio": round(pos_rms_std / max(ate_rmse, 1e-8), 4),
        "pos_spearman": round(0.0 if np.isnan(p_spear) else p_spear, 4),
    }


def _evaluate_short_window_deltas(
    raw_episodes: list[dict[str, np.ndarray]],
    mode: str,
    dt: float = 0.02,
    burn_in: int = 4,
    window_steps: int = 5,
    cov_scale: float = 1.0,
    meas_corr_scale: float = 1.0,
) -> dict[str, float]:
    """评估 0.1 s（5 步）短窗相对位移误差与 NEES，直接对应 ProprioMotionPrior 增量分布。"""
    chi2_95_3d = 7.814727903251179
    dp_errs_all: list[np.ndarray] = []
    dp_covs_all: list[np.ndarray] = []
    dp_norms: list[float] = []

    for ep in raw_episodes:
        T = len(ep["acc"])
        if T <= burn_in + window_steps + 1:
            continue
        rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])

        if mode == "joint_6d":
            ekf: Any = JointPvEkf6D(dt=dt)
        elif mode == "tight_9d_pure":
            ekf = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
        elif mode == "tight_9d_res":
            ekf = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=True)
        else:
            raise ValueError(f"不支持的短窗模式: {mode}")

        t_anchor = burn_in
        for t in range(T):
            if isinstance(ekf, JointPvEkf6D):
                ekf.step(
                    ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
                    ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                    rot_wb_seq[t], cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
                )
            else:
                ekf.step(
                    ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                    ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                    rot_wb_seq[t], da_imu_b=ep["da_imu"][t],
                    cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
                )
            if t == burn_in:
                # 在 t=burn_in 步完成速度与零偏热身后对齐参考位置原点
                ekf.reset_window_position(ep["pos_gt"][t])
                t_anchor = t
            elif t > burn_in and (t - t_anchor) == window_steps:
                dp_pred = ekf.x[:3] - ep["pos_gt"][t_anchor]
                dp_gt = ep["pos_gt"][t] - ep["pos_gt"][t_anchor]
                err = dp_pred - dp_gt
                dp_errs_all.append(err)
                dp_covs_all.append(ekf.P[:3, :3].copy())
                dp_norms.append(float(np.linalg.norm(err)))
                ekf.reset_window_position(ep["pos_gt"][t])
                t_anchor = t

    if not dp_errs_all:
        return {"windows": 0, "dp_rmse_m": 0.0, "dp_nees_3d": 0.0, "dp_cov_95": 0.0, "dp_std_over_err": 0.0}

    errs = np.stack(dp_errs_all, axis=0)
    covs = np.stack(dp_covs_all, axis=0)
    nees = _solve_nees_3d(errs, covs)
    stds = np.sqrt(np.maximum(np.trace(covs, axis1=-2, axis2=-1), 1e-12))
    enorms = np.linalg.norm(errs, axis=-1)
    return {
        "windows": int(len(errs)),
        "dp_rmse_m": float(np.sqrt(np.mean(np.sum(errs ** 2, axis=-1)))),
        "dp_nees_3d": float(np.mean(nees)),
        "dp_cov_95": float(np.mean(nees <= chi2_95_3d)),
        "dp_std_over_err": float(np.median(stds / np.maximum(enorms, 1e-6))),
    }


def extract_v3_raw_outputs_torch(
    observer: Any,
    episodes: list[dict[str, np.ndarray]],
    device: str = "cuda:0",
    batch_size: int = 128,
) -> list[dict[str, np.ndarray]]:
    """按 batch 提取 V3 观测器全量原始观测与基线 3x3 预测（仅函数内延迟导入 torch）。"""
    import torch

    if not episodes:
        return []
    observer.eval()
    cov_scale = float(observer.cov_temp.detach().cpu().item()) if hasattr(observer, "cov_temp") else 1.0
    max_len = max(len(ep["phys"]) for ep in episodes)
    results: list[dict[str, np.ndarray]] = []

    with torch.no_grad():
        for start in range(0, len(episodes), batch_size):
            chunk = episodes[start : start + batch_size]
            bsz = len(chunk)
            phys_b = torch.zeros(bsz, max_len, chunk[0]["phys"].shape[-1], device=device)
            moe_b = torch.zeros(bsz, max_len, chunk[0]["moe"].shape[-1], device=device)
            acc_b = torch.zeros(bsz, max_len, 3, device=device)
            gyro_b = torch.zeros(bsz, max_len, 3, device=device)
            pg_b = torch.zeros(bsz, max_len, 3, device=device)
            v_leg_b = torch.zeros(bsz, max_len, 4, 3, device=device)
            for i, ep in enumerate(chunk):
                L = len(ep["phys"])
                phys_b[i, :L] = torch.as_tensor(ep["phys"], dtype=torch.float32, device=device)
                moe_b[i, :L] = torch.as_tensor(ep["moe"], dtype=torch.float32, device=device)
                acc_b[i, :L] = torch.as_tensor(ep["acc"], dtype=torch.float32, device=device)
                gyro_b[i, :L] = torch.as_tensor(ep["gyro"], dtype=torch.float32, device=device)
                pg_b[i, :L] = torch.as_tensor(ep["pg"], dtype=torch.float32, device=device)
                v_leg_b[i, :L] = torch.as_tensor(ep["v_leg"], dtype=torch.float32, device=device)

            out = observer(phys_b, acc_b, gyro_b, pg_b, v_leg_b, moe=moe_b)
            vel_np = out["vel_body"].detach().cpu().numpy()
            cov_np = out["cov_mat"].detach().cpu().numpy()
            var_np = out["var_vel"].detach().cpu().numpy()
            lr_legs_np = out["log_r_legs"].detach().cpu().numpy()
            dv_legs_np = out["dv_legs"].detach().cpu().numpy()
            lr_zupt_np = out["log_r_zupt"].detach().cpu().numpy()
            lq_imu_np = out["log_q_imu"].detach().cpu().numpy()
            da_imu_np = out["da_imu"].detach().cpu().numpy()

            for i, ep in enumerate(chunk):
                L = len(ep["phys"])
                results.append(
                    {
                        "acc": ep["acc"],
                        "gyro": ep["gyro"],
                        "pg": ep["pg"],
                        "v_leg": ep["v_leg"],
                        "v_gt": ep["v_gt"],
                        "pos_gt": ep["pos_gt"],
                        "quat_wxyz": ep["quat_wxyz"],
                        "terrain": ep.get("terrain", "unknown"),
                        "v3_vel_body": vel_np[i, :L],
                        "v3_cov_body": cov_np[i, :L],
                        "v3_var_body": var_np[i, :L],
                        "log_r_legs": lr_legs_np[i, :L],
                        "dv_legs": dv_legs_np[i, :L],
                        "log_r_zupt": lr_zupt_np[i, :L],
                        "log_q_imu": lq_imu_np[i, :L],
                        "da_imu": da_imu_np[i, :L],
                        "cov_scale": np.array(cov_scale, dtype=np.float64),
                    }
                )
    return results


def _run_filter_on_raw_episode(
    ep: dict[str, np.ndarray],
    mode: str,
    dt: float = 0.02,
    burn_in: int = 4,
    meas_corr_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """在单条原始特征序列上运行指定滤波模式，返回完整世界系轨线。"""
    T = len(ep["acc"])
    rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])
    v_gt_world = np.einsum("tij,tj->ti", rot_wb_seq, ep["v_gt"])
    cov_scale = float(ep["cov_scale"])

    if mode == "joint_6d":
        ekf: Any = JointPvEkf6D(dt=dt)
    elif mode == "tight_9d_pure":
        ekf = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
    elif mode == "tight_9d_res":
        ekf = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=True)
    else:
        raise ValueError(f"未知模式: {mode}")

    pos_pred = np.zeros((T, 3), dtype=np.float64)
    vel_pred_w = np.zeros((T, 3), dtype=np.float64)
    pos_cov = np.zeros((T, 3, 3), dtype=np.float64)
    vel_cov_w = np.zeros((T, 3, 3), dtype=np.float64)
    ba_hist = np.zeros((T, 3), dtype=np.float64)

    for t in range(T):
        if isinstance(ekf, JointPvEkf6D):
            pw, vw, ppp, pvv = ekf.step(
                ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
            )
            ba = np.zeros(3, dtype=np.float64)
        else:
            pw, vw, ba, ppp, pvv = ekf.step(
                ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], da_imu_b=ep["da_imu"][t],
                cov_scale=cov_scale, meas_corr_scale=meas_corr_scale,
            )
        if t == burn_in:
            # 在 t=burn_in 完成速度热身后将位置锚定到真值参考原点并清零位置协方差
            ekf.reset_window_position(ep["pos_gt"][burn_in])
            pw = ekf.x[:3].copy()
            ppp = ekf.P[:3, :3].copy()
        pos_pred[t] = pw
        vel_pred_w[t] = vw
        pos_cov[t] = ppp
        vel_cov_w[t] = pvv
        ba_hist[t] = ba

    return {
        "pos_pred": pos_pred,
        "pos_gt": np.asarray(ep["pos_gt"], dtype=np.float64),
        "pos_cov": pos_cov,
        "vel_pred": vel_pred_w,
        "vel_gt": v_gt_world,
        "vel_cov": vel_cov_w,
        "ba_hist": ba_hist,
    }


def evaluate_joint_ekf_suite(
    raw_episodes: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
    meas_corr_scales: tuple[float, ...] = (1.0,),
) -> dict[str, Any]:
    """统一评测基线 3x3、Bartlett 修正 3x3、做法 2（6D 联合 EKF）与做法 1（9D 紧耦合）。"""
    # 1) 基线 3x3：按机体系字段严格传给 trajectory_eval.py，保持与先前实验 100% 同口径
    base_eps = []
    vel_errs_cal = []
    for ep in raw_episodes:
        var_v = ep.get("v3_var_body")
        if var_v is None:
            var_v = np.clip(np.diagonal(ep["v3_cov_body"], axis1=-2, axis2=-1), 1e-7, None)
        base_eps.append(
            {
                "vel_pred": ep["v3_vel_body"],
                "vel_gt": ep["v_gt"],
                "var_vel": var_v,
                "pos_gt": ep["pos_gt"],
                "quat_wxyz": ep["quat_wxyz"],
                "terrain": ep.get("terrain", "unknown"),
            }
        )
        if len(ep["v3_vel_body"]) > burn_in + 6:
            vel_errs_cal.append(ep["v3_vel_body"][burn_in:] - ep["v_gt"][burn_in:])

    corr_cal = estimate_error_corr_time(vel_errs_cal, dt=dt, max_lag=25)
    baseline_report = evaluate_trajectory_metrics(
        base_eps, dt=dt, corr_time_s=corr_cal["corr_time_s"], burn_in=burn_in
    )

    out: dict[str, Any] = {
        "corr_cal": corr_cal,
        "baseline_3d": baseline_report["overall"],
        "approaches": {},
    }

    for scale in meas_corr_scales:
        tag_suffix = "" if abs(scale - 1.0) < 1e-6 else f"_rscale_{scale:g}"
        for mode in ("joint_6d", "tight_9d_pure", "tight_9d_res"):
            ep_res = [
                _run_filter_on_raw_episode(
                    ep, mode=mode, dt=dt, burn_in=burn_in, meas_corr_scale=scale
                )
                for ep in raw_episodes
            ]
            traj_m = _compute_direct_pos_metrics(ep_res, dt=dt, burn_in=burn_in)
            win_m = _evaluate_short_window_deltas(
                raw_episodes,
                mode=mode,
                dt=dt,
                burn_in=burn_in,
                window_steps=5,
                cov_scale=float(raw_episodes[0]["cov_scale"]),
                meas_corr_scale=scale,
            )
            ba_final_rms = float(
                np.sqrt(np.mean([np.sum(r["ba_hist"][-1] ** 2) for r in ep_res]))
            )
            out["approaches"][f"{mode}{tag_suffix}"] = {
                "trajectory": traj_m,
                "window_0.1s": win_m,
                "ba_final_rms": ba_final_rms,
            }

    return out


def evaluate_lidar_blackout_suite(
    raw_episodes: list[dict[str, np.ndarray]],
    dt: float = 0.02,
    burn_in: int = 4,
    lidar_every_steps: int = 5,
    lidar_std_m: float = 0.03,
    blackout_start_s: float = 1.5,
    blackout_end_s: float = 3.5,
    seed: int = 20261205,
) -> dict[str, Any]:
    """对比 10 Hz LiDAR + 2.0 s 激光盲区下路径 1（紧耦合 9D）与路径 2（松耦合 6D）。"""
    rng = np.random.default_rng(seed)
    r_lidar = (lidar_std_m ** 2) * _EYE3
    chi2_95_3d = 7.814727903251179

    long_eps = [ep for ep in raw_episodes if len(ep["acc"]) >= int(round((blackout_end_s + 0.5) / dt))]
    if not long_eps:
        return {"episodes": 0}

    def _summarize(errs_all: list[np.ndarray], covs_all: list[np.ndarray], blk_errs: list[np.ndarray], end_errs: list[np.ndarray]) -> dict[str, float]:
        err_cat = np.concatenate(errs_all, axis=0)
        cov_cat = np.concatenate(covs_all, axis=0)
        blk_cat = np.concatenate(blk_errs, axis=0)
        nees = _solve_nees_3d(err_cat, cov_cat)
        return {
            "ate_all_m": float(np.sqrt(np.mean(np.sum(err_cat ** 2, axis=-1)))),
            "ate_blackout_m": float(np.sqrt(np.mean(np.sum(blk_cat ** 2, axis=-1)))),
            "blackout_end_err_m": float(np.mean(end_errs)),
            "pos_nees_3d": float(np.mean(nees)),
            "pos_cov_95": float(np.mean(nees <= chi2_95_3d)),
        }

    stats: dict[str, dict[str, list[Any]]] = {
        "loose_6d_plus_lidar": {"all_e": [], "all_c": [], "blk_e": [], "end_e": []},
        "tight_9d_pure_lidar": {"all_e": [], "all_c": [], "blk_e": [], "end_e": []},
        "tight_9d_res_lidar": {"all_e": [], "all_c": [], "blk_e": [], "end_e": []},
    }

    blk_start = int(round(blackout_start_s / dt))
    blk_end = int(round(blackout_end_s / dt))

    for ep in long_eps:
        T = len(ep["acc"])
        rot_wb_seq = quat_wxyz_to_rot_wb(ep["quat_wxyz"])
        cov_scale = float(ep["cov_scale"])
        lidar_noise = rng.normal(0.0, lidar_std_m, size=(T, 3))

        # 对松耦合 6D 模拟标准前端策略：激光正常期每 0.1 s 用 LiDAR 位姿硬重置，盲区期间纯用 6D 联合 EKF 递推
        ekf6 = JointPvEkf6D(dt=dt)
        ekf9_pure = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=False)
        ekf9_res = TightCoupledEkf9D(dt=dt, use_da_imu_feedforward=True)

        p_buf = {k: np.zeros((T, 3), dtype=np.float64) for k in stats}
        c_buf = {k: np.zeros((T, 3, 3), dtype=np.float64) for k in stats}

        for t in range(T):
            ekf6.step(
                ep["acc"][t], ep["pg"][t], ep["da_imu"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], cov_scale=cov_scale,
            )
            ekf9_pure.step(
                ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], da_imu_b=None, cov_scale=cov_scale,
            )
            ekf9_res.step(
                ep["acc"][t], ep["pg"][t], ep["log_q_imu"][t],
                ep["v_leg"][t], ep["dv_legs"][t], ep["log_r_legs"][t], ep["log_r_zupt"][t],
                rot_wb_seq[t], da_imu_b=ep["da_imu"][t], cov_scale=cov_scale,
            )

            if t == burn_in:
                ekf6.reset_window_position(ep["pos_gt"][burn_in])
                ekf9_pure.reset_window_position(ep["pos_gt"][burn_in])
                ekf9_res.reset_window_position(ep["pos_gt"][burn_in])

            in_blackout = blk_start <= t < blk_end
            has_lidar = (t > burn_in) and (not in_blackout) and ((t - burn_in) % lidar_every_steps == 0)
            if has_lidar:
                p_lidar = ep["pos_gt"][t] + lidar_noise[t]
                # 松耦合 6D 模拟：用加权平均或重锚定方式更新 6D 位置（保留 P_vv）
                s6 = ekf6.P[:3, :3] + r_lidar
                k6 = np.linalg.solve(s6.T, ekf6.P[:, :3].T).T
                ekf6.x = ekf6.x + k6 @ (p_lidar - ekf6.x[:3])
                ikh6 = _EYE6.copy()
                ikh6[:, :3] -= k6
                ekf6.P = 0.5 * (ikh6 @ ekf6.P @ ikh6.T + k6 @ r_lidar @ k6.T + (ikh6 @ ekf6.P @ ikh6.T + k6 @ r_lidar @ k6.T).T)

                ekf9_pure.update_position(p_lidar, r_lidar)
                ekf9_res.update_position(p_lidar, r_lidar)

            p_buf["loose_6d_plus_lidar"][t] = ekf6.x[:3]
            c_buf["loose_6d_plus_lidar"][t] = ekf6.P[:3, :3]
            p_buf["tight_9d_pure_lidar"][t] = ekf9_pure.x[:3]
            c_buf["tight_9d_pure_lidar"][t] = ekf9_pure.P[:3, :3]
            p_buf["tight_9d_res_lidar"][t] = ekf9_res.x[:3]
            c_buf["tight_9d_res_lidar"][t] = ekf9_res.P[:3, :3]

        sl_all = slice(burn_in + 1, T)
        sl_blk = slice(blk_start, blk_end)
        for k in stats:
            err_ep = p_buf[k] - ep["pos_gt"]
            stats[k]["all_e"].append(err_ep[sl_all])
            stats[k]["all_c"].append(c_buf[k][sl_all])
            stats[k]["blk_e"].append(err_ep[sl_blk])
            stats[k]["end_e"].append(float(np.linalg.norm(err_ep[blk_end - 1])))

    return {
        "episodes": len(long_eps),
        "blackout_window_s": [blackout_start_s, blackout_end_s],
        "lidar_hz": 1.0 / (lidar_every_steps * dt),
        "lidar_std_m": lidar_std_m,
        "methods": {
            k: _summarize(v["all_e"], v["all_c"], v["blk_e"], v["end_e"]) for k, v in stats.items()
        },
    }
