"""联合位置-速度 EKF（6D）、紧耦合 9D EKF 与有色滑移增广 12D-OU EKF 核心滤波模块。

纯 NumPy/SciPy 实现，零顶层 torch 导入，包含三种物理建模渐进的状态估计器：
1) JointPvEkf6D：6 维 [p_w, v_w] 联合 EKF，完整保持解析交叉协方差 P_pv 与短窗位置复位。
2) TightCoupledEkf9D：9 维 [p_w, v_w, b_a] 紧耦合 EKF，包含连续零偏随机游走全 5 组交叉
   过程噪声块 Q_b，在线辨识机体系加速度计零偏 b_a 并支持外部低频位置量测。
3) ColoredSlipEkf12D：12 维 [p_w, v_w, b_a, s_b] 滤波器，通过机体系共享 3D
   Ornstein-Uhlenbeck 慢变接触滑移状态 s_b 原生建模 50 Hz 连续打滑的时间相关性，
   在无需测量倍乘启发式（r_scale=1.0）的情况下改善跨尺度位置协方差一致性。
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .contract import ContactInnovation, ProprioWindow

GRAVITY_MPS2 = 9.81
_EYE3 = np.eye(3, dtype=np.float64)
_EYE6 = np.eye(6, dtype=np.float64)
_EYE9 = np.eye(9, dtype=np.float64)
_EYE12 = np.eye(12, dtype=np.float64)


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
    """将四足与 ZUPT 信息融合成等价世界系速度观测 (z_w, R_w)。"""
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


def _accumulate_continuous_bias_q(
    q_mat: np.ndarray,
    rot: np.ndarray,
    sb_var: float,
    dt: float,
) -> None:
    """将连续时间加速度计零偏随机游走产生的精确 9x9 交叉过程噪声块叠加至 q_mat[:9, :9]。"""
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    dt5 = dt4 * dt
    s_b = float(sb_var) * _EYE3
    m_w = float(sb_var) * (rot @ rot.T)
    m_w = 0.5 * (m_w + m_w.T)
    rb = rot * float(sb_var)

    q_mat[:3, :3] += (dt5 / 20.0) * m_w
    q_mat[:3, 3:6] += (dt4 / 8.0) * m_w
    q_mat[3:6, :3] += (dt4 / 8.0) * m_w
    q_mat[3:6, 3:6] += (dt3 / 3.0) * m_w

    q_pb = -(dt3 / 6.0) * rb
    q_vb = -(dt2 / 2.0) * rb
    q_mat[:3, 6:9] += q_pb
    q_mat[6:9, :3] += q_pb.T
    q_mat[3:6, 6:9] += q_vb
    q_mat[6:9, 3:6] += q_vb.T
    q_mat[6:9, 6:9] += dt * s_b


def _joseph_update_linear(
    x: np.ndarray,
    p: np.ndarray,
    z: np.ndarray,
    h_mat: np.ndarray,
    r_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对任意线性观测 z = H x + v 执行数值稳健的 Joseph 形式卡尔曼更新。"""
    ph_t = p @ h_mat.T
    s_mat = h_mat @ ph_t + r_mat
    s_mat = 0.5 * (s_mat + s_mat.T) + 1e-12 * np.eye(len(z), dtype=np.float64)
    k_mat = np.linalg.solve(s_mat.T, ph_t.T).T
    innov = np.asarray(z, dtype=np.float64) - h_mat @ x
    x_new = x + k_mat @ innov

    n = len(x)
    i_kh = np.eye(n, dtype=np.float64) - k_mat @ h_mat
    p_new = i_kh @ p @ i_kh.T + k_mat @ r_mat @ k_mat.T
    p_new = 0.5 * (p_new + p_new.T)
    return x_new, p_new, i_kh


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

        # 与 fk_ekf_observer.py 对齐：log_q_imu 为单位时间过程噪声谱密度，离散步长需乘 dt
        q_diag_b = np.exp(np.clip(np.asarray(log_q_imu, dtype=np.float64), -8.0, 4.0)) * dt + 1e-6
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
        p_vv = self.P[3:, 3:]
        s_mat = 0.5 * (p_vv + p_vv.T + r_v_w + r_v_w.T) + 1e-12 * _EYE3
        k_6 = np.linalg.solve(s_mat.T, self.P[:, 3:].T).T
        innov = np.asarray(z_v_w, dtype=np.float64) - self.x[3:]
        self.x = self.x + k_6 @ innov

        i_kh = _EYE6.copy()
        i_kh[:, 3:] -= k_6
        self.P = i_kh @ self.P @ i_kh.T + k_6 @ r_v_w @ k_6.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_position(
        self,
        p_meas_w: np.ndarray,
        r_pos_w: np.ndarray,
        chi2_gate: float | None = None,
    ) -> tuple[bool, float]:
        """融入绝对位置观测（全状态 6D 更新，用于共享位置消融对照组）。"""
        p_pp = self.P[:3, :3]
        r_pos = np.asarray(r_pos_w, dtype=np.float64)
        s_mat = 0.5 * (p_pp + p_pp.T + r_pos + r_pos.T) + 1e-12 * _EYE3
        innov = np.asarray(p_meas_w, dtype=np.float64) - self.x[:3]
        d2 = float(innov @ np.linalg.solve(s_mat, innov))
        if chi2_gate is not None and d2 > float(chi2_gate):
            return False, d2

        k_6 = np.linalg.solve(s_mat.T, self.P[:, :3].T).T
        self.x = self.x + k_6 @ innov
        i_kh = _EYE6.copy()
        i_kh[:, :3] -= k_6
        self.P = i_kh @ self.P @ i_kh.T + k_6 @ r_pos @ k_6.T
        self.P = 0.5 * (self.P + self.P.T)
        return True, d2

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
        """执行一步预测与足式融合更新，返回 (p_w, v_w, P_pp, P_vv)。"""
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
    """做法 1：紧耦合 9 维 [p_w, v_w, b_a] EKF，显式在线辨识加速度计零偏并支持外部位置观测。"""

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
        self.ba_rw_var_rate = float(ba_rw_std) ** 2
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
        """使用扣除在线零偏 b_a 后的比力推进 [p_w, v_w, b_a] 与完整 9x9 过程噪声。"""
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

        f_mat = _EYE9.copy()
        f_mat[:3, 3:6] = dt * _EYE3
        f_mat[:3, 6:9] = -0.5 * (dt ** 2) * rot
        f_mat[3:6, 6:9] = -dt * rot

        q_diag_b = np.exp(np.clip(np.asarray(log_q_imu, dtype=np.float64), -8.0, 4.0)) * dt + 1e-6
        q_vv_w = (rot * (q_diag_b * (float(cov_scale) ** 2))[None, :]) @ rot.T
        q_vv_w = 0.5 * (q_vv_w + q_vv_w.T) + 1e-12 * _EYE3

        q_mat = np.zeros((9, 9), dtype=np.float64)
        q_mat[:3, :3] = ((dt ** 2) / 3.0) * q_vv_w
        q_mat[:3, 3:6] = (0.5 * dt) * q_vv_w
        q_mat[3:6, :3] = (0.5 * dt) * q_vv_w
        q_mat[3:6, 3:6] = q_vv_w
        _accumulate_continuous_bias_q(q_mat, rot, self.ba_rw_var_rate, dt)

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


class ColoredSlipEkf12D:
    """12 维 [p_w, v_w, b_a, s_b] 滤波器：用 3D Ornstein-Uhlenbeck 慢变滑移态原生建模时间相关。"""

    def __init__(
        self,
        dt: float = 0.02,
        init_pos_var: float = 1e-8,
        init_vel_var: float = 0.25,
        init_ba_std: float = 0.25,
        ba_rw_std: float = 0.02,
        slip_tau_s: float = 0.35,
        slip_sigma_mps: float = 0.08,
        use_da_imu_feedforward: bool = True,
    ) -> None:
        self.dt = float(dt)
        self.init_pos_var = float(init_pos_var)
        self.init_vel_var = float(init_vel_var)
        self.init_ba_var = float(init_ba_std) ** 2
        self.ba_rw_var_rate = float(ba_rw_std) ** 2
        self.slip_tau_s = max(float(slip_tau_s), 1e-3)
        self.slip_var_inf = float(slip_sigma_mps) ** 2
        self.phi_s = math.exp(-self.dt / self.slip_tau_s)
        self.q_s_step = self.slip_var_inf * (1.0 - math.exp(-2.0 * self.dt / self.slip_tau_s))
        self.use_da_imu_feedforward = bool(use_da_imu_feedforward)
        self.x = np.zeros(12, dtype=np.float64)
        self.P = np.zeros((12, 12), dtype=np.float64)
        self.reset()

    def reset(
        self,
        p0: np.ndarray | None = None,
        v0: np.ndarray | None = None,
        ba0: np.ndarray | None = None,
    ) -> None:
        """重置 12D 状态与协方差。"""
        self.x.fill(0.0)
        if p0 is not None:
            self.x[:3] = np.asarray(p0, dtype=np.float64)
        if v0 is not None:
            self.x[3:6] = np.asarray(v0, dtype=np.float64)
        if ba0 is not None:
            self.x[6:9] = np.asarray(ba0, dtype=np.float64)

        self._window = None
        self._previous_delta_cross = None
        self._last_window_end_ns = None
        self._last_contact_end_ns = None
        self._used_contact_ids = set()
        self.P.fill(0.0)
        self.P[:3, :3] = self.init_pos_var * _EYE3
        self.P[3:6, 3:6] = self.init_vel_var * _EYE3
        self.P[6:9, 6:9] = self.init_ba_var * _EYE3
        self.P[9:12, 9:12] = self.slip_var_inf * _EYE3

    def begin_window(self, start_ns: int) -> None:
        """冻结窗首滤波态，随后逐步传播真实端点误差交叉块。"""
        if self._window is not None or start_ns < 0 or (
                self._last_window_end_ns is not None and start_ns < self._last_window_end_ns):
            raise ValueError("窗口起点重叠或倒退")
        previous = self._previous_delta_cross
        self._window = (start_ns, self.x[:3].copy(), self.P.copy(),
                        None if previous is None else previous[:3].copy())
        self._endpoint_cross = self.P.copy()

    def _propagate_cross(self, transition):
        if self._window is not None:
            self._endpoint_cross = transition @ self._endpoint_cross
        if self._previous_delta_cross is not None:
            self._previous_delta_cross = transition @ self._previous_delta_cross

    def finish_window(self, end_ns: int) -> ProprioWindow:
        """保留两端相关性，并输出与上一段位移的交叉块供联合建模。"""
        if self._window is None or end_ns <= self._window[0]:
            raise ValueError("缺少有效窗口起止")
        start_ns, start_position, start_cov, previous_start = self._window
        cross = self._endpoint_cross[:3, :3]
        covariance = self.P[:3, :3] + start_cov[:3, :3] - cross - cross.T
        previous = None if previous_start is None else self._previous_delta_cross[:3] - previous_start
        result = ProprioWindow(start_ns, end_ns, self.x[:3] - start_position,
                               (covariance + covariance.T) * 0.5, previous, self._endpoint_cross.copy())
        self._previous_delta_cross = self.P[:, :3] - self._endpoint_cross[:, :3]
        self._last_window_end_ns = end_ns
        self._window = None
        return result

    def reset_window_position(self, anchor_p: np.ndarray | None = None) -> None:
        """清零短窗位置及位置交叉协方差，保留热启动速度、b_a 与慢变滑移态 s_b。"""
        if self._window is not None:
            raise ValueError("窗内位置重置会破坏相对位移约束")
        if self._previous_delta_cross is not None:
            self._previous_delta_cross[:3] = 0.0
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
        """按 9D 惯性模型 + 3D OU 滑移阻尼推进 12D 状态与完整 12x12 协方差。"""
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
        self.x[9:12] = self.phi_s * self.x[9:12]

        f_mat = _EYE12.copy()
        f_mat[:3, 3:6] = dt * _EYE3
        f_mat[:3, 6:9] = -0.5 * (dt ** 2) * rot
        f_mat[3:6, 6:9] = -dt * rot
        f_mat[9:12, 9:12] = self.phi_s * _EYE3

        q_diag_b = np.exp(np.clip(np.asarray(log_q_imu, dtype=np.float64), -8.0, 4.0)) * dt + 1e-6
        q_vv_w = (rot * (q_diag_b * (float(cov_scale) ** 2))[None, :]) @ rot.T
        q_vv_w = 0.5 * (q_vv_w + q_vv_w.T) + 1e-12 * _EYE3

        q_mat = np.zeros((12, 12), dtype=np.float64)
        q_mat[:3, :3] = ((dt ** 2) / 3.0) * q_vv_w
        q_mat[:3, 3:6] = (0.5 * dt) * q_vv_w
        q_mat[3:6, :3] = (0.5 * dt) * q_vv_w
        q_mat[3:6, 3:6] = q_vv_w
        _accumulate_continuous_bias_q(q_mat, rot, self.ba_rw_var_rate, dt)
        q_mat[9:12, 9:12] = self.q_s_step * _EYE3

        self._propagate_cross(f_mat)
        self.P = f_mat @ self.P @ f_mat.T + q_mat
        self.P = 0.5 * (self.P + self.P.T)

    def update_contact(self, z_v_w, r_v_w, rot_wb, *, window_start_ns, window_end_ns,
                       observation_ids, contact) -> ContactInnovation | None:
        """从共享预测构造腿端创新，同一或重叠的采集窗最多更新一次。"""
        if not 0 <= window_start_ns < window_end_ns or not observation_ids:
            raise ValueError("接触观测缺少窗口或来源")
        if (not contact or self._used_contact_ids.intersection(observation_ids)
                or (self._last_contact_end_ns is not None and window_start_ns < self._last_contact_end_ns)):
            return None
        h_mat = self._velocity_jacobian(rot_wb)
        residual = np.asarray(z_v_w) - h_mat @ self.x
        innovation = ContactInnovation(window_start_ns, window_end_ns, tuple(observation_ids),
                                       residual, h_mat @ self.P @ h_mat.T + r_v_w, h_mat)
        self.update_velocity_world(z_v_w, r_v_w, rot_wb)
        self._last_contact_end_ns = window_end_ns
        self._used_contact_ids.update(observation_ids)
        return innovation

    @staticmethod
    def _velocity_jacobian(rot_wb):
        h_mat = np.zeros((3, 12), dtype=np.float64)
        h_mat[:, 3:6] = _EYE3
        h_mat[:, 9:12] = np.asarray(rot_wb, dtype=np.float64)
        return h_mat

    def update_velocity_world(self, z_v_w: np.ndarray, r_v_w: np.ndarray, rot_wb: np.ndarray) -> None:
        """按观测模型 z_w = v_w + R_wb * s_b + v_white 更新全部 12 维状态与协方差。"""
        self.x, self.P, transition = _joseph_update_linear(
            self.x, self.P, z_v_w, self._velocity_jacobian(rot_wb), r_v_w)
        self._propagate_cross(transition)

    def update_position(
        self,
        p_meas_w: np.ndarray,
        r_pos_w: np.ndarray,
        chi2_gate: float | None = None,
    ) -> tuple[bool, float]:
        """融入外部位置观测（如 10 Hz LiDAR 位置），支持卡方离群门控。"""
        h_mat = np.zeros((3, 12), dtype=np.float64)
        h_mat[:, :3] = _EYE3
        r_pos = np.asarray(r_pos_w, dtype=np.float64)
        s_mat = 0.5 * (self.P[:3, :3] + self.P[:3, :3].T + r_pos + r_pos.T) + 1e-12 * _EYE3
        innov = np.asarray(p_meas_w, dtype=np.float64) - self.x[:3]
        d2 = float(innov @ np.linalg.solve(s_mat, innov))
        if chi2_gate is not None and d2 > float(chi2_gate):
            return False, d2
        self.x, self.P, transition = _joseph_update_linear(self.x, self.P, p_meas_w, h_mat, r_pos)
        self._propagate_cross(transition)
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
        """执行一步 12D-OU 预测与更新，返回 (p_w, v_w, b_a, P_pp, P_vv)。"""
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
        self.update_velocity_world(z_v_w, r_v_w, rot_wb=rot_wb)
        return (
            self.x[:3].copy(),
            self.x[3:6].copy(),
            self.x[6:9].copy(),
            self.P[:3, :3].copy(),
            self.P[3:6, 3:6].copy(),
        )
