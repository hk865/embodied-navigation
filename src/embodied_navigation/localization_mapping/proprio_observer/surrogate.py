"""带准确噪声标定的本体运动状态代理生成器（仅用于离线仿真与动态 SLAM 闭环验证）。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry import pose_transform
from embodied_navigation.perception.dynamic_lidar_filter import _validate_se3

from .b6_bridge import B6MotionInput, adapt_imm_or_lidar_prior, prior_to_se3_step
from .contract import ProprioMotionPrior


def _validate_positive_vec3(values: tuple[float, float, float], name: str) -> tuple[float, float, float]:
    """校验三维标准差参数为严格正的有限浮点数。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all() or np.any(arr <= 0.0):
        raise ValueError(f"{name} 必须为三维正有限数值")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _se3_exp_delta(xi: np.ndarray) -> np.ndarray:
    """将六维局部扰动 [dx, dy, dz, rx, ry, rz] 映射为 SE(3) 右乘微增量。"""
    vec = np.asarray(xi, dtype=np.float64)
    q_xyzw = Rotation.from_rotvec(vec[3:]).as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    return pose_transform(vec[:3], q_wxyz)


def _se3_log_delta(base_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    """计算满足 base_pose @ _se3_exp_delta(xi) == target_pose 的六维误差向量。"""
    diff = np.linalg.inv(base_pose) @ target_pose
    rotvec = Rotation.from_matrix(diff[:3, :3]).as_rotvec()
    return np.concatenate([diff[:3, 3], rotvec]).astype(np.float64)


@dataclass(frozen=True)
class SurrogateNoiseConfig:
    """模拟“真值 + 准确标定噪声（轮速/IMU + 周期性低频定位锚点）”的代理噪声配置。"""

    odom_trans_sigma_m: tuple[float, float, float] = (0.0025, 0.0025, 0.0020)
    odom_rot_sigma_rad: tuple[float, float, float] = (0.0012, 0.0012, 0.0020)
    vel_sigma_mps: tuple[float, float, float] = (0.03, 0.03, 0.02)
    gps_period_s: float | None = 0.20
    gps_trans_sigma_m: tuple[float, float, float] = (0.015, 0.015, 0.012)
    gps_rot_sigma_rad: tuple[float, float, float] = (0.004, 0.004, 0.006)
    slip_events: tuple[tuple[float, float, float], ...] = ()
    calibrated: bool = True
    seed: int = 2026

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "odom_trans_sigma_m",
            _validate_positive_vec3(self.odom_trans_sigma_m, "odom_trans_sigma_m"),
        )
        object.__setattr__(
            self,
            "odom_rot_sigma_rad",
            _validate_positive_vec3(self.odom_rot_sigma_rad, "odom_rot_sigma_rad"),
        )
        object.__setattr__(
            self,
            "vel_sigma_mps",
            _validate_positive_vec3(self.vel_sigma_mps, "vel_sigma_mps"),
        )
        if self.gps_period_s is not None:
            if (
                isinstance(self.gps_period_s, bool)
                or not isinstance(self.gps_period_s, Real)
                or not math.isfinite(self.gps_period_s)
                or self.gps_period_s <= 0.0
            ):
                raise ValueError("gps_period_s 必须为正有限浮点秒数或 None")
            object.__setattr__(self, "gps_period_s", float(self.gps_period_s))
        object.__setattr__(
            self,
            "gps_trans_sigma_m",
            _validate_positive_vec3(self.gps_trans_sigma_m, "gps_trans_sigma_m"),
        )
        object.__setattr__(
            self,
            "gps_rot_sigma_rad",
            _validate_positive_vec3(self.gps_rot_sigma_rad, "gps_rot_sigma_rad"),
        )
        cleaned_events: list[tuple[float, float, float]] = []
        for idx, ev in enumerate(self.slip_events):
            if len(ev) != 3:
                raise ValueError(f"slip_events[{idx}] 必须为 (t_start_s, t_end_s, noise_scale)")
            t_s, t_e, scale = float(ev[0]), float(ev[1]), float(ev[2])
            if not (math.isfinite(t_s) and math.isfinite(t_e) and math.isfinite(scale)):
                raise ValueError(f"slip_events[{idx}] 包含非有限数值")
            if t_e <= t_s:
                raise ValueError(f"slip_events[{idx}] 需要满足 t_end_s > t_start_s")
            if scale < 1.0:
                raise ValueError(f"slip_events[{idx}] 的 noise_scale 不能小于 1.0")
            cleaned_events.append((t_s, t_e, scale))
        object.__setattr__(self, "slip_events", tuple(cleaned_events))
        if not isinstance(self.calibrated, bool):
            raise ValueError("calibrated 必须为布尔值")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed 必须为整数")


@dataclass(frozen=True)
class SurrogateCalibrationMetrics:
    """代理轨迹不确定度标定与融合诊断指标。"""

    delta_nees_mean: float
    vel_nees_mean: float
    pose_pos_rmse_m: float
    pose_rot_rmse_deg: float
    mean_gate_weight: float
    min_gate_weight: float
    gps_update_count: int
    window_count: int

    def to_dict(self) -> dict[str, float | int]:
        """导出可序列化指标字典。"""
        return {
            "delta_nees_mean": float(self.delta_nees_mean),
            "vel_nees_mean": float(self.vel_nees_mean),
            "pose_pos_rmse_m": float(self.pose_pos_rmse_m),
            "pose_rot_rmse_deg": float(self.pose_rot_rmse_deg),
            "mean_gate_weight": float(self.mean_gate_weight),
            "min_gate_weight": float(self.min_gate_weight),
            "gps_update_count": int(self.gps_update_count),
            "window_count": int(self.window_count),
        }


@dataclass(frozen=True)
class SurrogateTrajectoryBundle:
    """代理轨迹完整输出包：估计位姿序列、先验列表、B6 桥接输入与标定指标。"""

    est_samples: tuple[tuple[float, np.ndarray], ...]
    priors: tuple[ProprioMotionPrior, ...]
    b6_inputs: tuple[B6MotionInput, ...]
    metrics: SurrogateCalibrationMetrics


def _active_slip_scale(t_s: float, events: tuple[tuple[float, float, float], ...]) -> float:
    """返回当前时刻命中的最大打滑噪声放大倍数。"""
    scale = 1.0
    for t_start, t_end, ev_scale in events:
        if t_start <= t_s <= t_end and ev_scale > scale:
            scale = ev_scale
    return scale


def build_surrogate_motion_trajectory(
    truth_samples: Sequence[tuple[float, np.ndarray]],
    config: SurrogateNoiseConfig | None = None,
) -> SurrogateTrajectoryBundle:
    """从真值位姿序列构造带准确协方差标定的代理本体运动估计轨迹。

    每条输出先验均显式标记 ``regime="surrogate_*_noisy_truth"``，仅用于离线仿真
    和动态分支前置闭环验证，严禁混淆为真实学习模型或正式在线真值定位源。
    """
    cfg = config or SurrogateNoiseConfig()
    if len(truth_samples) < 2:
        raise ValueError("truth_samples 至少需要两个采样点")

    validated: list[tuple[float, np.ndarray]] = []
    prev_t = -float("inf")
    for t_raw, pose_raw in truth_samples:
        t_val = float(t_raw)
        if not math.isfinite(t_val) or t_val < 0.0 or t_val <= prev_t:
            raise ValueError("truth_samples 时间戳必须为非负、严格递增的有限浮点数")
        validated.append((t_val, _validate_se3(pose_raw, "truth_pose")))
        prev_t = t_val

    rng = np.random.default_rng(cfg.seed)
    nom_delta_sigma = np.array(
        [*cfg.odom_trans_sigma_m, *cfg.odom_rot_sigma_rad], dtype=np.float64
    )
    nom_vel_sigma = np.array(cfg.vel_sigma_mps, dtype=np.float64)
    r_gps_diag = np.square(
        np.array([*cfg.gps_trans_sigma_m, *cfg.gps_rot_sigma_rad], dtype=np.float64)
    )

    t_init, pose_init = validated[0]
    est_pose = pose_init.copy()
    p_diag = np.full(6, 1e-8, dtype=np.float64)
    est_samples: list[tuple[float, np.ndarray]] = [(t_init, est_pose.copy())]
    priors: list[ProprioMotionPrior] = []
    b6_inputs: list[B6MotionInput] = []
    gate_weights: list[float] = []

    delta_nees_list: list[float] = []
    vel_nees_list: list[float] = []
    pos_sq_errs: list[float] = []
    rot_sq_errs_deg: list[float] = []

    next_gps_t = (t_init + cfg.gps_period_s) if cfg.gps_period_s is not None else float("inf")
    gps_count = 0

    for idx in range(1, len(validated)):
        t0, t0_pose = validated[idx - 1]
        t1, t1_pose = validated[idx]
        dt = t1 - t0

        slip_scale = _active_slip_scale(t1, cfg.slip_events)
        true_delta_sigma = slip_scale * nom_delta_sigma
        true_vel_sigma = slip_scale * nom_vel_sigma
        rep_delta_sigma = true_delta_sigma if cfg.calibrated else nom_delta_sigma
        rep_vel_sigma = true_vel_sigma if cfg.calibrated else nom_vel_sigma

        delta_true = np.linalg.inv(t0_pose) @ t1_pose
        v_true = t1_pose[:3, :3].T @ ((t1_pose[:3, 3] - t0_pose[:3, 3]) / dt)

        eps_delta = rng.normal(0.0, true_delta_sigma)
        eps_vel = rng.normal(0.0, true_vel_sigma)

        delta_meas = delta_true @ _se3_exp_delta(eps_delta)
        vel_meas = v_true + eps_vel
        cov_delta_diag = np.square(rep_delta_sigma)
        cov_vel_diag = np.square(rep_vel_sigma)

        in_slip = slip_scale > 1.0
        regime = "surrogate_slip_noisy_truth" if in_slip else "surrogate_nominal_noisy_truth"
        slip_prob = 0.75 if in_slip else 0.05
        t1_ns = int(round(t1 * 1e9))
        t0_ns = int(round(t0 * 1e9))
        if t1_ns <= t0_ns:
            t1_ns = t0_ns + 1

        prior = ProprioMotionPrior(
            delta_t_body=delta_meas,
            vel_body_mps=vel_meas,
            cov_vel_diag=cov_vel_diag,
            cov_delta_diag=cov_delta_diag,
            slip_prob=slip_prob,
            regime=regime,
            valid=True,
            timestamp_ns=t1_ns,
        )
        priors.append(prior)

        delta_nees_list.append(float(np.sum(np.square(eps_delta) / cov_delta_diag)))
        vel_nees_list.append(float(np.sum(np.square(eps_vel) / cov_vel_diag)))

        est_prev = est_pose
        est_prop = prior_to_se3_step(prior, est_prev)
        p_prop = p_diag + prior.cov_delta_diag

        if cfg.gps_period_s is not None and t1 + 1e-9 >= next_gps_t:
            gps_sigma = np.array([*cfg.gps_trans_sigma_m, *cfg.gps_rot_sigma_rad], dtype=np.float64)
            eps_gps = rng.normal(0.0, gps_sigma)
            t_gps = t1_pose @ _se3_exp_delta(eps_gps)
            innovation = _se3_log_delta(est_prop, t_gps)
            # p_prop - prior.cov_delta_diag 即上一锚点至当前窗首的累计协方差，与单步先验之和构成完整创新方差。
            other_cov = np.maximum(0.0, p_prop - prior.cov_delta_diag) + r_gps_diag
            b6_in = adapt_imm_or_lidar_prior(prior, est_prev, t0_ns, innovation, other_cov)
            b6_inputs.append(b6_in)
            gate_weights.append(b6_in.weight)

            gain = p_prop / (p_prop + r_gps_diag)
            est_pose = est_prop @ _se3_exp_delta(gain * innovation)
            p_diag = np.maximum(1e-10, (1.0 - gain) * p_prop)
            gps_count += 1
            while next_gps_t <= t1 + 1e-9:
                next_gps_t += cfg.gps_period_s
        else:
            est_pose = est_prop
            p_diag = p_prop

        est_samples.append((t1, est_pose.copy()))
        pos_err = est_pose[:3, 3] - t1_pose[:3, 3]
        pos_sq_errs.append(float(np.dot(pos_err, pos_err)))
        rot_err_rad = float(np.linalg.norm(_se3_log_delta(t1_pose, est_pose)[3:]))
        rot_sq_errs_deg.append(math.degrees(rot_err_rad) ** 2)

    metrics = SurrogateCalibrationMetrics(
        delta_nees_mean=float(np.mean(delta_nees_list)),
        vel_nees_mean=float(np.mean(vel_nees_list)),
        pose_pos_rmse_m=math.sqrt(float(np.mean(pos_sq_errs))),
        pose_rot_rmse_deg=math.sqrt(float(np.mean(rot_sq_errs_deg))),
        mean_gate_weight=float(np.mean(gate_weights)) if gate_weights else 1.0,
        min_gate_weight=float(np.min(gate_weights)) if gate_weights else 1.0,
        gps_update_count=gps_count,
        window_count=len(priors),
    )
    return SurrogateTrajectoryBundle(
        est_samples=tuple(est_samples),
        priors=tuple(priors),
        b6_inputs=tuple(b6_inputs),
        metrics=metrics,
    )
