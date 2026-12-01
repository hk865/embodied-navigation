"""将已对齐的本体窗增量接到点云去畸变轨迹和跟踪器自车位姿。"""

from dataclasses import dataclass

import numpy as np

from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory, _validate_se3

from .contract import ProprioMotionPrior


def prior_to_se3_step(prior: ProprioMotionPrior, start_pose_world):
    if not prior.valid:
        raise ValueError("无效先验不能用于位姿传播")
    return _validate_se3(start_pose_world) @ prior.delta_t_body


def mahalanobis_gate_weight(residual, covariance_diag):
    """用同一坐标系、同一单位下的创新与总方差计算相对高斯似然。"""
    r = np.asarray(residual, dtype=float)
    v = np.asarray(covariance_diag, dtype=float)
    if (r.ndim != 1 or not r.size or r.shape != v.shape or not np.isfinite(r).all()
            or not np.isfinite(v).all() or np.any(v <= 0)):
        raise ValueError("残差与正对角方差必须逐轴匹配")
    return float(np.exp(-0.5 * np.sum(r * r / v)))


@dataclass(frozen=True)
class B6MotionInput:
    trajectory: Se3Trajectory
    robot_pose_world: np.ndarray
    weight: float


def adapt_imm_or_lidar_prior(prior, start_pose_world, start_ns, delta_residual, measurement_cov_diag):
    """调用方提供窗首锚点与六维独立观测创新；点云外参由扫描接口另传。"""
    if start_ns < 0 or start_ns >= prior.timestamp_ns:
        raise ValueError("起点须早于先验的窗尾")
    end = prior_to_se3_step(prior, start_pose_world)
    other = np.asarray(measurement_cov_diag, dtype=float)
    if other.shape != (6,) or np.any(other < 0):
        raise ValueError("观测对角方差须为六维非负数")
    weight = mahalanobis_gate_weight(delta_residual, prior.cov_delta_diag + other)
    trajectory = Se3Trajectory([(start_ns * 1e-9, start_pose_world), (prior.timestamp_ns * 1e-9, end)],
                               max_boundary_pad_s=0.0)
    return B6MotionInput(trajectory, end, weight)
