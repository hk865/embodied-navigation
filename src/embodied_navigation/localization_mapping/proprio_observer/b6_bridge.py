"""将已对齐的本体窗增量接到点云去畸变轨迹和跟踪器自车位姿。"""

from dataclasses import dataclass

import numpy as np

from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory, _validate_se3

from .contract import ContactInnovation, ProprioMotionPrior, ProprioWindow


def prior_to_se3_step(prior: ProprioMotionPrior, start_pose_world):
    if not prior.valid:
        raise ValueError("无效先验不能用于位姿传播")
    return _validate_se3(start_pose_world) @ prior.delta_t_body


def mahalanobis_gate_weight(residual, covariance_diag):
    """用同一坐标系、同一单位下的创新与总方差计算相对高斯似然。"""
    r = np.asarray(residual, dtype=float)
    v = np.asarray(covariance_diag, dtype=float)
    if v.ndim == 2:
        if (r.ndim != 1 or v.shape != (r.size, r.size) or not np.isfinite(r).all()
                or not np.isfinite(v).all() or not np.allclose(v, v.T)):
            raise ValueError("完整协方差须有限且对称")
        whitened = np.linalg.solve(np.linalg.cholesky(v), r)
        return float(np.exp(-0.5 * (whitened @ whitened)))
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
    if prior.window_start_ns is not None and prior.window_start_ns != start_ns:
        raise ValueError("调用方窗首与已冻结的本体窗不一致")
    if start_ns < 0 or start_ns >= prior.timestamp_ns:
        raise ValueError("起点须早于先验的窗尾")
    end = prior_to_se3_step(prior, start_pose_world)
    other = np.asarray(measurement_cov_diag, dtype=float)
    if other.shape == (6,):
        other = np.diag(other)
    if (other.shape != (6, 6) or not np.isfinite(other).all() or not np.allclose(other, other.T)
            or np.min(np.linalg.eigvalsh(other)) < -1e-12):
        raise ValueError("观测协方差须为六维半正定矩阵")
    weight = mahalanobis_gate_weight(delta_residual, prior.delta_covariance + other)
    trajectory = Se3Trajectory([(start_ns * 1e-9, start_pose_world), (prior.timestamp_ns * 1e-9, end)],
                               max_boundary_pad_s=0.0)
    return B6MotionInput(trajectory, end, weight)


def contact_measurement(innovation: ContactInnovation, pose_covariance, pose_state_cross_covariance):
    """从同一联合预测抽取接触条件信息；未知位姿与本体相关性时返回零。"""
    if pose_state_cross_covariance is None:
        return np.zeros((6, 6)), np.zeros(6)
    prior = np.asarray(pose_covariance, dtype=float)
    cross = np.asarray(pose_state_cross_covariance) @ innovation.measurement_jacobian.T
    induced = np.linalg.solve(prior, cross).T
    noise = innovation.innovation_covariance - induced @ cross
    lower = np.linalg.cholesky((noise + noise.T) * 0.5)
    whitened = np.linalg.solve(lower, induced)
    return whitened.T @ whitened, -whitened.T @ np.linalg.solve(lower, innovation.residual_W)


def condition_adjacent_window(previous: ProprioWindow, current: ProprioWindow, previous_jacobian,
                              current_jacobian, previous_residual, current_residual):
    """联合两段三维位移时给出第二段条件行；输入均在同一世界系与线性化点。"""
    if current.cross_previous_W is None or previous.window_end_ns != current.window_start_ns:
        raise ValueError("缺少相邻窗口间的交叉协方差")
    conditional = np.linalg.solve(previous.covariance_W, current.cross_previous_W.T).T
    noise = current.covariance_W - conditional @ current.cross_previous_W.T
    return (current_jacobian - conditional @ previous_jacobian,
            current_residual - conditional @ previous_residual, (noise + noise.T) * 0.5)
