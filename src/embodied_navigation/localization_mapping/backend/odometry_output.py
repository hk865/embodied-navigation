"""把同一次位姿估计与完整协方差变换到发布的 ROS 父坐标系。"""

import numpy as np


def corrected_odometry(raw_pose, raw_covariance, correction, *, stamp_ns, frame_id, health):
    """ROS 使用世界轴上的平移和固定轴转角，所有交叉块与位姿同步换系。"""
    pose = raw_pose if correction is None else correction @ raw_pose
    match = (health is not None and health.stamp_ns == stamp_ns and health.frame_id == frame_id
             and health.tangent_order == "rot_B_trans_W" and health.perturbation_side == "right"
             and tuple(health.reference_point_B) == (0., 0., 0.))
    if match and health.covariance_valid:
        pose = np.asarray(health.T_world_body)
        basis = np.zeros((6, 6))
        basis[:3, 3:] = np.eye(3)
        basis[3:, :3] = pose[:3, :3]
        cov = np.asarray(health.covariance_6x6).reshape(6, 6)
        return pose, basis @ cov @ basis.T
    if match and not np.allclose(health.T_world_body, pose, rtol=0., atol=1e-9):
        return np.asarray(health.T_world_body), np.full((6, 6), np.nan)
    if raw_covariance is None:
        return pose, None
    cov = np.asarray(raw_covariance, dtype=float).reshape(6, 6)
    if correction is not None and np.isfinite(cov).all():
        basis = np.kron(np.eye(2), correction[:3, :3])
        cov = basis @ cov @ basis.T
    return pose, cov
