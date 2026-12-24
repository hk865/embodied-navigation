"""将稀疏 SLAM 状态和高频 IMU 合成离线扫内约束，保留整体回环修正。"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.continuous_surface.inertial import IMU_PERIOD_NS


def reconcile(observed, relative, order, strength):
    """最小二乘保留状态先验，旋转约束一阶差分，平移约束二阶差分。"""
    count = len(observed)
    coefficients = (-1., 1.) if order == 1 else (1., -2., 1.)
    difference = diags(coefficients, np.arange(order+1), shape=(count-order, count))
    prior = diags(np.r_[1.e6, np.ones(count-1)])
    delta = spsolve((prior + strength**2 * (difference.T @ difference)).tocsc(),
                    prior @ (observed-relative))
    return delta+relative


def smooth_motion(times, body, imu_times, samples, angular=12., linear=20.):
    """仅限固定频率的完整记录。IMU 提供短时形状，长期漂移由原轨迹约束。"""
    step_ns = IMU_PERIOD_NS
    ix = np.rint((times-imu_times[0])/step_ns).astype(int)
    if (ix[0] < 0 or ix[-1] >= len(imu_times) or np.ptp(np.diff(ix)) or
            np.any(np.abs(np.diff(imu_times)-step_ns) >= step_ns//2)):
        raise ValueError("惯性差分要求等间隔观测且物理步完整")
    raw = samples[ix[0]:ix[-1]+1]
    ix -= ix[0]
    dt = step_ns * 1.e-9
    increments = Rotation.from_rotvec(raw[:, :3]*dt).as_matrix()
    spin = np.empty_like(increments)
    spin[0] = body[0, :3, :3]
    for i in range(1, len(spin)):
        spin[i] = spin[i-1] @ increments[i]
    drift = Rotation.from_matrix(body[:, :3, :3] @ spin[ix].transpose(0, 2, 1)).as_rotvec()
    filtered = reconcile(drift, np.zeros_like(drift), 1, angular)
    at_ticks = np.column_stack([np.interp(np.arange(len(raw)), ix, axis) for axis in filtered.T])
    orientations = Rotation.from_rotvec(at_ticks).as_matrix() @ spin
    acceleration = np.einsum("ijk,ik->ij", orientations, raw[:, 3:]) - [0., 0., 9.81]
    predicted = np.cumsum(np.cumsum(acceleration, axis=0), axis=0)*dt**2
    result = body.copy()
    result[:, :3, :3] = orientations[ix]
    result[:, :3, 3] = reconcile(body[:, :3, 3], predicted[ix], 2, linear)
    return result
