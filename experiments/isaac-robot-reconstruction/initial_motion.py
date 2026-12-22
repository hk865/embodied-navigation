"""用首个 SLAM 状态之前的 IMU 样本还原开头两段运动。"""

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_PERIOD_NS
from inertial_support import IMU_PERIOD_NS


def initial_speed(poses, samples, steps, spins):
    """用首段实测位移减去离散加速度引入的位移，恢复区间起点速度。"""
    orientation = poses[0, :3, :3]
    velocity = np.zeros(3)
    displacement = np.zeros(3)
    for step, spin, sample in zip(steps, spins, samples):
        orientation = orientation @ spin
        velocity += (orientation @ sample[3:]-[0., 0., 9.81])*step
        displacement += velocity*step
    return (poses[1, :3, 3]-poses[0, :3, 3]-displacement)/np.sum(steps)


def before_first(times, poses, timestamps, values):
    """用第一段状态差和加速度求初始速度，再按物理步反向积分。"""
    dt_ns = IMU_PERIOD_NS
    count = COMPLETE_SCAN_PERIOD_NS // dt_ns
    begin = int(round((times[0]-timestamps[0])/dt_ns))
    start = begin-2*count
    stop = begin+count+1
    if start < 0 or stop > len(timestamps) or np.any(np.abs(np.diff(timestamps[start:stop])-dt_ns) > dt_ns/2):
        raise ValueError("积分起点之前必须保留两个扫描周期的原始 IMU，之后需要一段完整位移")
    dt = dt_ns*1.e-9
    samples = values[start:stop]
    spins = Rotation.from_rotvec(samples[:, :3]*dt).as_matrix()
    positions = np.tile(np.eye(4), (len(samples), 1, 1))
    positions[2*count] = poses[0]
    forward = slice(2*count+1, None)
    velocity = initial_speed(poses, samples[forward], np.full(count, dt), spins[forward])
    for j in range(2*count, 0, -1):
        positions[j-1, :3, :3] = positions[j, :3, :3] @ spins[j].T
    accelerations = np.einsum("nij,nj->ni", positions[:2*count+1, :3, :3], samples[:2*count+1, 3:]) - [0., 0., 9.81]
    for j in range(2*count, 0, -1):
        positions[j-1, :3, 3] = positions[j, :3, 3] - velocity*dt
        velocity -= accelerations[j]*dt
    return positions[[0, count]]
