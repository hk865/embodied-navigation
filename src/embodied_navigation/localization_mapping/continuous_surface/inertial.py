"""从已到达的惯性样本恢复扫描时刻轨迹，按物理步传播当前状态。"""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

IMU_PERIOD_NS = 5_000_000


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


def advance_imu(pose, velocity, force, dt, increment):
    """按实际物理步末的比力做半隐式积分，就地更新姿态、速度和位置。"""
    pose[:3, :3] = pose[:3, :3] @ increment
    velocity += (pose[:3, :3] @ force-[0., 0., 9.81])*dt
    pose[:3, 3] += velocity*dt


def zero_end_speed_offset(end_rotation, first, begin, imu, imu_times, steps, inc):
    """回代到前一时刻，给出末速度为零时沿时间正向的位移取负值。"""
    offset = np.zeros(3)
    r = end_rotation
    for j in range(begin, first, -1):
        acc = r @ imu[j, 3:] - [0., 0., 9.81]
        offset += acc*steps[j]*((imu_times[j-1]-imu_times[first])*1.e-9)
        r = r @ inc[j].T
    return offset


def at_render_knots(times, body, imu_times, imu, phase):
    """将每个原生状态向前传播至下一渲染位姿关键点。用上一段的位移与比力积分反求末速度。

    该采集器记录 5 毫秒物理步末的 IMU，时间戳有微秒级的浮点舍入。
    区间两端都取最邻近物理步，按相邻实测时间积分，首个窗口用后一个状态反求起步速度。
    """
    if len(times) < 2:
        raise ValueError("首段速度估计需要两个状态")
    query = np.r_[times, times+phase]
    after = np.clip(np.searchsorted(imu_times, query), 1, len(imu)-1)
    nearest = after - (query-imu_times[after-1] < imu_times[after]-query)
    if (np.any(np.abs(imu_times[nearest]-query) >= IMU_PERIOD_NS//2) or
            np.any(np.abs(np.diff(imu_times[nearest.min():nearest.max()+1])-IMU_PERIOD_NS) >= IMU_PERIOD_NS//2)):
        raise ValueError("IMU 缺少覆盖渲染位姿的物理步")
    base, exposure = np.split(nearest, 2)
    out = body.copy()
    steps = np.diff(imu_times, prepend=imu_times[0])*1.e-9
    inc = Rotation.from_rotvec(imu[:, :3]*steps[:, None]).as_matrix()
    forward = slice(base[0]+1, base[1]+1)
    velocity = initial_speed(body, imu[forward], steps[forward], inc[forward])
    for i, (begin, end) in enumerate(zip(base, exposure)):
        if i:
            first = base[i-1]
            velocity = zero_end_speed_offset(body[i, :3, :3], first, begin, imu, imu_times, steps, inc)
            velocity += body[i, :3, 3] - body[i-1, :3, 3]
            velocity /= (imu_times[begin]-imu_times[first])*1.e-9
        for j in range(begin+1, end+1):
            advance_imu(out[i], velocity, imu[j, 3:], steps[j], inc[j])
    return out


def solve_terminal(stamps, imu, dt, inc, anchors, corrected, fallback):
    """末姿态固定，位移减去比力回代项。最多五次已到达的修正共同给出当前位置与速度。"""
    end = anchors[-1]
    position = corrected[-1, :3, 3]
    if len(anchors) == 1:
        return position, fallback
    observed = corrected[:, :3, 3].copy()
    for row, start in enumerate(anchors[:-1]):
        observed[row] -= zero_end_speed_offset(corrected[-1, :3, :3], start, end, imu, stamps, dt, inc)
    elapsed = (stamps[anchors]-stamps[end])*1.e-9
    design = np.stack((np.ones_like(elapsed), elapsed), axis=1)
    origin, speed = np.linalg.lstsq(design, observed, rcond=None)[0]
    return origin, speed


def sample_times(stamps, targets):
    """舍入到最邻近的物理步，超过半步的缺口保持为空。"""
    index = np.searchsorted(stamps, targets-IMU_PERIOD_NS//2)
    distance = abs(stamps[np.minimum(index, len(stamps)-1)]-targets)
    return np.where(distance < IMU_PERIOD_NS//2, index, -1)


class InertialFollower:
    """以最近五帧的地图位姿估计速度，不使用地图反馈之前的未来状态。"""

    def __init__(self):
        self.samples = deque(maxlen=256)
        self.history = deque(maxlen=5)
        self.pending = deque()
        self.pose = None
        self.velocity = None
        self.active = -1
        self.anchor_data = None
        self.count = 0

    def correct(self, stamp, pose, *, anchor_data=None):
        """将测量及其随附数据一起排队，直到惯性时钟走到相应物理步才启用。"""
        self.pending.append((stamp, pose, self.count, anchor_data))
        self.count += 1

    def step(self, stamp, sample):
        """收取一个惯性样本，按源时钟启用到期的测量并返回当前位姿。"""
        dt = 0.
        if self.samples:
            delta = stamp-self.samples[-1][0]
            if abs(delta-IMU_PERIOD_NS) >= IMU_PERIOD_NS//2:
                self.samples.clear()
                self.history.clear()
                self.velocity = None
            else:
                dt = delta*1.e-9
        self.samples.append((stamp, sample))
        previous = self.active
        while self.pending and self.pending[0][0] < stamp+IMU_PERIOD_NS//2:
            t, body, self.active, self.anchor_data = self.pending.popleft()
            self.history.append((t, body))
        if self.active != previous:
            self.restart()
        elif self.velocity is not None:
            increment = Rotation.from_rotvec(sample[:3]*dt).as_matrix()
            advance_imu(self.pose, self.velocity, sample[3:], dt, increment)
        return self.pose

    def restart(self):
        """从当前连续采样段可用的锚点重新估计末速度，再积分至最新样本。"""
        clock = np.fromiter((item[0] for item in self.samples), dtype=np.int64)
        ticks = sample_times(clock, np.array([row[0] for row in self.history]))
        first = np.flatnonzero(ticks < 0)
        skip = int(first[-1])+1 if len(first) else 0
        self.pose = self.history[-1][1].copy()
        if len(ticks)-skip < 2:
            self.velocity = None
            return
        samples = np.asarray([row[1] for row in self.samples])
        states = np.asarray([row[1] for row in self.history])[skip:]
        dt = np.diff(clock, prepend=clock[0])*1.e-9
        inc = Rotation.from_rotvec(samples[:, :3]*dt[:, None]).as_matrix()
        _, self.velocity = solve_terminal(clock, samples, dt, inc, ticks[skip:], states, None)
        for j in range(ticks[-1]+1, len(clock)):
            advance_imu(self.pose, self.velocity, samples[j, 3:], dt[j], inc[j])
