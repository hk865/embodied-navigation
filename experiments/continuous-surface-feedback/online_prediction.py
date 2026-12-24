"""用有限长度的 IMU 队列逐事件更新。新修正到来时从其采样时刻重积分到当前物理步。"""

from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

from clock_pairing import sample_times
from inertial_prediction import solve_terminal
from inertial_support import IMU_PERIOD_NS
from render_clock import advance_imu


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
