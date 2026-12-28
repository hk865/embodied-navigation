"""窄处的受惊撤步。以本人已走出的有向距离控制脚步，用同身材的抱物姿态收臂。"""

import math

import numpy as np

from .kinematics import blend
from .steering import bearing


# 窄处以屈臂护身为主。在真实街灯面片上核验三档受惊幅度后，保留外摆最小的一档。
RECOIL_WEIGHT = .16


def confined_space(network, origin, reach, neighbors):
    """以可触及的表面为界。邻人中心只来自本人已感知的上一时刻位置。"""
    return (len(network.nearest(origin, reach)) > 0
            or any(math.dist(origin, other) < reach + network.radius for other in neighbors))


def _sole(bank, model, t, q):
    """以当前身材两只鞋的局部凸包计算最低点，撤步时保持双鞋至少一处触地。"""
    body = bank.rig.world(t, q)
    bottom = []
    for foot in ("L_Foot", "R_Foot"):
        pose = body[:, bank.rig.names.index(foot)]
        vertices = bank.geometry[model][foot][0]
        bottom.append((pose[:, 2, :3] @ vertices.T).min(axis=1) + pose[:, 2, 3])
    return np.minimum(*bottom)


class GuardedRetreat:
    """撤步开始时选取与两腿当前姿态最接近的慢步相位，之后不再读取外界。"""

    def __init__(self, bank, model, before, q):
        self.origin = np.asarray(before.position[:2])
        self.axis = bearing(before.yaw)
        self.model = model
        self.row = bank.models.index(model)
        self.start, self.n, self.stride = bank.ranges[model, "slow"]
        joints = [bank.rig.names.index(f"{side}_{part}") for side in ("L", "R") for part in ("Thigh", "Calf", "Foot")]
        gait = bank.q[self.row, self.start:self.start+self.n][:, joints]
        self.phase = np.abs(np.sum(gait*q[joints], axis=-1)).sum(axis=1).argmax() / self.n

    def apply(self, bank, t, q, drive):
        distance = float((drive.position[:2] - self.origin) @ self.axis)
        phase = (self.phase + distance / self.stride) % 1.
        start, duration, _ = bank.ranges[self.model, "lift"]
        rows = np.full(2, self.row)
        frames = np.array([self.start + phase*self.n, start + min(duration, 30*drive.elapsed)])
        pos, rot = bank.sample(rows, frames)
        arm = bank.rig.arms["L"] + bank.rig.arms["R"]
        rot[0, arm] = rot[1, arm]
        # 收臂、回撤各占主导，保留原动捕的一部分受惊幅度，不改变上层决定的根轨迹。
        pos[1] = pos[0] + RECOIL_WEIGHT*(t - pos[0])
        pos[1, 0, :2] = 0.
        rot[1] = blend(rot[0], q, RECOIL_WEIGHT)
        pos[1, 0, 2] -= _sole(bank, self.model, pos[1:], rot[1:])[0]
        t[:], q[:] = pos[1], rot[1]
