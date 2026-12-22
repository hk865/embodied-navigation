"""保留步末惯性运动，仅把新地图对当前机体位姿的修正分散到未来几步。"""

from math import exp

from embodied_navigation.common.geometry.lie import so3_exp, so3_log


class MotionContinuity:
    """终端发布器的独立状态。输入是已交付的地图系位姿、末速度和 IMU 角速度。"""

    def __init__(self, decay_s=.05, transport=True):
        self.decay_s = decay_s
        self.transport = transport
        self.previous = None
        self.stamp = None

    def step(self, stamp, omega, target, velocity):
        # 缺步与冷启动由上游停用速度。暂停时代码不积累位移或角增量。
        if self.previous is None:
            self.previous = target.copy()
        elif velocity is not None:
            dt = (stamp-self.stamp)*1.e-9
            keep = exp(-dt/self.decay_s)
            position = self.previous[:3, 3]
            rotation = self.previous[:3, :3]
            if self.transport:
                position = position+velocity*dt
                rotation = rotation @ so3_exp(omega*dt)
            result = target.copy()
            result[:3, 3] += keep*(position-target[:3, 3])
            relative = target[:3, :3].T @ rotation
            result[:3, :3] = target[:3, :3] @ so3_exp(keep*so3_log(relative))
            self.previous = result
        self.stamp = stamp
        return self.previous
