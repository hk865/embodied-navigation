"""保留步末惯性运动，仅把新地图对当前机体位姿的修正分散到未来几步。"""

from math import exp

from embodied_navigation.common.geometry.lie import so3_exp, so3_log
from embodied_navigation.common.geometry.pose_buffer import interpolate_pose


class SurfaceSupport:
    """只按视觉后里程计的源时钟调整表面权重，拒接和惯性预测都不刷新支持时间。"""

    # 五帧覆盖现有末速度拟合窗口。正常 10 Hz 下允许短暂缺测，再用一秒完成过渡。
    period_ns = 100_000_000
    max_rejections = 5
    max_age_ns = max_rejections * period_ns
    transition_ns = 1_000_000_000

    def __init__(self):
        self.rejections = 0
        self.last_accepted = None
        self.first_stamp = None
        self.previous_stamp = None
        self.progress_ns = 0

    def observe(self, stamp, applied):
        """接收一次单调的表面决策，返回本锚点及它负责的惯性步共用的权重。"""
        # 锚点断流期间没有发布机会，恢复时单次最多推进一个正常周期。
        if self.previous_stamp is None:
            self.first_stamp = stamp
            elapsed = 0
        else:
            elapsed = min(stamp - self.previous_stamp, self.period_ns)
        self.previous_stamp = stamp
        if applied:
            # 正常启动要先填满观测窗口。若启动后一直缺面，首个有效校正也须渐入。
            if (self.last_accepted is None and self.rejections <= self.max_rejections
                    and stamp - self.first_stamp <= self.max_age_ns):
                self.progress_ns = self.transition_ns
            self.last_accepted = stamp
            self.rejections = 0
            self.progress_ns = min(self.transition_ns, self.progress_ns + elapsed)
        else:
            self.rejections += 1
            if self.last_accepted is None:
                return 0.
            if self.rejections > self.max_rejections or stamp - self.last_accepted > self.max_age_ns:
                self.progress_ns = max(0, self.progress_ns - elapsed)
        # 两端斜率为零。重获支撑后只有通过独立束验收的锚点才恢复权重。
        u = self.progress_ns / self.transition_ns
        return u * u * (3. - 2. * u)


def blend_anchor(native_in_map, surface, weight):
    """在同一地图系内插值机体位置与短弧旋转，避免绕远处的地图原点旋转。"""
    if weight == 1.:
        return surface
    if weight == 0.:
        return native_in_map
    return interpolate_pose(native_in_map, surface, weight)


class MotionContinuity:
    """终端发布器的独立状态。输入是已交付的地图系位姿、末速度和 IMU 角速度。"""

    def __init__(self, decay_s=.05, transport=True):
        self.decay_s = decay_s
        self.transport = transport
        self.previous = None
        self.stamp = None

    def step(self, stamp, omega, target, velocity):
        """先按当前角速率和末速度推进，再平滑吸收当前步已交付的校正。"""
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
