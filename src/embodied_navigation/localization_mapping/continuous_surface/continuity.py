"""在同一时钟上配对原生和表面预测，失去支撑时平滑撤回地图校正。"""

from math import exp

from embodied_navigation.common.geometry.lie import so3_exp, so3_log
from embodied_navigation.common.geometry.pose_buffer import interpolate_pose
from .inertial import IMU_PERIOD_NS, InertialFollower

MAX_ANCHOR_NS = 250_000_000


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


def recent_anchor(sim_age_ns, wall_age_ns):
    """同时检查锚点的物理时效和实际接收时效。"""
    # 视觉状态的原始时钟有浮点舍入，最多按同一个物理半步配对。
    return -IMU_PERIOD_NS//2 < sim_age_ns <= MAX_ANCHOR_NS and 0 <= wall_age_ns <= 500_000_000


class TrackingPair:
    """按相同输入时序传播原生与表面两条轨迹，单独衰减地图校正。

    stamp 是源时钟的纳秒数，arrived 与 now 来自同一接收端单调时钟。
    correct 每个视觉后状态调用一次，predict 按角速度和比力组成的六维样本逐步调用。
    """

    def __init__(self, initial_alignment):
        # 固定启动换系。撤回的是后续表面约束，地图原点和轴向不能随之丢失。
        self.initial = initial_alignment.copy()
        self.support = SurfaceSupport()
        self.native = InertialFollower()
        self.surface = InertialFollower()
        self.inertial_output = MotionContinuity()
        self.tracking_output = MotionContinuity()

    def correct(self, stamp, arrived, native, surface, applied):
        """返回供规划换系的同戳锚点。两套速度拟合保留未混合的测量，避免把权重变化估成运动。"""
        weight = self.support.observe(stamp, applied)
        self.native.correct(stamp, native)
        self.surface.correct(stamp, surface, anchor_data=(stamp, arrived, weight))
        return blend_anchor(self.initial @ native, surface, weight), weight

    def predict(self, stamp, sample, now):
        """只混合同一惯性步上的预测，并使用该步已启用锚点的权重。"""
        native = self.native.step(stamp, sample)
        surface = self.surface.step(stamp, sample)
        if self.native.velocity is None or self.surface.velocity is None:
            return "cold", None
        measured, arrived, weight = self.surface.anchor_data
        if not recent_anchor(stamp - measured, now - arrived):
            return "expired", None
        # 断流后不让上次发布的末速度跨越空白区间。
        if self.tracking_output.stamp is not None and stamp - self.tracking_output.stamp > MAX_ANCHOR_NS:
            self.inertial_output = MotionContinuity()
            self.tracking_output = MotionContinuity()
        target = blend_anchor(self.initial @ native, surface, weight)
        native_velocity = self.initial[:3, :3] @ self.native.velocity
        velocity = (1. - weight) * native_velocity + weight * self.surface.velocity
        inertial = self.inertial_output.step(stamp, sample[:3], native, self.native.velocity)
        tracking = self.tracking_output.step(stamp, sample[:3], target, velocity)
        return "ready", (inertial, tracking)
