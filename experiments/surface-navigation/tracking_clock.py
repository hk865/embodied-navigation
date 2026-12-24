"""高频预测保持与原生导航一致的锚点时效，禁用无新测量时的续发。"""

from inertial_support import IMU_PERIOD_NS
from online_prediction import InertialFollower
from pose_continuity import MotionContinuity, SurfaceSupport, blend_anchor


MAX_ANCHOR_NS = 250_000_000


def recent_anchor(sim_age_ns, wall_age_ns):
    """同时检查锚点的物理时效和实际接收时效。"""
    # 视觉状态的原始时钟有浮点舍入，最多按同一个物理半步配对。
    return -IMU_PERIOD_NS//2 < sim_age_ns <= MAX_ANCHOR_NS and 0 <= wall_age_ns <= 500_000_000


class TrackingPair:
    """按相同输入时序传播原生与表面两条轨迹，单独衰减地图校正。"""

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
