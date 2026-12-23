"""高频预测保持与原生导航一致的锚点时效，禁用无新测量时的续发。"""

from inertial_support import IMU_PERIOD_NS


def recent_anchor(sim_age_ns, wall_age_ns):
    # 视觉状态的原始时钟有浮点舍入，最多按同一个物理半步配对。
    return -IMU_PERIOD_NS//2 < sim_age_ns <= 250_000_000 and 0 <= wall_age_ns <= 500_000_000
