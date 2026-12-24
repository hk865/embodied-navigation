"""用有限长度的 IMU 队列逐事件更新。新修正到来时从其采样时刻重积分到当前物理步。"""

from embodied_navigation.localization_mapping.continuous_surface.inertial import InertialFollower

__all__ = (
    "InertialFollower",
)
