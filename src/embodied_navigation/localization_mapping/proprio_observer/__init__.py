"""四足本体运动观测器的数据契约与训练接口。"""

from .surrogate import (
    SurrogateCalibrationMetrics,
    SurrogateNoiseConfig,
    SurrogateTrajectoryBundle,
    build_surrogate_motion_trajectory,
)

__all__ = [
    "SurrogateCalibrationMetrics",
    "SurrogateNoiseConfig",
    "SurrogateTrajectoryBundle",
    "build_surrogate_motion_trajectory",
]
