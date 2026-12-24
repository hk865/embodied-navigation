"""保留步末惯性运动，仅把新地图对当前机体位姿的修正分散到未来几步。"""

from embodied_navigation.localization_mapping.continuous_surface.continuity import (
    SurfaceSupport,
    blend_anchor,
    MotionContinuity,
)

__all__ = (
    "MotionContinuity", "SurfaceSupport", "blend_anchor",
)
