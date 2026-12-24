"""高频预测保持与原生导航一致的锚点时效，禁用无新测量时的续发。"""

from embodied_navigation.localization_mapping.continuous_surface.continuity import (
    MAX_ANCHOR_NS,
    recent_anchor,
    TrackingPair,
)

__all__ = (
    "MAX_ANCHOR_NS", "TrackingPair", "recent_anchor",
)
