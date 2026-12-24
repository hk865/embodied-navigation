"""将连续面残差送入固定提交的退化保护器，并保留独立复核线束。"""

from collections import deque

import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.constraints import (
    GUARD_DIGEST,
    ORDER,
    read_guard,
    Matches,
    Constraint,
    linearize,
    choose,
    split_guard,
    FrozenSurface as SurfaceMap,
)

from visits import prior_files

__all__ = (
    "Constraint", "FrozenSurface", "GUARD_DIGEST", "MapActivation", "Matches", "ORDER",
    "choose", "linearize", "read_guard", "split_guard",
)


class FrozenSurface(SurfaceMap):
    """仅离线复访需要从原始访次目录解析先验网格及关键帧。"""

    def __init__(self, source, run, name, original=False):
        self.root, prior = prior_files(source, name)
        super().__init__(run/"models"/name, prior=prior if original else None)


class MapActivation:
    """只提交通过当前复核的变换。延迟路径额外检查三帧一致性。"""

    def __init__(self, policy):
        self.policy = policy
        self.active = np.eye(4)
        self.history = deque(maxlen=3)

    def approved(self, native, correction, applied):
        """按当前实验策略判断是否允许地图校正用于后续关联。"""
        if self.policy == "fixed":
            return False
        if self.policy == "each":
            return applied
        if not applied:
            self.history.clear()
            return False
        self.history.append(correction)
        if len(self.history) < self.history.maxlen:
            return False
        # 在当前机体位置检查差异。世界原点相距较远时，单看变换的平移会放大旋转误差。
        candidates = np.stack(self.history) @ native
        center = candidates[:, :3, 3]
        stable = np.max(np.linalg.norm(center-center[-1], axis=1)) <= .01
        changed = np.linalg.norm(center[-1]-(self.active @ native)[:3, 3]) > .035
        return bool(stable and changed)
