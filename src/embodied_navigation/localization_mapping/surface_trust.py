"""物理表面的只读光学契约。各消费者共享同一判定，观测缺失不提供通行证明。"""

from __future__ import annotations

from enum import Enum


class SurfaceTrust(Enum):
    """按实际首交面标注。玻璃后的物体和镜中虚像均不能替代宿主面。"""

    SOLID = "solid"
    TRANSMISSIVE_GLASS = "transmissive_glass"
    SPECULAR_MIRROR = "specular_mirror"
    UNKNOWN = "unknown"

    @property
    def can_see_through(self) -> bool:
        """仅经确认的透射允许观察后层，反射不提供直视路径。"""
        return self is SurfaceTrust.TRANSMISSIVE_GLASS

    @property
    def blocks_traversal(self) -> bool:
        """已证实的物理边界禁止穿行。未知时既不造障也不标空。"""
        return self is not SurfaceTrust.UNKNOWN

    @property
    def can_anchor(self) -> bool:
        """只有视觉与物理首面一致的实体可提供强视觉或语义锚。"""
        return self is SurfaceTrust.SOLID

    @property
    def optical_barrier(self) -> bool:
        """光路可能跨过物理边界，远回波不能给该面及后层投穿空票。"""
        return self in (SurfaceTrust.TRANSMISSIVE_GLASS, SurfaceTrust.SPECULAR_MIRROR)

    @classmethod
    def from_evidence(cls, *, physical_front: bool, opaque: bool = False,
                      transmitted: bool = False, reflected: bool = False) -> SurfaceTrust:
        """合并已独立复核的证据。缺首面、仅有风险提示或互相冲突时保留未知。"""
        if not physical_front or sum(map(bool, (opaque, transmitted, reflected))) != 1:
            return cls.UNKNOWN
        if transmitted:
            return cls.TRANSMISSIVE_GLASS
        return cls.SPECULAR_MIRROR if reflected else cls.SOLID
