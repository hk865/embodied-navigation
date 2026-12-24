"""把当前帧已经产生的实例、面元、可观测性与位姿修订提供给只读消费者。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from ..surface_trust import SurfaceTrust
from .revision_bridge import PoseRevision
from .shadow_tracker import ShadowStepOutput
from .store import MidtermMapStore
from .types import DegeneracyStatus


@dataclass(frozen=True)
class MidtermSnapshot:
    """所有时间均为同一次运行中的传感器纳秒，未确认或晚于当前帧的修订留空。"""

    stamp_ns: int
    tracking: ShadowStepOutput
    surface_trust: Mapping[int, SurfaceTrust]
    observability: DegeneracyStatus | None
    pose_revision: int | None
    revision_stamp_ns: int | None

    def __post_init__(self) -> None:
        """与调用方的表面映射脱离，读者不能替换或增删标签。"""
        object.__setattr__(self, "surface_trust", MappingProxyType(dict(self.surface_trust)))


def read_midterm_snapshot(
    store: MidtermMapStore,
    tracking: ShadowStepOutput,
    *,
    as_of_ns: int,
    surface_ids: Iterable[int] = (),
    revision: PoseRevision | None = None,
) -> MidtermSnapshot:
    """由地图所有者在帧边界调用一次，把结果交给异步读者。

    逐点实例号只能解释同一帧的点列。修订传入桥接器已确认的 latest。
    只读取指定面元和当前观测槽，不查询历史版本，也不消费待热换增量。
    """
    if tracking.stamp_ns != as_of_ns or any(t.stamp_ns != as_of_ns for t in tracking.active_snapshots):
        raise ValueError("逐点实例号和轨迹必须与当前激光帧同戳")
    trust = {}
    for sid in surface_ids:
        surface = store.get_surface(sid)
        if (surface is None or not surface.active
                or max(surface.first_hit_ns, surface.last_hit_ns, surface.last_free_ns) > as_of_ns):
            trust[sid] = SurfaceTrust.UNKNOWN
        else:
            trust[sid] = surface.trust
    status, _ = store.read_observability_snapshot()
    if status is not None and status.stamp_ns > as_of_ns:
        status = None
    if revision is not None and revision.stamp_ns > as_of_ns:
        revision = None
    return MidtermSnapshot(
        as_of_ns, tracking, trust, status,
        revision.pose_revision if revision is not None else None,
        revision.stamp_ns if revision is not None else None,
    )
