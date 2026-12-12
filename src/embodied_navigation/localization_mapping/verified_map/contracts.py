"""生产者提交一整个捕获或位姿批次，消费者固定一次不可变快照。"""

from typing import Optional, Protocol

from .types import (
    CommitReceipt, FrameEvidenceBatch, MapChanges, PoseRevisionBatch, SnapshotKey,
    VerifiedMapSnapshot, planning_effect, static_gate_weight,
)


class UnifiedMapView(Protocol):
    def latest(self) -> VerifiedMapSnapshot: ...

    def slice(self, as_of_ns: int, pose_revision: int, *,
              end_offset: Optional[int] = None) -> VerifiedMapSnapshot: ...

    def changes(self, since: SnapshotKey, until: SnapshotKey) -> MapChanges: ...


class MapEvidenceSink(Protocol):
    def submit_frame(self, batch: FrameEvidenceBatch) -> CommitReceipt: ...

    def publish_poses(self, batch: PoseRevisionBatch) -> CommitReceipt: ...
