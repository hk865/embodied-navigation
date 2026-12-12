"""地图的轻量读写契约；按需加载含数值投影的会话实现。"""

from .contracts import MapEvidenceSink, UnifiedMapView
from .types import (
    AnchorContribution, CommitReceipt, DynamicTrackSnapshot, EvidenceRef, FrameEvidenceBatch,
    LifecycleState, MapChanges, MapRole, OccupancyLabel, PoseRevisionBatch, SnapshotKey,
    SurfaceRole, VerifiedMapSnapshot, VerifiedObjectPrimitive, VerifiedSurfaceCluster,
    VerifiedVoxelState, planning_effect, static_gate_weight,
)


def __getattr__(name):
    if name == "VerifiedMapCore":
        from .core import VerifiedMapCore
        return VerifiedMapCore
    raise AttributeError(name)
