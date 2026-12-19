"""Wave 1 中端局部时空地图底座与三类核心查找接口。"""

from .queries import (
    query_covisible_keyframes,
    query_cross_leaf_support,
    trace_ordered_rays,
)
from .store import (
    FrameCache,
    HotMapDoubleBuffer,
    MidtermSpatialMap,
)
from .types import (
    CrossLeafHit,
    DegeneracyStatus,
    DynamicTrackSnapshot,
    FrontendHotPatch,
    RawRayFrame,
    RaySurfaceVerdict,
    RayTraceOutcome,
    RayVerdict,
    ReanchorProposal,
    SubmapPose,
    SurfaceElement,
    VisualPatchRef,
)

__all__ = [
    "CrossLeafHit",
    "DegeneracyStatus",
    "DynamicTrackSnapshot",
    "FrameCache",
    "FrontendHotPatch",
    "HotMapDoubleBuffer",
    "MidtermSpatialMap",
    "RawRayFrame",
    "RaySurfaceVerdict",
    "RayTraceOutcome",
    "RayVerdict",
    "ReanchorProposal",
    "SubmapPose",
    "SurfaceElement",
    "VisualPatchRef",
    "query_covisible_keyframes",
    "query_cross_leaf_support",
    "trace_ordered_rays",
]
