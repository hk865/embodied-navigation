"""Wave 1–2C 中端局部时空地图底座、三类核心查找接口与退化护栏。"""

from .degeneracy_guard import (
    DegeneracyAnalysis,
    DegeneracyGuardConfig,
    FineStructureProtectionResult,
    FineStructureProtector,
    VisualPatchCandidate,
    dalio_incremental_select,
    fuse_proprio_velocity_fallback,
    project_observable_subspace_update,
    score_and_select_visual_patches,
)
from .queries import (
    query_covisible_keyframes,
    query_cross_leaf_support,
    trace_ordered_rays,
)
from .store import (
    FrameCache,
    HotMapDoubleBuffer,
    MidtermMapStore,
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
    "DegeneracyAnalysis",
    "DegeneracyGuardConfig",
    "DegeneracyStatus",
    "DynamicTrackSnapshot",
    "FineStructureProtectionResult",
    "FineStructureProtector",
    "FrameCache",
    "FrontendHotPatch",
    "HotMapDoubleBuffer",
    "MidtermMapStore",
    "MidtermSpatialMap",
    "RawRayFrame",
    "RaySurfaceVerdict",
    "RayTraceOutcome",
    "RayVerdict",
    "ReanchorProposal",
    "SubmapPose",
    "SurfaceElement",
    "VisualPatchCandidate",
    "VisualPatchRef",
    "dalio_incremental_select",
    "fuse_proprio_velocity_fallback",
    "project_observable_subspace_update",
    "query_covisible_keyframes",
    "query_cross_leaf_support",
    "score_and_select_visual_patches",
    "trace_ordered_rays",
]
