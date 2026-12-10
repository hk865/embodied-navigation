"""融合 Mesh、细节点云与骨架/支撑面的空间记忆存储。"""

from __future__ import annotations

from .planes import (
    _dominant_anchor,
    _extract_structural_plane_patches,
    _fit_planar_quads_world,
)
from .store import HybridSceneStore, scene_graph_skeleton
from .types import (
    HYBRID_STORE_SCHEMA,
    DetailPointResidual,
    HybridObjectRecord,
    PlanarMeshPatch,
    SkeletonEdge,
    SupportSurfaceMeta,
    _to_anchor_local,
    _to_world,
)

__all__ = [
    "HYBRID_STORE_SCHEMA",
    "DetailPointResidual",
    "HybridObjectRecord",
    "HybridSceneStore",
    "PlanarMeshPatch",
    "SkeletonEdge",
    "scene_graph_skeleton",
    "SupportSurfaceMeta",
    "_dominant_anchor",
    "_extract_structural_plane_patches",
    "_fit_planar_quads_world",
    "_to_anchor_local",
    "_to_world",
]
