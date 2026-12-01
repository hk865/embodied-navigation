"""Pure-CPU offline 3D connected-mesh derivation, completion, PBR/COLMAP export, and 2DGS comparison.

Strict offline bypass layer:
- Never modifies online SLAM or agent hot paths.
- Reads causal prefix snapshots ``(as_of_ns, pose_revision)`` from
  ``CausalMemoryLedger`` + ``HybridSceneStore`` with zero future leakage.
- Enforces single-GPU serial execution budgets (<= 14 GB for Hunyuan3D,
  <= 16 GB for 2DGS/PGSR) while providing deterministic pure-CPU fallbacks
  for tests without GPU or external weights.
"""

from __future__ import annotations

from ._common import (
    COLMAP_MANIFEST_SCHEMA,
    HUNYUAN3D_VRAM_BUDGET_LIMIT_GB,
    OFFLINE_RECON_MANIFEST_SCHEMA,
    PBR_BUNDLE_SCHEMA,
    PROTOTYPE_LIBRARY_SCHEMA,
    TWODGS_VRAM_BUDGET_LIMIT_GB,
)
from .completion_align import (
    AlignmentCameraView,
    CompletionResult,
    GravityLockedAlignmentResult,
    GravityLockedSurfaceAligner,
    Hunyuan3DCompletionBackend,
    ObjectPrototype,
    ObjectPrototypeLibrary,
    PrototypeMatch,
)
from .mesh_derivation import (
    DerivedMeshEntity,
    DerivedMeshScene,
    MeshCleanStats,
    clean_and_orient_mesh,
    compute_vertex_normals,
    derive_connected_meshes_from_memory,
    write_obj_and_mtl,
)
from .pbr_colmap_export import (
    TwoDGSComparisonRunner,
    export_colmap_dataset,
    export_pbr_asset_bundle,
)
from .smoke import run_offline_recon_smoke

__all__ = [
    "COLMAP_MANIFEST_SCHEMA",
    "HUNYUAN3D_VRAM_BUDGET_LIMIT_GB",
    "OFFLINE_RECON_MANIFEST_SCHEMA",
    "PBR_BUNDLE_SCHEMA",
    "PROTOTYPE_LIBRARY_SCHEMA",
    "TWODGS_VRAM_BUDGET_LIMIT_GB",
    "AlignmentCameraView",
    "CompletionResult",
    "DerivedMeshEntity",
    "DerivedMeshScene",
    "GravityLockedAlignmentResult",
    "GravityLockedSurfaceAligner",
    "Hunyuan3DCompletionBackend",
    "MeshCleanStats",
    "ObjectPrototype",
    "ObjectPrototypeLibrary",
    "PrototypeMatch",
    "TwoDGSComparisonRunner",
    "clean_and_orient_mesh",
    "compute_vertex_normals",
    "derive_connected_meshes_from_memory",
    "export_colmap_dataset",
    "export_pbr_asset_bundle",
    "run_offline_recon_smoke",
    "write_obj_and_mtl",
]
