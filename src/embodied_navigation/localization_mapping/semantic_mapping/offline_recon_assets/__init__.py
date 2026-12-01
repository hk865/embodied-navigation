"""纯 CPU 离线 3D 连通网格推导、补全对齐、PBR/COLMAP 导出与 2DGS 对比模块。

严格的离线旁路层：
- 绝不修改在线 SLAM 或智能体热路径。
- 从 ``CausalMemoryLedger`` + ``HybridSceneStore`` 读取因果前缀快照
  ``(as_of_ns, pose_revision)``，保证零未来信息泄漏。
- 强制单 GPU 串行执行预算（Hunyuan3D <= 14 GB，2DGS/PGSR <= 16 GB），
  同时为无 GPU 或无外部权重的测试环境提供确定性纯 CPU 回退实现。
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
