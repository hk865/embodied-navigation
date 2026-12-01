"""层次化记忆树 + 四边时空图检索（CPU 优先）。

基于 ``CausalMemoryLedger`` 与 ``HybridSceneStore`` 实现 Phase 2（ADR-0005 决策 3）检索：

1. **位姿无关的精确外观矩阵索引**（``AppearanceMatrixIndex``）：
   严格按 ``observation_id`` 索引的 L2 归一化视觉向量（绝不拼接绝对世界坐标），
   支持精确的 O(Nd) 稠密余弦检索，且在闭环升级 ``pose_revision`` 时保持 0 重算。
2. **子图局部体素空间索引**（``SubmapLocalVoxelIndex``）：
   在子图局部坐标系中量化实体几何，支持 O(1) 刚性闭环更新以及非刚性 BA 更新时的
   定向脏子图重投影。
3. **层次化记忆树**（``HierarchicalMemoryTree``）：
   按 ``building -> floor -> room -> trajectory_segment -> leaf`` 自顶向下剪枝，
   支持**多父节点**归属（门口、楼梯、开放式通道），并在剪枝结果为空时**永久全局回退**。
4. **四边时空情景记忆图**（``SpatioTemporalMemoryGraph``）：
   包含 ``odometry_temporal``、``topo_adjacency``、``appearance_cross_view`` 与
   ``reasoning_prior`` 四类边，支持有界 ``h`` 跳扩散、严格因果前缀过滤
   （``as_of_ns`` + ``pose_revision``）以及增量式跨子图闭环校验。
5. **统一检索器与离线评测器**（``TreeGraphRetriever``、``run_tree_graph_eval``）：
   组合树剪枝、精确 O(Nd) 外观与体素入口召回、有界图扩散、``InstanceRerankerHead``
   以及轻量级 ``SceneDeltaStream`` 事件发布。
"""

from __future__ import annotations

from ._common import (
    EDGE_APPEARANCE_CROSS_VIEW,
    EDGE_ODOMETRY_TEMPORAL,
    EDGE_REASONING_PRIOR,
    EDGE_TOPO_ADJACENCY,
    TREE_LEVELS,
    VALID_EDGE_KINDS,
)
from .eval_smoke import run_tree_graph_eval
from .graph import (
    DiffusionHit,
    GraphEdge,
    GraphNode,
    NodeStateSnapshot,
    SpatioTemporalMemoryGraph,
)
from .indices import AppearanceEntry, AppearanceMatrixIndex, SubmapLocalVoxelIndex
from .retriever import RetrievalCandidate, RetrievalResult, TreeGraphRetriever
from .tree import HierarchicalMemoryTree, TreeNode, TreePruneResult

__all__ = [
    "EDGE_APPEARANCE_CROSS_VIEW",
    "EDGE_ODOMETRY_TEMPORAL",
    "EDGE_REASONING_PRIOR",
    "EDGE_TOPO_ADJACENCY",
    "TREE_LEVELS",
    "VALID_EDGE_KINDS",
    "AppearanceEntry",
    "AppearanceMatrixIndex",
    "DiffusionHit",
    "GraphEdge",
    "GraphNode",
    "HierarchicalMemoryTree",
    "NodeStateSnapshot",
    "RetrievalCandidate",
    "RetrievalResult",
    "SpatioTemporalMemoryGraph",
    "SubmapLocalVoxelIndex",
    "TreeGraphRetriever",
    "TreeNode",
    "TreePruneResult",
    "run_tree_graph_eval",
]
