"""Hierarchical Tree + 4-Edge Spatio-Temporal Graph Retrieval (CPU-first).

Implements Phase 2 (ADR-0005 Decision 3) retrieval over ``CausalMemoryLedger``
and ``HybridSceneStore``:

1. **Pose-invariant exact appearance matrix index** (``AppearanceMatrixIndex``):
   Strict ``observation_id``-indexed L2-normalized visual vectors (never
   concatenates absolute world coordinates), exact O(Nd) dense cosine search,
   and 0 recomputation across loop-closure ``pose_revision`` upgrades.
2. **Submap-local voxel spatial index** (``SubmapLocalVoxelIndex``):
   Quantizes entity geometry in submap-local frames for O(1) rigid loop
   updates plus targeted dirty-submap reprojection on non-rigid BA updates.
3. **Hierarchical memory tree** (``HierarchicalMemoryTree``):
   ``building -> floor -> room -> trajectory_segment -> leaf`` top-down
   pruning with **multi-parent** support (doorways, stairs, open-plan
   passages) and **permanent global fallback** whenever pruning yields empty.
4. **Four-edge spatio-temporal episodic graph** (``SpatioTemporalMemoryGraph``):
   ``odometry_temporal``, ``topo_adjacency``, ``appearance_cross_view``, and
   ``reasoning_prior`` edges with bounded ``h``-hop diffusion, strict causal
   prefix filtering (``as_of_ns`` + ``pose_revision``), and incremental
   cross-submap loop validation.
5. **Unified retriever & offline evaluator** (``TreeGraphRetriever``,
   ``run_tree_graph_eval``): combines tree pruning, exact O(Nd) appearance +
   voxel entry recall, bounded graph diffusion, ``InstanceRerankerHead``, and
   lightweight ``SceneDeltaStream`` emissions.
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
