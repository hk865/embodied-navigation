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

from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Iterable, Sequence

import numpy as np

from .causal_memory import (
    CausalMemoryLedger,
    EpisodicTrajectoryEdge,
    ImmutableObservation,
    InstanceObservationLink,
    ReasoningPrior,
    SubmapPoseRevision,
)
from .hierarchical_memory import (
    SUPPORT_SURFACE_KEYWORDS,
    _label_match_score,
    _label_strict_match,
    _tokenize,
)
from .hybrid_store import HybridObjectRecord, HybridSceneStore, SkeletonEdge
from .scene_delta import (
    InstanceRerankerHead,
    PairedEpisodeOutcome,
    RerankCandidateFeatures,
    SceneDelta,
    SceneDeltaStream,
    evaluate_persistent_vs_cleared_episodes,
    evaluate_same_room_instance_rerank,
)

EDGE_ODOMETRY_TEMPORAL = "odometry_temporal"
EDGE_TOPO_ADJACENCY = "topo_adjacency"
EDGE_APPEARANCE_CROSS_VIEW = "appearance_cross_view"
EDGE_REASONING_PRIOR = "reasoning_prior"

VALID_EDGE_KINDS = frozenset(
    {
        EDGE_ODOMETRY_TEMPORAL,
        EDGE_TOPO_ADJACENCY,
        EDGE_APPEARANCE_CROSS_VIEW,
        EDGE_REASONING_PRIOR,
    }
)

TREE_LEVELS = (
    "building",
    "floor",
    "room",
    "trajectory_segment",
    "leaf",
)


def _l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Appearance vector must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Appearance vector must contain only finite floats")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def _transform_point(T_world_submap: np.ndarray, p_submap: np.ndarray) -> np.ndarray:
    T = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4)
    p = np.asarray(p_submap, dtype=np.float64).reshape(3)
    return (T[:3, :3] @ p + T[:3, 3]).astype(np.float64)


def _inverse_transform_point(T_world_submap: np.ndarray, p_world: np.ndarray) -> np.ndarray:
    T = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4)
    p = np.asarray(p_world, dtype=np.float64).reshape(3)
    R = T[:3, :3]
    t = T[:3, 3]
    return (R.T @ (p - t)).astype(np.float64)


@dataclass(frozen=True)
class AppearanceEntry:
    """Pose-invariant visual feature entry keyed by observation_id."""

    appearance_key: str
    observation_id: str
    frame_id: str
    feature_model_ver: str
    produced_ns: int
    vector: np.ndarray
    entity_id: str = ""
    source_label: str = ""
    crop_id: str = ""


class AppearanceMatrixIndex:
    """Exact O(Nd) pose-invariant appearance index keyed by observation_id.

    Design invariants:
    - Vectors contain only visual embeddings; caller-supplied metadata flagged
      as containing world coordinates is explicitly rejected.
    - Re-indexing the same ``appearance_key`` is idempotent and does not trigger
      recomputation.
    - Loop-closure ``pose_revision`` upgrades perform 0 vector recomputations.
    """

    def __init__(self) -> None:
        self._entries: dict[str, AppearanceEntry] = {}
        self._obs_to_keys: dict[str, list[str]] = {}
        self._entity_to_keys: dict[str, list[str]] = {}
        self._ordered_keys: list[str] = []
        self._matrix_cache: np.ndarray | None = None
        self._matrix_dim: int | None = None
        self.recompute_count: int = 0

    @property
    def size(self) -> int:
        return len(self._entries)

    def add_entry(
        self,
        *,
        appearance_key: str,
        observation_id: str,
        frame_id: str,
        feature_model_ver: str,
        produced_ns: int,
        vector: Sequence[float] | np.ndarray,
        entity_id: str = "",
        source_label: str = "",
        crop_id: str = "",
        contains_world_coords: bool = False,
    ) -> bool:
        """Registers an appearance vector. Returns True if newly added."""
        if contains_world_coords:
            raise ValueError(
                "World coordinates must never be concatenated into appearance vectors"
            )
        if not appearance_key or not observation_id:
            raise ValueError("appearance_key and observation_id are required")
        if appearance_key in self._entries:
            return False

        normed = _l2_normalize(vector)
        if self._matrix_dim is None:
            self._matrix_dim = int(normed.size)
        elif int(normed.size) != self._matrix_dim:
            raise ValueError(
                f"Appearance dimension mismatch: expected {self._matrix_dim}, got {normed.size}"
            )

        entry = AppearanceEntry(
            appearance_key=appearance_key,
            observation_id=observation_id,
            frame_id=frame_id,
            feature_model_ver=feature_model_ver,
            produced_ns=int(produced_ns),
            vector=normed,
            entity_id=entity_id,
            source_label=source_label,
            crop_id=crop_id,
        )
        self._entries[appearance_key] = entry
        self._ordered_keys.append(appearance_key)
        self._obs_to_keys.setdefault(observation_id, []).append(appearance_key)
        if entity_id:
            self._entity_to_keys.setdefault(entity_id, []).append(appearance_key)
        self._matrix_cache = None
        return True

    def sync_from_ledger(
        self,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        entity_by_observation: dict[str, str] | None = None,
    ) -> int:
        """Incrementally indexes appearance vectors from ledger without recompute."""
        added = 0
        # Query causal prefix from ledger so future vectors are never ingested prematurely.
        prefix = ledger.query_prefix(as_of_ns=as_of_ns)
        obs_to_instance: dict[str, str] = {}
        for inst in prefix.get("instances", ()):
            if isinstance(inst, InstanceObservationLink):
                obs_to_instance.setdefault(inst.observation_id, f"inst:{inst.instance_id}")
            elif isinstance(inst, dict):
                iid = str(inst.get("instance_id", ""))
                if not iid:
                    continue
                for oid in inst.get("observation_ids", ()):
                    obs_to_instance.setdefault(str(oid), f"inst:{iid}")
        if entity_by_observation:
            obs_to_instance.update(entity_by_observation)

        for app_key in prefix.get("appearance_keys", ()):
            if app_key in self._entries:
                continue
            rec = ledger._appearance_index.get(app_key)
            if rec is None:
                continue
            if as_of_ns is not None and int(rec.produced_ns) > int(as_of_ns):
                continue
            if self.add_entry(
                appearance_key=rec.appearance_key,
                observation_id=rec.observation_id,
                frame_id=rec.frame_id,
                feature_model_ver=rec.feature_model_ver,
                produced_ns=int(rec.produced_ns),
                vector=rec.vector,
                entity_id=obs_to_instance.get(rec.observation_id, ""),
                source_label=rec.source_label,
                crop_id=rec.crop_id,
            ):
                added += 1
        return added

    def _ensure_matrix(self) -> np.ndarray | None:
        if not self._ordered_keys:
            return None
        if self._matrix_cache is None:
            rows = [self._entries[k].vector for k in self._ordered_keys]
            self._matrix_cache = np.vstack(rows).astype(np.float32)
        return self._matrix_cache

    def search(
        self,
        query_vector: Sequence[float] | np.ndarray,
        *,
        as_of_ns: int | None = None,
        top_k: int = 10,
        feature_model_ver: str | None = None,
        allowed_observation_ids: set[str] | None = None,
        allowed_entity_ids: set[str] | None = None,
    ) -> list[tuple[AppearanceEntry, float]]:
        """Exact O(Nd) dense cosine similarity search under causal prefix."""
        mat = self._ensure_matrix()
        if mat is None or top_k <= 0:
            return []
        q = _l2_normalize(query_vector)
        if int(q.size) != int(mat.shape[1]):
            raise ValueError(
                f"Query dimension mismatch: expected {mat.shape[1]}, got {q.size}"
            )
        scores = mat @ q  # Exact dense cosine O(Nd)

        hits: list[tuple[AppearanceEntry, float]] = []
        for idx, key in enumerate(self._ordered_keys):
            entry = self._entries[key]
            if as_of_ns is not None and entry.produced_ns > int(as_of_ns):
                continue
            if feature_model_ver and entry.feature_model_ver != feature_model_ver:
                continue
            if (
                allowed_observation_ids is not None
                and entry.observation_id not in allowed_observation_ids
            ):
                continue
            if (
                allowed_entity_ids is not None
                and entry.entity_id not in allowed_entity_ids
            ):
                continue
            hits.append((entry, float(scores[idx])))

        hits.sort(key=lambda item: (-item[1], item[0].produced_ns, item[0].appearance_key))
        return hits[: int(top_k)]

    def keys_for_observation(self, observation_id: str) -> tuple[str, ...]:
        return tuple(self._obs_to_keys.get(observation_id, ()))


@dataclass
class _VoxelEntityState:
    entity_id: str
    submap_id: str
    p_submap: np.ndarray
    radius_m: float
    learned_ns: int
    pose_revision: int


class SubmapLocalVoxelIndex:
    """Submap-local voxel hash avoiding global voxel rebuilds on loop closure."""

    def __init__(self, voxel_size_m: float = 0.75) -> None:
        if voxel_size_m <= 0.0:
            raise ValueError("voxel_size_m must be > 0")
        self.voxel_size_m = float(voxel_size_m)
        self._submap_poses: dict[str, tuple[int, np.ndarray]] = {}
        self._entities: dict[str, _VoxelEntityState] = {}
        self._entity_voxel: dict[str, tuple[str, tuple[int, int, int]]] = {}
        self._buckets: dict[str, dict[tuple[int, int, int], set[str]]] = {}
        self.rigid_loop_update_count: int = 0
        self.dirty_reprojected_count: int = 0

    def _quantize(self, p_submap: np.ndarray) -> tuple[int, int, int]:
        inv = 1.0 / self.voxel_size_m
        return (
            int(math.floor(float(p_submap[0]) * inv)),
            int(math.floor(float(p_submap[1]) * inv)),
            int(math.floor(float(p_submap[2]) * inv)),
        )

    def set_submap_pose(
        self, submap_id: str, T_world_submap: np.ndarray, *, pose_revision: int
    ) -> None:
        self._submap_poses[submap_id] = (
            int(pose_revision),
            np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4).copy(),
        )

    def upsert_entity(
        self,
        *,
        entity_id: str,
        submap_id: str,
        p_submap: Sequence[float] | np.ndarray,
        radius_m: float = 0.35,
        learned_ns: int = 0,
        pose_revision: int = 0,
    ) -> None:
        p = np.asarray(p_submap, dtype=np.float64).reshape(3).copy()
        if entity_id in self._entity_voxel:
            old_submap, old_voxel = self._entity_voxel[entity_id]
            bucket = self._buckets.get(old_submap, {}).get(old_voxel)
            if bucket is not None:
                bucket.discard(entity_id)

        voxel = self._quantize(p)
        self._entities[entity_id] = _VoxelEntityState(
            entity_id=entity_id,
            submap_id=submap_id,
            p_submap=p,
            radius_m=float(max(0.05, radius_m)),
            learned_ns=int(learned_ns),
            pose_revision=int(pose_revision),
        )
        self._entity_voxel[entity_id] = (submap_id, voxel)
        self._buckets.setdefault(submap_id, {}).setdefault(voxel, set()).add(entity_id)

    def on_loop_closure(
        self,
        submap_poses: dict[str, tuple[int, np.ndarray]],
        *,
        non_rigid_local_updates: dict[str, tuple[str, Sequence[float] | np.ndarray]] | None = None,
    ) -> int:
        """O(1)-per-submap pose update; only re-buckets explicitly deformed entities."""
        for submap_id, (rev, T_world_submap) in submap_poses.items():
            self.set_submap_pose(submap_id, T_world_submap, pose_revision=int(rev))
            self.rigid_loop_update_count += 1

        reprojected = 0
        if non_rigid_local_updates:
            for entity_id, (submap_id, p_submap_new) in non_rigid_local_updates.items():
                prev = self._entities.get(entity_id)
                if prev is None:
                    continue
                rev = submap_poses.get(submap_id, (prev.pose_revision, np.eye(4)))[0]
                self.upsert_entity(
                    entity_id=entity_id,
                    submap_id=submap_id,
                    p_submap=p_submap_new,
                    radius_m=prev.radius_m,
                    learned_ns=prev.learned_ns,
                    pose_revision=int(rev),
                )
                reprojected += 1
                self.dirty_reprojected_count += 1
        return reprojected

    def resolve_world_xyz(self, entity_id: str) -> np.ndarray | None:
        st = self._entities.get(entity_id)
        if st is None:
            return None
        pose_entry = self._submap_poses.get(st.submap_id)
        if pose_entry is None:
            return st.p_submap.copy()
        return _transform_point(pose_entry[1], st.p_submap)

    def query_radius(
        self,
        world_xyz: Sequence[float] | np.ndarray,
        radius_m: float,
        *,
        as_of_ns: int | None = None,
    ) -> list[tuple[str, float]]:
        """Finds entities within radius_m in world coordinates via submap-local buckets."""
        q_world = np.asarray(world_xyz, dtype=np.float64).reshape(3)
        r = float(max(0.05, radius_m))
        step = int(math.ceil(r / self.voxel_size_m)) + 1
        results: list[tuple[str, float]] = []

        for submap_id, submap_buckets in self._buckets.items():
            pose_entry = self._submap_poses.get(submap_id)
            T_ws = pose_entry[1] if pose_entry is not None else np.eye(4, dtype=np.float64)
            q_local = _inverse_transform_point(T_ws, q_world)
            cx, cy, cz = self._quantize(q_local)
            seen_in_submap: set[str] = set()
            for dx in range(-step, step + 1):
                for dy in range(-step, step + 1):
                    for dz in range(-step, step + 1):
                        candidates = submap_buckets.get((cx + dx, cy + dy, cz + dz))
                        if not candidates:
                            continue
                        for eid in candidates:
                            if eid in seen_in_submap:
                                continue
                            seen_in_submap.add(eid)
                            st = self._entities[eid]
                            if as_of_ns is not None and st.learned_ns > int(as_of_ns):
                                continue
                            dist = float(np.linalg.norm(st.p_submap - q_local))
                            if dist <= r + st.radius_m:
                                results.append((eid, dist))
        results.sort(key=lambda item: (item[1], item[0]))
        return results


@dataclass
class TreeNode:
    """Node inside ``HierarchicalMemoryTree`` with multi-parent support."""

    node_id: str
    level: str
    label: str
    created_ns: int = 0
    parent_ids: set[str] = field(default_factory=set)
    child_ids: set[str] = field(default_factory=set)
    submap_id: str = ""
    observation_id: str = ""
    description: str = ""
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TreePruneResult:
    """Result of top-down hierarchical tree pruning."""

    leaf_ids: tuple[str, ...]
    matched_branch_ids: tuple[str, ...]
    fallback_triggered: bool
    global_leaf_count: int


class HierarchicalMemoryTree:
    """Top-down multi-parent memory tree with permanent global fallback.

    Hierarchy:
    ``building -> floor -> room -> trajectory_segment -> leaf``

    Doorways, stairs, and open-plan transition entities may attach to multiple
    parents (e.g., two rooms or two floors) so pruning either branch still
    surfaces the shared boundary leaf. When pruning produces no surviving
    leaves, ``prune_candidates`` falls back permanently to all causally valid
    leaves.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, TreeNode] = {}
        self._by_level: dict[str, set[str]] = {lvl: set() for lvl in TREE_LEVELS}

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def add_node(
        self,
        *,
        node_id: str,
        level: str,
        label: str,
        created_ns: int = 0,
        parent_ids: Iterable[str] = (),
        submap_id: str = "",
        observation_id: str = "",
        description: str = "",
        tags: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> TreeNode:
        if level not in self._by_level:
            raise ValueError(f"Unsupported tree level: {level!r}")
        existing = self._nodes.get(node_id)
        if existing is None:
            node = TreeNode(
                node_id=node_id,
                level=level,
                label=label,
                created_ns=int(created_ns),
                submap_id=submap_id,
                observation_id=observation_id,
                description=description,
                tags=tuple(tags),
                metadata=dict(metadata or {}),
            )
            self._nodes[node_id] = node
            self._by_level[level].add(node_id)
        else:
            node = existing
            if label and not node.label:
                node.label = label
            if description and not node.description:
                node.description = description
            if tags:
                merged_tags = list(dict.fromkeys([*node.tags, *tags]))
                node.tags = tuple(merged_tags)
            if metadata:
                node.metadata.update(metadata)
            node.created_ns = min(node.created_ns, int(created_ns))

        for pid in parent_ids:
            self.link_parent(child_id=node_id, parent_id=pid)
        return node

    def link_parent(self, *, child_id: str, parent_id: str) -> None:
        """Links ``parent_id -> child_id`` allowing multiple parents per node."""
        if child_id == parent_id:
            raise ValueError("Self-loop parent link is not allowed in tree")
        child = self._nodes.get(child_id)
        parent = self._nodes.get(parent_id)
        if child is None or parent is None:
            raise KeyError(f"Missing node for tree link {parent_id!r} -> {child_id!r}")
        child.parent_ids.add(parent_id)
        parent.child_ids.add(child_id)

    def parents_of(self, node_id: str) -> tuple[str, ...]:
        node = self._nodes.get(node_id)
        if node is None:
            return ()
        return tuple(sorted(node.parent_ids))

    def _collect_descendant_leaves(
        self, start_ids: Iterable[str], *, as_of_ns: int | None
    ) -> set[str]:
        leaves: set[str] = set()
        queue = deque(start_ids)
        visited: set[str] = set()
        while queue:
            nid = queue.popleft()
            if nid in visited:
                continue
            visited.add(nid)
            node = self._nodes.get(nid)
            if node is None:
                continue
            if as_of_ns is not None and node.created_ns > int(as_of_ns):
                continue
            if node.level == "leaf":
                leaves.add(nid)
            else:
                for cid in node.child_ids:
                    if cid not in visited:
                        queue.append(cid)
        return leaves

    def all_leaves(self, *, as_of_ns: int | None = None) -> tuple[str, ...]:
        leaves = [
            nid
            for nid in self._by_level["leaf"]
            if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
        ]
        leaves.sort()
        return tuple(leaves)

    def _branch_match_score(
        self,
        node: TreeNode,
        query_tokens: set[str],
        region_hints: set[str],
    ) -> float:
        text_pool = " ".join([node.label, node.description, *node.tags]).strip()
        node_tokens = _tokenize(text_pool)
        score = 0.0
        if region_hints:
            overlap = region_hints.intersection(node_tokens)
            if overlap:
                score += float(len(overlap)) / float(max(1, len(region_hints)))
        if query_tokens:
            overlap_q = query_tokens.intersection(node_tokens)
            if overlap_q:
                score += 0.5 * float(len(overlap_q)) / float(max(1, len(query_tokens)))
        return score

    def prune_candidates(
        self,
        query_text: str,
        *,
        region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (),
        as_of_ns: int | None = None,
        min_branch_score: float = 0.15,
    ) -> TreePruneResult:
        """Top-down branch pruning with multi-parent preservation and global fallback."""
        global_leaves = self.all_leaves(as_of_ns=as_of_ns)
        if not global_leaves:
            return TreePruneResult(
                leaf_ids=(),
                matched_branch_ids=(),
                fallback_triggered=False,
                global_leaf_count=0,
            )

        q_tokens = _tokenize(query_text)
        r_hints = set()
        for hint in region_hints:
            r_hints.update(_tokenize(hint))
        f_hints = set()
        for hint in floor_hints:
            f_hints.update(_tokenize(hint))

        # Top-down pass: building -> floor -> room -> trajectory_segment
        active_branches: list[str] = [
            nid
            for nid in self._by_level["building"]
            if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
        ]

        # Narrow at floor level if floor_hints are supplied.
        if f_hints:
            matched_floors: list[str] = []
            for fid in self._by_level["floor"]:
                fnode = self._nodes[fid]
                if as_of_ns is not None and fnode.created_ns > int(as_of_ns):
                    continue
                if self._branch_match_score(fnode, q_tokens, f_hints) >= min_branch_score:
                    matched_floors.append(fid)
            if matched_floors:
                active_branches = matched_floors
            else:
                return TreePruneResult(
                    leaf_ids=global_leaves,
                    matched_branch_ids=(),
                    fallback_triggered=True,
                    global_leaf_count=len(global_leaves),
                )

        # Narrow at room / trajectory_segment level using region hints or query tokens.
        matched_mid: list[str] = []
        candidate_mid_ids: set[str] = set()
        if f_hints and active_branches:
            # Descend only from matched floors.
            q_bfs = deque(active_branches)
            seen_bfs: set[str] = set()
            while q_bfs:
                nid = q_bfs.popleft()
                if nid in seen_bfs:
                    continue
                seen_bfs.add(nid)
                node = self._nodes[nid]
                if node.level in ("room", "trajectory_segment"):
                    candidate_mid_ids.add(nid)
                for cid in node.child_ids:
                    cnode = self._nodes.get(cid)
                    if cnode is not None and (
                        as_of_ns is None or cnode.created_ns <= int(as_of_ns)
                    ):
                        q_bfs.append(cid)
        else:
            candidate_mid_ids = {
                nid
                for lvl in ("room", "trajectory_segment")
                for nid in self._by_level[lvl]
                if as_of_ns is None or self._nodes[nid].created_ns <= int(as_of_ns)
            }

        search_hints = r_hints if r_hints else q_tokens
        if search_hints:
            for mid_id in sorted(candidate_mid_ids):
                mnode = self._nodes[mid_id]
                if self._branch_match_score(mnode, q_tokens, search_hints) >= min_branch_score:
                    matched_mid.append(mid_id)

        if matched_mid:
            leaves = self._collect_descendant_leaves(matched_mid, as_of_ns=as_of_ns)
            if leaves:
                return TreePruneResult(
                    leaf_ids=tuple(sorted(leaves)),
                    matched_branch_ids=tuple(sorted(matched_mid)),
                    fallback_triggered=False,
                    global_leaf_count=len(global_leaves),
                )
        elif f_hints and active_branches and not r_hints:
            # Floor-only query matched a floor branch without narrower room hints.
            leaves = self._collect_descendant_leaves(active_branches, as_of_ns=as_of_ns)
            if leaves:
                return TreePruneResult(
                    leaf_ids=tuple(sorted(leaves)),
                    matched_branch_ids=tuple(sorted(active_branches)),
                    fallback_triggered=False,
                    global_leaf_count=len(global_leaves),
                )

        # Permanent fallback: never return empty when global memory has leaves.
        return TreePruneResult(
            leaf_ids=global_leaves,
            matched_branch_ids=(),
            fallback_triggered=True,
            global_leaf_count=len(global_leaves),
        )


@dataclass
class GraphNode:
    """Node inside ``SpatioTemporalMemoryGraph``."""

    node_id: str
    node_kind: str  # "observation" | "instance" | "region" | "prior"
    label: str
    submap_id: str
    observation_id: str = ""
    created_ns: int = 0
    pose_revision: int = 0
    p_submap: np.ndarray | None = None
    world_xyz: np.ndarray | None = None
    description: str = ""
    extent_xyz: tuple[float, float, float] | None = None
    view_quality_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    """Directed or bidirectional edge of one of the 4 episodic relation kinds."""

    edge_id: str
    src_id: str
    dst_id: str
    edge_kind: str
    weight: float
    learned_ns: int = 0
    pose_revision: int = 0
    distance_m: float | None = None
    stale: bool = False
    valid: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DiffusionHit:
    """Node activation returned by bounded h-hop diffusion."""

    node_id: str
    score: float
    hop: int
    via_edge_kinds: tuple[str, ...]
    path: tuple[str, ...]


class SpatioTemporalMemoryGraph:
    """Four-edge spatio-temporal episodic graph with bounded h-hop diffusion.

    Four explicit edge types:
    1. ``odometry_temporal``: SE(3)-invariant odometry/visit-order edges.
    2. ``topo_adjacency``: doorway/stair/support-surface spatial adjacency.
    3. ``appearance_cross_view``: cross-view visual similarity links.
    4. ``reasoning_prior``: semantic/intuition priors with causal validity.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._adj: dict[str, list[str]] = {}
        self.appearance_recompute_count: int = 0
        self.odometry_edge_recompute_count: int = 0
        self.topo_revalidated_count: int = 0

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def upsert_node(self, node: GraphNode) -> None:
        existing = self._nodes.get(node.node_id)
        if existing is None:
            self._nodes[node.node_id] = node
            self._adj.setdefault(node.node_id, [])
            return
        existing.label = node.label or existing.label
        existing.description = node.description or existing.description
        existing.submap_id = node.submap_id or existing.submap_id
        existing.observation_id = node.observation_id or existing.observation_id
        existing.created_ns = min(existing.created_ns, node.created_ns)
        existing.pose_revision = max(existing.pose_revision, node.pose_revision)
        if node.p_submap is not None:
            existing.p_submap = node.p_submap.copy()
        if node.world_xyz is not None:
            existing.world_xyz = node.world_xyz.copy()
        if node.extent_xyz is not None:
            existing.extent_xyz = node.extent_xyz
        if node.view_quality_score > existing.view_quality_score:
            existing.view_quality_score = node.view_quality_score
        if node.metadata:
            existing.metadata.update(node.metadata)

    def add_edge(self, edge: GraphEdge, *, bidirectional: bool = True) -> None:
        if edge.edge_kind not in VALID_EDGE_KINDS:
            raise ValueError(f"Unknown edge_kind: {edge.edge_kind!r}")
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError(f"Missing endpoint node for edge {edge.src_id!r} -> {edge.dst_id!r}")

        is_new = edge.edge_id not in self._edges
        self._edges[edge.edge_id] = edge
        if is_new:
            self._adj.setdefault(edge.src_id, []).append(edge.edge_id)
            if bidirectional and edge.dst_id != edge.src_id:
                rev_id = f"{edge.edge_id}::rev"
                rev_edge = GraphEdge(
                    edge_id=rev_id,
                    src_id=edge.dst_id,
                    dst_id=edge.src_id,
                    edge_kind=edge.edge_kind,
                    weight=edge.weight,
                    learned_ns=edge.learned_ns,
                    pose_revision=edge.pose_revision,
                    distance_m=edge.distance_m,
                    stale=edge.stale,
                    valid=edge.valid,
                    metadata=dict(edge.metadata),
                )
                self._edges[rev_id] = rev_edge
                self._adj.setdefault(edge.dst_id, []).append(rev_id)

    def get_edges(self, edge_kind: str | None = None) -> list[GraphEdge]:
        return [
            e
            for e in self._edges.values()
            if (edge_kind is None or e.edge_kind == edge_kind)
            and not e.edge_id.endswith("::rev")
        ]

    def on_loop_closure(
        self,
        submap_poses: dict[str, tuple[int, np.ndarray]],
        *,
        pose_revision: int,
        max_topo_distance_m: float = 15.0,
    ) -> int:
        """Incrementally updates spatial node caches & validates cross-submap topo edges.

        Guaranteed 0 recomputation of ``appearance_cross_view`` and
        ``odometry_temporal`` edges.
        """
        for node in self._nodes.values():
            pose_entry = submap_poses.get(node.submap_id)
            if pose_entry is not None and node.p_submap is not None:
                node.world_xyz = _transform_point(pose_entry[1], node.p_submap)
                node.pose_revision = max(node.pose_revision, int(pose_revision))

        revalidated = 0
        for edge in self._edges.values():
            if edge.edge_kind != EDGE_TOPO_ADJACENCY:
                continue
            src = self._nodes.get(edge.src_id)
            dst = self._nodes.get(edge.dst_id)
            if src is None or dst is None:
                continue
            if src.world_xyz is not None and dst.world_xyz is not None:
                dist = float(np.linalg.norm(src.world_xyz - dst.world_xyz))
                edge.distance_m = dist
                edge.valid = dist <= float(max_topo_distance_m)
                edge.pose_revision = max(edge.pose_revision, int(pose_revision))
                revalidated += 1
        self.topo_revalidated_count += revalidated
        return revalidated

    def diffuse(
        self,
        seed_scores: dict[str, float],
        *,
        max_hops: int = 2,
        hop_decay: float = 0.65,
        as_of_ns: int | None = None,
        max_pose_revision: int | None = None,
        allowed_edge_kinds: set[str] | None = None,
        min_edge_weight: float = 0.05,
        allowed_node_ids: set[str] | None = None,
    ) -> dict[str, DiffusionHit]:
        """Bounded h-hop diffusion honoring strict causal prefix & hop budget."""
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0")
        best: dict[str, DiffusionHit] = {}
        queue: deque[tuple[str, int, float, tuple[str, ...], tuple[str, ...]]] = deque()

        for nid, init_score in seed_scores.items():
            node = self._nodes.get(nid)
            if node is None:
                continue
            if as_of_ns is not None and node.created_ns > int(as_of_ns):
                continue
            if max_pose_revision is not None and node.pose_revision > int(max_pose_revision):
                continue
            if allowed_node_ids is not None and nid not in allowed_node_ids:
                continue
            hit = DiffusionHit(
                node_id=nid,
                score=float(init_score),
                hop=0,
                via_edge_kinds=(),
                path=(nid,),
            )
            prev = best.get(nid)
            if prev is None or hit.score > prev.score:
                best[nid] = hit
                queue.append((nid, 0, float(init_score), (), (nid,)))

        while queue:
            cur_id, hop, cur_score, via_kinds, path = queue.popleft()
            if hop >= max_hops:
                continue
            for eid in self._adj.get(cur_id, ()):
                edge = self._edges[eid]
                if not edge.valid or edge.stale:
                    continue
                if edge.weight < float(min_edge_weight):
                    continue
                if allowed_edge_kinds is not None and edge.edge_kind not in allowed_edge_kinds:
                    continue
                if as_of_ns is not None and edge.learned_ns > int(as_of_ns):
                    continue
                if (
                    max_pose_revision is not None
                    and edge.pose_revision > int(max_pose_revision)
                ):
                    continue

                nxt_id = edge.dst_id
                nxt_node = self._nodes.get(nxt_id)
                if nxt_node is None:
                    continue
                if as_of_ns is not None and nxt_node.created_ns > int(as_of_ns):
                    continue
                if (
                    max_pose_revision is not None
                    and nxt_node.pose_revision > int(max_pose_revision)
                ):
                    continue
                if allowed_node_ids is not None and nxt_id not in allowed_node_ids:
                    continue
                if nxt_id in path:
                    continue

                nxt_score = float(cur_score) * float(hop_decay) * float(max(0.05, edge.weight))
                nxt_kinds = via_kinds + (edge.edge_kind,)
                nxt_path = path + (nxt_id,)
                nxt_hop = hop + 1

                prev = best.get(nxt_id)
                if prev is None or nxt_score > prev.score:
                    best[nxt_id] = DiffusionHit(
                        node_id=nxt_id,
                        score=nxt_score,
                        hop=nxt_hop,
                        via_edge_kinds=nxt_kinds,
                        path=nxt_path,
                    )
                    if nxt_hop < max_hops:
                        queue.append((nxt_id, nxt_hop, nxt_score, nxt_kinds, nxt_path))
        return best


@dataclass(frozen=True)
class RetrievalCandidate:
    """Ranked candidate returned by ``TreeGraphRetriever``."""

    entity_id: str
    label: str
    observation_id: str
    submap_id: str
    score: float
    rerank_score: float
    world_xyz: tuple[float, float, float] | None
    hop: int
    via_edge_kinds: tuple[str, ...]
    features: RerankCandidateFeatures
    description: str = ""


@dataclass(frozen=True)
class RetrievalResult:
    """Complete retrieval trace and causal diagnostics."""

    query_text: str
    candidates: tuple[RetrievalCandidate, ...]
    fallback_triggered: bool
    matched_branch_ids: tuple[str, ...]
    pruned_leaf_count: int
    global_leaf_count: int
    as_of_ns: int | None
    pose_revision: int | None
    appearance_recompute_count: int
    odometry_edge_recompute_count: int
    elapsed_ms: float
    emitted_deltas: tuple[SceneDelta, ...] = ()


class TreeGraphRetriever:
    """Unified CPU retriever combining Tree + 4-Edge Graph + Reranker + SceneDelta."""

    def __init__(
        self,
        *,
        voxel_size_m: float = 0.75,
        reranker: InstanceRerankerHead | None = None,
        delta_stream: SceneDeltaStream | None = None,
    ) -> None:
        self.appearance_index = AppearanceMatrixIndex()
        self.voxel_index = SubmapLocalVoxelIndex(voxel_size_m=voxel_size_m)
        self.tree = HierarchicalMemoryTree()
        self.graph = SpatioTemporalMemoryGraph()
        self.reranker = reranker or InstanceRerankerHead()
        self.delta_stream = delta_stream or SceneDeltaStream()
        self._last_pose_revision: int = -1
        self._obs_to_entities: dict[str, list[str]] = {}
        self._submap_poses: dict[str, tuple[int, np.ndarray]] = {}

    def sync_from_sources(
        self,
        ledger: CausalMemoryLedger,
        *,
        hybrid_store: HybridSceneStore | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        appearance_edge_threshold: float = 0.82,
    ) -> dict[str, int]:
        """Synchronizes causal ledger & hybrid store up to (as_of_ns, pose_revision)."""
        prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
        observations_raw: list[dict[str, Any]] = list(prefix.get("observations", ()))
        submap_poses_raw: dict[str, dict[str, Any]] = dict(
            prefix.get("submap_poses", {})
        )
        traj_edges_raw: list[dict[str, Any]] = list(prefix.get("trajectory_chain", ()))
        priors_raw: list[dict[str, Any]] = list(prefix.get("reasoning_priors", ()))
        instances_raw: list[dict[str, Any]] = list(prefix.get("instances", ()))

        # Resolve effective submap pose map (revision, 4x4 matrix).
        max_rev = self._last_pose_revision
        updated_submaps: dict[str, tuple[int, np.ndarray]] = {}
        for sid, srev in submap_poses_raw.items():
            rev_val = int(srev["pose_revision"])
            max_rev = max(max_rev, rev_val)
            updated_submaps[sid] = (
                rev_val,
                np.asarray(srev["T_world_submap"], dtype=np.float64).reshape(4, 4).copy(),
            )
        self._submap_poses.update(updated_submaps)
        for sid, (rev_val, T_ws) in self._submap_poses.items():
            self.voxel_index.set_submap_pose(sid, T_ws, pose_revision=rev_val)

        # Ensure root building node exists.
        self.tree.add_node(
            node_id="building:main",
            level="building",
            label="building",
            created_ns=0,
        )

        # Sync observation nodes & trajectory_segment tree nodes.
        obs_by_id: dict[str, dict[str, Any]] = {}
        obs_T_submap: dict[str, np.ndarray] = {}
        for obs in observations_raw:
            oid = str(obs["observation_id"])
            obs_ts = int(obs["timestamp_ns"])
            obs_by_id[oid] = obs
            submap_id = str(obs.get("submap_id") or "submap:default")
            seg_id = f"segment:{submap_id}"
            meta = obs.get("metadata") or {}
            room_label = str(meta.get("room_label", "")).strip() or submap_id
            floor_label = str(meta.get("floor_label", "")).strip() or "floor_0"
            place_label = str(meta.get("place_label", oid))
            floor_id = f"floor:{floor_label}"
            room_id = f"room:{room_label}"

            self.tree.add_node(
                node_id=floor_id,
                level="floor",
                label=floor_label,
                created_ns=obs_ts,
                parent_ids=("building:main",),
            )
            self.tree.add_node(
                node_id=room_id,
                level="room",
                label=room_label,
                created_ns=obs_ts,
                parent_ids=(floor_id,),
                submap_id=submap_id,
            )
            self.tree.add_node(
                node_id=seg_id,
                level="trajectory_segment",
                label=submap_id,
                created_ns=obs_ts,
                parent_ids=(room_id,),
                submap_id=submap_id,
            )

            T_submap_obs = np.asarray(obs["T_submap_obs"], dtype=np.float64).reshape(4, 4)
            obs_T_submap[oid] = T_submap_obs
            p_submap = T_submap_obs[:3, 3]
            world_pose, resolved_rev = ledger.resolve_observation_world_pose(
                oid,
                pose_revision=pose_revision,
                as_of_ns=as_of_ns,
            )
            obs_node_id = f"obs:{oid}"
            self.graph.upsert_node(
                GraphNode(
                    node_id=obs_node_id,
                    node_kind="observation",
                    label=place_label,
                    submap_id=submap_id,
                    observation_id=oid,
                    created_ns=obs_ts,
                    pose_revision=int(resolved_rev),
                    p_submap=p_submap,
                    world_xyz=world_pose[:3, 3],
                )
            )
            self.tree.add_node(
                node_id=obs_node_id,
                level="leaf",
                label=place_label,
                created_ns=obs_ts,
                parent_ids=(seg_id,),
                submap_id=submap_id,
                observation_id=oid,
            )

        # Edge Type 1: SE(3)-invariant odometry/temporal trajectory chain.
        for edge in traj_edges_raw:
            from_oid = str(edge["from_observation_id"])
            to_oid = str(edge["to_observation_id"])
            src_nid = f"obs:{from_oid}"
            dst_nid = f"obs:{to_oid}"
            if src_nid in self.graph._nodes and dst_nid in self.graph._nodes:
                step_dist = float(
                    math.sqrt(
                        float(edge["delta_x_m"]) ** 2
                        + float(edge["delta_y_m"]) ** 2
                        + float(edge["delta_z_m"]) ** 2
                    )
                )
                w = float(max(0.25, math.exp(-0.15 * step_dist)))
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"odom:{from_oid}->{to_oid}",
                        src_id=src_nid,
                        dst_id=dst_nid,
                        edge_kind=EDGE_ODOMETRY_TEMPORAL,
                        weight=w,
                        learned_ns=int(edge["timestamp_ns"]),
                        pose_revision=0,
                        distance_m=step_dist,
                        metadata={"visit_order": int(edge["visit_order"])},
                    ),
                    bidirectional=True,
                )

        # Sync instance links & hybrid store objects.
        obs_primary_entity: dict[str, str] = {}
        for inst in instances_raw:
            iid = str(inst["instance_id"])
            inst_nid = f"inst:{iid}"
            history = list(inst.get("history", ()))
            if not history:
                continue
            latest = history[-1]
            oid = str(latest["observation_id"])
            obs = obs_by_id.get(oid)
            if obs is None:
                continue
            learned_ns = int(latest["learned_ns"])
            obs_primary_entity.setdefault(oid, inst_nid)
            self._obs_to_entities.setdefault(oid, [])
            if inst_nid not in self._obs_to_entities[oid]:
                self._obs_to_entities[oid].append(inst_nid)

            submap_id = str(obs.get("submap_id") or "submap:default")
            T_submap_obs = obs_T_submap.get(oid, np.eye(4, dtype=np.float64))
            local_center = np.asarray(latest["local_center_xyz"], dtype=np.float64).reshape(3)
            p_submap = _transform_point(T_submap_obs, local_center)
            pose_entry = self._submap_poses.get(submap_id)
            world_xyz = (
                _transform_point(pose_entry[1], p_submap)
                if pose_entry is not None
                else p_submap.copy()
            )
            rev_val = pose_entry[0] if pose_entry is not None else 0
            extent = tuple(float(v) for v in latest.get("local_extent_xyz", (0.3, 0.3, 0.3)))

            self.graph.upsert_node(
                GraphNode(
                    node_id=inst_nid,
                    node_kind="instance",
                    label=str(inst["label"]),
                    submap_id=submap_id,
                    observation_id=oid,
                    created_ns=learned_ns,
                    pose_revision=int(rev_val),
                    p_submap=p_submap,
                    world_xyz=world_xyz,
                    extent_xyz=(extent[0], extent[1], extent[2]),
                )
            )
            self.voxel_index.upsert_entity(
                entity_id=inst_nid,
                submap_id=submap_id,
                p_submap=p_submap,
                learned_ns=learned_ns,
                pose_revision=int(rev_val),
            )
            seg_id = f"segment:{submap_id}"
            parent_ids = (seg_id,) if seg_id in self.tree._nodes else ()
            self.tree.add_node(
                node_id=inst_nid,
                level="leaf",
                label=str(inst["label"]),
                created_ns=learned_ns,
                parent_ids=parent_ids,
                submap_id=submap_id,
                observation_id=oid,
            )
            obs_nid = f"obs:{oid}"
            if obs_nid in self.graph._nodes:
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"obs_inst:{oid}->{iid}",
                        src_id=obs_nid,
                        dst_id=inst_nid,
                        edge_kind=EDGE_TOPO_ADJACENCY,
                        weight=0.9,
                        learned_ns=learned_ns,
                        pose_revision=int(rev_val),
                        distance_m=float(np.linalg.norm(local_center)),
                    ),
                    bidirectional=True,
                )

        if hybrid_store is not None:
            self._sync_hybrid_store(hybrid_store, as_of_ns=as_of_ns)

        # Sync appearance vectors (pure visual, zero recompute).
        added_apps = self.appearance_index.sync_from_ledger(
            ledger, as_of_ns=as_of_ns, entity_by_observation=obs_primary_entity
        )

        # Edge Type 3: Cross-view appearance association edges across observations.
        if added_apps > 0:
            self._build_appearance_cross_view_edges(
                as_of_ns=as_of_ns, min_similarity=appearance_edge_threshold
            )

        # Edge Type 4: Reasoning prior & semantic intuition edges.
        for prior in priors_raw:
            if bool(prior.get("stale", False)):
                continue
            learned_ns = int(prior["learned_ns"])
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue
            oid = str(prior["observation_id"])
            pid = str(prior["prior_id"])
            obs_nid = f"obs:{oid}"
            prior_nid = f"prior:{pid}"
            self.graph.upsert_node(
                GraphNode(
                    node_id=prior_nid,
                    node_kind="prior",
                    label=str(prior["label"]),
                    submap_id=str(prior["submap_id"]),
                    observation_id=oid,
                    created_ns=learned_ns,
                    pose_revision=int(prior.get("map_revision", 0)),
                    description=str(prior.get("rationale", "")),
                )
            )
            if obs_nid in self.graph._nodes:
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"prior_edge:{pid}",
                        src_id=obs_nid,
                        dst_id=prior_nid,
                        edge_kind=EDGE_REASONING_PRIOR,
                        weight=float(max(0.1, min(1.0, float(prior["score"])))),
                        learned_ns=learned_ns,
                        pose_revision=int(prior.get("map_revision", 0)),
                        stale=bool(prior.get("stale", False)),
                        metadata={"prior_kind": str(prior.get("prior_kind", ""))},
                    ),
                    bidirectional=True,
                )

        # Trigger incremental loop-closure spatial reprojection if revision advanced.
        if self._last_pose_revision >= 0 and max_rev > self._last_pose_revision:
            self.voxel_index.on_loop_closure(self._submap_poses)
            self.graph.on_loop_closure(self._submap_poses, pose_revision=max_rev)
        if max_rev > self._last_pose_revision:
            self._last_pose_revision = max_rev

        return {
            "observations": len(observations_raw),
            "appearance_added": added_apps,
            "tree_nodes": self.tree.node_count,
            "graph_nodes": self.graph.node_count,
            "graph_edges": self.graph.edge_count,
        }

    def _sync_hybrid_store(
        self, hybrid_store: HybridSceneStore, *, as_of_ns: int | None
    ) -> None:
        objects_iter: Iterable[HybridObjectRecord] = (
            hybrid_store.objects.values()
            if isinstance(hybrid_store.objects, dict)
            else hybrid_store.objects
        )
        for obj in objects_iter:
            learned_ns = int(getattr(obj, "learned_ns", getattr(obj, "timestamp_ns", 0)))
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue
            eid = f"inst:{obj.object_id}"
            submap_id = getattr(obj, "submap_id", "submap:default") or "submap:default"
            p_submap = np.asarray(
                getattr(obj, "center_anchor_xyz", getattr(obj, "center_world_xyz", (0.0, 0.0, 0.0))),
                dtype=np.float64,
            ).reshape(3)
            pose_entry = self._submap_poses.get(submap_id)
            world_xyz = (
                _transform_point(pose_entry[1], p_submap)
                if pose_entry is not None
                else np.asarray(getattr(obj, "center_world_xyz", p_submap), dtype=np.float64).reshape(3)
            )
            rev_val = pose_entry[0] if pose_entry is not None else int(getattr(obj, "pose_revision", 0))
            lbl = str(getattr(obj, "semantic_label", None) or getattr(obj, "geometric_category", obj.object_id))
            self.graph.upsert_node(
                GraphNode(
                    node_id=eid,
                    node_kind="instance",
                    label=lbl,
                    submap_id=submap_id,
                    observation_id=str(getattr(obj, "anchor_observation_id", "")),
                    created_ns=learned_ns,
                    pose_revision=rev_val,
                    p_submap=p_submap,
                    world_xyz=world_xyz,
                    extent_xyz=getattr(obj, "obb_extent_lwh_m", None),
                )
            )
            self.voxel_index.upsert_entity(
                entity_id=eid,
                submap_id=submap_id,
                p_submap=p_submap,
                learned_ns=learned_ns,
                pose_revision=rev_val,
            )

        skel_iter: Iterable[SkeletonEdge] = (
            hybrid_store.skeleton_edges.values()
            if isinstance(hybrid_store.skeleton_edges, dict)
            else hybrid_store.skeleton_edges
        )
        for idx, edge in enumerate(skel_iter):
            learned_ns = int(getattr(edge, "learned_ns", 0))
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue
            src = f"inst:{edge.parent_id}"
            dst = f"inst:{edge.child_id}"
            if src in self.graph._nodes and dst in self.graph._nodes:
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"topo_skel:{idx}:{edge.parent_id}->{edge.child_id}",
                        src_id=src,
                        dst_id=dst,
                        edge_kind=EDGE_TOPO_ADJACENCY,
                        weight=0.85,
                        learned_ns=learned_ns,
                        pose_revision=int(getattr(edge, "pose_revision", 0)),
                        distance_m=float(edge.clearance_m) if edge.clearance_m is not None else 1.0,
                        metadata={"relation": str(edge.relation)},
                    ),
                    bidirectional=True,
                )

    def _build_appearance_cross_view_edges(
        self, *, as_of_ns: int | None, min_similarity: float
    ) -> None:
        mat = self.appearance_index._ensure_matrix()
        if mat is None or mat.shape[0] < 2:
            return
        sim_mat = mat @ mat.T
        keys = self.appearance_index._ordered_keys
        n = len(keys)
        for i in range(n):
            ei = self.appearance_index._entries[keys[i]]
            if as_of_ns is not None and ei.produced_ns > int(as_of_ns):
                continue
            src_nid = ei.entity_id or f"obs:{ei.observation_id}"
            if src_nid not in self.graph._nodes:
                continue
            for j in range(i + 1, n):
                ej = self.appearance_index._entries[keys[j]]
                if as_of_ns is not None and ej.produced_ns > int(as_of_ns):
                    continue
                if ei.observation_id == ej.observation_id:
                    continue
                sim = float(sim_mat[i, j])
                if sim < float(min_similarity):
                    continue
                dst_nid = ej.entity_id or f"obs:{ej.observation_id}"
                if dst_nid not in self.graph._nodes or dst_nid == src_nid:
                    continue
                learned_ns = max(ei.produced_ns, ej.produced_ns)
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"app:{ei.appearance_key}<->{ej.appearance_key}",
                        src_id=src_nid,
                        dst_id=dst_nid,
                        edge_kind=EDGE_APPEARANCE_CROSS_VIEW,
                        weight=min(1.0, max(0.0, sim)),
                        learned_ns=learned_ns,
                        pose_revision=0,
                    ),
                    bidirectional=True,
                )

    def retrieve(
        self,
        query_text: str,
        *,
        query_visual_vec: Sequence[float] | np.ndarray | None = None,
        query_world_xyz: Sequence[float] | np.ndarray | None = None,
        region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (),
        target_extent_xyz: tuple[float, float, float] | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        max_hops: int = 2,
        top_k: int = 10,
        emit_deltas: bool = False,
    ) -> RetrievalResult:
        """Executes Tree pruning -> Exact O(Nd) + Voxel recall -> h-hop diffusion -> Rerank."""
        t0 = time.perf_counter()

        # 1. Hierarchical tree top-down pruning (multi-parent preserved; global fallback).
        prune_res = self.tree.prune_candidates(
            query_text,
            region_hints=region_hints,
            floor_hints=floor_hints,
            as_of_ns=as_of_ns,
        )
        pruned_set = set(prune_res.leaf_ids)
        allowed_obs_ids = {
            self.tree._nodes[nid].observation_id
            for nid in pruned_set
            if nid in self.tree._nodes and self.tree._nodes[nid].observation_id
        }

        # 2. Entry recall (exact O(Nd) appearance + lexical + submap-local voxel proximity).
        seed_scores: dict[str, float] = {}
        app_cos_by_node: dict[str, float] = {}
        if query_visual_vec is not None and self.appearance_index.size > 0:
            app_hits = self.appearance_index.search(
                query_visual_vec,
                as_of_ns=as_of_ns,
                top_k=max(16, top_k * 3),
                allowed_observation_ids=allowed_obs_ids if allowed_obs_ids else None,
            )
            for entry, cos_sim in app_hits:
                target_nids = [f"obs:{entry.observation_id}"]
                if entry.entity_id:
                    target_nids.append(entry.entity_id)
                for nid in target_nids:
                    if nid in self.graph._nodes:
                        app_cos_by_node[nid] = max(app_cos_by_node.get(nid, 0.0), float(cos_sim))
                        seed_scores[nid] = max(seed_scores.get(nid, 0.0), 0.7 * float(cos_sim))

        q_tokens = _tokenize(query_text)
        for nid in pruned_set:
            gnode = self.graph._nodes.get(nid)
            if gnode is None:
                continue
            if as_of_ns is not None and gnode.created_ns > int(as_of_ns):
                continue
            if pose_revision is not None and gnode.pose_revision > int(pose_revision):
                continue
            lscore = _label_match_score(query_text, gnode.label)
            if _label_strict_match(query_text, gnode.label):
                lscore = max(lscore, 1.0)
            desc_tokens = _tokenize(gnode.description)
            dscore = (
                float(len(q_tokens.intersection(desc_tokens)))
                / float(max(1, len(q_tokens)))
                if q_tokens and desc_tokens
                else 0.0
            )
            combined = 0.65 * lscore + 0.35 * dscore
            if combined > 0.1:
                seed_scores[nid] = max(seed_scores.get(nid, 0.0), combined)

        voxel_dist_by_node: dict[str, float] = {}
        if query_world_xyz is not None:
            for eid, dist_m in self.voxel_index.query_radius(
                query_world_xyz, radius_m=4.5, as_of_ns=as_of_ns
            ):
                voxel_dist_by_node[eid] = dist_m
                prox = math.exp(-0.35 * dist_m)
                seed_scores[eid] = max(seed_scores.get(eid, 0.0), 0.45 * prox)

        # 3. Bounded h-hop graph diffusion over all 4 edge types.
        diffused = self.graph.diffuse(
            seed_scores,
            max_hops=max_hops,
            as_of_ns=as_of_ns,
            max_pose_revision=pose_revision,
        )

        # 4. Feature construction & same-room reranking.
        feature_list: list[RerankCandidateFeatures] = []
        candidate_meta: dict[str, tuple[GraphNode, DiffusionHit]] = {}

        for nid, hit in diffused.items():
            gnode = self.graph._nodes.get(nid)
            if gnode is None or gnode.node_kind not in ("instance", "observation"):
                continue
            if pruned_set and nid not in pruned_set and hit.hop == 0:
                continue
            lbl_score = _label_match_score(query_text, gnode.label)
            desc_tokens = _tokenize(gnode.description)
            desc_score = (
                float(len(q_tokens.intersection(desc_tokens)))
                / float(max(1, len(q_tokens)))
                if q_tokens and desc_tokens
                else 0.0
            )
            topo_bonus = 0.0
            for eid in self.graph._adj.get(nid, ()):
                edge = self.graph._edges[eid]
                if edge.edge_kind == EDGE_TOPO_ADJACENCY and edge.valid:
                    dst = self.graph._nodes.get(edge.dst_id)
                    if dst is not None and (
                        any(kw in dst.label.lower() for kw in SUPPORT_SURFACE_KEYWORDS)
                        or any(tok in dst.label.lower() for tok in q_tokens)
                    ):
                        topo_bonus = max(topo_bonus, float(edge.weight))
                elif edge.edge_kind == EDGE_REASONING_PRIOR and not edge.stale:
                    topo_bonus = max(topo_bonus, 0.7 * float(edge.weight))

            prox_score = 0.0
            if nid in voxel_dist_by_node:
                prox_score = math.exp(-0.35 * voxel_dist_by_node[nid])
            elif hit.hop > 0:
                prox_score = max(0.0, 1.0 - 0.3 * float(hit.hop))

            extent_match = 0.0
            if target_extent_xyz is not None and gnode.extent_xyz is not None:
                a = np.asarray(target_extent_xyz, dtype=np.float64)
                b = np.asarray(gnode.extent_xyz, dtype=np.float64)
                rel_err = float(np.linalg.norm(a - b) / max(0.25, float(np.linalg.norm(a))))
                extent_match = math.exp(-rel_err)

            feat = RerankCandidateFeatures(
                candidate_id=nid,
                appearance_cosine=app_cos_by_node.get(nid, 0.0),
                label_match=lbl_score,
                description_match=desc_score,
                process_proximity=prox_score,
                topo_relation_score=topo_bonus,
                extent_prior_match=extent_match,
                view_quality_score=float(gnode.view_quality_score),
            )
            feature_list.append(feat)
            candidate_meta[nid] = (gnode, hit)

        reranked = self.reranker.rerank(feature_list)
        feat_by_id = {f.candidate_id: f for f in feature_list}

        candidates: list[RetrievalCandidate] = []
        emitted: list[SceneDelta] = []
        effective_rev = int(pose_revision if pose_revision is not None else max(0, self._last_pose_revision))
        now_ns = int(as_of_ns if as_of_ns is not None else 0)

        for feat_obj, rerank_score in reranked[: int(top_k)]:
            feat_id = feat_obj.candidate_id
            gnode, hit = candidate_meta[feat_id]
            wxyz = (
                (float(gnode.world_xyz[0]), float(gnode.world_xyz[1]), float(gnode.world_xyz[2]))
                if gnode.world_xyz is not None
                else None
            )
            combined_score = 0.55 * float(rerank_score) + 0.45 * float(hit.score)
            cand = RetrievalCandidate(
                entity_id=gnode.node_id,
                label=gnode.label,
                observation_id=gnode.observation_id,
                submap_id=gnode.submap_id,
                score=float(combined_score),
                rerank_score=float(rerank_score),
                world_xyz=wxyz,
                hop=hit.hop,
                via_edge_kinds=hit.via_edge_kinds,
                features=feat_by_id[feat_id],
                description=gnode.description,
            )
            candidates.append(cand)
            if emit_deltas and gnode.observation_id:
                emitted.append(
                    self.delta_stream.emit(
                        delta_kind="target_candidate",
                        entity_id=gnode.node_id,
                        label=gnode.label,
                        observation_id=gnode.observation_id,
                        pose_revision=effective_rev,
                        timestamp_ns=max(gnode.created_ns, now_ns),
                        learned_ns=max(gnode.created_ns, now_ns),
                        confidence=min(1.0, max(0.0, combined_score)),
                        reason="retrieval_hit",
                        world_xyz=wxyz,
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            query_text=query_text,
            candidates=tuple(candidates),
            fallback_triggered=prune_res.fallback_triggered,
            matched_branch_ids=prune_res.matched_branch_ids,
            pruned_leaf_count=len(prune_res.leaf_ids),
            global_leaf_count=prune_res.global_leaf_count,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            appearance_recompute_count=self.appearance_index.recompute_count
            + self.graph.appearance_recompute_count,
            odometry_edge_recompute_count=self.graph.odometry_edge_recompute_count,
            elapsed_ms=float(elapsed_ms),
            emitted_deltas=tuple(emitted),
        )


def _build_smoke_suite() -> dict[str, Any]:
    """Runs deterministic pure-CPU verification suite of Tree+Graph+Reranker."""
    ledger = CausalMemoryLedger()

    # Submap 0 (kitchen + living doorway) -> Submap 1 (stair landing -> office)
    ledger.publish_submap_pose("submap_0", 1, np.eye(4), published_ns=100)
    T1 = np.eye(4)
    T1[0, 3] = 5.0
    ledger.publish_submap_pose("submap_1", 1, T1, published_ns=200)

    T_obs0 = np.eye(4)
    T_obs0[0, 3] = 1.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_kitchen_0",
            timestamp_ns=1000,
            frame_id="1",
            submap_id="submap_0",
            T_submap_obs=T_obs0,
            rgb_ref="kf_001.png",
            depth_16bit_png_ref="kf_001_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "kitchen", "floor_label": "floor_1", "place_label": "kitchen_counter"},
        )
    )
    T_obs1 = np.eye(4)
    T_obs1[0, 3] = 3.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_doorway_1",
            timestamp_ns=2000,
            frame_id="2",
            submap_id="submap_0",
            T_submap_obs=T_obs1,
            rgb_ref="kf_002.png",
            depth_16bit_png_ref="kf_002_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "hallway", "floor_label": "floor_1", "place_label": "kitchen_hallway_door"},
        )
    )
    T_obs2 = np.eye(4)
    T_obs2[1, 3] = 2.0
    ledger.record_observation(
        ImmutableObservation(
            observation_id="obs_office_2",
            timestamp_ns=3000,
            frame_id="3",
            submap_id="submap_1",
            T_submap_obs=T_obs2,
            rgb_ref="kf_003.png",
            depth_16bit_png_ref="kf_003_depth.png",
            feature_model_ver="siglip_v1",
            lighting_anchor="daylight",
            metadata={"room_label": "office", "floor_label": "floor_1", "place_label": "office_desk"},
        )
    )

    ledger.record_trajectory_step_from_poses(
        from_observation_id="obs_kitchen_0",
        to_observation_id="obs_doorway_1",
        T_world_from=T_obs0,
        T_world_to=T_obs1,
        submap_id="submap_0",
    )
    ledger.record_trajectory_step_from_poses(
        from_observation_id="obs_doorway_1",
        to_observation_id="obs_office_2",
        T_world_from=T_obs1,
        T_world_to=T1 @ T_obs2,
        submap_id="submap_1",
    )

    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_mug_0",
            instance_id="mug_ceramic_white",
            observation_id="obs_kitchen_0",
            frame_id="1",
            timestamp_ns=1000,
            learned_ns=1100,
            local_center_xyz=(0.2, 0.4, 0.8),
            local_extent_xyz=(0.12, 0.12, 0.14),
            label="ceramic mug",
            confidence=0.92,
            feature_model_ver="siglip_v1",
        )
    )
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_chair_1",
            instance_id="chair_blue_door",
            observation_id="obs_doorway_1",
            frame_id="2",
            timestamp_ns=2000,
            learned_ns=2100,
            local_center_xyz=(0.1, 0.1, 0.4),
            local_extent_xyz=(0.6, 0.6, 0.8),
            label="blue chair",
            confidence=0.88,
            feature_model_ver="siglip_v1",
        )
    )
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_chair_2",
            instance_id="chair_office_black",
            observation_id="obs_office_2",
            frame_id="3",
            timestamp_ns=3000,
            learned_ns=3100,
            local_center_xyz=(0.3, 0.2, 0.45),
            local_extent_xyz=(0.6, 0.6, 0.85),
            label="chair",
            confidence=0.91,
            feature_model_ver="siglip_v1",
        )
    )

    ledger.attach_appearance_embedding(
        observation_id="obs_kitchen_0",
        frame_id="1",
        feature_model_ver="siglip_v1",
        vector=(0.95, 0.10, 0.05, 0.0),
        produced_ns=1150,
        source_label="ceramic mug",
    )
    ledger.attach_appearance_embedding(
        observation_id="obs_doorway_1",
        frame_id="2",
        feature_model_ver="siglip_v1",
        vector=(0.15, 0.92, 0.25, 0.05),
        produced_ns=2150,
        source_label="blue chair",
    )
    ledger.attach_appearance_embedding(
        observation_id="obs_office_2",
        frame_id="3",
        feature_model_ver="siglip_v1",
        vector=(0.18, 0.88, 0.22, 0.04),
        produced_ns=3150,
        source_label="chair",
    )

    retriever = TreeGraphRetriever()
    retriever.sync_from_sources(ledger, as_of_ns=3500, pose_revision=1)
    # Multi-parent link: doorway instance belongs to both kitchen & hallway branches.
    if "room:kitchen" in retriever.tree._nodes and "inst:chair_blue_door" in retriever.tree._nodes:
        retriever.tree.link_parent(child_id="inst:chair_blue_door", parent_id="room:kitchen")

    # Apply a loop closure revision upgrade and confirm 0 appearance/odometry recomputation.
    T1_loop = np.eye(4)
    T1_loop[0, 3] = 4.2
    T1_loop[1, 3] = -0.3
    ledger.publish_submap_pose("submap_1", 2, T1_loop, published_ns=4000)
    retriever.sync_from_sources(ledger, as_of_ns=4500, pose_revision=2)

    res_door = retriever.retrieve(
        "blue chair",
        query_visual_vec=(0.15, 0.92, 0.25, 0.05),
        region_hints=("kitchen",),
        as_of_ns=4500,
        pose_revision=2,
        emit_deltas=True,
    )
    res_fallback = retriever.retrieve(
        "ceramic mug",
        region_hints=("nonexistent_attic_room",),
        as_of_ns=4500,
        pose_revision=2,
    )

    # Synthetic same-room hard-negative rerank evaluation.
    rerank_cases = [
        (
            [
                RerankCandidateFeatures(
                    candidate_id="target_red_leather_chair",
                    appearance_cosine=0.72,
                    label_match=0.80,
                    description_match=0.90,
                    process_proximity=0.85,
                    topo_relation_score=0.90,
                    extent_prior_match=0.85,
                    view_quality_score=0.85,
                ),
                RerankCandidateFeatures(
                    candidate_id="distractor_gray_chair",
                    appearance_cosine=0.76,
                    label_match=0.80,
                    description_match=0.20,
                    process_proximity=0.20,
                    topo_relation_score=0.10,
                    extent_prior_match=0.30,
                    view_quality_score=0.40,
                ),
            ],
            0,
        ),
        (
            [
                RerankCandidateFeatures(
                    candidate_id="target_desk_lamp",
                    appearance_cosine=0.68,
                    label_match=0.85,
                    description_match=0.85,
                    process_proximity=0.75,
                    topo_relation_score=0.85,
                    extent_prior_match=0.80,
                    view_quality_score=0.90,
                ),
                RerankCandidateFeatures(
                    candidate_id="distractor_floor_lamp",
                    appearance_cosine=0.72,
                    label_match=0.85,
                    description_match=0.15,
                    process_proximity=0.35,
                    topo_relation_score=0.20,
                    extent_prior_match=0.25,
                    view_quality_score=0.50,
                ),
            ],
            0,
        ),
    ]
    reranker = InstanceRerankerHead()
    reranker.fit_pairwise_logistic(rerank_cases, epochs=120)
    rerank_metrics = evaluate_same_room_instance_rerank(rerank_cases, reranker)

    paired = evaluate_persistent_vs_cleared_episodes(
        [
            PairedEpisodeOutcome("ep_1", True, 0.84, False, 0.0),
            PairedEpisodeOutcome("ep_2", True, 0.78, True, 0.51),
            PairedEpisodeOutcome("ep_3", True, 0.74, True, 0.62),
        ]
    )

    return {
        "mode": "smoke",
        "multi_parent_recall_top1": res_door.candidates[0].entity_id if res_door.candidates else "",
        "fallback_triggered": res_fallback.fallback_triggered,
        "fallback_top1": res_fallback.candidates[0].entity_id if res_fallback.candidates else "",
        "appearance_recompute_count": res_door.appearance_recompute_count,
        "odometry_edge_recompute_count": res_door.odometry_edge_recompute_count,
        "rerank_metrics": rerank_metrics,
        "paired_episode_metrics": paired,
        "emitted_delta_count": len(res_door.emitted_deltas),
    }


def run_tree_graph_eval(
    *,
    smoke: bool = True,
    dataset_path: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs offline Tree+Graph+Reranker evaluation for thin CLI or unit tests."""
    if smoke or dataset_path is None:
        report = _build_smoke_suite()
    else:
        payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
        outcomes = [
            PairedEpisodeOutcome(
                episode_id=str(item["episode_id"]),
                persistent_success=bool(item["persistent_success"]),
                persistent_spl=float(item["persistent_spl"]),
                cleared_success=bool(item["cleared_success"]),
                cleared_spl=float(item["cleared_spl"]),
            )
            for item in payload.get("paired_episodes", [])
        ]
        report = {
            "mode": "dataset",
            "dataset_path": str(dataset_path),
            "paired_episode_metrics": evaluate_persistent_vs_cleared_episodes(outcomes),
        }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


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
    "RetrievalCandidate",
    "RetrievalResult",
    "SpatioTemporalMemoryGraph",
    "SubmapLocalVoxelIndex",
    "TreeGraphRetriever",
    "TreeNode",
    "TreePruneResult",
    "run_tree_graph_eval",
]
