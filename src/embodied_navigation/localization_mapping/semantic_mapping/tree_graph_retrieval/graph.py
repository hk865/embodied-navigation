"""Four-edge spatio-temporal episodic graph with bounded h-hop diffusion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ._common import EDGE_TOPO_ADJACENCY, VALID_EDGE_KINDS, _transform_point


@dataclass(frozen=True)
class NodeStateSnapshot:
    """Immutable timestamped/versioned state snapshot for causal graph nodes."""

    ts_ns: int
    pose_revision: int
    label: str
    submap_id: str
    observation_id: str = ""
    p_submap: np.ndarray | None = None
    world_xyz: np.ndarray | None = None
    description: str = ""
    extent_xyz: tuple[float, float, float] | None = None
    view_quality_score: float = 0.0


@dataclass
class GraphNode:
    """Node inside ``SpatioTemporalMemoryGraph`` preserving causal state history."""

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
    snapshots: list[NodeStateSnapshot] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.snapshots:
            self.snapshots.append(
                NodeStateSnapshot(
                    ts_ns=int(self.created_ns),
                    pose_revision=int(self.pose_revision),
                    label=self.label,
                    submap_id=self.submap_id,
                    observation_id=self.observation_id,
                    p_submap=self.p_submap.copy() if self.p_submap is not None else None,
                    world_xyz=self.world_xyz.copy() if self.world_xyz is not None else None,
                    description=self.description,
                    extent_xyz=self.extent_xyz,
                    view_quality_score=float(self.view_quality_score),
                )
            )

    def resolve_snapshot(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> NodeStateSnapshot | None:
        """Selects the latest snapshot visible at ``as_of_ns`` (and ``pose_revision``)."""
        if not self.snapshots:
            if as_of_ns is not None and self.created_ns > int(as_of_ns):
                return None
            if pose_revision is not None and self.pose_revision > int(pose_revision):
                return None
            return NodeStateSnapshot(
                ts_ns=int(self.created_ns),
                pose_revision=int(self.pose_revision),
                label=self.label,
                submap_id=self.submap_id,
                observation_id=self.observation_id,
                p_submap=self.p_submap,
                world_xyz=self.world_xyz,
                description=self.description,
                extent_xyz=self.extent_xyz,
                view_quality_score=float(self.view_quality_score),
            )
        chosen: NodeStateSnapshot | None = None
        for snap in self.snapshots:
            if as_of_ns is not None and snap.ts_ns > int(as_of_ns):
                continue
            if pose_revision is not None and snap.pose_revision > int(pose_revision):
                continue
            if chosen is None or (snap.ts_ns, snap.pose_revision) >= (
                chosen.ts_ns,
                chosen.pose_revision,
            ):
                chosen = snap
        return chosen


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
    stale_since_ns: int | None = None
    distance_gated: bool = False

    def is_stale_at(self, as_of_ns: int | None = None) -> bool:
        if self.stale and self.stale_since_ns is None:
            return True
        if self.stale_since_ns is not None:
            if as_of_ns is None:
                return True
            return int(self.stale_since_ns) <= int(as_of_ns)
        return False


@dataclass(frozen=True)
class DiffusionHit:
    """Node activation returned by bounded h-hop diffusion."""

    node_id: str
    score: float
    hop: int
    via_edge_kinds: tuple[str, ...]
    path: tuple[str, ...]
    evidence_ns: int = 0


class SpatioTemporalMemoryGraph:
    """Four-edge spatio-temporal episodic graph with bounded h-hop diffusion.

    Four explicit edge types:
    1. ``odometry_temporal``: SE(3)-invariant odometry/visit-order edges.
    2. ``topo_adjacency``: doorway/stair/support-surface spatial adjacency.
    3. ``appearance_cross_view``: cross-view visual similarity links.
    4. ``reasoning_prior``: semantic/intuition priors with causal validity.
    """

    def __init__(self, *, max_topo_distance_m: float = 15.0) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._adj: dict[str, list[str]] = {}
        self._submap_pose_history: dict[str, dict[int, tuple[int, np.ndarray]]] = {}
        self._max_topo_distance_m: float = float(max_topo_distance_m)
        self.appearance_recompute_count: int = 0
        self.odometry_edge_recompute_count: int = 0
        self.topo_revalidated_count: int = 0

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def set_submap_pose(
        self,
        submap_id: str,
        T_world_submap: np.ndarray,
        *,
        pose_revision: int,
        published_ns: int = 0,
    ) -> None:
        T_copy = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4).copy()
        self._submap_pose_history.setdefault(submap_id, {})[int(pose_revision)] = (
            int(published_ns),
            T_copy,
        )

    def resolve_submap_pose_with_meta(
        self,
        submap_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> tuple[np.ndarray, int, int] | None:
        """Returns ``(T_world_submap, resolved_rev, published_ns)`` under causal prefix."""
        hist = self._submap_pose_history.get(submap_id)
        if not hist:
            return None
        best_rev = -1
        best_T: np.ndarray | None = None
        best_pub_ns = 0
        for rev, (pub_ns, T_ws) in hist.items():
            if pose_revision is not None and rev > int(pose_revision):
                continue
            if as_of_ns is not None and pub_ns > int(as_of_ns):
                continue
            if rev >= best_rev:
                best_rev = rev
                best_T = T_ws
                best_pub_ns = int(pub_ns)
        if best_T is None:
            return None
        return best_T, best_rev, best_pub_ns

    def resolve_submap_pose(
        self,
        submap_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> np.ndarray | None:
        resolved = self.resolve_submap_pose_with_meta(
            submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        return resolved[0] if resolved is not None else None

    def resolve_node_world_xyz_with_meta(
        self,
        node: GraphNode,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> tuple[np.ndarray | None, NodeStateSnapshot | None, int, int]:
        """Returns ``(world_xyz, snapshot, resolved_pose_rev, pose_published_ns)``."""
        snap = node.resolve_snapshot(as_of_ns=as_of_ns, pose_revision=pose_revision)
        if snap is None:
            return None, None, 0, 0
        resolved_pose = self.resolve_submap_pose_with_meta(
            snap.submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        if resolved_pose is not None and snap.p_submap is not None:
            T_ws, r_rev, pub_ns = resolved_pose
            return _transform_point(T_ws, snap.p_submap), snap, r_rev, pub_ns
        if self._submap_pose_history.get(snap.submap_id):
            # Submap has pose history only after (as_of_ns, pose_revision): never fall back
            # to a future cached world_xyz.
            return None, snap, 0, int(snap.ts_ns)
        return (
            (snap.world_xyz.copy() if snap.world_xyz is not None else None),
            snap,
            snap.pose_revision,
            snap.ts_ns,
        )

    def resolve_node_world_xyz(
        self,
        node: GraphNode,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> tuple[np.ndarray | None, NodeStateSnapshot | None]:
        world_xyz, snap, _, _ = self.resolve_node_world_xyz_with_meta(
            node, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        return world_xyz, snap

    def _edge_validity_and_evidence_ns(
        self,
        edge: GraphEdge,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        max_topo_distance_m: float | None = None,
    ) -> tuple[bool, int]:
        if edge.is_stale_at(as_of_ns):
            return False, int(edge.learned_ns)
        if as_of_ns is not None and edge.learned_ns > int(as_of_ns):
            return False, int(edge.learned_ns)
        if pose_revision is not None and edge.pose_revision > int(pose_revision):
            return False, int(edge.learned_ns)
        if not edge.valid and not edge.distance_gated:
            return False, int(edge.learned_ns)
        src = self._nodes.get(edge.src_id)
        dst = self._nodes.get(edge.dst_id)
        if src is None or dst is None:
            return False, int(edge.learned_ns)
        src_xyz, src_snap, _, src_pub_ns = self.resolve_node_world_xyz_with_meta(
            src, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        dst_xyz, dst_snap, _, dst_pub_ns = self.resolve_node_world_xyz_with_meta(
            dst, as_of_ns=as_of_ns, pose_revision=pose_revision
        )
        if src_snap is None or dst_snap is None:
            return False, int(edge.learned_ns)
        ev_ns = max(
            int(edge.learned_ns),
            int(src_snap.ts_ns),
            int(dst_snap.ts_ns),
            int(src_pub_ns),
            int(dst_pub_ns),
        )
        if edge.distance_gated:
            if (
                edge.edge_kind != EDGE_TOPO_ADJACENCY
                or src_xyz is None
                or dst_xyz is None
            ):
                return False, ev_ns
            limit = float(
                max_topo_distance_m
                if max_topo_distance_m is not None
                else self._max_topo_distance_m
            )
            return float(np.linalg.norm(src_xyz - dst_xyz)) <= limit, ev_ns
        if edge.edge_kind == EDGE_TOPO_ADJACENCY and src_xyz is not None and dst_xyz is not None:
            limit = float(
                max_topo_distance_m
                if max_topo_distance_m is not None
                else self._max_topo_distance_m
            )
            ok = bool(edge.valid and (float(np.linalg.norm(src_xyz - dst_xyz)) <= limit))
            return ok, ev_ns
        return bool(edge.valid), ev_ns

    def is_edge_valid_at(
        self,
        edge: GraphEdge,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        max_topo_distance_m: float | None = None,
    ) -> bool:
        ok, _ = self._edge_validity_and_evidence_ns(
            edge,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            max_topo_distance_m=max_topo_distance_m,
        )
        return ok

    def upsert_node(self, node: GraphNode) -> None:
        existing = self._nodes.get(node.node_id)
        if existing is None:
            self._nodes[node.node_id] = node
            self._adj.setdefault(node.node_id, [])
            return

        new_snap = NodeStateSnapshot(
            ts_ns=int(node.created_ns),
            pose_revision=int(node.pose_revision),
            label=node.label or existing.label,
            submap_id=node.submap_id or existing.submap_id,
            observation_id=node.observation_id or existing.observation_id,
            p_submap=node.p_submap.copy() if node.p_submap is not None else None,
            world_xyz=node.world_xyz.copy() if node.world_xyz is not None else None,
            description=node.description or existing.description,
            extent_xyz=node.extent_xyz if node.extent_xyz is not None else existing.extent_xyz,
            view_quality_score=float(node.view_quality_score),
        )
        # Deduplicate exact (ts_ns, pose_revision, observation_id) snapshots.
        replaced = False
        for i, prev in enumerate(existing.snapshots):
            if (
                prev.ts_ns == new_snap.ts_ns
                and prev.pose_revision == new_snap.pose_revision
                and prev.observation_id == new_snap.observation_id
            ):
                existing.snapshots[i] = new_snap
                replaced = True
                break
        if not replaced:
            existing.snapshots.append(new_snap)
            existing.snapshots.sort(key=lambda s: (s.ts_ns, s.pose_revision))

        existing.created_ns = min(existing.created_ns, int(node.created_ns))
        # Preserve earliest creation pose_revision so historical queries stay valid;
        # latest coordinates track the newest snapshot in time.
        latest = existing.snapshots[-1]
        existing.label = latest.label
        existing.description = latest.description
        existing.submap_id = latest.submap_id
        existing.observation_id = latest.observation_id
        if latest.p_submap is not None:
            existing.p_submap = latest.p_submap.copy()
        if latest.world_xyz is not None:
            existing.world_xyz = latest.world_xyz.copy()
        if latest.extent_xyz is not None:
            existing.extent_xyz = latest.extent_xyz
        if node.view_quality_score > existing.view_quality_score:
            existing.view_quality_score = node.view_quality_score
        if node.metadata:
            existing.metadata.update(node.metadata)

    def add_edge(self, edge: GraphEdge, *, bidirectional: bool = True) -> None:
        if edge.edge_kind not in VALID_EDGE_KINDS:
            raise ValueError(f"Unknown edge_kind: {edge.edge_kind!r}")
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError(f"Missing endpoint node for edge {edge.src_id!r} -> {edge.dst_id!r}")

        prev_edge = self._edges.get(edge.edge_id)
        is_new = prev_edge is None
        if prev_edge is not None and prev_edge.src_id != edge.src_id:
            old_adj = self._adj.get(prev_edge.src_id, [])
            if edge.edge_id in old_adj:
                old_adj.remove(edge.edge_id)
            self._adj.setdefault(edge.src_id, []).append(edge.edge_id)
        elif is_new:
            self._adj.setdefault(edge.src_id, []).append(edge.edge_id)
        self._edges[edge.edge_id] = edge

        if bidirectional and edge.dst_id != edge.src_id:
            rev_id = f"{edge.edge_id}::rev"
            prev_rev = self._edges.get(rev_id)
            rev_is_new = prev_rev is None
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
                stale_since_ns=edge.stale_since_ns,
                distance_gated=edge.distance_gated,
            )
            if prev_rev is not None and prev_rev.src_id != edge.dst_id:
                old_rev_adj = self._adj.get(prev_rev.src_id, [])
                if rev_id in old_rev_adj:
                    old_rev_adj.remove(rev_id)
                self._adj.setdefault(edge.dst_id, []).append(rev_id)
            elif rev_is_new:
                self._adj.setdefault(edge.dst_id, []).append(rev_id)
            self._edges[rev_id] = rev_edge

    def mark_edge_stale(self, edge_id: str, *, stale_since_ns: int | None = None) -> bool:
        """Marks an edge (and its reverse edge if present) stale at ``stale_since_ns``."""
        updated = False
        for target_id in (edge_id, f"{edge_id}::rev"):
            edge = self._edges.get(target_id)
            if edge is None:
                continue
            edge.stale = True
            if stale_since_ns is not None:
                edge.stale_since_ns = (
                    int(stale_since_ns)
                    if edge.stale_since_ns is None
                    else min(edge.stale_since_ns, int(stale_since_ns))
                )
            updated = True
        return updated

    def get_edges(self, edge_kind: str | None = None) -> list[GraphEdge]:
        return [
            e
            for e in self._edges.values()
            if (edge_kind is None or e.edge_kind == edge_kind)
            and not e.edge_id.endswith("::rev")
        ]

    def on_loop_closure(
        self,
        submap_poses: dict[str, tuple[int, np.ndarray] | tuple[int, np.ndarray, int]],
        *,
        pose_revision: int,
        max_topo_distance_m: float = 15.0,
        published_ns: int | None = None,
    ) -> int:
        """Incrementally updates spatial caches & validates cross-submap topo edges.

        Guaranteed 0 recomputation of ``appearance_cross_view`` and
        ``odometry_temporal`` edges, while keeping historical pose revisions and
        each submap's own ``published_ns`` intact.
        """
        for sid, entry in submap_poses.items():
            if len(entry) >= 3:
                rev, T_ws, entry_pub_ns = int(entry[0]), entry[1], int(entry[2])
            else:
                rev, T_ws = int(entry[0]), entry[1]
                existing_pub = (
                    self._submap_pose_history.get(sid, {}).get(rev, (0, None))[0]
                )
                entry_pub_ns = int(published_ns) if published_ns is not None else int(existing_pub)
            self.set_submap_pose(sid, T_ws, pose_revision=rev, published_ns=entry_pub_ns)

        for node in self._nodes.values():
            pose_entry = submap_poses.get(node.submap_id)
            if pose_entry is not None and node.p_submap is not None:
                node.world_xyz = _transform_point(pose_entry[1], node.p_submap)

        revalidated = 0
        for edge in self._edges.values():
            if edge.edge_kind != EDGE_TOPO_ADJACENCY:
                continue
            if not edge.distance_gated and not edge.valid:
                continue
            src = self._nodes.get(edge.src_id)
            dst = self._nodes.get(edge.dst_id)
            if src is None or dst is None:
                continue
            if src.world_xyz is not None and dst.world_xyz is not None:
                dist = float(np.linalg.norm(src.world_xyz - dst.world_xyz))
                edge.distance_m = dist
                if edge.distance_gated:
                    edge.valid = dist <= float(max_topo_distance_m)
                if not edge.edge_id.endswith("::rev"):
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
        seed_evidence_ns: dict[str, int] | None = None,
    ) -> dict[str, DiffusionHit]:
        """Bounded h-hop diffusion honoring strict causal prefix & hop budget."""
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0")
        best: dict[str, DiffusionHit] = {}
        queue: deque[tuple[str, int, float, tuple[str, ...], tuple[str, ...], int]] = deque()
        ev_map = seed_evidence_ns or {}

        for nid, init_score in seed_scores.items():
            node = self._nodes.get(nid)
            if node is None:
                continue
            _, snap, _, seed_pub_ns = self.resolve_node_world_xyz_with_meta(
                node, as_of_ns=as_of_ns, pose_revision=max_pose_revision
            )
            if snap is None:
                continue
            if allowed_node_ids is not None and nid not in allowed_node_ids:
                continue
            init_ev_ns = max(int(snap.ts_ns), int(ev_map.get(nid, 0)), int(seed_pub_ns))
            hit = DiffusionHit(
                node_id=nid,
                score=float(init_score),
                hop=0,
                via_edge_kinds=(),
                path=(nid,),
                evidence_ns=init_ev_ns,
            )
            prev = best.get(nid)
            if prev is None or hit.score > prev.score:
                best[nid] = hit
                queue.append((nid, 0, float(init_score), (), (nid,), init_ev_ns))

        while queue:
            cur_id, hop, cur_score, via_kinds, path, cur_ev_ns = queue.popleft()
            if hop >= max_hops:
                continue
            for eid in self._adj.get(cur_id, ()):
                edge = self._edges[eid]
                if edge.weight < float(min_edge_weight):
                    continue
                if allowed_edge_kinds is not None and edge.edge_kind not in allowed_edge_kinds:
                    continue
                edge_ok, edge_ev_ns = self._edge_validity_and_evidence_ns(
                    edge, as_of_ns=as_of_ns, pose_revision=max_pose_revision
                )
                if not edge_ok:
                    continue

                nxt_id = edge.dst_id
                nxt_node = self._nodes.get(nxt_id)
                if nxt_node is None:
                    continue
                nxt_snap = nxt_node.resolve_snapshot(
                    as_of_ns=as_of_ns, pose_revision=max_pose_revision
                )
                if nxt_snap is None:
                    continue
                if allowed_node_ids is not None and nxt_id not in allowed_node_ids:
                    continue
                if nxt_id in path:
                    continue

                nxt_score = float(cur_score) * float(hop_decay) * float(max(0.05, edge.weight))
                nxt_kinds = via_kinds + (edge.edge_kind,)
                nxt_path = path + (nxt_id,)
                nxt_hop = hop + 1
                nxt_ev_ns = max(cur_ev_ns, edge_ev_ns)

                prev = best.get(nxt_id)
                if prev is None or nxt_score > prev.score:
                    best[nxt_id] = DiffusionHit(
                        node_id=nxt_id,
                        score=nxt_score,
                        hop=nxt_hop,
                        via_edge_kinds=nxt_kinds,
                        path=nxt_path,
                        evidence_ns=nxt_ev_ns,
                    )
                    if nxt_hop < max_hops:
                        queue.append(
                            (nxt_id, nxt_hop, nxt_score, nxt_kinds, nxt_path, nxt_ev_ns)
                        )
        return best
