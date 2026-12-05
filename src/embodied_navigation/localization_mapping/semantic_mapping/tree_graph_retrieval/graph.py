"""带 h 跳有界扩散的四边时空情景记忆图。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from ._common import (EDGE_APPEARANCE_CROSS_VIEW, EDGE_ODOMETRY_TEMPORAL, EDGE_TOPO_ADJACENCY,
                      VALID_EDGE_KINDS, _transform_point, prepare_submap_poses)


@dataclass(frozen=True)
class NodeStateSnapshot:
    """因果图节点的不可变带时间戳/版本状态快照。"""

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
    """``SpatioTemporalMemoryGraph`` 中保存因果状态历史的图节点。"""

    node_id: str
    node_kind: str  # 节点类型："observation" | "instance" | "region" | "prior"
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
        """选择在 ``as_of_ns``（及 ``pose_revision``）时可见的最新快照。"""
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
    """4 类情景关系之一的有向边或双向边。"""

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
    """有界 h 跳扩散返回的节点激活结果。"""

    node_id: str
    score: float
    hop: int
    via_edge_kinds: tuple[str, ...]
    path: tuple[str, ...]
    evidence_ns: int = 0
    required_revision: int = 0


class SpatioTemporalMemoryGraph:
    """支持有界 h 跳扩散的四边时空情景记忆图。

    显式包含四类边：
    1. ``odometry_temporal``：SE(3) 不变的里程计/访问时序边。
    2. ``topo_adjacency``：门口/楼梯/支撑面空间邻接边。
    3. ``appearance_cross_view``：跨视角外观相似性关联边。
    4. ``reasoning_prior``：带因果有效期的语义/直觉推理先验边。
    """

    def __init__(self, *, max_topo_distance_m: float = 15.0) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._edge_history: dict[str, dict[tuple[int, int], GraphEdge | None]] = {}
        self._revision_ordered_eids: set[str] = set()
        self._revocations: dict[str, set[tuple[int, int]]] = {}
        self.edge_build_count = 0
        self.edge_redirect_count = 0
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
        existing = self._submap_pose_history.get(submap_id, {}).get(int(pose_revision))
        if existing is not None:
            if int(published_ns) != existing[0] or not np.array_equal(existing[1], T_copy):
                raise ValueError(f"Conflicting submap pose {submap_id!r} revision {pose_revision}")
            return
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
        """返回因果前缀下可见的 ``(T_world_submap, resolved_rev, published_ns)``。"""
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
        """返回 ``(world_xyz, snapshot, resolved_pose_rev, pose_published_ns)``。"""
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
            # 该子图仅在 (as_of_ns, pose_revision) 之后才有位姿历史：绝不回退到未来的缓存 world_xyz。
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

    def _order_key(self, eid: str, key: tuple[int, int]) -> tuple[int, int]:
        """按边自身声明的排序规则返回比较键：普通边时间优先，显式快照编译边修订优先。"""
        return (key[1], key[0]) if eid in self._revision_ordered_eids else key

    def _edge_at(self, eid, as_of_ns, pose_revision):
        history = self._edge_history[eid]
        def visible(key):
            return ((as_of_ns is None or key[0] <= as_of_ns)
                    and (pose_revision is None or key[1] <= pose_revision))
        keys = sorted(
            (key for key in history if visible(key)),
            key=lambda k: self._order_key(eid, k),
            reverse=True,
        )
        if not keys:
            return None
        stale = max(
            (key for key in self._revocations.get(eid, ()) if visible(key)),
            key=lambda k: self._order_key(eid, k),
            default=None,
        )
        if current := history[keys[0]]:
            if stale is not None and self._order_key(eid, stale) >= self._order_key(eid, keys[0]):
                return None
        else:
            return None
        # 重复的不可变观测沿用最早未中断的来源凭证。
        for key in keys[1:]:
            old = history[key]
            if old is None or (stale is not None and self._order_key(eid, stale) >= self._order_key(eid, key)):
                break
            if (old.src_id != current.src_id or old.dst_id != current.dst_id
                    or old.edge_kind != current.edge_kind or old.weight != current.weight
                    or old.distance_gated != current.distance_gated
                    or (not old.distance_gated and old.valid != current.valid)
                    or old.stale != current.stale or old.stale_since_ns != current.stale_since_ns
                    or old.metadata != current.metadata):
                break
            current = old
        return current

    def outgoing_edges(self, node_id, *, as_of_ns=None, pose_revision=None):
        for eid in sorted(self._adj.get(node_id, ())):
            edge = self._edge_at(eid, as_of_ns, pose_revision)
            if edge is not None and edge.src_id == node_id:
                yield edge

    def edge_evidence(
        self, edge: GraphEdge, *, as_of_ns: int | None = None,
        pose_revision: int | None = None, max_topo_distance_m: float | None = None,
    ) -> tuple[bool, int, int]:
        ns, rev = edge.learned_ns, edge.pose_revision
        if edge.edge_id in self._edge_history:
            current = self._edge_at(edge.edge_id, as_of_ns, pose_revision)
            if current is None or (current.src_id, current.dst_id) != (edge.src_id, edge.dst_id):
                return False, ns, rev
            edge = current
            ns, rev = edge.learned_ns, edge.pose_revision
        if (edge.is_stale_at(as_of_ns) or (as_of_ns is not None and ns > as_of_ns)
                or (pose_revision is not None and rev > pose_revision)
                or (not edge.valid and not edge.distance_gated)):
            return False, ns, rev
        coords = []
        for nid in (edge.src_id, edge.dst_id):
            node = self._nodes[nid]
            if edge.edge_kind == EDGE_TOPO_ADJACENCY:
                xyz, snap, coord_rev, published = self.resolve_node_world_xyz_with_meta(
                    node, as_of_ns=as_of_ns, pose_revision=pose_revision)
                coords.append((xyz, coord_rev, published))
            else:
                snap = node.resolve_snapshot(as_of_ns=as_of_ns, pose_revision=pose_revision)
            if snap is None:
                return False, ns, rev
            ns, rev = max(ns, snap.ts_ns), max(rev, snap.pose_revision)
        if coords and all(xyz is not None for xyz, _, _ in coords):
            limit = self._max_topo_distance_m if max_topo_distance_m is None else max_topo_distance_m
            distance = np.linalg.norm(coords[0][0] - coords[1][0])
            return (bool(distance <= limit), max(ns, *(c[2] for c in coords)),
                    max(rev, *(c[1] for c in coords)))
        return edge.valid and not edge.distance_gated, ns, rev

    def _edge_validity_and_evidence_ns(self, edge, **prefix):
        valid, ns, _ = self.edge_evidence(edge, **prefix)
        return valid, ns

    def is_edge_valid_at(self, edge: GraphEdge, **prefix) -> bool:
        return self.edge_evidence(edge, **prefix)[0]

    def upsert_node(self, node: GraphNode) -> None:
        existing = self._nodes.get(node.node_id)
        if existing is None:
            self._nodes[node.node_id] = node
            self._adj.setdefault(node.node_id, [])
            return

        new_snap = node.snapshots[-1]
        # 对完全相同的 (ts_ns, pose_revision, observation_id) 快照去重。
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
        # 保留最早创建时的 pose_revision 以确保历史前缀查询有效；
        # 最新坐标则随时间上最新的快照同步更新。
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

    def update_local_anchor(self, node_id, p_submap, *, learned_ns, required_revision):
        node = self._nodes[node_id]
        snap = node.resolve_snapshot(as_of_ns=learned_ns, pose_revision=required_revision)
        if snap is None:
            raise ValueError(f"Anchor {node_id!r} has no visible state to update")
        local = np.asarray(p_submap, dtype=float).reshape(3).copy()
        pose = self.resolve_submap_pose(snap.submap_id, as_of_ns=learned_ns,
                                        pose_revision=required_revision)
        self.upsert_node(GraphNode(
            node_id, node.node_kind, snap.label, snap.submap_id, snap.observation_id,
            created_ns=learned_ns, pose_revision=required_revision, p_submap=local,
            world_xyz=None if pose is None else _transform_point(pose, local),
            description=snap.description, extent_xyz=snap.extent_xyz,
            view_quality_score=snap.view_quality_score,
        ))

    def add_edge(self, edge: GraphEdge, *, bidirectional: bool = True, revision_ordered: bool = False) -> None:
        if edge.edge_kind not in VALID_EDGE_KINDS:
            raise ValueError(f"Unknown edge_kind: {edge.edge_kind!r}")
        if not np.isfinite(edge.weight) or not 0 <= edge.weight <= 1:
            raise ValueError("Edge weight must be finite and in [0, 1]")
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError(f"Missing endpoint node for edge {edge.src_id!r} -> {edge.dst_id!r}")

        key = edge.learned_ns, edge.pose_revision
        previous = self._edges.get(edge.edge_id)
        if previous is None:
            self.edge_build_count += 1
        elif (previous.src_id, previous.dst_id) != (edge.src_id, edge.dst_id):
            self.edge_redirect_count += 1
        elif previous.weight != edge.weight:
            self.appearance_recompute_count += int(edge.edge_kind == EDGE_APPEARANCE_CROSS_VIEW)
            self.odometry_edge_recompute_count += int(edge.edge_kind == EDGE_ODOMETRY_TEMPORAL)

        rev_id = edge.edge_id + "::rev"
        reverse = (replace(edge, edge_id=rev_id, src_id=edge.dst_id, dst_id=edge.src_id)
                   if bidirectional and edge.dst_id != edge.src_id else None)
        for eid, entry in ((edge.edge_id, edge), (rev_id, reverse)):
            if revision_ordered:
                self._revision_ordered_eids.add(eid)
            self._set_edge_history_entry(eid, key, entry)

    def _set_edge_history_entry(
        self,
        eid: str,
        key: tuple[int, int],
        entry: GraphEdge | None,
    ) -> None:
        """统一更新单条边的历史键值、正反邻接索引与最新视图。"""
        history = self._edge_history.setdefault(eid, {})
        prev_entry = history.get(key)
        history[key] = entry
        if prev_entry is not None and (entry is None or prev_entry.src_id != entry.src_id):
            if not any(
                other is not None and other.src_id == prev_entry.src_id
                for other in history.values()
            ):
                adj_old = self._adj.get(prev_entry.src_id)
                if adj_old is not None and eid in adj_old:
                    adj_old.remove(eid)
        if entry is not None:
            adjacent = self._adj.setdefault(entry.src_id, [])
            if eid not in adjacent:
                adjacent.append(eid)
        self._refresh_latest_edge(eid)

    def revoke_edge_at(self, edge_id: str, key: tuple[int, int]) -> None:
        """在指定 (ts, rev) 键撤销正反边并清理残留邻接。"""
        for full_eid in (edge_id, edge_id + "::rev"):
            if full_eid in self._edge_history:
                self._set_edge_history_entry(full_eid, key, None)

    def _refresh_latest_edge(self, eid):
        history = self._edge_history.get(eid)
        if not history:
            return
        latest_key = max(history, key=lambda k: self._order_key(eid, k))
        latest = history[latest_key]
        if latest is None:
            self._edges.pop(eid, None)
            return
        latest_ord = self._order_key(eid, latest_key)
        stale = min(
            (
                key
                for key in self._revocations.get(eid, ())
                if self._order_key(eid, key) >= latest_ord
            ),
            key=lambda k: self._order_key(eid, k),
            default=None,
        )
        if stale is None:
            self._edges[eid] = replace(latest)
        else:
            since = min(stale[0], latest.stale_since_ns) if latest.stale_since_ns is not None else stale[0]
            self._edges[eid] = replace(latest, stale=True, stale_since_ns=since)

    def mark_edge_stale(self, edge_id: str, *, stale_since_ns: int | None = None,
                        required_revision: int = 0) -> bool:
        for eid in (edge_id, edge_id + "::rev"):
            ts = (self._edges[eid].learned_ns if stale_since_ns is None and eid in self._edges
                  else int(stale_since_ns or 0))
            self._revocations.setdefault(eid, set()).add((ts, required_revision))
            self._refresh_latest_edge(eid)
        return edge_id in self._edges

    def remove_edge(self, edge_id: str) -> None:
        """在重建完整因果时间线前移除一条派生边。"""
        for eid in (edge_id, edge_id + "::rev"):
            history = self._edge_history.pop(eid, {})
            for source in {e.src_id for e in history.values() if e is not None}:
                self._adj[source].remove(eid)
            self._revocations.pop(eid, None)
            self._revision_ordered_eids.discard(eid)
            self._edges.pop(eid, None)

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
        """增量更新空间缓存并重新校验跨子图拓扑邻接边。

        保证 ``appearance_cross_view`` 与 ``odometry_temporal`` 边的重算次数
        均为 0，同时完整保留历史位姿修订版本与各子图自身的 ``published_ns``。
        """
        prepared = prepare_submap_poses(submap_poses, self._submap_pose_history, published_ns)
        for sid, (revision, transform, stamp) in prepared.items():
            self._submap_pose_history.setdefault(sid, {})[revision] = (stamp, transform)

        for node in self._nodes.values():
            pose_entry = submap_poses.get(node.submap_id)
            if pose_entry is not None and node.p_submap is not None:
                node.world_xyz, _ = self.resolve_node_world_xyz(node)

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
            if src.submap_id not in submap_poses and dst.submap_id not in submap_poses:
                continue
            src_xyz, _ = self.resolve_node_world_xyz(src)
            dst_xyz, _ = self.resolve_node_world_xyz(dst)
            if src_xyz is not None and dst_xyz is not None:
                dist = float(np.linalg.norm(src_xyz - dst_xyz))
                edge.distance_m = dist
                if edge.distance_gated:
                    edge.valid = dist <= float(max_topo_distance_m)
                if not edge.edge_id.endswith("::rev"):
                    revalidated += 1
        self.topo_revalidated_count += revalidated
        return revalidated

    def diffuse(
        self, seed_scores: dict[str, float], *, max_hops: int = 2,
        hop_decay: float = 0.65, as_of_ns: int | None = None,
        max_pose_revision: int | None = None, allowed_edge_kinds: set[str] | None = None,
        min_edge_weight: float = 0.05, allowed_node_ids: set[str] | None = None,
        seed_evidence_ns: dict[str, int] | None = None,
        seed_required_revision: dict[str, int] | None = None,
        diffusion_mode: str = "max_product",
        edge_filter: Callable[[GraphEdge], bool] | None = None,
    ) -> dict[str, DiffusionHit]:
        """有界最强路径扩散或按关系均衡的个性化 PageRank 扩散。"""
        if max_hops < 0 or not np.isfinite(hop_decay) or not 0 <= hop_decay <= 1:
            raise ValueError("Expected non-negative max_hops and finite hop_decay in [0, 1]")
        if diffusion_mode not in ("max_product", "ppr"):
            raise ValueError(f"Unknown diffusion mode {diffusion_mode!r}")
        if diffusion_mode == "ppr" and not 0 < hop_decay < 1:
            raise ValueError("PageRank damping must be strictly between zero and one")
        if not np.isfinite(min_edge_weight):
            raise ValueError("Minimum edge weight must be finite")
        seeds = {}
        for nid, score in sorted(seed_scores.items()):
            if not np.isfinite(score):
                raise ValueError("Seed score must be finite")
            if score <= 0 or nid not in self._nodes:
                continue
            if allowed_node_ids is not None and nid not in allowed_node_ids:
                continue
            snap = self._nodes[nid].resolve_snapshot(as_of_ns=as_of_ns,
                                                     pose_revision=max_pose_revision)
            if snap is None:
                continue
            ts = max(snap.ts_ns, (seed_evidence_ns or {}).get(nid, 0))
            rev = max(snap.pose_revision, (seed_required_revision or {}).get(nid, 0))
            if (as_of_ns is not None and ts > as_of_ns
                    or max_pose_revision is not None and rev > max_pose_revision):
                continue
            seeds[nid] = DiffusionHit(nid, float(score), 0, (), (nid,), ts, rev)

        cache = {}
        row_dependencies = {}
        def neighbors(nid):
            if nid not in cache:
                eligible = []
                dep_ns = dep_rev = 0
                for eid in sorted(self._adj.get(nid, ())):
                    edge = self._edge_at(eid, as_of_ns, max_pose_revision)
                    if edge is None or edge.src_id != nid:
                        if diffusion_mode == "ppr":
                            # 关闭或重定向的转移边会改变所在行的其余所有转移概率（含悬空节点重启）。
                            for ts, rev in (*self._edge_history[eid], *self._revocations.get(eid, ())):
                                if ((as_of_ns is None or ts <= as_of_ns)
                                        and (max_pose_revision is None or rev <= max_pose_revision)):
                                    dep_ns, dep_rev = max(dep_ns, ts), max(dep_rev, rev)
                        continue
                    if (allowed_node_ids is not None and edge.dst_id not in allowed_node_ids
                            or allowed_edge_kinds is not None and edge.edge_kind not in allowed_edge_kinds
                            or edge_filter is not None and not edge_filter(edge)):
                        continue
                    if edge.weight <= 0 or edge.weight < min_edge_weight:
                        dep_ns = max(dep_ns, edge.learned_ns)
                        dep_rev = max(dep_rev, edge.pose_revision)
                        continue
                    ok, ts, rev = self.edge_evidence(edge, as_of_ns=as_of_ns,
                                                     pose_revision=max_pose_revision)
                    if edge.stale_since_ns is not None and edge.is_stale_at(as_of_ns):
                        ts = max(ts, edge.stale_since_ns)
                    dep_ns, dep_rev = max(dep_ns, ts), max(dep_rev, rev)
                    if ok:
                        eligible.append((edge, ts, rev))
                cache[nid] = eligible
                row_dependencies[nid] = dep_ns, dep_rev
            return cache[nid]

        def rank(hit):
            return (-hit.score, hit.hop, hit.evidence_ns, hit.required_revision,
                    hit.path, hit.via_edge_kinds)

        best = dict(seeds)
        frontier = seeds
        for _ in range(max_hops):
            following = {}
            for hit in frontier.values():
                for edge, ts, rev in neighbors(hit.node_id):
                    if edge.dst_id in hit.path:
                        continue
                    score = hit.score * hop_decay * edge.weight
                    if score <= 0 and diffusion_mode == "max_product":
                        continue
                    candidate = DiffusionHit(edge.dst_id, score, hit.hop + 1,
                                             hit.via_edge_kinds + (edge.edge_kind,),
                                             hit.path + (edge.dst_id,), max(ts, hit.evidence_ns),
                                             max(rev, hit.required_revision))
                    previous = following.get(edge.dst_id)
                    if previous is None or rank(candidate) < rank(previous):
                        following[edge.dst_id] = candidate
            for nid, candidate in following.items():
                if nid not in best or rank(candidate) < rank(best[nid]):
                    best[nid] = candidate
            frontier = following
            if not frontier:
                break
        if diffusion_mode == "max_product" or not seeds:
            return best

        # 每类可用关系分配均等概率质量；同一关系内指向同一目标的平行报告仅取最强边，避免重复计票。
        scale = max(h.score for h in seeds.values())
        total = sum(h.score / scale for h in seeds.values())
        personal = {nid: hit.score / scale / total for nid, hit in seeds.items()}
        seed_dep = (max(h.evidence_ns for h in seeds.values()),
                    max(h.required_revision for h in seeds.values()))
        mass = personal
        evidence = dict.fromkeys(seeds, seed_dep)
        for _ in range(max_hops):
            updated = defaultdict(float)
            deps = {}
            def contribute(nid, amount, ts, rev):
                if amount > 0:
                    updated[nid] += amount
                    old_ts, old_rev = deps.get(nid, (0, 0))
                    deps[nid] = (max(old_ts, ts), max(old_rev, rev))

            restart = 1 - hop_decay
            restart_ts, restart_rev = seed_dep
            for nid, probability in mass.items():
                groups = defaultdict(dict)
                ts, rev = evidence[nid]
                for edge, edge_ts, edge_rev in neighbors(nid):
                    group = groups[edge.edge_kind]
                    group[edge.dst_id] = max(edge.weight, group.get(edge.dst_id, 0.0))
                    ts, rev = max(ts, edge_ts), max(rev, edge_rev)
                row_ns, row_rev = row_dependencies[nid]
                ts, rev = max(ts, row_ns), max(rev, row_rev)
                if not groups:
                    restart += hop_decay * probability
                    restart_ts, restart_rev = max(ts, restart_ts), max(rev, restart_rev)
                for group in groups.values():
                    share = hop_decay * probability / len(groups)
                    total_weight = sum(group.values())
                    for dst, weight in group.items():
                        contribute(dst, share * weight / total_weight, ts, rev)
            for nid, probability in personal.items():
                contribute(nid, restart * probability, restart_ts, restart_rev)
            mass, evidence = updated, deps
        return {nid: replace(best[nid], score=probability, evidence_ns=evidence[nid][0],
                             required_revision=evidence[nid][1]) for nid, probability in mass.items()}
