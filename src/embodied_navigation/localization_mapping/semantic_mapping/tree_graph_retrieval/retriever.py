"""组合层次树 + 四边图 + 重排器 + SceneDelta 的统一 CPU 检索器。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time
from typing import Any, Sequence

import numpy as np

from embodied_navigation.common.geometry import wrap_angle

from ..causal_memory import CausalMemoryLedger
from ..hybrid_store import HybridSceneStore
from ..hybrid_store.types import skeleton_edge_version_sig
from ..scene_delta import (
    InstanceRerankerHead,
    RerankCandidateFeatures,
    SceneDelta,
    SceneDeltaStream,
)
from ._common import (
    EDGE_APPEARANCE_CROSS_VIEW,
    EDGE_ODOMETRY_TEMPORAL,
    EDGE_REASONING_PRIOR,
    EDGE_TOPO_ADJACENCY,
    SUPPORT_SURFACE_KEYWORDS,
    _label_match_score,
    _tokenize,
    _transform_point,
    prepare_submap_poses,
)
from .graph import (
    GraphEdge,
    GraphNode,
    NodeStateSnapshot,
    SpatioTemporalMemoryGraph,
)
from .indices import (
    AppearanceMatrixIndex, SubmapLocalVoxelIndex,
    active_instance_observations, instance_observation_changes,
)
from .tree import HierarchicalMemoryTree


@dataclass(frozen=True)
class RetrievalCandidate:
    """``TreeGraphRetriever`` 返回的排序后检索候选。"""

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
    learned_ns: int = 0
    required_revision: int = 0
    appearance_observation_id: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    """完整的检索轨迹与因果诊断信息。"""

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
    """组合层次树 + 四边图 + 重排器 + SceneDelta 的统一 CPU 检索器。"""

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
        self._submap_revs: dict[str, int] = {}
        self._instance_history: dict[str, dict[str, dict]] = {}
        self._pair_edges: dict[tuple[str, str], set[str]] = {}
        self._pending_appearance_pairs: dict[tuple[str, str], float] = {}
        self._obs_by_id: dict[str, dict[str, Any]] = {}
        self._obs_T_submap: dict[str, np.ndarray] = {}
        self._obs_seg_id: dict[str, str] = {}
        self._ledger_instance_nids: set[str] = set()
        self._active_skeleton_attachments: dict[
            str, tuple[tuple[Any, ...], list[str], list[tuple[str, str, str]], int, int, tuple[str, ...]]
        ] = {}
        self._active_skeleton_ext_vu: dict[str, int | None] = {}
        # 按发布时序/修订保留每条骨架边的挂接与撤销历史，支持异版交错回放时按目标时钟精确撤销旧版并保留新版
        self._skeleton_attachment_history: dict[
            str, list[tuple[tuple[Any, ...] | None, list[str], list[tuple[str, str, str]], int, int, tuple[str, ...]]]
        ] = {}
        # 完整拓扑骨架台账（显式快照 + 普通同步）与非拓扑几何骨架快照，分别按各自语义确定性编译
        self._topo_explicit_events: dict[
            str, dict[tuple[int, int], tuple[Any, set[str], tuple[Any, ...], int | None]]
        ] = {}
        self._topo_explicit_snaps: dict[
            tuple[int, int], tuple[frozenset[str], dict[str, int]]
        ] = {}
        self._topo_explicit_snap_owners: dict[
            tuple[int, int], set[tuple[str, tuple[int, int]]]
        ] = {}
        self._topo_ordinary_events: dict[
            str, dict[tuple[int, int], tuple[Any, set[str], tuple[Any, ...], int | None] | None]
        ] = {}
        self._topo_ordinary_snaps: dict[tuple[int, int], frozenset[str]] = {}
        self._topo_ordinary_snap_owners: dict[
            tuple[int, int], set[tuple[str, tuple[int, int]]]
        ] = {}
        self._geom_positive_events: dict[
            str, dict[tuple[int, int], tuple[Any, str, str, tuple[Any, ...], int, int]]
        ] = {}
        self._geom_full_snaps: dict[tuple[int, int], frozenset[str]] = {}
        self._geom_snap_owners: dict[
            tuple[int, int], set[tuple[str, tuple[int, int]]]
        ] = {}
        self._compiled_geom_eids: dict[str, set[str]] = {}
        self._active_geom_edges: dict[str, tuple[tuple[Any, ...], str, str, int, int]] = {}
        self._base_region_snaps: dict[str, list[NodeStateSnapshot]] = {}
        self._skel_region_contribs: dict[str, dict[str, list[NodeStateSnapshot]]] = {}
        self._skel_tree_text_sources: dict[str, set[tuple[str, str]]] = {}
        self._compiled_skel_graph_eids: dict[str, set[str]] = {}
        self._compiled_skel_tree_links: dict[str, set[tuple[str, str, str]]] = {}
        self._active_instance_links: dict[str, dict[str, dict[str, Any]]] = {}
        self._inst_skeleton_links: dict[str, list[tuple[str, str, str, int]]] = {}

    @staticmethod
    def _region_ids(meta, submap_id, room_label=None):
        floor = str(meta.get("floor_id") or meta.get("floor_label") or "floor_0")
        room = str(room_label or meta.get("region_id") or meta.get("room_id")
                   or meta.get("room_label") or submap_id)
        # 未标注楼层的旧版单层场景保留其公开房间 ID 格式。
        floor_id = floor if floor.startswith("floor:") else f"floor:{floor}"
        room_key = room if floor == "floor_0" else f"{floor}:{room}"
        return floor_id, f"room:{room_key}"

    def _active_observations(self, as_of_ns):
        """解析每个被跟踪身份当前有效的正向观测区间。"""
        active = {}
        tracked = set()
        for nid, records in self._instance_history.items():
            active[nid] = active_instance_observations(records.values(), as_of_ns)
            tracked.update(h["observation_id"] for h in records.values()
                           if as_of_ns is None or h["learned_ns"] <= as_of_ns)
        return active, tracked

    def sync_from_sources(
        self,
        ledger: CausalMemoryLedger,
        *,
        hybrid_store: HybridSceneStore | None = None,
        hybrid_published_ns: int | None = None,
        skeleton_published_ns: int | None = None,
        skeleton_pose_revision: int | None = None,
        skeleton_only: bool = False,
        skeleton_valid_until_ns: Mapping[str, int] | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        non_rigid_local_updates: dict | None = None,
        appearance_edge_threshold: float = 0.82,
        max_cross_view_neighbors: int = 5,
    ) -> dict[str, int]:
        """在指定时刻与位姿修订版本下索引可见证据。

        当几何数据异步发布时，请传入 hybrid_published_ns。
        若缺少发布时间戳，则以最后一个贡献观测或输入位姿的发布时间作为最早已知可用时刻。
        """
        prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
        observations_raw: list[dict[str, Any]] = list(prefix.get("observations", ()))
        submap_poses_raw: dict[str, dict[str, Any]] = dict(
            prefix.get("submap_poses", {})
        )
        traj_edges_raw: list[dict[str, Any]] = list(prefix.get("trajectory_chain", ()))
        # B3 的 query_prefix 仅选择当前解析到的位姿；此处索引所有源数据已可用的历史先验，
        # 以确保先在较晚位姿同步后再执行历史回溯查询时，与直接同步看到一致的证据。
        priors_raw = [p.to_dict() for p in ledger._priors.values()]
        instances_raw: list[dict[str, Any]] = list(prefix.get("instances", ()))

        # 解析截至 (as_of_ns, pose_revision) 的全部历史子图位姿修订版本，
        # 使先在更高修订版本同步后的历史回溯查询依然保持准确。
        for sid, rev_list in ledger._submap_revisions.items():
            for hist_rev in rev_list:
                r_val = int(hist_rev.pose_revision)
                p_ns = int(hist_rev.published_ns)
                if as_of_ns is not None and p_ns > int(as_of_ns):
                    continue
                if pose_revision is not None and r_val > int(pose_revision):
                    continue
                T_hist = np.asarray(hist_rev.T_world_submap, dtype=np.float64).reshape(4, 4).copy()
                self.voxel_index.set_submap_pose(
                    sid, T_hist, pose_revision=r_val, published_ns=p_ns
                )
                self.graph.set_submap_pose(
                    sid, T_hist, pose_revision=r_val, published_ns=p_ns
                )

        max_rev = self._last_pose_revision
        changed_loop_submaps = {}
        for sid, srev in submap_poses_raw.items():
            rev = srev["pose_revision"]
            max_rev = max(max_rev, rev)
            previous = self._submap_revs.get(sid)
            if previous is not None and rev > previous:
                changed_loop_submaps[sid] = (rev, srev["T_world_submap"], srev["published_ns"])
            self._submap_revs[sid] = max(rev, self._submap_revs.get(sid, -1))

        # 确保根建筑节点存在。
        self.tree.add_node(
            node_id="building:main",
            level="building",
            label="building",
            created_ns=0,
        )

        # 同步观测节点及按房间划分的 trajectory_segment 树节点。
        obs_by_id: dict[str, dict[str, Any]] = {}
        for obs in observations_raw:
            oid = str(obs["observation_id"])
            obs_ts = int(obs["timestamp_ns"])
            obs_by_id[oid] = obs
            self._obs_by_id[oid] = obs
            submap_id = str(obs.get("submap_id") or "submap:default")
            meta = obs.get("metadata") or {}
            room_label = str(meta.get("room_label", "")).strip() or submap_id
            floor_label = str(meta.get("floor_label", "")).strip() or "floor_0"
            place_label = str(meta.get("place_label", oid))
            floor_id, room_id = self._region_ids(meta, submap_id)
            seg_id = f"segment:{submap_id}:{room_id}"
            self._obs_seg_id[oid] = seg_id
            for rid, label in ((room_id, room_label), (floor_id, floor_label)):
                base_snap = NodeStateSnapshot(
                    ts_ns=obs_ts,
                    pose_revision=0,
                    label=label,
                    submap_id=submap_id,
                    observation_id=oid,
                )
                base_list = self._base_region_snaps.setdefault(rid, [])
                if not any(
                    prev.ts_ns == base_snap.ts_ns
                    and prev.pose_revision == base_snap.pose_revision
                    and prev.observation_id == base_snap.observation_id
                    for prev in base_list
                ):
                    base_list.append(base_snap)
                self.graph.upsert_node(GraphNode(rid, "region", label, submap_id, oid,
                                                 created_ns=obs_ts))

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
            self._obs_T_submap[oid] = T_submap_obs
            p_submap = T_submap_obs[:3, 3]
            T_ws_obs = self.graph.resolve_submap_pose(
                submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
            )
            obs_world_xyz = _transform_point(T_ws_obs, p_submap) if T_ws_obs is not None else None
            obs_node_id = f"obs:{oid}"
            self.graph.upsert_node(
                GraphNode(
                    node_id=obs_node_id,
                    node_kind="observation",
                    label=place_label,
                    description=str(meta.get("description", "")),
                    view_quality_score=float(np.clip(meta.get("view_quality_score", 0.0), 0, 1)),
                    submap_id=submap_id,
                    observation_id=oid,
                    created_ns=obs_ts,
                    pose_revision=0,
                    p_submap=p_submap,
                    world_xyz=obs_world_xyz,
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

        # 边类型 1：SE(3) 不变的里程计/时序轨迹链（增量添加）。
        for edge in traj_edges_raw:
            from_oid = str(edge["from_observation_id"])
            to_oid = str(edge["to_observation_id"])
            odom_eid = f"odom:{from_oid}->{to_oid}"
            if odom_eid in self.graph._edges:
                continue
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
                yaw = abs(wrap_angle(float(edge["delta_yaw_rad"])))
                w = math.exp(-step_dist / 6.0 - yaw / math.pi)
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=odom_eid,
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

        instances_changed = self._sync_instances(instances_raw, obs_by_id, as_of_ns)

        ledger_pose_map: dict[str, dict[int, int]] = {
            sid: {int(hr.pose_revision): int(hr.published_ns) for hr in rev_list}
            for sid, rev_list in ledger._submap_revisions.items()
        }
        ledger_obs_map: dict[str, dict[str, Any]] = {
            str(oid): {
                "observation_id": str(obs.observation_id),
                "submap_id": str(obs.submap_id),
                "timestamp_ns": int(obs.timestamp_ns),
            }
            for oid, obs in ledger._observations.items()
        }
        recompiled_topo_keys: set[str] = set()
        if hybrid_store is not None:
            with hybrid_store._lock:
                recompiled_topo_keys = self._sync_hybrid_store(
                    hybrid_store,
                    obs_by_id=obs_by_id,
                    ledger_pose_map=ledger_pose_map,
                    ledger_obs_map=ledger_obs_map,
                    as_of_ns=as_of_ns,
                    pose_revision=pose_revision,
                    published_ns=hybrid_published_ns,
                    skeleton_published_ns=skeleton_published_ns,
                    skeleton_pose_revision=skeleton_pose_revision,
                    skeleton_only=skeleton_only,
                    skeleton_valid_until_ns=skeleton_valid_until_ns,
                )
        if instances_changed:
            # 无论当前是否仍有活跃骨架边（含显式/普通历史已关闭场景），实例历史变更时重算受影响拓扑边次级链接
            all_topo_keys = sorted(
                (self._topo_explicit_events.keys() | self._topo_ordinary_events.keys())
                - recompiled_topo_keys
            )
            for edge_key in all_topo_keys:
                self._recompile_skeleton_edge_from_snapshots(
                    edge_key=edge_key,
                    obs_by_id=obs_by_id,
                )

        added_apps = self.appearance_index.sync_from_ledger(ledger, as_of_ns=as_of_ns)
        self._build_appearance_cross_view_edges(
            min_similarity=appearance_edge_threshold, max_neighbors=max_cross_view_neighbors,
        )

        # 边类型 4：推理先验与语义直觉边（含过期失效标记）。
        for prior in priors_raw:
            required_rev = max(int(prior.get("map_revision", 0)), int(prior.get("pose_revision") or 0))
            if pose_revision is not None and required_rev > pose_revision:
                continue
            learned_ns = int(prior["learned_ns"])
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue
            pid = str(prior["prior_id"])
            edge_id = f"prior_edge:{pid}"
            oid = str(prior["observation_id"])
            if oid not in obs_by_id:
                continue
            prior_kind = str(prior.get("prior_kind", ""))
            prior_lbl = str(prior.get("label", "")).strip()
            seg_id = self._obs_seg_id.get(oid, "")
            is_stale = bool(prior.get("stale", False))
            if is_stale:
                self.graph.mark_edge_stale(edge_id, stale_since_ns=learned_ns, required_revision=required_rev)
                self.tree.mark_source_stale(pid, stale_since_ns=learned_ns,
                                            required_revision=required_rev)
                continue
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
                    pose_revision=required_rev,
                    description=str(prior.get("rationale", "")),
                )
            )
            if obs_nid in self.graph._nodes:
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=edge_id,
                        src_id=obs_nid,
                        dst_id=prior_nid,
                        edge_kind=EDGE_REASONING_PRIOR,
                        weight=float(np.clip(prior["score"], 0, 1)),
                        learned_ns=learned_ns,
                        pose_revision=required_rev,
                        stale=False,
                        metadata={"prior_kind": prior_kind},
                    ),
                    bidirectional=True,
                )
            if prior_kind == "room_hypothesis" and prior_lbl and prior["score"] > 0:
                obs_rec = obs_by_id.get(oid) or self._obs_by_id.get(oid)
                meta = (obs_rec.get("metadata") or {}) if obs_rec is not None else {}
                floor_label = str(meta.get("floor_label", "")).strip() or "floor_0"
                floor_id, hint_room_id = self._region_ids(meta, prior["submap_id"], prior_lbl)
                if floor_id not in self.tree._nodes:
                    self.tree.add_node(
                        node_id=floor_id,
                        level="floor",
                        label=floor_label,
                        created_ns=learned_ns, required_revision=required_rev, source_id=pid,
                        parent_ids=("building:main",),
                    )
                self.tree.add_node(
                    node_id=hint_room_id,
                    level="room",
                    label=prior_lbl,
                    created_ns=learned_ns, required_revision=required_rev, source_id=pid,
                    submap_id=str(prior["submap_id"]),
                )
                self.tree.link_parent(
                    child_id=hint_room_id,
                    parent_id=floor_id,
                    created_ns=learned_ns, required_revision=required_rev, source_id=pid,
                )
                if seg_id and seg_id in self.tree._nodes:
                    self.tree.link_parent(
                        child_id=seg_id,
                        parent_id=hint_room_id, weight=min(1.0, float(prior["score"])),
                        created_ns=learned_ns, required_revision=required_rev, source_id=pid,
                    )
        if changed_loop_submaps or non_rigid_local_updates:
            self.on_loop_closure(changed_loop_submaps, non_rigid_local_updates=non_rigid_local_updates)
        if max_rev > self._last_pose_revision:
            self._last_pose_revision = max_rev

        return {
            "observations": len(observations_raw),
            "appearance_added": added_apps,
            "tree_nodes": self.tree.node_count,
            "graph_nodes": self.graph.node_count,
            "graph_edges": self.graph.edge_count,
        }

    def _sync_instances(self, instances_raw, obs_by_id, as_of_ns) -> bool:
        changed = False
        for inst in instances_raw:
            iid = str(inst["instance_id"])
            inst_nid = f"inst:{iid}"
            self._ledger_instance_nids.add(inst_nid)
            history = self._instance_history.setdefault(inst_nid, {})
            prev_len = len(history)
            history.update((link["link_id"], link) for link in inst["history"])
            if len(history) != prev_len:
                changed = True
            positives = {}
            newest_geometry = (-1, -1, -1, "")
            for stamp, removed, added in instance_observation_changes(history.values(), as_of_ns):
                if removed or added:
                    changed = True
                positives.update((link["link_id"], link) for link in added)
                for link in removed:
                    positives.pop(link["link_id"], None)
                    self.tree.mark_source_stale(link["link_id"], stale_since_ns=stamp)
                    self.graph.mark_edge_stale(f"obs_inst:{link['link_id']}", stale_since_ns=stamp)
                    # 同步撤销依赖已关闭正向 link_id 的骨架次级父节点归属（按链接自身修订号撤销，避免被未来修订锁死）
                    for parent_rid, child_nid, inst_src, link_rev in self._inst_skeleton_links.pop(link["link_id"], ()):
                        self.tree.mark_link_stale(
                            parent_id=parent_rid,
                            child_id=child_nid,
                            stale_since_ns=stamp,
                            required_revision=link_rev,
                            source_id=inst_src,
                        )
                self.voxel_index.set_entity_active(inst_nid, learned_ns=stamp, active=bool(positives))
                for link in added:
                    learned_ns = link["learned_ns"]
                    oid = link["observation_id"]
                    obs = obs_by_id[oid]

                    submap_id = obs["submap_id"]
                    T_submap_obs = self._obs_T_submap[oid]
                    local_center = np.asarray(
                        link["local_center_xyz"], dtype=np.float64
                    ).reshape(3)
                    p_submap = _transform_point(T_submap_obs, local_center)
                    extent = tuple(link["local_extent_xyz"])
                    lbl = link["label"]

                    order = (link["instance_version"], link["timestamp_ns"], learned_ns, link["link_id"])
                    if order >= newest_geometry:
                        newest_geometry = order
                        self.graph.upsert_node(
                            GraphNode(
                                node_id=inst_nid,
                                node_kind="instance",
                                label=lbl,
                                submap_id=submap_id,
                                observation_id=oid,
                                created_ns=learned_ns,
                                pose_revision=0,
                                p_submap=p_submap,
                                extent_xyz=extent,
                            )
                        )
                        self.voxel_index.upsert_entity(
                            entity_id=inst_nid,
                            submap_id=submap_id,
                            p_submap=p_submap,
                            extent_xyz=extent,
                            rotation_submap_obb=T_submap_obs[:3, :3],
                            learned_ns=learned_ns,
                            pose_revision=0,
                        )
                    self.tree.add_node(
                        node_id=inst_nid,
                        level="leaf",
                        label=lbl,
                        created_ns=learned_ns,
                        parent_ids=(self._obs_seg_id[oid],), source_id=link["link_id"],
                        submap_id=submap_id,
                        observation_id=oid,
                    )
                    obs_nid = f"obs:{oid}"
                    self.graph.add_edge(
                        GraphEdge(
                            edge_id=f"obs_inst:{link['link_id']}",
                            src_id=obs_nid,
                            dst_id=inst_nid,
                            edge_kind=EDGE_TOPO_ADJACENCY,
                            weight=0.9,
                            learned_ns=learned_ns,
                            pose_revision=0,
                            distance_m=float(np.linalg.norm(local_center)),
                        ),
                        bidirectional=True,
                    )
            self._active_instance_links[inst_nid] = dict(positives)
        return changed

    def on_loop_closure(
        self,
        submap_poses,
        *,
        published_ns=None,
        non_rigid_local_updates=None,
        batch_pose_revision: int | None = None,
    ):
        """向图索引和体素索引发布刚性地图变换及局部 BA 修正。"""
        submap_poses = prepare_submap_poses(submap_poses, self.graph._submap_pose_history, published_ns)
        updates = non_rigid_local_updates or {}
        prepared = []
        for nid, update in updates.items():
            sid, point = update[:2]
            pose = submap_poses.get(sid)
            if published_ns is not None:
                if len(update) == 3 and int(update[2]) != int(published_ns):
                    raise ValueError("non_rigid_local_updates timestamp cannot override batch published_ns")
                ts = int(published_ns)
            else:
                ts = update[2] if len(update) == 3 else (
                    pose[2] if pose is not None and len(pose) == 3 else None)
            if ts is None:
                raise ValueError("local anchor correction requires published_ns")
            if nid not in self.graph._nodes or nid not in self.voxel_index._entities:
                raise KeyError(nid)
            current_pose = self.graph.resolve_submap_pose_with_meta(sid, as_of_ns=ts)
            if pose is None and (current_pose is None or int(ts) < int(current_pose[2])):
                raise ValueError("local anchor correction timestamp cannot precede its submap pose revision")
            # 跨子图局部修正必须登记在本次修正批次修订号下，保证实时索引与孤立历史前缀回放一致
            revision = (
                int(batch_pose_revision)
                if batch_pose_revision is not None
                else (pose[0] if pose is not None else (current_pose[1] if current_pose else 0))
            )
            snap = self.graph._nodes[nid].resolve_snapshot(as_of_ns=ts, pose_revision=revision)
            state = self.voxel_index._resolve_entity_state(nid, as_of_ns=ts, pose_revision=revision)
            if snap is None or snap.submap_id != sid or state is None or state.submap_id != sid:
                raise ValueError("local anchor correction requires a visible source in its submap")
            point = np.asarray(point, dtype=np.float64).reshape(3)
            if not np.isfinite(point).all():
                raise ValueError("local anchor coordinates must be finite")
            prepared.append((nid, sid, point, int(ts), int(revision)))
        self.voxel_index.on_loop_closure(
            submap_poses,
            published_ns=published_ns,
            non_rigid_local_updates=None,
            batch_pose_revision=batch_pose_revision,
        )
        # 按统一解析好的 (ts, revision) 同步写入体素索引与图索引，保证双库版本时间戳完全同源
        voxel_batches: dict[tuple[int, int], dict[str, tuple[str, np.ndarray, int]]] = {}
        for nid, sid, point, ts, revision in prepared:
            voxel_batches.setdefault((ts, revision), {})[nid] = (sid, point, ts)
        for (ts, revision), batch_updates in voxel_batches.items():
            self.voxel_index.on_loop_closure(
                {},
                published_ns=ts,
                non_rigid_local_updates=batch_updates,
                batch_pose_revision=revision,
            )
        for nid, _sid, point, ts, revision in prepared:
            self.graph.update_local_anchor(nid, point, learned_ns=ts, required_revision=revision)
        # 即使仅发生局部位置修正，也刷新关联边的缓存距离。
        for nid, _sid, _pt, _ts, _rev in prepared:
            sid = self.graph._nodes[nid].submap_id
            if sid not in submap_poses:
                pose = self.graph.resolve_submap_pose_with_meta(sid)
                if pose is not None:
                    submap_poses[sid] = (pose[1], pose[0], pose[2])
        revision = max((p[0] for p in submap_poses.values()), default=self._last_pose_revision)
        if batch_pose_revision is not None:
            revision = max(revision, int(batch_pose_revision))
        self.graph.on_loop_closure(submap_poses, pose_revision=revision, published_ns=published_ns)
        for sid, pose in submap_poses.items():
            self._submap_revs[sid] = max(self._submap_revs.get(sid, -1), pose[0])
        self._last_pose_revision = max(self._last_pose_revision, revision)

    def _sync_hybrid_store(
        self,
        hybrid_store: HybridSceneStore,
        *,
        obs_by_id,
        ledger_pose_map: Mapping[str, Mapping[int, int]] | None = None,
        ledger_obs_map: Mapping[str, Mapping[str, Any]] | None = None,
        as_of_ns,
        pose_revision,
        published_ns,
        skeleton_published_ns: int | None = None,
        skeleton_pose_revision: int | None = None,
        skeleton_only: bool = False,
        skeleton_valid_until_ns: Mapping[str, int] | None = None,
    ) -> set[str]:
        def _resolve_obs_rec(oid: str) -> Mapping[str, Any] | None:
            if oid in obs_by_id:
                return obs_by_id[oid]
            if ledger_obs_map and oid in ledger_obs_map:
                return ledger_obs_map[oid]
            return None

        def evidence(record, sources, *, apply_query_filter: bool = True):
            ids = set(sources) | {record.anchor_observation_id}
            if not sources:
                # 早于逐实体贡献者列表的旧档案仍可能依赖其他输入锚点；此时纳入该子图内全部潜在贡献锚点。
                ids.update(oid for oid in hybrid_store.anchor_poses_world
                           if hybrid_store.anchor_submaps.get(oid, record.submap_id) == record.submap_id)
            obs_lookup: dict[str, Mapping[str, Any]] = {}
            for oid in ids:
                rec_o = obs_by_id.get(oid) if apply_query_filter else _resolve_obs_rec(oid)
                if rec_o is None:
                    return None
                obs_lookup[oid] = rec_o
            # 仅当调用方显式提供独立骨架发布时钟（skeleton_published_ns）时才与几何刷新/重聚类时钟解耦；
            # 未提供独立骨架时钟（如直接以 hybrid_published_ns 同步整库）时沿用混合库发布时间与修订
            is_topo_skel = getattr(record, "relation", None) in ("doorway_pass", "stair_link")
            use_explicit_skel_clock = is_topo_skel and skeleton_published_ns is not None
            base_pub_ns = (
                0
                if use_explicit_skel_clock
                else max(published_ns or 0, hybrid_store.published_ns or 0)
            )
            ns = max(
                base_pub_ns,
                int(getattr(record, "learned_ns", 0)),
                *(int(obs_lookup[oid]["timestamp_ns"]) for oid in ids),
            )
            rev = int(getattr(record, "pose_revision", 0))
            record_revision = rev
            target_skel_ts = int(skeleton_published_ns) if use_explicit_skel_clock else None
            explicit_skel_rev = (
                int(skeleton_pose_revision)
                if (use_explicit_skel_clock and skeleton_pose_revision is not None)
                else None
            )
            edge_anch_revs = (
                dict(getattr(record, "anchor_revisions", ()) or ())
                if use_explicit_skel_clock
                else {}
            )
            for oid in ids:
                obs_ts = int(obs_lookup[oid]["timestamp_ns"])
                sid = obs_lookup[oid]["submap_id"]
                history = self.graph._submap_pose_history.get(sid, {})
                if use_explicit_skel_clock:
                    assert target_skel_ts is not None
                    # 骨架发布时刻必须已观测到全部来源锚，且仅消费边自身显式绑定并在子图历史真实可见的锚修订
                    if obs_ts > target_skel_ts:
                        return None
                    if oid not in edge_anch_revs:
                        return None
                    bound_rev = int(edge_anch_revs[oid])
                    if explicit_skel_rev is not None and bound_rev > explicit_skel_rev:
                        return None
                    if bound_rev in history:
                        pub_ns = int(history[bound_rev][0])
                    elif ledger_pose_map and bound_rev in ledger_pose_map.get(sid, {}):
                        pub_ns = int(ledger_pose_map[sid][bound_rev])
                    else:
                        return None
                    if pub_ns > target_skel_ts:
                        return None
                    rev = max(rev, bound_rev)
                    ns = max(ns, pub_ns, obs_ts)
                else:
                    # 缺失 resolved_revisions 的旧档沿用未解析锚原始下界（默认全局 pose_revision），防止旧归档在低修订重放中被误判为有效
                    fallback_unmapped = (
                        int(
                            hybrid_store.legacy_revision_floor
                            if getattr(hybrid_store, "legacy_revision_floor", None) is not None
                            else hybrid_store.pose_revision
                        )
                        if getattr(hybrid_store, "legacy_missing_revisions", False)
                        else record_revision
                    )
                    dep = hybrid_store.resolved_revisions.get(oid, fallback_unmapped)
                    rev = max(rev, dep)
                    if dep in history:
                        ns = max(ns, int(history[dep][0]))
                    elif not apply_query_filter and ledger_pose_map and dep in ledger_pose_map.get(sid, {}):
                        ns = max(ns, int(ledger_pose_map[sid][dep]))
                    elif dep or oid in hybrid_store.resolved_revisions:
                        return None
            if use_explicit_skel_clock:
                assert target_skel_ts is not None
                ns = max(ns, target_skel_ts)
                if explicit_skel_rev is not None:
                    rev = max(rev, explicit_skel_rev)
            if apply_query_filter and (
                (as_of_ns is not None and ns > as_of_ns)
                or (pose_revision is not None and rev > pose_revision)
            ):
                return None
            return ns, rev

        geometries: dict[str, tuple[str, int, int]] = {}
        geometries_unfiltered: dict[str, tuple[str, int, int]] = {}
        for obj in [*hybrid_store.planar_patches, *hybrid_store.objects]:
            plane = hasattr(obj, "plane_id")
            raw_id = obj.plane_id if plane else obj.object_id
            nid = f"inst:{raw_id}"
            if plane or raw_id.startswith("geom_") or nid in self._ledger_instance_nids:
                nid = f"geom:{raw_id}"
            bound_raw = evidence(
                obj,
                obj.source_observation_ids if plane else obj.observation_ids,
                apply_query_filter=False,
            )
            if bound_raw is not None:
                geometries_unfiltered[raw_id] = (nid, int(bound_raw[0]), int(bound_raw[1]))
            bound = evidence(obj, obj.source_observation_ids if plane else obj.observation_ids)
            if bound is None:
                continue
            ts, rev = bound
            geometries[raw_id] = (nid, ts, rev)
            if skeleton_only:
                # 仅发布拓扑骨架变更时不改写既有几何节点与体素索引，防止覆写近期已提交的局部修正
                continue
            anchor = obj.anchor_observation_id
            transform = self._obs_T_submap[anchor]
            center = _transform_point(transform, obj.center_anchor_xyz)
            label = obj.plane_kind if plane else obj.semantic_label or obj.geometric_category
            if plane:
                extent = np.ptp(obj.vertices_anchor, axis=0)
                rotation = transform[:3, :3]
            else:
                extent = obj.obb_extent_lwh_m
                anchor_pose = hybrid_store.anchor_poses_world.get(anchor)
                if anchor_pose is None:
                    c, sn = math.cos(obj.obb_yaw_anchor_rad), math.sin(obj.obb_yaw_anchor_rad)
                    axes = np.array(((c, -sn, 0), (sn, c, 0), (0, 0, 1)))
                else:
                    # B3 拟合水平 OBB 并将长轴方向存放在相机锚点坐标系下；跨坐标系转换时需保留倾斜分量。
                    axis = np.asarray(obj.obb_dir_anchor)
                    up = anchor_pose[2, :3]
                    side = np.cross(up, axis)
                    side /= np.linalg.norm(side)
                    axes = np.column_stack((axis, side, np.cross(axis, side)))
                rotation = transform[:3, :3] @ axes
            self.graph.upsert_node(GraphNode(
                nid, "structure" if plane else "instance", label, obj.submap_id, anchor,
                created_ns=ts, pose_revision=rev, p_submap=center, extent_xyz=tuple(extent)))
            self.voxel_index.upsert_entity(entity_id=nid, submap_id=obj.submap_id,
                p_submap=center, learned_ns=ts, pose_revision=rev,
                extent_xyz=extent, rotation_submap_obb=rotation)
            self.tree.add_node(node_id=nid, level="leaf", label=label, created_ns=ts,
                required_revision=rev, parent_ids=(self._obs_seg_id[anchor],),
                submap_id=obj.submap_id, observation_id=anchor)

        # 非拓扑几何骨架边（如 anchored_to / supports）按几何自身时钟/修订与查询解耦维护
        if not skeleton_only:
            self._sync_geometric_skeleton_edges(
                hybrid_store=hybrid_store,
                evidence=evidence,
                resolve_obs_rec=_resolve_obs_rec,
                geometries=geometries_unfiltered,
                as_of_ns=as_of_ns,
                pose_revision=pose_revision,
                published_ns=published_ns,
            )

        # 显式拓扑骨架快照若自身时间或修订超出本次查询前缀，跳过拓扑写入，绝不用查询上界篡改快照真实发布修订
        if skeleton_published_ns is not None:
            explicit_snap_ts = int(skeleton_published_ns)
            explicit_snap_rev: int | None = (
                int(skeleton_pose_revision) if skeleton_pose_revision is not None else None
            )
            if (as_of_ns is not None and explicit_snap_ts > int(as_of_ns)) or (
                explicit_snap_rev is not None
                and pose_revision is not None
                and explicit_snap_rev > int(pose_revision)
            ):
                return set()
            topo_edges_in_store = [
                e
                for e in hybrid_store.skeleton_edges
                if getattr(e, "relation", None) in ("doorway_pass", "stair_link")
            ]
            if explicit_snap_rev is None and not topo_edges_in_store:
                if pose_revision is not None and int(hybrid_store.pose_revision) > int(pose_revision):
                    return set()

            # 先在查询过滤前确定每条边的固有发布 (e_ts, e_rev)，再按 (as_of_ns, pose_revision) 过滤
            desired_topo: dict[str, tuple[Any, set[str], tuple[Any, ...], int, int]] = {}
            unfiltered_revs: list[int] = []
            for edge in topo_edges_in_store:
                anchor = edge.anchor_observation_id
                end = edge.end_anchor_observation_id or anchor
                source_ids = set(edge.source_observation_ids) | {anchor, end}
                bound_raw = evidence(edge, source_ids, apply_query_filter=False)
                if bound_raw is None:
                    continue
                e_ts, e_rev = int(bound_raw[0]), int(bound_raw[1])
                unfiltered_revs.append(e_rev)
                if (as_of_ns is not None and e_ts > int(as_of_ns)) or (
                    pose_revision is not None and e_rev > int(pose_revision)
                ):
                    continue
                sig = skeleton_edge_version_sig(edge)
                desired_topo[str(edge.edge_id)] = (edge, source_ids, sig, e_ts, e_rev)

            vu_map = {str(k): int(v) for k, v in (skeleton_valid_until_ns or {}).items()}
            for edge_key, (edge, source_ids, sig, _e_ts, e_rev) in desired_topo.items():
                self._topo_explicit_events.setdefault(edge_key, {})[
                    (explicit_snap_ts, int(e_rev))
                ] = (edge, source_ids, sig, vu_map.get(edge_key))

            snap_abs_rev = (
                int(explicit_snap_rev)
                if explicit_snap_rev is not None
                else max([int(hybrid_store.pose_revision), *unfiltered_revs])
            )
            snap_key_exp = (explicit_snap_ts, snap_abs_rev)
            new_owned = {
                (ek, (explicit_snap_ts, int(ev[4])))
                for ek, ev in desired_topo.items()
            }
            if explicit_snap_rev is not None or pose_revision is None or snap_abs_rev <= int(pose_revision):
                member_keys = (
                    frozenset(desired_topo.keys())
                    if explicit_snap_rev is not None
                    else frozenset(str(e.edge_id) for e in topo_edges_in_store)
                )
                self._topo_explicit_snaps[snap_key_exp] = (member_keys, vu_map)
                prev_owned = self._topo_explicit_snap_owners.get(snap_key_exp, set())
                for removed_ek, removed_ev_key in prev_owned - new_owned:
                    still_owned = any(
                        (removed_ek, removed_ev_key) in owned
                        for other_sk, owned in self._topo_explicit_snap_owners.items()
                        if other_sk != snap_key_exp
                    )
                    if not still_owned:
                        self._topo_explicit_events.get(removed_ek, {}).pop(removed_ev_key, None)
                self._topo_explicit_snap_owners[snap_key_exp] = new_owned
            elif new_owned:
                # 窄查询遇到未来显式快照时不写入缺失集合，但仍登记事件归属以便后续同键全量替换精确清理
                self._topo_explicit_snap_owners.setdefault(snap_key_exp, set()).update(new_owned)

            affected_keys = sorted(
                self._topo_explicit_events.keys()
                | self._topo_ordinary_events.keys()
                | self._compiled_skel_graph_eids.keys()
                | self._compiled_skel_tree_links.keys()
                | self._active_skeleton_attachments.keys()
            )
            for edge_key in affected_keys:
                self._recompile_skeleton_edge_from_snapshots(
                    edge_key=edge_key,
                    obs_by_id=obs_by_id,
                )
            return set(affected_keys)

        # 普通 sync_from_sources 路径：按实际发布键记录完整成员集与正事件，合并后再统一去重与按前缀产生撤销
        topo_edges_ord = [
            e
            for e in hybrid_store.skeleton_edges
            if getattr(e, "relation", None) in ("doorway_pass", "stair_link")
        ]
        desired_topo_ord: dict[str, tuple[Any, set[str], tuple[Any, ...], int, int]] = {}
        unfiltered_ord_ts: list[int] = []
        unfiltered_ord_revs: list[int] = []
        for edge in topo_edges_ord:
            anchor = edge.anchor_observation_id
            end = edge.end_anchor_observation_id or anchor
            source_ids = set(edge.source_observation_ids) | {anchor, end}
            bound_raw = evidence(edge, source_ids, apply_query_filter=False)
            if bound_raw is None:
                continue
            ts, rev = int(bound_raw[0]), int(bound_raw[1])
            unfiltered_ord_ts.append(ts)
            unfiltered_ord_revs.append(rev)
            if (as_of_ns is not None and ts > int(as_of_ns)) or (
                pose_revision is not None and rev > int(pose_revision)
            ):
                continue
            sig = skeleton_edge_version_sig(edge)
            desired_topo_ord[str(edge.edge_id)] = (edge, source_ids, sig, ts, rev)

        if published_ns is not None:
            ord_pub_ts = int(published_ns)
        elif hybrid_store.published_ns is not None:
            ord_pub_ts = int(hybrid_store.published_ns)
        elif as_of_ns is not None:
            ord_pub_ts = int(as_of_ns)
        else:
            ord_pub_ts = max(
                [
                    0,
                    *unfiltered_ord_ts,
                    *(int(o["timestamp_ns"]) for o in obs_by_id.values()),
                ]
            )
        store_ord_rev = max([int(hybrid_store.pose_revision), *unfiltered_ord_revs])
        if store_ord_rev > 0:
            # 普通快照修订号必须由混合库与未过滤边自身决定，绝不因窄查询 pose_revision 而被降级伪造
            ord_pub_rev = store_ord_rev
        elif pose_revision is not None:
            ord_pub_rev = int(pose_revision)
        else:
            ord_pub_rev = max(0, int(self._last_pose_revision))
        ord_snap_key = (ord_pub_ts, ord_pub_rev)
        has_prior_topo_history = bool(
            self._topo_explicit_events
            or self._topo_explicit_snaps
            or self._topo_ordinary_events
            or self._topo_ordinary_snaps
            or self._active_skeleton_attachments
        )
        new_ord_owned: set[tuple[str, tuple[int, int]]] = set()
        for edge_key, (edge, source_ids, sig, ts, rev) in desired_topo_ord.items():
            edge_until_ns = (
                int(skeleton_valid_until_ns[edge_key])
                if skeleton_valid_until_ns and edge_key in skeleton_valid_until_ns
                else None
            )
            ev_key = (int(ts), int(rev))
            self._topo_ordinary_events.setdefault(edge_key, {})[ev_key] = (
                edge,
                source_ids,
                sig,
                edge_until_ns,
            )
            new_ord_owned.add((edge_key, ev_key))

        # 当历史尚无任何拓扑骨架边且本次普通库亦无拓扑边时，不写入空快照；若快照本身超越查询前缀，仍按真实发布键暂存完整快照以待宽前缀读取，但保证窄前缀不伪造撤销
        all_ord_keys = frozenset(str(e.edge_id) for e in topo_edges_ord)
        snap_ord_visible = (as_of_ns is None or ord_pub_ts <= int(as_of_ns)) and (
            pose_revision is None or ord_pub_rev <= int(pose_revision)
        )
        if topo_edges_ord or has_prior_topo_history:
            self._topo_ordinary_snaps[ord_snap_key] = all_ord_keys
            prev_ord_owned = self._topo_ordinary_snap_owners.get(ord_snap_key, set())
            kept_wide_owned: set[tuple[str, tuple[int, int]]] = set()
            for removed_ek, removed_ev_key in prev_ord_owned - new_ord_owned:
                in_query_prefix = (as_of_ns is None or removed_ev_key[0] <= int(as_of_ns)) and (
                    pose_revision is None or removed_ev_key[1] <= int(pose_revision)
                )
                if not snap_ord_visible and removed_ek in all_ord_keys and not in_query_prefix:
                    kept_wide_owned.add((removed_ek, removed_ev_key))
                    continue
                still_owned = any(
                    (removed_ek, removed_ev_key) in owned
                    for other_sk, owned in self._topo_ordinary_snap_owners.items()
                    if other_sk != ord_snap_key
                )
                if not still_owned:
                    self._topo_ordinary_events.get(removed_ek, {}).pop(removed_ev_key, None)
            self._topo_ordinary_snap_owners[ord_snap_key] = kept_wide_owned | new_ord_owned
        elif new_ord_owned:
            self._topo_ordinary_snap_owners.setdefault(ord_snap_key, set()).update(new_ord_owned)

        affected_ord = sorted(
            self._topo_explicit_events.keys()
            | self._topo_ordinary_events.keys()
            | self._compiled_skel_graph_eids.keys()
            | self._compiled_skel_tree_links.keys()
            | self._active_skeleton_attachments.keys()
        )
        later_ord_snaps = any(
            k > ord_snap_key for k in self._topo_ordinary_snaps
        )
        has_any_explicit = bool(self._topo_explicit_events or self._topo_explicit_snaps)
        recompiled_ord: set[str] = set()
        for edge_key in affected_ord:
            existing_att = self._active_skeleton_attachments.get(edge_key)
            cur_item = desired_topo_ord.get(edge_key)
            cur_ext_vu = (
                int(skeleton_valid_until_ns[edge_key])
                if skeleton_valid_until_ns and edge_key in skeleton_valid_until_ns
                else None
            )
            later_ord_events = False
            if cur_item is not None:
                cur_ev_key = (int(cur_item[3]), int(cur_item[4]))
                later_ord_events = any(
                    ev_k > cur_ev_key for ev_k in self._topo_ordinary_events.get(edge_key, ())
                )
            if (
                not has_any_explicit
                and not later_ord_snaps
                and not later_ord_events
                and cur_item is not None
                and existing_att is not None
                and existing_att[0] == cur_item[2]
                and int(cur_item[4]) >= int(existing_att[4])
                and cur_ext_vu == self._active_skeleton_ext_vu.get(edge_key)
            ):
                edge, source_ids, _sig, _ts, _rev = cur_item
                _old_sig, _old_g_eids, cur_tree_links, edge_ts, edge_rev, _old_submaps = existing_att
                anchor = edge.anchor_observation_id
                end = edge.end_anchor_observation_id or anchor
                kind = "room" if edge.relation == "doorway_pass" else "floor"
                ep_rids: list[str] = []
                for name, oid in ((edge.parent_id, anchor), (edge.child_id, end)):
                    obs_rec = obs_by_id.get(oid) or self._obs_by_id[oid]
                    ep_submap_id = obs_rec["submap_id"]
                    meta = obs_rec.get("metadata") or {}
                    _, room_id = self._region_ids(meta, ep_submap_id, str(name))
                    rid = room_id if kind == "room" else (
                        str(name) if str(name).startswith("floor:") else f"floor:{name}"
                    )
                    ep_rids.append(rid)
                edge_until_ns = (
                    int(skeleton_valid_until_ns[edge_key])
                    if skeleton_valid_until_ns and edge_key in skeleton_valid_until_ns
                    else None
                )
                self._reconcile_skeleton_secondary_instances(
                    edge_id=str(edge.edge_id),
                    source_ids=source_ids,
                    endpoints=ep_rids,
                    write_ts=edge_ts,
                    write_rev=edge_rev,
                    tree_links=cur_tree_links,
                    max_instance_learned_ns=edge_until_ns,
                    revision_ordered=False,
                )
                # 仅就地协调当前态的边不加入 recompiled_ord，确保外层 instances_changed 时仍重算历史快照实例链接
                continue
            self._recompile_skeleton_edge_from_snapshots(
                edge_key=edge_key,
                obs_by_id=obs_by_id,
            )
            recompiled_ord.add(edge_key)
        return recompiled_ord

    def _sync_geometric_skeleton_edges(
        self,
        *,
        hybrid_store: HybridSceneStore,
        evidence: Any,
        resolve_obs_rec: Any,
        geometries: dict[str, tuple[str, int, int]],
        as_of_ns: int | None,
        pose_revision: int | None,
        published_ns: int | None,
    ) -> None:
        """按非拓扑几何骨架边自身的发布时钟/修订与查询解耦维护图边，防止窄查询或换锚乱序抹除最新正/反边。"""
        geom_edges_in_store = [
            e
            for e in hybrid_store.skeleton_edges
            if getattr(e, "relation", "") not in ("doorway_pass", "stair_link")
        ]
        pre_bounds: list[tuple[Any, int, int]] = []
        for edge in geom_edges_in_store:
            anchor = edge.anchor_observation_id
            end = edge.end_anchor_observation_id or anchor
            source_ids = set(edge.source_observation_ids) | {anchor, end}
            bound = evidence(edge, source_ids, apply_query_filter=False)
            if bound is not None:
                pre_bounds.append((edge, int(bound[0]), int(bound[1])))

        if published_ns is not None:
            base_g_ts = int(published_ns)
        elif hybrid_store.published_ns is not None:
            base_g_ts = int(hybrid_store.published_ns)
        elif as_of_ns is not None:
            base_g_ts = int(as_of_ns)
        else:
            base_g_ts = max((b_ts for _e, b_ts, _b_rev in pre_bounds), default=0)

        base_g_rev = max(
            [int(hybrid_store.pose_revision), *(b_rev for _e, _b_ts, b_rev in pre_bounds)]
        )
        # 非 anchored_to 几何边查找账本实例端点时，受限于该次发布上限与当前查询上限，严禁读取未来态时间戳
        ep_ceil_ts = base_g_ts if as_of_ns is None else min(base_g_ts, int(as_of_ns))
        ep_ceil_rev = base_g_rev if pose_revision is None else min(base_g_rev, int(pose_revision))

        all_geom_edges: dict[str, tuple[Any, str, str, tuple[Any, ...], int, int]] = {}
        for edge, write_ts, write_rev in pre_bounds:
            relation = getattr(edge, "relation", "")
            child = geometries.get(edge.child_id)
            parent = geometries.get(edge.parent_id)
            if relation != "anchored_to":
                ep_resolved: dict[str, tuple[str, int, int]] = {}
                for raw_id in (edge.parent_id, edge.child_id):
                    if raw_id in geometries:
                        ep_resolved[raw_id] = geometries[raw_id]
                        continue
                    nid = f"inst:{raw_id}"
                    if nid in self._ledger_instance_nids:
                        snap = self.graph._nodes.get(nid)
                        snap = (
                            snap.resolve_snapshot(as_of_ns=ep_ceil_ts, pose_revision=ep_ceil_rev)
                            if snap is not None
                            else None
                        )
                        if snap is not None:
                            ep_resolved[raw_id] = (nid, int(snap.ts_ns), int(snap.pose_revision))
                parent = ep_resolved.get(edge.parent_id)
                child = ep_resolved.get(edge.child_id)
            if relation == "anchored_to":
                obs_parent = resolve_obs_rec(edge.parent_id)
                if obs_parent is not None:
                    parent = (f"obs:{edge.parent_id}", int(obs_parent["timestamp_ns"]), 0)
            if parent is None or child is None:
                continue
            src_nid, dst_nid = parent[0], child[0]
            write_ts = max(write_ts, int(parent[1]), int(child[1]))
            write_rev = max(write_rev, int(parent[2]), int(child[2]))
            sig = skeleton_edge_version_sig(edge)
            all_geom_edges[str(edge.edge_id)] = (edge, src_nid, dst_nid, sig, write_ts, write_rev)

        if published_ns is not None:
            g_ts = int(published_ns)
        elif hybrid_store.published_ns is not None:
            g_ts = int(hybrid_store.published_ns)
        elif as_of_ns is not None:
            g_ts = int(as_of_ns)
        else:
            g_ts = max((v[4] for v in all_geom_edges.values()), default=0)

        g_rev = max(
            [int(hybrid_store.pose_revision), *(int(v[5]) for v in all_geom_edges.values())]
        )

        # 仅当该几何快照自身属于本次 (as_of_ns, pose_revision) 前缀时才写入全量快照集合，防止窄查询覆写未来宽快照
        snap_in_prefix = (as_of_ns is None or g_ts <= int(as_of_ns)) and (
            pose_revision is None or g_rev <= int(pose_revision)
        )
        desired_geom = {
            ek: item
            for ek, item in all_geom_edges.items()
            if (as_of_ns is None or item[4] <= int(as_of_ns))
            and (pose_revision is None or item[5] <= int(pose_revision))
        }
        raw_geom_keys = frozenset(str(e.edge_id) for e in geom_edges_in_store)
        snap_key = (g_ts, g_rev)

        new_geom_owned: set[tuple[str, tuple[int, int]]] = set()
        for ek, item in desired_geom.items():
            ev_key = (int(item[4]), int(item[5]))
            self._geom_positive_events.setdefault(ek, {})[ev_key] = item
            new_geom_owned.add((ek, ev_key))

        evicted_geom_eks: set[str] = set()
        prev_raw_at_snap = self._geom_full_snaps.get(snap_key)
        force_recompile_geom_eks: set[str] = set()
        if snap_in_prefix:
            self._geom_full_snaps[snap_key] = raw_geom_keys
            if prev_raw_at_snap is not None:
                # 若同一快照键此前缺少某些边而本次重新补回，强制重编以清除历史同键 None 撤销
                force_recompile_geom_eks.update(
                    ek for ek in raw_geom_keys if ek not in prev_raw_at_snap
                )
            prev_geom_owned = self._geom_snap_owners.get(snap_key, set())
            for removed_ek, removed_ev_key in prev_geom_owned - new_geom_owned:
                still_owned = any(
                    (removed_ek, removed_ev_key) in owned
                    for other_sk, owned in self._geom_snap_owners.items()
                    if other_sk != snap_key
                )
                if not still_owned:
                    if self._geom_positive_events.get(removed_ek, {}).pop(removed_ev_key, None) is not None:
                        evicted_geom_eks.add(removed_ek)
            self._geom_snap_owners[snap_key] = new_geom_owned
        else:
            prev_geom_owned = self._geom_snap_owners.get(snap_key, set())
            kept_geom_owned: set[tuple[str, tuple[int, int]]] = set()
            for removed_ek, removed_ev_key in prev_geom_owned - new_geom_owned:
                in_query_prefix = (as_of_ns is None or removed_ev_key[0] <= int(as_of_ns)) and (
                    pose_revision is None or removed_ev_key[1] <= int(pose_revision)
                )
                if removed_ek in raw_geom_keys and not in_query_prefix:
                    kept_geom_owned.add((removed_ek, removed_ev_key))
                    continue
                still_owned = any(
                    (removed_ek, removed_ev_key) in owned
                    for other_sk, owned in self._geom_snap_owners.items()
                    if other_sk != snap_key
                )
                if not still_owned:
                    if self._geom_positive_events.get(removed_ek, {}).pop(removed_ev_key, None) is not None:
                        evicted_geom_eks.add(removed_ek)
            updated_geom_owned = kept_geom_owned | new_geom_owned
            if updated_geom_owned:
                self._geom_snap_owners[snap_key] = updated_geom_owned
            else:
                self._geom_snap_owners.pop(snap_key, None)

        later_snaps_exist = any(
            k > snap_key for k in self._geom_full_snaps
        )
        later_events_exist = any(
            ev_k > snap_key
            for by_ek in self._geom_positive_events.values()
            for ev_k in by_ek
        )

        if not snap_in_prefix:
            # 窄查询遇到未来混合库时：重编失主边，并发射/重编落在查询前缀内的几何正事件，绝不写入缺失或删除快照
            for ek in sorted(evicted_geom_eks - set(desired_geom.keys())):
                self._recompile_geometric_skeleton_edge(ek)
            for ek, (edge, src_nid, dst_nid, sig, write_ts, write_rev) in desired_geom.items():
                has_later_for_ek = any(
                    sk > (write_ts, write_rev)
                    for sk in self._geom_full_snaps
                ) or any(
                    ev_k > (write_ts, write_rev)
                    for ev_k in self._geom_positive_events.get(ek, {})
                )
                if has_later_for_ek or ek in evicted_geom_eks:
                    self._recompile_geometric_skeleton_edge(ek)
                    continue
                prev = self._active_geom_edges.get(ek)
                if (
                    prev is not None
                    and prev[0] == sig
                    and prev[1] == src_nid
                    and prev[2] == dst_nid
                    and int(prev[3]) == int(write_ts)
                    and int(prev[4]) == int(write_rev)
                ):
                    continue
                skel_eid = f"topo_skel:{ek}"
                self.graph.add_edge(
                    GraphEdge(
                        skel_eid,
                        src_nid,
                        dst_nid,
                        EDGE_TOPO_ADJACENCY,
                        0.85,
                        learned_ns=write_ts,
                        pose_revision=write_rev,
                        metadata={"relation": edge.relation},
                        distance_gated=True,
                    ),
                    bidirectional=True,
                    revision_ordered=False,
                )
                self._compiled_geom_eids.setdefault(ek, set()).add(skel_eid)
                self._active_geom_edges[ek] = (sig, src_nid, dst_nid, write_ts, write_rev)
            return

        if not later_snaps_exist and not later_events_exist:
            # 失主边与此前在同快照键缺席/已关闭的历史正事件边一律全量重编，清除残余历史与撤销后同步更新正反边、邻接及活动缓存
            known_geom_eks = (
                self._compiled_geom_eids.keys()
                | self._active_geom_edges.keys()
                | self._geom_positive_events.keys()
            )
            need_recompile_fast = set(evicted_geom_eks) | (force_recompile_geom_eks & known_geom_eks)
            for old_ek in known_geom_eks - raw_geom_keys:
                if old_ek not in self._active_geom_edges:
                    need_recompile_fast.add(old_ek)
            for ek in desired_geom:
                item = desired_geom[ek]
                write_ts, write_rev = int(item[4]), int(item[5])
                has_later_for_ek = any(
                    sk > (write_ts, write_rev) for sk in self._geom_full_snaps
                ) or any(
                    ev_k > (write_ts, write_rev)
                    for ev_k in self._geom_positive_events.get(ek, {})
                )
                if has_later_for_ek or (ek in known_geom_eks and ek not in self._active_geom_edges):
                    need_recompile_fast.add(ek)
            for ek in sorted(need_recompile_fast):
                self._recompile_geometric_skeleton_edge(ek)
            for old_ek in list(self._active_geom_edges.keys()):
                if old_ek in need_recompile_fast or old_ek in desired_geom or old_ek in raw_geom_keys:
                    continue
                _osig, _osrc, _odst, o_ts, o_rev = self._active_geom_edges[old_ek]
                if (g_ts, g_rev) < (o_ts, o_rev):
                    continue
                self.graph.revoke_edge_at(f"topo_skel:{old_ek}", (g_ts, g_rev))
                self._active_geom_edges.pop(old_ek, None)

            for ek, (edge, src_nid, dst_nid, sig, write_ts, write_rev) in desired_geom.items():
                if ek in need_recompile_fast:
                    continue
                prev = self._active_geom_edges.get(ek)
                if (
                    prev is not None
                    and prev[0] == sig
                    and prev[1] == src_nid
                    and prev[2] == dst_nid
                    and int(prev[3]) == int(write_ts)
                    and int(prev[4]) == int(write_rev)
                ):
                    continue
                skel_eid = f"topo_skel:{ek}"
                self.graph.add_edge(
                    GraphEdge(
                        skel_eid,
                        src_nid,
                        dst_nid,
                        EDGE_TOPO_ADJACENCY,
                        0.85,
                        learned_ns=write_ts,
                        pose_revision=write_rev,
                        metadata={"relation": edge.relation},
                        distance_gated=True,
                    ),
                    bidirectional=True,
                    revision_ordered=False,
                )
                self._compiled_geom_eids.setdefault(ek, set()).add(skel_eid)
                self._active_geom_edges[ek] = (sig, src_nid, dst_nid, write_ts, write_rev)
            return

        # 检测到乱序几何快照到达：从全量快照表与正事件表联合重编全部受影响几何边
        affected_geom = sorted(
            self._compiled_geom_eids.keys()
            | self._active_geom_edges.keys()
            | self._geom_positive_events.keys()
            | evicted_geom_eks
        )
        for ek in affected_geom:
            self._recompile_geometric_skeleton_edge(ek)

    def _recompile_geometric_skeleton_edge(self, ek: str) -> None:
        """从非拓扑几何正事件表与全量快照表联合按普通图边 ``(ts_ns, pose_revision)`` 重编单条几何骨架边及反向边。"""
        for geid in self._compiled_geom_eids.pop(ek, ()):
            self.graph.remove_edge(geid)
        self._active_geom_edges.pop(ek, None)

        merged: dict[tuple[int, int], tuple[Any, str, str, tuple[Any, ...], int, int] | None] = {}
        for sk, raw_keys in self._geom_full_snaps.items():
            if ek not in raw_keys:
                merged[sk] = None
        for ev_k, item in self._geom_positive_events.get(ek, {}).items():
            merged[ev_k] = item
        if not merged:
            return

        timeline = sorted(merged.keys())
        emitted: dict[int, tuple[tuple[Any, ...], str, str, int, int]] = {}
        absent_at: set[int] = set()
        for idx, sk in enumerate(timeline):
            item = merged[sk]
            if item is None:
                absent_at.add(idx)
                continue
            edge, src_nid, dst_nid, sig, write_ts, write_rev = item
            # 保留每个改变可见前缀的正事件，避免跨高修订换端点后的同修订回归事件被旧去重跳过
            skel_eid = f"topo_skel:{ek}"
            self.graph.add_edge(
                GraphEdge(
                    skel_eid,
                    src_nid,
                    dst_nid,
                    EDGE_TOPO_ADJACENCY,
                    0.85,
                    learned_ns=write_ts,
                    pose_revision=write_rev,
                    metadata={"relation": edge.relation},
                    distance_gated=True,
                ),
                bidirectional=True,
                revision_ordered=False,
            )
            self._compiled_geom_eids.setdefault(ek, set()).add(skel_eid)
            emitted[idx] = (sig, src_nid, dst_nid, write_ts, write_rev)

        if emitted:
            first_emit_idx = min(emitted.keys())
            skel_eid = f"topo_skel:{ek}"
            for j in sorted(absent_at):
                if j <= first_emit_idx:
                    continue
                c_ts, c_rev = timeline[j]
                self.graph.revoke_edge_at(skel_eid, (c_ts, c_rev))

            last_emit_idx = max(emitted.keys())
            has_later_absence = any(j > last_emit_idx for j in absent_at)
            if not has_later_absence:
                self._active_geom_edges[ek] = emitted[last_emit_idx]

    def _rebuild_region_graph_node(self, rid: str) -> None:
        """确定性重建区域图节点快照，保留非骨架来源及剩余有效骨架边的贡献。"""
        snaps: list[NodeStateSnapshot] = list(self._base_region_snaps.get(rid, ()))
        for by_rid in self._skel_region_contribs.values():
            snaps.extend(by_rid.get(rid, ()))
        deduped: list[NodeStateSnapshot] = []
        seen: dict[tuple[int, int, str], int] = {}
        for snap in snaps:
            k = (int(snap.ts_ns), int(snap.pose_revision), str(snap.observation_id))
            if k in seen:
                deduped[seen[k]] = snap
            else:
                seen[k] = len(deduped)
                deduped.append(snap)
        deduped.sort(key=lambda s: (int(s.ts_ns), int(s.pose_revision)))
        if not deduped:
            if not self.graph._adj.get(rid):
                self.graph._nodes.pop(rid, None)
                self.graph._adj.pop(rid, None)
            elif rid in self.graph._nodes:
                self.graph._nodes[rid].snapshots = []
            return
        node = self.graph._nodes.get(rid)
        if node is None:
            latest = deduped[-1]
            self.graph._nodes[rid] = GraphNode(
                rid,
                "region",
                latest.label,
                latest.submap_id,
                latest.observation_id,
                created_ns=min(int(s.ts_ns) for s in deduped),
                pose_revision=deduped[0].pose_revision,
                snapshots=deduped,
            )
            self.graph._adj.setdefault(rid, [])
            return
        node.snapshots = deduped
        node.created_ns = min(int(s.ts_ns) for s in deduped)
        latest = deduped[-1]
        node.label = latest.label
        node.submap_id = latest.submap_id
        node.observation_id = latest.observation_id

    def _clear_compiled_skeleton_edge(self, edge_key: str) -> None:
        """清除指定骨架边此前写入的图边、骨架区域贡献、树父链接与实例二级挂载（保留共享区域节点与另一来源历史）。"""
        for geid in self._compiled_skel_graph_eids.pop(edge_key, ()):
            self.graph.remove_edge(geid)
        for rid, tree_src in self._skel_tree_text_sources.pop(edge_key, ()):
            th = self.tree._text_history.get(rid)
            if th is not None:
                th.pop(tree_src, None)
        touched_rids = list(self._skel_region_contribs.pop(edge_key, {}).keys())
        for rid in touched_rids:
            self._rebuild_region_graph_node(rid)
        for parent_rid, child_nid, link_source_id in self._compiled_skel_tree_links.pop(edge_key, ()):
            by_src = self.tree._links.get((parent_rid, child_nid))
            if by_src is not None:
                by_src.pop(link_source_id, None)
                self.tree._revision_ordered_links.discard((parent_rid, child_nid, link_source_id))
                if not by_src:
                    self.tree._links.pop((parent_rid, child_nid), None)
                    self.tree._edge_created_ns.pop((parent_rid, child_nid), None)
                    c_node = self.tree._nodes.get(child_nid)
                    p_node = self.tree._nodes.get(parent_rid)
                    if c_node is not None:
                        c_node.parent_ids.discard(parent_rid)
                    if p_node is not None:
                        p_node.child_ids.discard(child_nid)
            if "::" in link_source_id:
                raw_lid = link_source_id.split("::", 1)[1]
                rem = [
                    row
                    for row in self._inst_skeleton_links.get(raw_lid, ())
                    if row[:3] != (parent_rid, child_nid, link_source_id)
                ]
                if rem:
                    self._inst_skeleton_links[raw_lid] = rem
                else:
                    self._inst_skeleton_links.pop(raw_lid, None)

    def _emit_skeleton_edge_version(
        self,
        *,
        edge: Any,
        source_ids: set[str],
        sig: tuple[Any, ...],
        write_ts: int,
        write_rev: int,
        obs_by_id: Mapping[str, Any],
        max_instance_learned_ns: int | None,
        revision_ordered: bool,
        stop_emit_ns: int | None = None,
        emitted_link_keys: dict[tuple[str, str, str], list[tuple[int, int]]] | None = None,
        deferred_ext_closures: list[tuple[str, str, str, int, int]] | None = None,
    ) -> tuple[tuple[Any, ...], list[str], list[tuple[str, str, str]], int, int, tuple[str, ...]] | None:
        """向图与树写入单个拓扑骨架边版本（含区域节点证据、主边、双向网关及实例交集区间内的二级父链接）。"""
        edge_key = str(edge.edge_id)
        skel_eid = f"topo_skel:{edge_key}"
        anchor = edge.anchor_observation_id
        end = edge.end_anchor_observation_id or anchor
        relation = edge.relation
        topo_edge_meta = {"relation": relation, "geom_sig": sig[3:]}
        g_eids: list[str] = []
        tree_links: list[tuple[str, str, str]] = []
        kind = "room" if relation == "doorway_pass" else "floor"
        endpoints = []
        tree_src = f"skel:{edge_key}"
        for name, oid in ((edge.parent_id, anchor), (edge.child_id, end)):
            obs_rec = obs_by_id.get(oid) or self._obs_by_id[oid]
            ep_submap_id = obs_rec["submap_id"]
            meta = obs_rec.get("metadata") or {}
            _, room_id = self._region_ids(meta, ep_submap_id, str(name))
            rid = room_id if kind == "room" else (
                str(name) if str(name).startswith("floor:") else f"floor:{name}"
            )
            contrib_snap = NodeStateSnapshot(
                ts_ns=int(write_ts),
                pose_revision=int(write_rev),
                label=str(name),
                submap_id=ep_submap_id,
                observation_id=oid,
            )
            self._skel_region_contribs.setdefault(edge_key, {}).setdefault(rid, []).append(contrib_snap)
            self.graph.upsert_node(GraphNode(rid, "region", str(name), ep_submap_id,
                                             oid, created_ns=write_ts, pose_revision=write_rev))
            self.tree.add_node(node_id=rid, level=kind, label=str(name), created_ns=write_ts,
                               required_revision=write_rev, source_id=tree_src)
            self._skel_tree_text_sources.setdefault(edge_key, set()).add((rid, tree_src))
            endpoints.append(rid)
        for oid in sorted(source_ids):
            obs_nid = f"obs:{oid}"
            for rid in endpoints:
                self.tree.link_parent(
                    child_id=obs_nid,
                    parent_id=rid,
                    created_ns=write_ts,
                    required_revision=write_rev,
                    source_id=edge.edge_id,
                    weight=0.5,
                    revision_ordered=revision_ordered,
                )
                tree_links.append((rid, obs_nid, edge_key))
                gw_eid = f"gateway:{edge.edge_id}:{oid}:{rid}"
                self.graph.add_edge(
                    GraphEdge(
                        gw_eid, obs_nid, rid,
                        EDGE_TOPO_ADJACENCY, 0.5, learned_ns=write_ts, pose_revision=write_rev,
                        metadata=dict(topo_edge_meta),
                    ),
                    bidirectional=True,
                    revision_ordered=revision_ordered,
                )
                g_eids.append(gw_eid)
        self._reconcile_skeleton_secondary_instances(
            edge_id=edge_key,
            source_ids=source_ids,
            endpoints=endpoints,
            write_ts=write_ts,
            write_rev=write_rev,
            tree_links=tree_links,
            max_instance_learned_ns=max_instance_learned_ns,
            stop_emit_ns=stop_emit_ns,
            revision_ordered=revision_ordered,
            emitted_link_keys=emitted_link_keys,
            deferred_ext_closures=deferred_ext_closures,
        )
        src, dst = endpoints
        self.graph.add_edge(
            GraphEdge(
                skel_eid, src, dst, EDGE_TOPO_ADJACENCY, 0.85,
                learned_ns=write_ts, pose_revision=write_rev, metadata=dict(topo_edge_meta),
                distance_gated=False,
            ),
            bidirectional=True,
            revision_ordered=revision_ordered,
        )
        g_eids.append(skel_eid)
        edge_submaps = tuple(
            sorted(
                {
                    (obs_by_id.get(oid) or self._obs_by_id[oid])["submap_id"]
                    for oid in source_ids
                    if oid in obs_by_id or oid in self._obs_by_id
                }
            )
        )
        return (sig, g_eids, tree_links, write_ts, write_rev, edge_submaps)

    def _recompile_skeleton_edge_from_snapshots(
        self,
        *,
        edge_key: str,
        obs_by_id: Mapping[str, Any],
    ) -> None:
        """合并显式快照与普通同步事件，按对应排序规则确定性重编单条拓扑骨架边及其区域证据与实例挂载。"""
        self._clear_compiled_skeleton_edge(edge_key)
        self._skeleton_attachment_history.pop(edge_key, None)
        self._active_skeleton_attachments.pop(edge_key, None)
        self._active_skeleton_ext_vu.pop(edge_key, None)

        exp_pos = self._topo_explicit_events.get(edge_key, {})
        ord_ev = self._topo_ordinary_events.get(edge_key, {})
        has_explicit = bool(exp_pos or self._topo_explicit_snaps)

        # 合并同一骨架 ID 来自普通同步与显式快照的全部发布/撤销事件；同签名去重延后至合并后的第一遍中统一执行
        merged: dict[tuple[int, int], tuple[Any, set[str], tuple[Any, ...], int | None] | None] = {}
        for snap_key, present_keys in self._topo_ordinary_snaps.items():
            if edge_key not in present_keys:
                merged[snap_key] = None
        for k, val in ord_ev.items():
            merged[k] = val
        for snap_key, (present_keys, _vu_map) in self._topo_explicit_snaps.items():
            if edge_key not in present_keys and snap_key not in exp_pos:
                merged[snap_key] = None
        for k, val in exp_pos.items():
            merged[k] = val

        if not merged:
            return
        use_rev_ord = has_explicit
        timeline = sorted(
            merged.keys(),
            key=(lambda k: (k[1], k[0])) if use_rev_ord else (lambda k: (k[0], k[1])),
        )
        emitted_by_idx: dict[int, tuple[tuple[Any, ...], list[str], list[tuple[str, str, str]], int, int, tuple[str, ...]]] = {}
        compiled_geids: set[str] = set()
        compiled_tlinks: set[tuple[str, str, str]] = set()
        hist_entries: list[tuple[tuple[Any, ...] | None, list[str], list[tuple[str, str, str]], int, int, tuple[str, ...]]] = []
        last_in_group: dict[int, tuple[tuple[Any, ...] | None, int | None, int | None]] = {}
        ver_link_keys: dict[int, dict[tuple[str, str, str], list[tuple[int, int]]]] = {}
        ver_ext_closures: dict[int, list[tuple[str, str, str, int, int]]] = {}

        # 第一遍：按同修订/时序有效期与实例正区间交集写入正支持；同修订连续相同签名沿用最早凭证
        for idx, snap_key in enumerate(timeline):
            s_ts, s_rev = snap_key
            item = merged[snap_key]
            group_key = s_rev if use_rev_ord else -1
            if item is None:
                hist_entries.append((None, [], [], s_ts, s_rev, ()))
                last_in_group[group_key] = (None, None, None)
                continue
            edge, source_ids, sig, ext_vu = item
            next_same_ts: int | None = None
            for n_ts, n_rev in timeline[idx + 1:]:
                if (n_rev == s_rev) if use_rev_ord else (n_rev <= s_rev):
                    n_item = merged[(n_ts, n_rev)]
                    if n_item is None or n_item[2] != sig:
                        next_same_ts = n_ts
                        break
            # 外部/实例失效上限与骨架替换截止分开计算，避免高修订/跨版本切换把后续接管版本的共有楼层标旧覆盖
            eff_vu = ext_vu

            prev_att, prev_idx, prev_ext_vu = last_in_group.get(group_key, (None, None, None))
            # 仅当同组最新已发版本的实际修订不高于当前所需修订（s_rev >= prev_att[4]）且签名与到期一致时才复用；降修订必须补写低修订版本
            if (
                prev_att is not None
                and prev_att[0] == sig
                and prev_ext_vu == ext_vu
                and s_rev >= int(prev_att[4])
                and prev_idx is not None
            ):
                ep_rids: list[str] = []
                anchor = edge.anchor_observation_id
                end = edge.end_anchor_observation_id or anchor
                kind = "room" if edge.relation == "doorway_pass" else "floor"
                for name, oid in ((edge.parent_id, anchor), (edge.child_id, end)):
                    obs_rec = obs_by_id.get(oid) or self._obs_by_id[oid]
                    ep_submap_id = obs_rec["submap_id"]
                    meta = obs_rec.get("metadata") or {}
                    _, room_id = self._region_ids(meta, ep_submap_id, str(name))
                    rid = room_id if kind == "room" else (
                        str(name) if str(name).startswith("floor:") else f"floor:{name}"
                    )
                    ep_rids.append(rid)
                shared_vkeys = ver_link_keys.setdefault(prev_idx, {})
                shared_ext_closures = ver_ext_closures.setdefault(prev_idx, [])
                self._reconcile_skeleton_secondary_instances(
                    edge_id=str(edge.edge_id),
                    source_ids=source_ids,
                    endpoints=ep_rids,
                    write_ts=prev_att[3],
                    write_rev=prev_att[4],
                    tree_links=prev_att[2],
                    max_instance_learned_ns=eff_vu,
                    stop_emit_ns=next_same_ts,
                    revision_ordered=use_rev_ord,
                    emitted_link_keys=shared_vkeys,
                    deferred_ext_closures=shared_ext_closures,
                )
                ver_link_keys[idx] = shared_vkeys
                ver_ext_closures[idx] = shared_ext_closures
                compiled_tlinks.update(prev_att[2])
                emitted_by_idx[idx] = prev_att
                hist_entries.append(prev_att)
                continue

            cur_vkeys: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
            cur_ext_closures: list[tuple[str, str, str, int, int]] = []
            att = self._emit_skeleton_edge_version(
                edge=edge,
                source_ids=source_ids,
                sig=sig,
                write_ts=s_ts,
                write_rev=s_rev,
                obs_by_id=obs_by_id,
                max_instance_learned_ns=eff_vu,
                stop_emit_ns=next_same_ts,
                revision_ordered=use_rev_ord,
                emitted_link_keys=cur_vkeys,
                deferred_ext_closures=cur_ext_closures,
            )
            if att is None:
                hist_entries.append((None, [], [], s_ts, s_rev, ()))
                last_in_group[group_key] = (None, None, None)
                continue
            ver_link_keys[idx] = cur_vkeys
            ver_ext_closures[idx] = cur_ext_closures
            emitted_by_idx[idx] = att
            compiled_geids.update(att[1])
            compiled_tlinks.update(att[2])
            hist_entries.append(att)
            last_in_group[group_key] = (att, idx, ext_vu)

        # 第二遍：关闭在同修订后继或更高修订最早快照中被替换/删除的边、独有网关与树父链接
        for idx, att in emitted_by_idx.items():
            s_ts, s_rev = timeline[idx]
            sig, g_eids, tree_links, _w_ts, _w_rev, _submaps = att
            close_targets: list[tuple[int, int, set[str], set[tuple[str, str, str]]]] = []
            for j in range(idx + 1, len(timeline)):
                n_ts, n_rev = timeline[j]
                if use_rev_ord and n_rev != s_rev:
                    continue
                n_att = emitted_by_idx.get(j)
                if n_att is None or n_att[0] != sig:
                    close_targets.append(
                        (
                            n_ts,
                            n_rev,
                            set(n_att[1]) if n_att is not None else set(),
                            set(n_att[2]) if n_att is not None else set(),
                        )
                    )
                    if use_rev_ord or n_rev <= s_rev:
                        break
            if use_rev_ord:
                seen_higher_revs: set[int] = set()
                for j in range(idx + 1, len(timeline)):
                    n_ts, n_rev = timeline[j]
                    if n_rev <= s_rev or n_rev in seen_higher_revs:
                        continue
                    seen_higher_revs.add(n_rev)
                    n_att = emitted_by_idx.get(j)
                    close_targets.append(
                        (
                            n_ts,
                            n_rev,
                            set(n_att[1]) if n_att is not None else set(),
                            set(n_att[2]) if n_att is not None else set(),
                        )
                    )
            for close_ts, close_rev, keep_g, keep_t in close_targets:
                for geid in set(g_eids) - keep_g:
                    self.graph.revoke_edge_at(geid, (close_ts, close_rev))
                for parent_rid, child_nid, link_source_id in set(tree_links) - keep_t:
                    self.tree.mark_link_stale(
                        parent_id=parent_rid,
                        child_id=child_nid,
                        stale_since_ns=close_ts,
                        required_revision=close_rev,
                        source_id=link_source_id,
                    )
                    if not use_rev_ord or close_rev == s_rev:
                        # 仅对本骨架版本自身产生的晚到实例正支持键（且严格早于同/低修订后续恢复时刻）补充关闭凭证
                        triple_k = (parent_rid, child_nid, link_source_id)
                        reopen_ts = min(
                            (
                                timeline[k_idx][0]
                                for k_idx, k_att in emitted_by_idx.items()
                                if k_idx > idx
                                and (
                                    timeline[k_idx][1] == close_rev
                                    if use_rev_ord
                                    else timeline[k_idx][1] <= close_rev
                                )
                                and triple_k in k_att[2]
                            ),
                            default=None,
                        )
                        for pos_ts, pos_rev in ver_link_keys.get(idx, {}).get(triple_k, ()):
                            if (
                                (not use_rev_ord or pos_rev <= close_rev)
                                and pos_ts >= close_ts
                                and (reopen_ts is None or pos_ts < reopen_ts)
                            ):
                                self.tree.mark_link_stale(
                                    parent_id=parent_rid,
                                    child_id=child_nid,
                                    stale_since_ns=pos_ts,
                                    required_revision=max(close_rev, pos_rev),
                                    source_id=link_source_id,
                                )
            # 外部骨架到期仅在到期时刻尚未被接管版本承接该链接时才写入，避免旧版本到期抢关后续接管版本的共有楼层
            for parent_rid, child_nid, link_source_id, ext_end_ns, ext_rev in ver_ext_closures.get(idx, ()):
                triple_k = (parent_rid, child_nid, link_source_id)
                taken_over = any(
                    k_idx > idx
                    and timeline[k_idx][0] <= ext_end_ns
                    and (not use_rev_ord or timeline[k_idx][1] == s_rev)
                    and triple_k in k_att[2]
                    for k_idx, k_att in emitted_by_idx.items()
                )
                if not taken_over:
                    self.tree.mark_link_stale(
                        parent_id=parent_rid,
                        child_id=child_nid,
                        stale_since_ns=ext_end_ns,
                        required_revision=ext_rev,
                        source_id=link_source_id,
                    )

        if compiled_geids:
            self._compiled_skel_graph_eids[edge_key] = compiled_geids
        if compiled_tlinks:
            self._compiled_skel_tree_links[edge_key] = compiled_tlinks
        self._skeleton_attachment_history[edge_key] = hist_entries
        if hist_entries and hist_entries[-1][0] is not None:
            self._active_skeleton_attachments[edge_key] = hist_entries[-1]
            last_raw_item = merged.get(timeline[-1])
            if last_raw_item is not None:
                self._active_skeleton_ext_vu[edge_key] = last_raw_item[3]

    def _instance_positive_intervals(self) -> list[tuple[str, dict[str, Any], int, int | None]]:
        """从全部实例观测历史重建 ``(inst_nid, link_dict, start_ns, end_ns)`` 正支持区间列表。"""
        intervals: list[tuple[str, dict[str, Any], int, int | None]] = []
        for nid, records in self._instance_history.items():
            open_spans: dict[str, tuple[dict[str, Any], int]] = {}
            for stamp, removed, added in instance_observation_changes(records.values(), as_of_ns=None):
                for link in removed:
                    lid = str(link["link_id"])
                    if lid in open_spans:
                        old_link, start_ns = open_spans.pop(lid)
                        intervals.append((nid, old_link, int(start_ns), int(stamp)))
                for link in added:
                    lid = str(link["link_id"])
                    open_spans[lid] = (link, int(link["learned_ns"]))
            for lid, (link, start_ns) in open_spans.items():
                intervals.append((nid, link, int(start_ns), None))
        return intervals

    def _reconcile_skeleton_secondary_instances(
        self,
        *,
        edge_id: str,
        source_ids: set[str],
        endpoints: Sequence[str],
        write_ts: int,
        write_rev: int,
        tree_links: list[tuple[str, str, str]],
        max_instance_learned_ns: int | None = None,
        stop_emit_ns: int | None = None,
        revision_ordered: bool = False,
        emitted_link_keys: dict[tuple[str, str, str], list[tuple[int, int]]] | None = None,
        deferred_ext_closures: list[tuple[str, str, str, int, int]] | None = None,
    ) -> None:
        """按“实例正支持区间 ∩ 同修订骨架有效期”重建边界次级父节点归属，并在实例关闭点标旧。"""
        existing_set = set(tree_links)
        intervals = self._instance_positive_intervals()
        ext_end = int(max_instance_learned_ns) if max_instance_learned_ns is not None else None
        for oid in sorted(source_ids):
            for rid in endpoints:
                for nid, h, inst_start, inst_end in intervals:
                    if h["observation_id"] != oid or h["existence_status"] != "observed":
                        continue
                    link_start = max(int(write_ts), int(inst_start))
                    if stop_emit_ns is not None and link_start >= int(stop_emit_ns):
                        continue
                    i_end = int(inst_end) if inst_end is not None else None
                    if ext_end is not None and i_end is not None:
                        eff_end: int | None = min(ext_end, i_end)
                    elif ext_end is not None:
                        eff_end = ext_end
                    else:
                        eff_end = i_end
                    if eff_end is not None and link_start >= eff_end:
                        continue
                    inst_src = f"{edge_id}::{h['link_id']}"
                    triple = (rid, nid, inst_src)
                    if emitted_link_keys is not None:
                        emitted_link_keys.setdefault(triple, []).append((int(link_start), int(write_rev)))
                    if triple not in existing_set:
                        self.tree.link_parent(
                            child_id=nid,
                            parent_id=rid,
                            created_ns=link_start,
                            required_revision=write_rev,
                            source_id=inst_src,
                            weight=0.5,
                            revision_ordered=revision_ordered,
                        )
                        tree_links.append(triple)
                        existing_set.add(triple)
                        if inst_end is None:
                            self._inst_skeleton_links.setdefault(h["link_id"], []).append(
                                (rid, nid, inst_src, int(write_rev))
                            )
                    if eff_end is not None:
                        from_ext_only = ext_end is not None and (i_end is None or ext_end < i_end)
                        if from_ext_only and deferred_ext_closures is not None:
                            deferred_ext_closures.append((rid, nid, inst_src, eff_end, int(write_rev)))
                        elif not from_ext_only and stop_emit_ns is not None and eff_end > int(stop_emit_ns):
                            # 实例自身结束晚于骨架替换时刻时，交由后续接管版本关闭，避免旧高修订误关接管者
                            continue
                        else:
                            self.tree.mark_link_stale(
                                parent_id=rid,
                                child_id=nid,
                                stale_since_ns=eff_end,
                                required_revision=write_rev,
                                source_id=inst_src,
                            )

    def _build_appearance_cross_view_edges(
        self,
        *,
        min_similarity: float, max_neighbors: int,
    ) -> None:
        changed, removed = self.appearance_index.update_neighbors(
            min_similarity=min_similarity, max_neighbors=max_neighbors)
        for pair in removed:
            self._pending_appearance_pairs.pop(pair, None)
            for edge_id in self._pair_edges.pop(pair, ()):
                self.graph.remove_edge(edge_id)
        pairs_to_sync = dict(changed)
        # 重试此前部分端点尚未可见的配对，并在图重建复用外观缓存时补回未写入的近邻边
        for pair, sim in self._pending_appearance_pairs.items():
            if pair not in removed:
                pairs_to_sync.setdefault(pair, float(sim))
        for later, row in self.appearance_index._neighbors.items():
            for early, sim in row.items():
                pair = (early, later)
                if pair not in self._pair_edges and pair not in removed:
                    pairs_to_sync[pair] = float(sim)
        for pair, sim in pairs_to_sync.items():
            previous_ids = self._pair_edges.get(pair, set())
            current_ids = set()
            ei, ej = (self.appearance_index._entries[key] for key in pair)
            obs_src = f"obs:{ei.observation_id}"
            obs_dst = f"obs:{ej.observation_id}"
            w = min(1.0, max(0.0, sim))
            t0 = max(ei.produced_ns, ej.produced_ns)

            # 收集两条条目绑定历史中 >= t0 的单调变更时间点，使每个因果区间 [t_k, t_{k+1}) 保持不可变。
            cps: set[int] = {t0}
            for ts, _ in ei.binding_history:
                if ts >= t0:
                    cps.add(ts)
            for ts, _ in ej.binding_history:
                if ts >= t0:
                    cps.add(ts)
            sorted_cps = sorted(cps)

            all_endpoints_visible = True
            for idx_cp, t_k in enumerate(sorted_cps):
                ent_i = self.appearance_index.entity_id_at(ei, t_k)
                ent_j = self.appearance_index.entity_id_at(ej, t_k)
                src_k = ent_i if ent_i else obs_src
                dst_k = ent_j if ent_j else obs_dst
                next_cp = (
                    sorted_cps[idx_cp + 1] if idx_cp + 1 < len(sorted_cps) else None
                )
                seg_edge_id = f"app:seg:{t_k}:{ei.appearance_key}<->{ej.appearance_key}"
                if src_k != dst_k:
                    if src_k in self.graph._nodes and dst_k in self.graph._nodes:
                        current_ids.add(seg_edge_id)
                        self.graph.add_edge(GraphEdge(
                            edge_id=seg_edge_id, src_id=src_k, dst_id=dst_k,
                            edge_kind=EDGE_APPEARANCE_CROSS_VIEW, weight=w,
                            learned_ns=t_k, stale_since_ns=next_cp,
                        ), bidirectional=True)
                    else:
                        # 只要任一有效分段端点尚未进入当前可见图，就保留在待补建集合中供后续同步补齐
                        all_endpoints_visible = False

            for edge_id in previous_ids - current_ids:
                self.graph.remove_edge(edge_id)
            # 始终完整记录已写入图的边集合，防止近邻淘汰时遗漏清理残留分段边
            self._pair_edges[pair] = current_ids
            if all_endpoints_visible:
                self._pending_appearance_pairs.pop(pair, None)
            else:
                self._pending_appearance_pairs[pair] = float(sim)

    def retrieve(
        self,
        query_text: str,
        *,
        query_visual_vec: Sequence[float] | np.ndarray | None = None,
        feature_model_ver: str | None = None,
        diffusion_mode: str = "max_product",
        query_world_xyz: Sequence[float] | np.ndarray | None = None,
        region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (),
        target_extent_xyz: tuple[float, float, float] | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        max_hops: int = 2,
        top_k: int = 10,
        emit_deltas: bool = False,
        action_epoch: int = 0,
        emit_at_ns: int | None = None,
        max_emit_deltas: int | None = None,
    ) -> RetrievalResult:
        """执行树剪枝 -> 精确 O(Nd) + 体素召回 -> h 跳扩散 -> 重排序全流程。"""
        t0 = time.perf_counter()

        # 1. 自顶向下层次树剪枝（保留多父节点归属，并支持全局回退）。
        prune_res = self.tree.prune_candidates(
            query_text,
            region_hints=region_hints,
            floor_hints=floor_hints,
            as_of_ns=as_of_ns, pose_revision=pose_revision,
        )
        if top_k <= 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RetrievalResult(
                query_text=query_text,
                candidates=(),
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
                emitted_deltas=(),
            )

        active, tracked = self._active_observations(as_of_ns)
        owners = {}
        for nid, observations in active.items():
            for oid in observations:
                owners.setdefault(oid, []).append(nid)
        allowed = set(self.graph._nodes)
        allowed.difference_update(nid for nid, observations in active.items() if not observations)
        allowed.difference_update(f"obs:{oid}" for oid in tracked - owners.keys())
        pruned_set = set(prune_res.leaf_ids) & allowed
        allowed_obs = {nid[4:] for nid in pruned_set if nid.startswith("obs:")}
        for nid in pruned_set & active.keys():
            allowed_obs.update(active[nid])
        q_tokens = _tokenize(query_text)
        prefix = dict(as_of_ns=as_of_ns, pose_revision=pose_revision)
        appearance = {}
        visual_time = {}
        visual_observation = {}
        if query_visual_vec is not None and np.size(query_visual_vec):
            for entry, cosine in self.appearance_index.search(
                query_visual_vec, as_of_ns=as_of_ns, feature_model_ver=feature_model_ver,
                top_k=self.appearance_index.size, allowed_observation_ids=allowed_obs,
            ):
                nid = entry.entity_id or f"obs:{entry.observation_id}"
                if nid not in pruned_set or (nid in active and entry.observation_id not in active[nid]):
                    continue
                score = float(np.clip(cosine, 0.0, 1.0))
                ts = max(entry.produced_ns, entry.entity_learned_ns)
                if nid not in appearance or (score, -ts) > (appearance[nid], -visual_time[nid]):
                    appearance[nid], visual_time[nid] = score, ts
                    visual_observation[nid] = entry.observation_id

        spatial = {}
        if query_world_xyz is not None:
            for nid, distance, stamp in self.voxel_index.query_radius(
                query_world_xyz, radius_m=4.5, allowed_entity_ids=pruned_set, **prefix
            ):
                spatial[nid] = (math.exp(-0.5 * (distance / 2.0) ** 2), stamp)

        def spatial_feature(nid):
            if query_world_xyz is None:
                return 0.0, False
            if nid in spatial:
                return spatial[nid][0], True
            distance = self.voxel_index.distance_to_entity(nid, query_world_xyz, **prefix)
            if distance is None and self.graph._nodes[nid].node_kind == "observation":
                xyz, _ = self.graph.resolve_node_world_xyz(self.graph._nodes[nid], **prefix)
                if xyz is not None:
                    distance = np.linalg.norm(xyz - query_world_xyz)
            if distance is None:
                return 0.0, False
            return math.exp(-0.5 * (distance / 2.0) ** 2), True

        def text_features(snap):
            desc = _tokenize(snap.description)
            return (_label_match_score(query_text, snap.label) if q_tokens else 0.0,
                    len(q_tokens & desc) / len(q_tokens) if q_tokens and desc else 0.0)

        def fuse(values, mask):
            weights = self.reranker.weights * np.asarray(mask)
            denominator = np.sum(np.abs(weights))
            if not denominator:
                return None
            # 训练得到的负权重系数同样提供互补证据。
            return float((np.dot(weights, values) - weights[weights < 0].sum()) / denominator)

        prior_tokens = q_tokens | _tokenize(" ".join(region_hints))
        def usable_edge(edge):
            if edge.edge_kind == EDGE_REASONING_PRIOR:
                prior_id = edge.src_id if self.graph._nodes[edge.src_id].node_kind == "prior" else edge.dst_id
                prior = self.graph._nodes[prior_id].resolve_snapshot(**prefix)
                return prior is not None and bool(prior_tokens & _tokenize(prior.label))
            for inst, obs in ((edge.src_id, edge.dst_id), (edge.dst_id, edge.src_id)):
                if inst in active and obs.startswith("obs:") and obs[4:] not in active[inst]:
                    if edge.edge_kind == EDGE_TOPO_ADJACENCY:
                        return False
            return True

        seed_scores, seed_times, seed_revs = {}, {}, {}
        for nid in pruned_set:
            node = self.graph._nodes.get(nid)
            if node is None:
                continue
            snap = node.resolve_snapshot(**prefix)
            if snap is None:
                continue
            lexical, desc = text_features(snap)
            prox, stamp = spatial.get(nid, (0.0, 0))
            visual = appearance.get(nid, 0.0)
            prior_score, prior_time, prior_rev = 0.0, 0, 0
            if prior_tokens:
                for edge in self.graph.outgoing_edges(nid, **prefix):
                    if edge.edge_kind != EDGE_REASONING_PRIOR or not usable_edge(edge):
                        continue
                    valid, ns, rev = self.graph.edge_evidence(edge, **prefix)
                    if valid and 0.7 * edge.weight > prior_score:
                        prior_score, prior_time, prior_rev = 0.7 * edge.weight, ns, rev
            if not any((visual, lexical, desc, prox, prior_score)):
                continue
            prox, has_space = spatial_feature(nid)
            score = fuse((visual, lexical, desc, prox, prior_score, 0, 0),
                         (nid in appearance, bool(q_tokens and snap.label),
                          bool(q_tokens and snap.description), has_space, prior_score > 0, False, False))
            if score is None or score <= 0:
                continue
            tree_ns, tree_rev = prune_res.leaf_evidence.get(nid, (0, 0))
            coord_rev = 0
            if has_space:
                _, _, coord_rev, pose_stamp = self.graph.resolve_node_world_xyz_with_meta(node, **prefix)
                stamp = max(stamp, pose_stamp)
            seed_scores[nid] = score * prune_res.leaf_membership.get(nid, 1.0)
            seed_times[nid] = max(tree_ns, visual_time.get(nid, 0), stamp, snap.ts_ns, prior_time)
            seed_revs[nid] = max(tree_rev, snap.pose_revision, coord_rev, prior_rev)

        diffused = self.graph.diffuse(
            seed_scores, max_hops=max_hops, as_of_ns=as_of_ns, max_pose_revision=pose_revision,
            seed_evidence_ns=seed_times, seed_required_revision=seed_revs, allowed_node_ids=allowed,
            diffusion_mode=diffusion_mode, edge_filter=usable_edge,
        )
        scored_entries = []
        for nid, hit in diffused.items():
            node = self.graph._nodes[nid]
            if node.node_kind not in ("instance", "observation"):
                continue
            xyz, snap, coord_rev, published = self.graph.resolve_node_world_xyz_with_meta(node, **prefix)
            if snap is None:
                continue
            lexical, desc = text_features(snap)
            stamp = max(hit.evidence_ns, snap.ts_ns, published, visual_time.get(nid, 0))
            revision = max(hit.required_revision, snap.pose_revision, coord_rev)
            relation, relation_ns, relation_rev = 0.0, 0, 0
            for edge in self.graph.outgoing_edges(nid, **prefix):
                if edge.dst_id not in allowed or not usable_edge(edge):
                    continue
                if edge.edge_kind not in (EDGE_REASONING_PRIOR, EDGE_TOPO_ADJACENCY):
                    continue
                valid, ns, rev = self.graph.edge_evidence(edge, **prefix)
                if not valid:
                    continue
                dst = self.graph._nodes[edge.dst_id].resolve_snapshot(**prefix)
                if edge.edge_kind == EDGE_REASONING_PRIOR:
                    bonus = 0.7 * edge.weight
                elif _tokenize(dst.label) & (q_tokens | set(SUPPORT_SURFACE_KEYWORDS)):
                    bonus = edge.weight
                else:
                    continue
                if (bonus, -ns, -rev) > (relation, -relation_ns, -relation_rev):
                    relation, relation_ns, relation_rev = bonus, ns, rev
            prox, has_space = spatial_feature(nid)
            spatial_ns = spatial.get(nid, (0.0, 0))[1]
            stamp = max(stamp, spatial_ns, relation_ns)
            revision = max(revision, relation_rev)
            extent_match = 0.0
            has_extent = target_extent_xyz is not None and snap.extent_xyz is not None
            if has_extent:
                target = np.asarray(target_extent_xyz)
                extent_match = math.exp(-np.linalg.norm(target - snap.extent_xyz)
                                        / max(0.25, np.linalg.norm(target)))
            feat = RerankCandidateFeatures(nid, appearance.get(nid, 0), lexical, desc,
                                           prox, relation, extent_match, snap.view_quality_score)
            raw = fuse(feat.as_array(), (nid in appearance, bool(q_tokens and snap.label),
                       bool(q_tokens and snap.description), has_space, relation > 0,
                       has_extent, snap.view_quality_score > 0))
            # 通过扩散到达的节点同时携带入射路径的因果证据。
            if raw is None and hit.hop == 0:
                continue
            score = hit.score if raw is None else 0.55 * raw + 0.45 * hit.score
            cand = RetrievalCandidate(
                entity_id=nid, label=snap.label, observation_id=snap.observation_id,
                submap_id=snap.submap_id, score=score, rerank_score=raw or 0.0,
                world_xyz=tuple(map(float, xyz)) if xyz is not None else None,
                hop=hit.hop, via_edge_kinds=hit.via_edge_kinds, features=feat,
                description=snap.description, learned_ns=stamp, required_revision=revision,
                appearance_observation_id=visual_observation.get(nid) or visual_observation.get(hit.path[0]))
            scored_entries.append((score, cand.rerank_score, nid, cand, stamp, coord_rev))

        # 仅隶属单一已知实例的视角参与该物理实例所属分组的竞争。
        # 当该实例自身已被召回时，优先采用实例节点的坐标与标签。
        instance_ids = {item[2] for item in scored_entries if item[2] in active}
        groups = {}
        for item in sorted(scored_entries, key=lambda row: (-row[0], -row[1], row[2])):
            nid, cand = item[2], item[3]
            group = nid
            if nid.startswith("obs:") and len(owners.get(cand.observation_id, ())) == 1:
                group = owners[cand.observation_id][0]
                if group in instance_ids or group in groups:
                    continue
                xyz, snap, coord_rev, ns = self.graph.resolve_node_world_xyz_with_meta(
                    self.graph._nodes[group], **prefix)
                stamp = max(cand.learned_ns, active[group][cand.observation_id], snap.ts_ns, ns)
                cand = replace(cand, entity_id=group, label=snap.label,
                               world_xyz=tuple(map(float, xyz)) if xyz is not None else None,
                               submap_id=snap.submap_id, description=snap.description,
                               features=replace(cand.features, candidate_id=group),
                               learned_ns=stamp,
                               required_revision=max(cand.required_revision, coord_rev, snap.pose_revision))
                item = (cand.score, cand.rerank_score, group, cand, stamp, coord_rev)
            groups.setdefault(group, item)
        top_entries = list(groups.values())[:top_k]
        candidates = [item[3] for item in top_entries]
        emitted: list[SceneDelta] = []
        delta_entries = (
            top_entries
            if max_emit_deltas is None
            else top_entries[: max(0, int(max_emit_deltas))]
        )

        for _, _, _, cand, cand_evidence_ns, resolved_pose_rev in delta_entries:
            if emit_deltas and cand.observation_id:
                obs_rec = self._obs_by_id.get(cand.observation_id)
                obs_ts = int(obs_rec["timestamp_ns"]) if obs_rec is not None else int(cand_evidence_ns)
                delta_learned = (
                    max(obs_ts, int(cand_evidence_ns), int(emit_at_ns))
                    if emit_at_ns is not None
                    else max(obs_ts, int(cand_evidence_ns))
                )
                delta_rev = int(resolved_pose_rev)
                emitted.append(
                    self.delta_stream.emit(
                        delta_kind="target_candidate",
                        entity_id=cand.entity_id,
                        label=cand.label,
                        observation_id=cand.observation_id,
                        appearance_observation_id=cand.appearance_observation_id,
                        pose_revision=delta_rev, required_revision=cand.required_revision,
                        timestamp_ns=obs_ts,
                        learned_ns=delta_learned,
                        confidence=min(1.0, max(0.0, cand.score)),
                        reason="retrieval_hit",
                        world_xyz=cand.world_xyz,
                        action_epoch=int(action_epoch),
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
