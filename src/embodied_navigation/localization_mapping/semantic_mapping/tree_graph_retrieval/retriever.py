"""组合层次树 + 四边图 + 重排器 + SceneDelta 的统一 CPU 检索器。"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
import math
import time
from typing import Any, Sequence

import numpy as np

from ..anchor_contracts import DynamicTrackTagRecord
from ..memory_ir import (
    EntityObservationEvent,
    StateTransitionEvent,
    SubmapPoseEvent,
)
from ..memory_ir.events import available_ns

from embodied_navigation.common.geometry import wrap_angle

from ..causal_memory import CausalMemoryLedger
from ..hybrid_store import HybridSceneStore, SkeletonEdge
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
)
from .graph import (
    GraphEdge,
    GraphNode,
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
    semantic_matched: bool = True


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
    abstain_reason: str | None = None


_MIN_SEMANTIC_RELEVANCE = 0.05
_CONTEXT_BOOST = 0.10
_BRANCH_BOOST = 0.05


def _entity_id_variants(entity_id: str) -> tuple[str, ...]:
    """生成实体 ID 及其 ``inst:`` 前缀变体，统一隔离匹配口径。"""
    eid = str(entity_id or "").strip()
    if not eid:
        return ()
    if eid.startswith("inst:"):
        raw = eid[5:]
        return (eid, raw) if raw else (eid,)
    if ":" not in eid:
        return (eid, f"inst:{eid}")
    return (eid,)


def _event_marks_dynamic_quarantine(event: EntityObservationEvent | StateTransitionEvent) -> bool:
    """检查记忆事件是否携带动态代理或静态隔离标记。"""
    if isinstance(event, EntityObservationEvent):
        hint = event.kinematics_hint or {}
        track = hint.get("track")
        movable = hint.get("movable_class") or (
            track.get("movable_class") if isinstance(track, Mapping) else None
        )
        if movable == "dynamic_agent":
            return True
        if hint.get("quarantined_dynamic") or hint.get("quarantine_from_static_memory"):
            return True
    else:
        flags = event.evidence_flags
        if isinstance(flags, Mapping):
            if flags.get("movable_class") == "dynamic_agent":
                return True
            if flags.get("quarantined_dynamic") or flags.get("quarantine_from_static_memory"):
                return True
        if event.status == "quarantined_dynamic":
            return True
    return False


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
            str, tuple[tuple[Any, ...], list[str], list[tuple[str, str, str]]]
        ] = {}
        self._active_instance_links: dict[str, dict[str, dict[str, Any]]] = {}
        self._inst_skeleton_links: dict[str, list[tuple[str, str, str]]] = {}
        self._quarantined_since_ns: dict[str, int] = {}
        self._dynamic_quarantines: dict[int, tuple[DynamicTrackTagRecord, float | None]] = {}

    def quarantine_entity(self, entity_id: str, *, as_of_ns: int = 0) -> None:
        """将动态或隔离实体及其前缀变体加入静态检索排除集合。"""
        ts = int(as_of_ns)
        for variant in _entity_id_variants(entity_id):
            prev = self._quarantined_since_ns.get(variant)
            self._quarantined_since_ns[variant] = ts if prev is None else min(prev, ts)
            self._active_instance_links.pop(variant, None)
            if self.voxel_index.has_entity(variant):
                self.voxel_index.set_entity_active(variant, learned_ns=ts, active=False)
            gnode = self.graph.get_node(variant)
            if gnode is not None:
                gnode.metadata["quarantined_dynamic"] = True

    def is_entity_quarantined(self, entity_id: str, *, as_of_ns: int | None = None) -> bool:
        """判断实体在指定因果时刻是否已被隔离出静态检索。"""
        for variant in _entity_id_variants(entity_id):
            since_ns = self._quarantined_since_ns.get(variant)
            if since_ns is not None and (as_of_ns is None or since_ns <= int(as_of_ns)):
                return True
        return False

    def quarantined_entity_ids(self, *, as_of_ns: int | None = None) -> set[str]:
        """返回在 ``as_of_ns`` 时处于隔离状态的全部实体 ID 集合。"""
        return {
            eid
            for eid, since_ns in self._quarantined_since_ns.items()
            if as_of_ns is None or since_ns <= int(as_of_ns)
        }

    def register_dynamic_quarantine(
        self,
        records: Sequence[DynamicTrackTagRecord],
        *,
        voxel_size_m: float | None = None,
    ) -> int:
        """登记 Wave 2A 动态隔离区，在静态图检索中屏蔽落入区内的实体。"""
        active_count = 0
        for rec in records:
            if rec.quarantine_from_static_memory:
                self._dynamic_quarantines[int(rec.track_id)] = (rec, voxel_size_m)
                active_count += 1
            else:
                self._dynamic_quarantines.pop(int(rec.track_id), None)
        return active_count

    def clear_expired_quarantine(
        self,
        *,
        now_ns: int | None = None,
        max_age_ns: int = 2_000_000_000,
        track_ids: Sequence[int] | None = None,
    ) -> int:
        """清理过期、已退出或指定的动态隔离区记录。"""
        if track_ids is not None:
            removed = 0
            for tid in track_ids:
                if self._dynamic_quarantines.pop(int(tid), None) is not None:
                    removed += 1
            return removed
        if not self._dynamic_quarantines:
            return 0
        ref_ns = (
            int(now_ns)
            if now_ns is not None
            else max(rec.stamp_ns for rec, _ in self._dynamic_quarantines.values())
        )
        expired_ids = [
            tid
            for tid, (rec, _) in self._dynamic_quarantines.items()
            if (ref_ns - int(rec.stamp_ns)) > int(max_age_ns)
            or rec.lifecycle.lower() in ("expired", "retired", "deleted", "removed")
        ]
        for tid in expired_ids:
            self._dynamic_quarantines.pop(tid, None)
        return len(expired_ids)

    def is_point_in_dynamic_quarantine(
        self,
        world_xyz: Sequence[float],
        *,
        stamp_ns: int | None = None,
        max_age_ns: int | None = None,
        padding_m: float = 0.25,
        voxel_size_m: float | None = None,
    ) -> bool:
        """判定世界坐标是否处于任一活跃动态隔离区内。"""
        if not self._dynamic_quarantines:
            return False
        px, py, pz = float(world_xyz[0]), float(world_xyz[1]), float(world_xyz[2])
        pad = max(0.0, float(padding_m))
        for rec, rec_voxel_m in self._dynamic_quarantines.values():
            if not rec.quarantine_from_static_memory:
                continue
            if (
                stamp_ns is not None
                and max_age_ns is not None
                and (int(stamp_ns) - int(rec.stamp_ns)) > int(max_age_ns)
            ):
                continue
            cx, cy, cz = rec.center_xyz
            ex, ey, ez = rec.extent_xyz
            if (
                abs(px - cx) <= 0.5 * max(0.0, ex) + pad
                and abs(py - cy) <= 0.5 * max(0.0, ey) + pad
                and abs(pz - cz) <= 0.5 * max(0.0, ez) + pad
            ):
                return True
            eff_vox = voxel_size_m if voxel_size_m is not None else rec_voxel_m
            if eff_vox is not None and eff_vox > 0.0 and rec.occupied_voxel_keys:
                key = (
                    int(math.floor(px / eff_vox)),
                    int(math.floor(py / eff_vox)),
                    int(math.floor(pz / eff_vox)),
                )
                if key in rec.occupied_voxel_keys:
                    return True
        return False

    def segment_parents_for_observation(self, observation_id: str) -> tuple[str, ...]:
        """返回源观测在树中已登记的轨迹段父节点。"""
        segment = self._obs_seg_id.get(observation_id)
        return (segment,) if segment is not None else ()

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
        scene_skeleton: Sequence[SkeletonEdge] | None = None,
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
        priors_raw = [p.to_dict() for p in ledger.reasoning_priors()]
        instances_raw: list[dict[str, Any]] = list(prefix.get("instances", ()))

        # 解析截至 (as_of_ns, pose_revision) 的全部历史子图位姿修订版本与动态隔离实体，
        # 使先在更高修订版本同步后的历史回溯查询依然保持准确。
        for hist_rev in ledger.memory_log.slice(as_of_ns, pose_revision):
            if isinstance(hist_rev, SubmapPoseEvent):
                self.voxel_index.set_submap_pose(
                    hist_rev.submap_id, hist_rev.T_world_submap,
                    pose_revision=hist_rev.pose_revision, published_ns=hist_rev.published_ns,
                )
                self.graph.set_submap_pose(
                    hist_rev.submap_id, hist_rev.T_world_submap,
                    pose_revision=hist_rev.pose_revision, published_ns=hist_rev.published_ns,
                )
            elif isinstance(hist_rev, (EntityObservationEvent, StateTransitionEvent)):
                if _event_marks_dynamic_quarantine(hist_rev):
                    self.quarantine_entity(hist_rev.entity_id, as_of_ns=available_ns(hist_rev))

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
            if self.graph.has_edge(odom_eid):
                continue
            src_nid = f"obs:{from_oid}"
            dst_nid = f"obs:{to_oid}"
            if self.graph.get_node(src_nid) is not None and self.graph.get_node(dst_nid) is not None:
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

        self._sync_instances(instances_raw, obs_by_id, as_of_ns)

        if hybrid_store is not None or scene_skeleton is not None:
            store_lock = hybrid_store.transaction() if hybrid_store is not None else nullcontext()
            with store_lock:
                self._sync_hybrid_store(
                    hybrid_store,
                    obs_by_id=obs_by_id,
                    as_of_ns=as_of_ns,
                    pose_revision=pose_revision,
                    published_ns=hybrid_published_ns,
                    skeleton_published_ns=skeleton_published_ns,
                    skeleton_pose_revision=skeleton_pose_revision,
                    skeleton_only=skeleton_only,
                    scene_skeleton=scene_skeleton,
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
            if self.graph.get_node(obs_nid) is not None:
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
                if not self.tree.has_node(floor_id):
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
                if seg_id and self.tree.has_node(seg_id):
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

    def _sync_instances(self, instances_raw, obs_by_id, as_of_ns):
        for inst in instances_raw:
            iid = str(inst["instance_id"])
            inst_nid = f"inst:{iid}"
            if (
                inst.get("movable_class") == "dynamic_agent"
                or inst.get("quarantined_dynamic")
                or self.is_entity_quarantined(inst_nid, as_of_ns=as_of_ns)
            ):
                # 严禁将动态代理（如行人）或已隔离实体写入静态图、体素与层次树索引。
                self.quarantine_entity(inst_nid, as_of_ns=int(as_of_ns or 0))
                continue
            self._ledger_instance_nids.add(inst_nid)
            history = self._instance_history.setdefault(inst_nid, {})
            history.update((link["link_id"], link) for link in inst["history"])
            positives = {}
            newest_geometry = (-1, -1, -1, "")
            for stamp, removed, added in instance_observation_changes(history.values(), as_of_ns):
                positives.update((link["link_id"], link) for link in added)
                for link in removed:
                    positives.pop(link["link_id"], None)
                    self.tree.mark_source_stale(link["link_id"], stale_since_ns=stamp)
                    self.graph.mark_edge_stale(f"obs_inst:{link['link_id']}", stale_since_ns=stamp)
                    # 同步撤销依赖已关闭正向 link_id 的骨架次级父节点归属，防止后续同步再次复活
                    for parent_rid, child_nid, inst_src in self._inst_skeleton_links.pop(link["link_id"], ()):
                        self.tree.mark_link_stale(
                            parent_id=parent_rid,
                            child_id=child_nid,
                            stale_since_ns=stamp,
                            required_revision=max(0, self._last_pose_revision),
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

    def on_loop_closure(
        self,
        submap_poses,
        *,
        published_ns=None,
        non_rigid_local_updates=None,
        batch_pose_revision: int | None = None,
    ):
        """向图索引和体素索引发布刚性地图变换及局部 BA 修正。"""
        submap_poses = self.graph.prepare_pose_update(submap_poses, published_ns)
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
            if self.graph.get_node(nid) is None or not self.voxel_index.has_entity(nid):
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
            snap = self.graph.get_node(nid).resolve_snapshot(as_of_ns=ts, pose_revision=revision)
            state = self.voxel_index.resolve_entity_state(nid, as_of_ns=ts, pose_revision=revision)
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
            sid = self.graph.get_node(nid).submap_id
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
        hybrid_store: HybridSceneStore | None,
        *,
        obs_by_id,
        as_of_ns,
        pose_revision,
        published_ns,
        skeleton_published_ns: int | None = None,
        skeleton_pose_revision: int | None = None,
        skeleton_only: bool = False,
        scene_skeleton: Sequence[SkeletonEdge] | None = None,
    ):
        store_ns = hybrid_store.published_ns if hybrid_store is not None else 0
        store_rev = hybrid_store.pose_revision if hybrid_store is not None else 0
        revisions = hybrid_store.resolved_revisions if hybrid_store is not None else {}

        def evidence(record, sources):
            ids = set(sources) | {record.anchor_observation_id}
            if not sources and hybrid_store is not None:
                # 早于逐实体贡献者列表的旧档案仍可能依赖其他输入锚点；此时纳入该子图内全部潜在贡献锚点。
                ids.update(oid for oid in hybrid_store.anchor_poses_world
                           if hybrid_store.anchor_submaps.get(oid, record.submap_id) == record.submap_id)
            if not ids.issubset(obs_by_id):
                return None
            ns = max(published_ns or 0, store_ns or 0,
                     int(getattr(record, "learned_ns", 0)),
                     *(obs_by_id[oid]["timestamp_ns"] for oid in ids))
            rev = int(getattr(record, "pose_revision", 0))
            record_revision = rev
            for oid in ids:
                dep = revisions.get(oid, record_revision)
                rev = max(rev, dep)
                sid = obs_by_id[oid]["submap_id"]
                published = self.graph.pose_publication_ns(sid, dep)
                if published is not None:
                    ns = max(ns, published)
                elif dep or oid in revisions:
                    return None
            if ((as_of_ns is not None and ns > as_of_ns)
                    or (pose_revision is not None and rev > pose_revision)):
                return None
            return ns, rev

        geometries = {}
        records = [*hybrid_store.planar_patches, *hybrid_store.objects] if hybrid_store is not None else ()
        for obj in records:
            plane = hasattr(obj, "plane_id")
            bound = evidence(obj, obj.source_observation_ids if plane else obj.observation_ids)
            if bound is None:
                continue
            ts, rev = bound
            raw_id = obj.plane_id if plane else obj.object_id
            nid = f"inst:{raw_id}"
            if plane or raw_id.startswith("geom_") or nid in self._ledger_instance_nids:
                nid = f"geom:{raw_id}"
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

        # 先对比当前骨架边完整端点/来源签名，撤销已失效或换端点的旧图边、网关边以及树上观测/实例次级父归属
        desired_skel: dict[str, tuple[Any, set[str], tuple[Any, ...], int, int]] = {}
        edges = list(hybrid_store.skeleton_edges) if hybrid_store is not None else []
        if scene_skeleton is not None:
            edges = [e for e in edges if e.relation not in ("doorway_pass", "stair_link")] + list(scene_skeleton)
        for edge in edges:
            anchor = edge.anchor_observation_id
            end = edge.end_anchor_observation_id or anchor
            source_ids = set(edge.source_observation_ids) | {anchor, end}
            is_topology = edge.relation in ("doorway_pass", "stair_link")
            if scene_skeleton is not None and is_topology:
                # 直接来自关键帧图的边只依赖锚点位姿与拓扑发布时间，不依赖网格聚类发布时间。
                if not source_ids.issubset(obs_by_id):
                    continue
                poses = [
                    self.graph.resolve_submap_pose_with_meta(
                        obs_by_id[oid]["submap_id"], as_of_ns=as_of_ns, pose_revision=skeleton_pose_revision
                        if skeleton_pose_revision is not None else pose_revision,
                    )
                    for oid in source_ids
                ]
                if any(pose is None for pose in poses):
                    continue
                ts = max(max(obs_by_id[oid]["timestamp_ns"] for oid in source_ids),
                         max(pose[2] for pose in poses))
                rev = max(pose[1] for pose in poses)
            else:
                bound = evidence(edge, source_ids)
                if bound is None:
                    continue
                ts, rev = bound
            if is_topology:
                if skeleton_published_ns is not None:
                    ts = max(ts, int(skeleton_published_ns))
                if skeleton_pose_revision is not None:
                    rev = max(rev, int(skeleton_pose_revision))
                if (as_of_ns is not None and ts > as_of_ns) or (
                    pose_revision is not None and rev > pose_revision
                ):
                    continue
            sig = (
                edge.relation,
                edge.parent_id,
                edge.child_id,
                anchor,
                end,
                tuple(sorted(source_ids)),
            )
            desired_skel[str(edge.edge_id)] = (edge, source_ids, sig, ts, rev)

        revoke_ns = int(
            skeleton_published_ns
            if skeleton_published_ns is not None
            else (as_of_ns if as_of_ns is not None else (published_ns or store_ns or 0))
        )
        revoke_rev = int(
            skeleton_pose_revision
            if skeleton_pose_revision is not None
            else (
                pose_revision
                if pose_revision is not None
                else max(0, self._last_pose_revision, store_rev)
            )
        )
        just_revoked_eids: set[str] = set()
        for old_eid in list(self._active_skeleton_attachments.keys()):
            old_sig, old_g_eids, old_tree_links = self._active_skeleton_attachments[old_eid]
            cur_item = desired_skel.get(old_eid)
            if cur_item is not None and cur_item[2] == old_sig:
                continue
            for parent_rid, child_nid, link_source_id in old_tree_links:
                self.tree.mark_link_stale(
                    parent_id=parent_rid,
                    child_id=child_nid,
                    stale_since_ns=revoke_ns,
                    required_revision=revoke_rev,
                    source_id=link_source_id,
                )
                if "::" in link_source_id:
                    raw_lid = link_source_id.split("::", 1)[1]
                    rem = [
                        row
                        for row in self._inst_skeleton_links.get(raw_lid, ())
                        if row != (parent_rid, child_nid, link_source_id)
                    ]
                    if rem:
                        self._inst_skeleton_links[raw_lid] = rem
                    else:
                        self._inst_skeleton_links.pop(raw_lid, None)
            for geid in old_g_eids:
                for full_eid in (geid, geid + "::rev"):
                    self.graph.revoke_edge_revision(full_eid, revoke_ns, revoke_rev)
            self._active_skeleton_attachments.pop(old_eid, None)
            just_revoked_eids.add(old_eid)

        for edge_key, (edge, source_ids, sig, ts, rev) in desired_skel.items():
            existing_att = self._active_skeleton_attachments.get(edge_key)
            if existing_att is not None:
                # 即使骨架边本身未换端，后续新增的有效实例链接也必须增量补挂次级父节点归属
                if edge.relation in ("doorway_pass", "stair_link"):
                    _old_sig, _old_g_eids, cur_tree_links = existing_att
                    anchor = edge.anchor_observation_id
                    end = edge.end_anchor_observation_id or anchor
                    kind = "room" if edge.relation == "doorway_pass" else "floor"
                    ep_rids: list[str] = []
                    for name, oid in ((edge.parent_id, anchor), (edge.child_id, end)):
                        ep_submap_id = obs_by_id[oid]["submap_id"]
                        meta = obs_by_id[oid].get("metadata") or {}
                        _, room_id = self._region_ids(meta, ep_submap_id, str(name))
                        rid = room_id if kind == "room" else (
                            str(name) if str(name).startswith("floor:") else f"floor:{name}"
                        )
                        ep_rids.append(rid)
                    self._reconcile_skeleton_secondary_instances(
                        edge_id=str(edge.edge_id),
                        source_ids=source_ids,
                        endpoints=ep_rids,
                        write_ts=ts,
                        write_rev=rev,
                        tree_links=cur_tree_links,
                    )
                continue
            skel_eid = f"topo_skel:{edge.edge_id}"
            has_prior_history = (
                edge_key in just_revoked_eids
                or self.graph.has_edge_history(skel_eid)
            )
            write_ts = max(ts, revoke_ns) if has_prior_history else ts
            write_rev = max(rev, revoke_rev) if has_prior_history else rev
            anchor = edge.anchor_observation_id
            end = edge.end_anchor_observation_id or anchor
            relation = edge.relation
            g_eids: list[str] = []
            tree_links: list[tuple[str, str, str]] = []
            if relation in ("doorway_pass", "stair_link"):
                kind = "room" if relation == "doorway_pass" else "floor"
                endpoints = []
                for name, oid in ((edge.parent_id, anchor), (edge.child_id, end)):
                    ep_submap_id = obs_by_id[oid]["submap_id"]
                    meta = obs_by_id[oid].get("metadata") or {}
                    _, room_id = self._region_ids(meta, ep_submap_id, str(name))
                    rid = room_id if kind == "room" else (
                        str(name) if str(name).startswith("floor:") else f"floor:{name}")
                    self.graph.upsert_node(GraphNode(rid, "region", str(name), ep_submap_id,
                                                     oid, created_ns=write_ts, pose_revision=write_rev))
                    self.tree.add_node(node_id=rid, level=kind, label=str(name), created_ns=write_ts,
                                       required_revision=write_rev)
                    endpoints.append(rid)
                for oid in sorted(source_ids):
                    obs_nid = f"obs:{oid}"
                    for rid in endpoints:
                        self.tree.link_parent(child_id=obs_nid, parent_id=rid,
                            created_ns=write_ts, required_revision=write_rev, source_id=edge.edge_id, weight=0.5)
                        tree_links.append((rid, obs_nid, str(edge.edge_id)))
                        gw_eid = f"gateway:{edge.edge_id}:{oid}:{rid}"
                        self.graph.add_edge(GraphEdge(
                            gw_eid, obs_nid, rid,
                            EDGE_TOPO_ADJACENCY, 0.5, learned_ns=write_ts, pose_revision=write_rev,
                            metadata={"relation": relation}))
                        g_eids.append(gw_eid)
                self._reconcile_skeleton_secondary_instances(
                    edge_id=str(edge.edge_id),
                    source_ids=source_ids,
                    endpoints=endpoints,
                    write_ts=write_ts,
                    write_rev=write_rev,
                    tree_links=tree_links,
                )
                src, dst = endpoints
            else:
                child = geometries.get(edge.child_id)
                parent = geometries.get(edge.parent_id)
                if relation != "anchored_to":
                    for raw_id in (edge.parent_id, edge.child_id):
                        nid = f"inst:{raw_id}"
                        if raw_id not in geometries and nid in self._ledger_instance_nids:
                            snap = self.graph.get_node(nid)
                            snap = snap.resolve_snapshot(as_of_ns=as_of_ns, pose_revision=pose_revision) if snap else None
                            if snap is not None:
                                geometries[raw_id] = (nid, snap.ts_ns, snap.pose_revision)
                    parent, child = geometries.get(edge.parent_id), geometries.get(edge.child_id)
                if relation == "anchored_to" and edge.parent_id in obs_by_id:
                    parent = (f"obs:{edge.parent_id}", obs_by_id[edge.parent_id]["timestamp_ns"], 0)
                if parent is None or child is None:
                    continue
                src, dst = parent[0], child[0]
                write_ts = max(write_ts, parent[1], child[1])
                write_rev = max(write_rev, parent[2], child[2])
            self.graph.add_edge(GraphEdge(
                skel_eid, src, dst, EDGE_TOPO_ADJACENCY, 0.85,
                learned_ns=write_ts, pose_revision=write_rev, metadata={"relation": relation},
                distance_gated=relation not in ("doorway_pass", "stair_link")),
                bidirectional=True)
            g_eids.append(skel_eid)
            self._active_skeleton_attachments[edge_key] = (sig, g_eids, tree_links)

    def _reconcile_skeleton_secondary_instances(
        self,
        *,
        edge_id: str,
        source_ids: set[str],
        endpoints: Sequence[str],
        write_ts: int,
        write_rev: int,
        tree_links: list[tuple[str, str, str]],
    ) -> None:
        """为边界骨架边上的当前有效实例幂等补挂次级父节点归属，绝不复用已关闭的 link_id。"""
        existing_set = set(tree_links)
        for oid in sorted(source_ids):
            for rid in endpoints:
                for nid, active_links in self._active_instance_links.items():
                    for h in active_links.values():
                        if h["observation_id"] == oid and h["existence_status"] == "observed":
                            inst_src = f"{edge_id}::{h['link_id']}"
                            triple = (rid, nid, inst_src)
                            if triple in existing_set:
                                continue
                            self.tree.link_parent(
                                child_id=nid,
                                parent_id=rid,
                                created_ns=max(write_ts, h["learned_ns"]),
                                required_revision=write_rev,
                                source_id=inst_src,
                                weight=0.5,
                            )
                            tree_links.append(triple)
                            existing_set.add(triple)
                            self._inst_skeleton_links.setdefault(h["link_id"], []).append(triple)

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
        for pair, sim in self.appearance_index.neighbor_pairs():
            if pair not in self._pair_edges and pair not in removed:
                pairs_to_sync[pair] = float(sim)
        for pair, sim in pairs_to_sync.items():
            previous_ids = self._pair_edges.get(pair, set())
            current_ids = set()
            ei, ej = (self.appearance_index.entry(key) for key in pair)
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
                    if self.graph.get_node(src_k) is not None and self.graph.get_node(dst_k) is not None:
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
        query_text: str | None,
        *,
        description: str | None = None,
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
    ) -> RetrievalResult:
        """执行树剪枝 -> 精确 O(Nd) + 体素召回 -> h 跳扩散 -> 重排序全流程。"""
        t0 = time.perf_counter()

        query_text = query_text or ''
        description = (description or '').strip()
        label_query = query_text.strip() or description
        detail_query = description or label_query
        goal_directed = bool(label_query) or query_visual_vec is not None
        prune_res = self.tree.prune_candidates(
            label_query,
            region_hints=region_hints,
            floor_hints=floor_hints,
            as_of_ns=as_of_ns, pose_revision=pose_revision,
            soft_routing=goal_directed,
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
        nodes = SpatioTemporalMemoryGraph.node_lookup(self.graph)
        allowed = set(nodes)
        allowed.difference_update(nid for nid, observations in active.items() if not observations)
        allowed.difference_update(f"obs:{oid}" for oid in tracked - owners.keys())
        quarantined_ids = self.quarantined_entity_ids(as_of_ns=as_of_ns)
        for nid in list(allowed):
            gnode = nodes.get(nid)
            if nid in quarantined_ids or self.is_entity_quarantined(nid, as_of_ns=as_of_ns):
                allowed.discard(nid)
                continue
            gnode_meta = getattr(gnode, "metadata", None) if gnode is not None else None
            if isinstance(gnode_meta, Mapping) and (
                gnode_meta.get("movable_class") == "dynamic_agent"
                or gnode_meta.get("quarantined_dynamic") is True
            ):
                allowed.discard(nid)
                continue
            if gnode is not None and gnode.node_kind == "instance" and self._dynamic_quarantines:
                xyz, _, _, _ = self.graph.resolve_node_world_xyz_with_meta(
                    gnode, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                if xyz is not None and self.is_point_in_dynamic_quarantine(xyz):
                    allowed.discard(nid)
        pruned_set = set(prune_res.leaf_ids) & allowed
        allowed_obs = {nid[4:] for nid in pruned_set if nid.startswith("obs:")}
        for nid in pruned_set & active.keys():
            allowed_obs.update(active[nid])
        q_tokens = _tokenize(label_query) | _tokenize(detail_query)
        prefix = dict(as_of_ns=as_of_ns, pose_revision=pose_revision)
        appearance = {}
        visual_time = {}
        visual_observation = {}
        if query_visual_vec is not None and np.size(query_visual_vec):
            for entry, cosine in self.appearance_index.search(
                query_visual_vec, as_of_ns=as_of_ns, feature_model_ver=feature_model_ver,
                top_k=self.appearance_index.size, allowed_observation_ids=allowed_obs,
                excluded_entity_ids=quarantined_ids,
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
            if distance is None and nodes.get(nid).node_kind == "observation":
                xyz, _ = self.graph.resolve_node_world_xyz(nodes.get(nid), **prefix)
                if xyz is not None:
                    distance = np.linalg.norm(xyz - query_world_xyz)
            if distance is None:
                return 0.0, False
            return math.exp(-0.5 * (distance / 2.0) ** 2), True

        def text_features(snap):
            return (_label_match_score(label_query, snap.label),
                    _label_match_score(detail_query, snap.description or ''))

        def weighted_score(values, weights):
            denominator = np.sum(np.abs(weights))
            if not denominator:
                return None
            return float((np.dot(weights, values) - weights[weights < 0].sum()) / denominator)

        def fuse(nid, values, mask, prior_score):
            weights = self.reranker.weights * np.asarray(mask)
            if not goal_directed:
                return weighted_score(values, weights)
            semantic = values[:3]
            strongest = max(semantic)
            if max(strongest, prior_score) < _MIN_SEMANTIC_RELEVANCE:
                return None
            base = weighted_score(semantic, weights[:3])
            base = max(prior_score, strongest if base is None else base)
            context = 0.0
            if mask[3] or mask[5]:  # 查询提供了可比较的位置或尺寸。
                context = weighted_score(values[3:], weights[3:]) or 0.0
            branch = 0.0
            if prune_res.matched_branch_ids and not prune_res.fallback_triggered:
                branch = prune_res.leaf_membership.get(nid, 0.0)
            return base + _CONTEXT_BOOST * context + _BRANCH_BOOST * branch

        prior_tokens = q_tokens if goal_directed else _tokenize(" ".join(region_hints))
        def usable_edge(edge):
            if edge.edge_kind == EDGE_REASONING_PRIOR:
                prior_id = edge.src_id if nodes.get(edge.src_id).node_kind == "prior" else edge.dst_id
                prior = nodes.get(prior_id).resolve_snapshot(**prefix)
                return prior is not None and bool(prior_tokens & _tokenize(prior.label))
            for inst, obs in ((edge.src_id, edge.dst_id), (edge.dst_id, edge.src_id)):
                if inst in active and obs.startswith("obs:") and obs[4:] not in active[inst]:
                    if edge.edge_kind == EDGE_TOPO_ADJACENCY:
                        return False
            return True

        seed_scores, seed_times, seed_revs = {}, {}, {}
        for nid in pruned_set:
            node = nodes.get(nid)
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
            score = fuse(nid, (visual, lexical, desc, prox, prior_score, 0, 0),
                         (nid in appearance, bool(q_tokens and snap.label),
                          bool(q_tokens and snap.description), has_space, prior_score > 0, False, False),
                         prior_score)
            if score is None or score <= 0:
                continue
            tree_ns, tree_rev = prune_res.leaf_evidence.get(nid, (0, 0))
            coord_rev = 0
            if has_space:
                _, _, coord_rev, pose_stamp = self.graph.resolve_node_world_xyz_with_meta(node, **prefix)
                stamp = max(stamp, pose_stamp)
            seed_scores[nid] = min(1.0, score) if goal_directed else score * prune_res.leaf_membership.get(nid, 1.0)
            seed_times[nid] = max(tree_ns, visual_time.get(nid, 0), stamp, snap.ts_ns, prior_time)
            seed_revs[nid] = max(tree_rev, snap.pose_revision, coord_rev, prior_rev)

        diffused = self.graph.diffuse(
            seed_scores, max_hops=max_hops, as_of_ns=as_of_ns, max_pose_revision=pose_revision,
            seed_evidence_ns=seed_times, seed_required_revision=seed_revs, allowed_node_ids=allowed,
            diffusion_mode=diffusion_mode, edge_filter=usable_edge,
        )
        scored_entries = []
        for nid, hit in diffused.items():
            node = nodes.get(nid)
            if node.node_kind not in ("instance", "observation"):
                continue
            xyz, snap, coord_rev, published = self.graph.resolve_node_world_xyz_with_meta(node, **prefix)
            if snap is None:
                continue
            lexical, desc = text_features(snap)
            stamp = max(hit.evidence_ns, snap.ts_ns, published, visual_time.get(nid, 0))
            revision = max(hit.required_revision, snap.pose_revision, coord_rev)
            relation, relation_ns, relation_rev = 0.0, 0, 0
            prior_score, prior_ns, prior_rev = 0.0, 0, 0
            for edge in self.graph.outgoing_edges(nid, **prefix):
                if edge.dst_id not in allowed or not usable_edge(edge):
                    continue
                if edge.edge_kind not in (EDGE_REASONING_PRIOR, EDGE_TOPO_ADJACENCY):
                    continue
                valid, ns, rev = self.graph.edge_evidence(edge, **prefix)
                if not valid:
                    continue
                dst = nodes.get(edge.dst_id).resolve_snapshot(**prefix)
                if edge.edge_kind == EDGE_REASONING_PRIOR:
                    bonus = 0.7 * edge.weight
                    if (bonus, -ns, -rev) > (prior_score, -prior_ns, -prior_rev):
                        prior_score, prior_ns, prior_rev = bonus, ns, rev
                elif _tokenize(dst.label) & (q_tokens | set(SUPPORT_SURFACE_KEYWORDS)):
                    bonus = edge.weight
                else:
                    continue
                if (bonus, -ns, -rev) > (relation, -relation_ns, -relation_rev):
                    relation, relation_ns, relation_rev = bonus, ns, rev
            prox, has_space = spatial_feature(nid)
            spatial_ns = spatial.get(nid, (0.0, 0))[1]
            stamp = max(stamp, spatial_ns, relation_ns, prior_ns)
            revision = max(revision, relation_rev, prior_rev)
            extent_match = 0.0
            has_extent = target_extent_xyz is not None and snap.extent_xyz is not None
            if has_extent:
                target = np.asarray(target_extent_xyz)
                extent_match = math.exp(-np.linalg.norm(target - snap.extent_xyz)
                                        / max(0.25, np.linalg.norm(target)))
            feat = RerankCandidateFeatures(nid, appearance.get(nid, 0), lexical, desc,
                                           prox, relation, extent_match, snap.view_quality_score)
            raw = fuse(nid, feat.as_array(), (nid in appearance, bool(q_tokens and snap.label),
                       bool(q_tokens and snap.description), has_space, relation > 0,
                       has_extent, snap.view_quality_score > 0), prior_score)
            if raw is None:
                if hit.hop == 0:
                    continue
                # 目标查询的间接命中须有从语义种子出发的图边证据。
                if goal_directed and (not hit.via_edge_kinds or hit.path[0] not in seed_scores):
                    continue
            rank_score = raw if raw is not None else 0.0
            rerank_score = min(1.0, rank_score)
            score = min(1.0, hit.score if raw is None else 0.55 * rerank_score + 0.45 * hit.score)
            own_semantic_score = max(appearance.get(nid, 0.0), lexical, desc, prior_score)
            cand = RetrievalCandidate(
                entity_id=nid, label=snap.label, observation_id=snap.observation_id,
                submap_id=snap.submap_id, score=score, rerank_score=rerank_score,
                semantic_matched=bool(own_semantic_score >= _MIN_SEMANTIC_RELEVANCE),
                world_xyz=tuple(map(float, xyz)) if xyz is not None else None,
                hop=hit.hop, via_edge_kinds=hit.via_edge_kinds, features=feat,
                description=snap.description, learned_ns=stamp, required_revision=revision,
                appearance_observation_id=visual_observation.get(nid) or visual_observation.get(hit.path[0]))
            scored_entries.append((score, rank_score, nid, cand, stamp, coord_rev))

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
                    nodes.get(group), **prefix)
                stamp = max(cand.learned_ns, active[group][cand.observation_id], snap.ts_ns, ns)
                cand = replace(cand, entity_id=group, label=snap.label,
                               world_xyz=tuple(map(float, xyz)) if xyz is not None else None,
                               submap_id=snap.submap_id, description=snap.description,
                               features=replace(cand.features, candidate_id=group),
                               learned_ns=stamp,
                               required_revision=max(cand.required_revision, coord_rev, snap.pose_revision))
                item = (cand.score, item[1], group, cand, stamp, coord_rev)
            groups.setdefault(group, item)
        top_entries = list(groups.values())[:top_k]
        candidates = [item[3] for item in top_entries]
        emitted: list[SceneDelta] = []

        for _, _, _, cand, cand_evidence_ns, resolved_pose_rev in top_entries:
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
            abstain_reason='no_semantic_match' if goal_directed and not candidates else None,
        )
