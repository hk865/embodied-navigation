"""Unified CPU retriever combining Tree + 4-Edge Graph + Reranker + SceneDelta."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Iterable, Sequence

import numpy as np

from ..causal_memory import CausalMemoryLedger
from ..hybrid_store import HybridObjectRecord, HybridSceneStore, SkeletonEdge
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
    _label_strict_match,
    _tokenize,
    _transform_point,
)
from .graph import (
    DiffusionHit,
    GraphEdge,
    GraphNode,
    NodeStateSnapshot,
    SpatioTemporalMemoryGraph,
)
from .indices import AppearanceMatrixIndex, SubmapLocalVoxelIndex
from .tree import HierarchicalMemoryTree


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
        self._submap_revs: dict[str, int] = {}
        self._obs_to_entities: dict[str, list[str]] = {}
        self._obs_instances: dict[str, set[str]] = {}
        self._obs_by_id: dict[str, dict[str, Any]] = {}
        self._obs_T_submap: dict[str, np.ndarray] = {}
        self._obs_seg_id: dict[str, str] = {}
        self._app_key_to_entity: dict[str, str] = {}
        self._crop_to_entity: dict[tuple[str, str], str] = {}
        self._submap_poses: dict[str, tuple[int, np.ndarray]] = {}
        self._submap_pose_pub_ns: dict[str, int] = {}
        self._ledger_instance_nids: set[str] = set()
        self._hybrid_obj_to_nid: dict[str, str] = {}

    def sync_from_sources(
        self,
        ledger: CausalMemoryLedger,
        *,
        hybrid_store: HybridSceneStore | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        appearance_edge_threshold: float = 0.82,
        max_cross_view_neighbors: int = 5,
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

        # Resolve ALL historical submap pose revisions up to (as_of_ns, pose_revision)
        # so retrospective queries stay accurate even if synced first at a higher revision.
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

        # Resolve effective submap pose map (revision, 4x4 matrix) preserving per-submap published_ns.
        max_rev = self._last_pose_revision
        updated_submaps: dict[str, tuple[int, np.ndarray]] = {}
        changed_loop_submaps: dict[str, tuple[int, np.ndarray, int]] = {}
        for sid, srev in submap_poses_raw.items():
            rev_val = int(srev["pose_revision"])
            pub_ns = int(srev.get("published_ns", 0))
            T_ws = np.asarray(srev["T_world_submap"], dtype=np.float64).reshape(4, 4).copy()
            max_rev = max(max_rev, rev_val)
            updated_submaps[sid] = (rev_val, T_ws)
            self._submap_pose_pub_ns[sid] = pub_ns
            prev_rev = self._submap_revs.get(sid)
            if prev_rev is not None and rev_val > prev_rev:
                changed_loop_submaps[sid] = (rev_val, T_ws, pub_ns)
            self._submap_revs[sid] = max(prev_rev if prev_rev is not None else -1, rev_val)
            self.voxel_index.set_submap_pose(
                sid, T_ws, pose_revision=rev_val, published_ns=pub_ns
            )
            self.graph.set_submap_pose(
                sid, T_ws, pose_revision=rev_val, published_ns=pub_ns
            )
        self._submap_poses.update(updated_submaps)

        # Ensure root building node exists.
        self.tree.add_node(
            node_id="building:main",
            level="building",
            label="building",
            created_ns=0,
        )

        # Sync observation nodes & room-partitioned trajectory_segment tree nodes.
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
            floor_id = f"floor:{floor_label}"
            room_id = f"room:{room_label}"
            seg_id = f"segment:{submap_id}:{room_id}"
            self._obs_seg_id[oid] = seg_id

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

        # Edge Type 1: SE(3)-invariant odometry/temporal trajectory chain (incremental).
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
                w = float(max(0.25, math.exp(-0.15 * step_dist)))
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

        # Sync ALL causal history links per instance so earlier observations are preserved.
        for inst in instances_raw:
            iid = str(inst["instance_id"])
            inst_nid = f"inst:{iid}"
            self._ledger_instance_nids.add(inst_nid)
            history = sorted(
                inst.get("history", ()),
                key=lambda h: (int(h.get("learned_ns", 0)), int(h.get("timestamp_ns", 0))),
            )
            for link in history:
                oid = str(link["observation_id"])
                obs = obs_by_id.get(oid) or self._obs_by_id.get(oid)
                if obs is None:
                    continue
                learned_ns = int(link["learned_ns"])
                if as_of_ns is not None and learned_ns > int(as_of_ns):
                    continue

                self._obs_instances.setdefault(oid, set()).add(inst_nid)
                self._obs_to_entities.setdefault(oid, [])
                if inst_nid not in self._obs_to_entities[oid]:
                    self._obs_to_entities[oid].append(inst_nid)
                app_key = link.get("appearance_key")
                if app_key:
                    self._app_key_to_entity[str(app_key)] = inst_nid
                    if "::" in str(app_key):
                        _, cid = str(app_key).split("::", 1)
                        self._crop_to_entity[(oid, cid)] = inst_nid

                submap_id = str(obs.get("submap_id") or "submap:default")
                T_submap_obs = self._obs_T_submap.get(oid, np.eye(4, dtype=np.float64))
                local_center = np.asarray(
                    link["local_center_xyz"], dtype=np.float64
                ).reshape(3)
                p_submap = _transform_point(T_submap_obs, local_center)
                T_ws = self.graph.resolve_submap_pose(
                    submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                world_xyz = (
                    _transform_point(T_ws, p_submap) if T_ws is not None else None
                )
                extent = tuple(
                    float(v) for v in link.get("local_extent_xyz", (0.3, 0.3, 0.3))
                )
                lbl = str(link.get("label") or inst["label"])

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
                        world_xyz=world_xyz,
                        extent_xyz=(extent[0], extent[1], extent[2]),
                    )
                )
                self.voxel_index.upsert_entity(
                    entity_id=inst_nid,
                    submap_id=submap_id,
                    p_submap=p_submap,
                    radius_m=max(0.2, 0.5 * max(extent[0], extent[1], extent[2])),
                    learned_ns=learned_ns,
                    pose_revision=0,
                )
                seg_id = self._obs_seg_id.get(oid, "")
                parent_ids = (seg_id,) if seg_id and seg_id in self.tree._nodes else ()
                self.tree.add_node(
                    node_id=inst_nid,
                    level="leaf",
                    label=lbl,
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
                            pose_revision=0,
                            distance_m=float(np.linalg.norm(local_center)),
                        ),
                        bidirectional=True,
                    )

        if hybrid_store is not None:
            self._sync_hybrid_store(
                hybrid_store,
                obs_by_id=obs_by_id,
                as_of_ns=as_of_ns,
                pose_revision=pose_revision,
            )

        # Unambiguous observation->entity map (only when 1 entity observed per obs).
        obs_single_entity = {
            oid: next(iter(eids))
            for oid, eids in self._obs_instances.items()
            if len(eids) == 1
        }
        # Sync appearance vectors (pure visual, zero recompute).
        added_apps = self.appearance_index.sync_from_ledger(
            ledger,
            as_of_ns=as_of_ns,
            entity_by_observation=obs_single_entity,
            entity_by_appearance_key=self._app_key_to_entity,
            entity_by_crop=self._crop_to_entity,
        )

        # Edge Type 3: Cross-view appearance association edges across observations.
        if added_apps > 0 or self.appearance_index.last_rebound_count > 0:
            self._build_appearance_cross_view_edges(
                as_of_ns=as_of_ns,
                min_similarity=appearance_edge_threshold,
                max_neighbors=max_cross_view_neighbors,
            )

        # Edge Type 4: Reasoning prior & semantic intuition edges (including stale invalidation).
        for prior in priors_raw:
            learned_ns = int(prior["learned_ns"])
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue
            pid = str(prior["prior_id"])
            edge_id = f"prior_edge:{pid}"
            oid = str(prior["observation_id"])
            prior_kind = str(prior.get("prior_kind", ""))
            prior_lbl = str(prior.get("label", "")).strip()
            seg_id = self._obs_seg_id.get(oid, "")
            is_stale = bool(prior.get("stale", False))
            if is_stale:
                self.graph.mark_edge_stale(edge_id, stale_since_ns=learned_ns)
                if prior_kind == "room_hypothesis" and prior_lbl and seg_id:
                    hint_room_id = f"room:{prior_lbl}"
                    if (hint_room_id, seg_id) in self.tree._edge_created_ns:
                        self.tree.mark_link_stale(
                            parent_id=hint_room_id,
                            child_id=seg_id,
                            stale_since_ns=learned_ns,
                        )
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
                    pose_revision=int(prior.get("map_revision", 0)),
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
                        weight=float(max(0.1, min(1.0, float(prior["score"])))),
                        learned_ns=learned_ns,
                        pose_revision=int(prior.get("map_revision", 0)),
                        stale=False,
                        metadata={"prior_kind": prior_kind},
                    ),
                    bidirectional=True,
                )
            if prior_kind == "room_hypothesis" and prior_lbl:
                obs_rec = obs_by_id.get(oid) or self._obs_by_id.get(oid)
                meta = (obs_rec.get("metadata") or {}) if obs_rec is not None else {}
                floor_label = str(meta.get("floor_label", "")).strip() or "floor_0"
                floor_id = f"floor:{floor_label}"
                if floor_id not in self.tree._nodes:
                    self.tree.add_node(
                        node_id=floor_id,
                        level="floor",
                        label=floor_label,
                        created_ns=learned_ns,
                        parent_ids=("building:main",),
                    )
                hint_room_id = f"room:{prior_lbl}"
                self.tree.add_node(
                    node_id=hint_room_id,
                    level="room",
                    label=prior_lbl,
                    created_ns=learned_ns,
                    submap_id=str(prior["submap_id"]),
                )
                self.tree.link_parent(
                    child_id=hint_room_id,
                    parent_id=floor_id,
                    created_ns=learned_ns,
                )
                if seg_id and seg_id in self.tree._nodes:
                    self.tree.link_parent(
                        child_id=seg_id,
                        parent_id=hint_room_id,
                        created_ns=learned_ns,
                    )
        # Propagate stale status even if ledger._priors was mutated in place outside query_prefix.
        for pid, p_rec in ledger._priors.items():
            if getattr(p_rec, "stale", False):
                p_ns = int(getattr(p_rec, "learned_ns", 0))
                if as_of_ns is None or p_ns <= int(as_of_ns):
                    self.graph.mark_edge_stale(f"prior_edge:{pid}", stale_since_ns=p_ns)

        # Trigger per-submap loop-closure spatial reprojection preserving per-submap published_ns.
        if changed_loop_submaps:
            self.voxel_index.on_loop_closure(changed_loop_submaps, published_ns=None)
            graph_submap_updates = {
                sid: (rev, T_ws, self._submap_pose_pub_ns.get(sid, 0))
                for sid, (rev, T_ws) in self._submap_poses.items()
            }
            self.graph.on_loop_closure(
                graph_submap_updates, pose_revision=max_rev, published_ns=None
            )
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
        self,
        hybrid_store: HybridSceneStore,
        *,
        obs_by_id: dict[str, dict[str, Any]],
        as_of_ns: int | None,
        pose_revision: int | None,
    ) -> None:
        objects_iter: Iterable[HybridObjectRecord] = (
            hybrid_store.objects.values()
            if isinstance(hybrid_store.objects, dict)
            else hybrid_store.objects
        )
        for obj in objects_iter:
            anchor_oid = str(getattr(obj, "anchor_observation_id", "") or "")
            if anchor_oid:
                anchor_obs = obs_by_id.get(anchor_oid) or self._obs_by_id.get(anchor_oid)
                if anchor_obs is None:
                    continue
                anchor_ts = int(anchor_obs["timestamp_ns"])
                if as_of_ns is not None and anchor_ts > int(as_of_ns):
                    continue
                learned_ns = max(anchor_ts, int(getattr(obj, "learned_ns", anchor_ts)))
            else:
                learned_ns = int(getattr(obj, "learned_ns", getattr(obj, "timestamp_ns", 0)))
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue

            raw_oid = str(obj.object_id)
            cand_inst = f"inst:{raw_oid}"
            if raw_oid.startswith("geom_") or cand_inst in self._ledger_instance_nids:
                eid = f"geom:{raw_oid}"
            else:
                eid = cand_inst
            self._hybrid_obj_to_nid[raw_oid] = eid
            submap_id = getattr(obj, "submap_id", "submap:default") or "submap:default"
            center_anchor = np.asarray(
                getattr(obj, "center_anchor_xyz", getattr(obj, "center_world_xyz", (0.0, 0.0, 0.0))),
                dtype=np.float64,
            ).reshape(3)
            T_submap_obs = (
                self._obs_T_submap.get(anchor_oid, np.eye(4, dtype=np.float64))
                if anchor_oid
                else np.eye(4, dtype=np.float64)
            )
            p_submap = _transform_point(T_submap_obs, center_anchor)
            T_ws = self.graph.resolve_submap_pose(
                submap_id, as_of_ns=as_of_ns, pose_revision=pose_revision
            )
            world_xyz = (
                _transform_point(T_ws, p_submap)
                if T_ws is not None
                else (
                    None
                    if self.graph._submap_pose_history.get(submap_id)
                    else np.asarray(
                        getattr(obj, "center_world_xyz", p_submap), dtype=np.float64
                    ).reshape(3)
                )
            )
            lbl = str(
                getattr(obj, "semantic_label", None)
                or getattr(obj, "geometric_category", obj.object_id)
            )
            extent = getattr(obj, "obb_extent_lwh_m", None)
            radius_m = (
                max(0.25, 0.5 * max(float(v) for v in extent))
                if extent is not None
                else 0.35
            )
            self.graph.upsert_node(
                GraphNode(
                    node_id=eid,
                    node_kind="instance",
                    label=lbl,
                    submap_id=submap_id,
                    observation_id=anchor_oid,
                    created_ns=learned_ns,
                    pose_revision=0,
                    p_submap=p_submap,
                    world_xyz=world_xyz,
                    extent_xyz=extent,
                )
            )
            self.voxel_index.upsert_entity(
                entity_id=eid,
                submap_id=submap_id,
                p_submap=p_submap,
                radius_m=radius_m,
                learned_ns=learned_ns,
                pose_revision=0,
            )
            seg_id = self._obs_seg_id.get(anchor_oid, "") if anchor_oid else ""
            parent_ids = (seg_id,) if seg_id and seg_id in self.tree._nodes else ()
            self.tree.add_node(
                node_id=eid,
                level="leaf",
                label=lbl,
                created_ns=learned_ns,
                parent_ids=parent_ids,
                submap_id=submap_id,
                observation_id=anchor_oid,
            )

        skel_iter: Iterable[SkeletonEdge] = (
            hybrid_store.skeleton_edges.values()
            if isinstance(hybrid_store.skeleton_edges, dict)
            else hybrid_store.skeleton_edges
        )
        for idx, edge in enumerate(skel_iter):
            anchor_oid = str(getattr(edge, "anchor_observation_id", "") or "")
            if anchor_oid:
                anchor_obs = obs_by_id.get(anchor_oid) or self._obs_by_id.get(anchor_oid)
                if anchor_obs is None:
                    continue
                anchor_ts = int(anchor_obs["timestamp_ns"])
                if as_of_ns is not None and anchor_ts > int(as_of_ns):
                    continue
                learned_ns = max(anchor_ts, int(getattr(edge, "learned_ns", anchor_ts)))
            else:
                learned_ns = int(getattr(edge, "learned_ns", 0))
            if as_of_ns is not None and learned_ns > int(as_of_ns):
                continue

            src = self._hybrid_obj_to_nid.get(str(edge.parent_id), f"inst:{edge.parent_id}")
            dst = self._hybrid_obj_to_nid.get(str(edge.child_id), f"inst:{edge.child_id}")
            if src in self.graph._nodes and dst in self.graph._nodes:
                src_node = self.graph._nodes[src]
                dst_node = self.graph._nodes[dst]
                src_xyz, _ = self.graph.resolve_node_world_xyz(
                    src_node, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                dst_xyz, _ = self.graph.resolve_node_world_xyz(
                    dst_node, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                if src_xyz is not None and dst_xyz is not None:
                    dist_m = float(np.linalg.norm(src_xyz - dst_xyz))
                    is_valid = dist_m <= self.graph._max_topo_distance_m
                else:
                    dist_m = float(edge.clearance_m) if edge.clearance_m is not None else 1.0
                    is_valid = True
                self.graph.add_edge(
                    GraphEdge(
                        edge_id=f"topo_skel:{idx}:{edge.parent_id}->{edge.child_id}",
                        src_id=src,
                        dst_id=dst,
                        edge_kind=EDGE_TOPO_ADJACENCY,
                        weight=0.85,
                        learned_ns=learned_ns,
                        pose_revision=0,
                        distance_m=dist_m,
                        valid=is_valid,
                        metadata={"relation": str(edge.relation)},
                        distance_gated=True,
                    ),
                    bidirectional=True,
                )

    def _build_appearance_cross_view_edges(
        self,
        *,
        as_of_ns: int | None,
        min_similarity: float,
        max_neighbors: int = 5,
    ) -> None:
        mat = self.appearance_index._ensure_matrix()
        if mat is None or mat.shape[0] < 2:
            return
        sim_mat = mat @ mat.T
        keys = self.appearance_index._ordered_keys
        entries = [self.appearance_index._entries[k] for k in keys]
        ordered_valid = sorted(
            (
                idx
                for idx, entry in enumerate(entries)
                if as_of_ns is None or int(entry.produced_ns) <= int(as_of_ns)
            ),
            key=lambda idx: (int(entries[idx].produced_ns), entries[idx].appearance_key),
        )
        max_k = int(max_neighbors)
        selected_pairs: set[tuple[int, int]] = set()
        for pos, i in enumerate(ordered_valid):
            ei = entries[i]
            cands: list[tuple[float, int]] = []
            for prev_pos in range(pos):
                j = ordered_valid[prev_pos]
                ej = entries[j]
                if ei.feature_model_ver != ej.feature_model_ver:
                    continue
                if ei.observation_id == ej.observation_id:
                    continue
                sim = float(sim_mat[i, j])
                if sim < float(min_similarity):
                    continue
                cands.append((sim, j))
            if max_k > 0 and len(cands) > max_k:
                cands.sort(key=lambda item: (-item[0], entries[item[1]].appearance_key))
                cands = cands[:max_k]
            for _, j in cands:
                selected_pairs.add((j, i) if j < i else (i, j))

        for i, j in sorted(selected_pairs):
            ei = entries[i]
            ej = entries[j]
            sim = float(sim_mat[i, j])
            obs_src = f"obs:{ei.observation_id}"
            obs_dst = f"obs:{ej.observation_id}"
            w = min(1.0, max(0.0, sim))
            t0 = max(ei.produced_ns, ej.produced_ns)

            # Collect monotonic change-point timestamps >= t0 across both entries'
            # binding histories so every causal interval [t_k, t_{k+1}) is immutable.
            cps: set[int] = {t0}
            for ts, _ in ei.binding_history:
                if as_of_ns is None or int(ts) <= int(as_of_ns):
                    if int(ts) >= t0:
                        cps.add(int(ts))
            for ts, _ in ej.binding_history:
                if as_of_ns is None or int(ts) <= int(as_of_ns):
                    if int(ts) >= t0:
                        cps.add(int(ts))
            sorted_cps = sorted(cps)

            for idx_cp, t_k in enumerate(sorted_cps):
                ent_i = self.appearance_index.entity_id_at(ei, t_k)
                ent_j = self.appearance_index.entity_id_at(ej, t_k)
                src_k = ent_i if ent_i else obs_src
                dst_k = ent_j if ent_j else obs_dst
                next_cp = (
                    sorted_cps[idx_cp + 1] if idx_cp + 1 < len(sorted_cps) else None
                )
                seg_edge_id = f"app:seg:{t_k}:{ei.appearance_key}<->{ej.appearance_key}"
                if (
                    src_k != dst_k
                    and src_k in self.graph._nodes
                    and dst_k in self.graph._nodes
                ):
                    existing_seg = self.graph._edges.get(seg_edge_id)
                    if (
                        existing_seg is None
                        or existing_seg.src_id != src_k
                        or existing_seg.dst_id != dst_k
                    ):
                        self.graph.add_edge(
                            GraphEdge(
                                edge_id=seg_edge_id,
                                src_id=src_k,
                                dst_id=dst_k,
                                edge_kind=EDGE_APPEARANCE_CROSS_VIEW,
                                weight=w,
                                learned_ns=t_k,
                                pose_revision=0,
                                stale=next_cp is not None,
                                stale_since_ns=next_cp,
                            ),
                            bidirectional=True,
                        )
                    elif next_cp is not None:
                        self.graph.mark_edge_stale(seg_edge_id, stale_since_ns=next_cp)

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

        pruned_set = set(prune_res.leaf_ids)
        allowed_obs_ids = {
            self.tree._nodes[nid].observation_id
            for nid in pruned_set
            if nid in self.tree._nodes and self.tree._nodes[nid].observation_id
        }

        # 2. Entry recall (exact O(Nd) appearance + lexical + submap-local voxel proximity).
        seed_scores: dict[str, float] = {}
        seed_evidence_ns: dict[str, int] = {}
        app_cos_by_node: dict[str, float] = {}
        if query_visual_vec is not None and self.appearance_index.size > 0:
            app_hits = self.appearance_index.search(
                query_visual_vec,
                as_of_ns=as_of_ns,
                top_k=max(16, top_k * 3),
                allowed_observation_ids=allowed_obs_ids if allowed_obs_ids else None,
            )
            for entry, cos_sim in app_hits:
                eff_eid = self.appearance_index.entity_id_at(entry, as_of_ns)
                target_nids = [eff_eid] if eff_eid else [f"obs:{entry.observation_id}"]
                ev_t = max(
                    int(entry.produced_ns),
                    int(entry.entity_learned_ns) if eff_eid else 0,
                )
                for nid in target_nids:
                    if nid in self.graph._nodes:
                        app_cos_by_node[nid] = max(app_cos_by_node.get(nid, 0.0), float(cos_sim))
                        seed_scores[nid] = max(seed_scores.get(nid, 0.0), 0.7 * float(cos_sim))
                        seed_evidence_ns[nid] = max(
                            seed_evidence_ns.get(nid, 0), ev_t
                        )

        q_tokens = _tokenize(query_text)
        for nid in pruned_set:
            gnode = self.graph._nodes.get(nid)
            if gnode is None:
                continue
            snap = gnode.resolve_snapshot(as_of_ns=as_of_ns, pose_revision=pose_revision)
            if snap is None:
                continue
            lscore = _label_match_score(query_text, snap.label)
            if _label_strict_match(query_text, snap.label):
                lscore = max(lscore, 1.0)
            desc_tokens = _tokenize(snap.description)
            dscore = (
                float(len(q_tokens.intersection(desc_tokens)))
                / float(max(1, len(q_tokens)))
                if q_tokens and desc_tokens
                else 0.0
            )
            combined = 0.65 * lscore + 0.35 * dscore
            if combined > 0.1:
                seed_scores[nid] = max(seed_scores.get(nid, 0.0), combined)
                seed_evidence_ns[nid] = max(seed_evidence_ns.get(nid, 0), int(snap.ts_ns))

        voxel_dist_by_node: dict[str, float] = {}
        voxel_allowed = (
            pruned_set if (not prune_res.fallback_triggered and pruned_set) else None
        )
        if query_world_xyz is not None:
            for eid, dist_m, v_learned_ns in self.voxel_index.query_radius(
                query_world_xyz,
                radius_m=4.5,
                as_of_ns=as_of_ns,
                pose_revision=pose_revision,
                allowed_entity_ids=voxel_allowed,
            ):
                voxel_dist_by_node[eid] = dist_m
                prox = math.exp(-0.35 * dist_m)
                seed_scores[eid] = max(seed_scores.get(eid, 0.0), 0.45 * prox)
                seed_evidence_ns[eid] = max(seed_evidence_ns.get(eid, 0), int(v_learned_ns))

        # 3. Bounded h-hop graph diffusion over all 4 edge types.
        diffused = self.graph.diffuse(
            seed_scores,
            max_hops=max_hops,
            as_of_ns=as_of_ns,
            max_pose_revision=pose_revision,
            seed_evidence_ns=seed_evidence_ns,
        )

        # 4. Feature construction & same-room reranking (strict causal filtering on edges).
        feature_list: list[RerankCandidateFeatures] = []
        candidate_meta: dict[
            str, tuple[GraphNode, NodeStateSnapshot, np.ndarray | None, DiffusionHit, int, int]
        ] = {}

        for nid, hit in diffused.items():
            gnode = self.graph._nodes.get(nid)
            if gnode is None or gnode.node_kind not in ("instance", "observation"):
                continue
            world_xyz_arr, snap, resolved_pose_rev, pose_pub_ns = (
                self.graph.resolve_node_world_xyz_with_meta(
                    gnode, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
            )
            if snap is None:
                continue
            if (
                not prune_res.fallback_triggered
                and pruned_set
                and nid in self.tree._nodes
                and nid not in pruned_set
                and hit.hop == 0
            ):
                continue

            lbl_score = _label_match_score(query_text, snap.label)
            desc_tokens = _tokenize(snap.description)
            desc_score = (
                float(len(q_tokens.intersection(desc_tokens)))
                / float(max(1, len(q_tokens)))
                if q_tokens and desc_tokens
                else 0.0
            )
            topo_bonus = 0.0
            cand_evidence_ns = max(
                int(hit.evidence_ns), int(snap.ts_ns), int(pose_pub_ns)
            )
            for eid in self.graph._adj.get(nid, ()):
                edge = self.graph._edges[eid]
                edge_ok, edge_ev_ns = self.graph._edge_validity_and_evidence_ns(
                    edge, as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                if not edge_ok:
                    continue
                dst = self.graph._nodes.get(edge.dst_id)
                if dst is None:
                    continue
                dst_snap = dst.resolve_snapshot(
                    as_of_ns=as_of_ns, pose_revision=pose_revision
                )
                if dst_snap is None:
                    continue
                if edge.edge_kind == EDGE_TOPO_ADJACENCY:
                    if (
                        any(kw in dst_snap.label.lower() for kw in SUPPORT_SURFACE_KEYWORDS)
                        or any(tok in dst_snap.label.lower() for tok in q_tokens)
                    ):
                        topo_bonus = max(topo_bonus, float(edge.weight))
                        cand_evidence_ns = max(cand_evidence_ns, int(edge_ev_ns))
                elif edge.edge_kind == EDGE_REASONING_PRIOR:
                    topo_bonus = max(topo_bonus, 0.7 * float(edge.weight))
                    cand_evidence_ns = max(cand_evidence_ns, int(edge_ev_ns))

            prox_score = 0.0
            if nid in voxel_dist_by_node:
                prox_score = math.exp(-0.35 * voxel_dist_by_node[nid])
            elif hit.hop > 0:
                prox_score = max(0.0, 1.0 - 0.3 * float(hit.hop))

            extent_match = 0.0
            if target_extent_xyz is not None and snap.extent_xyz is not None:
                a = np.asarray(target_extent_xyz, dtype=np.float64)
                b = np.asarray(snap.extent_xyz, dtype=np.float64)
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
                view_quality_score=float(snap.view_quality_score),
            )
            feature_list.append(feat)
            candidate_meta[nid] = (
                gnode,
                snap,
                world_xyz_arr,
                hit,
                cand_evidence_ns,
                resolved_pose_rev,
            )

        reranked = self.reranker.rerank(feature_list)
        feat_by_id = {f.candidate_id: f for f in feature_list}

        scored_entries: list[tuple[float, float, str, RetrievalCandidate, int, int]] = []
        for feat_obj, rerank_score in reranked:
            feat_id = feat_obj.candidate_id
            (
                gnode,
                snap,
                world_xyz_arr,
                hit,
                cand_evidence_ns,
                resolved_pose_rev,
            ) = candidate_meta[feat_id]
            wxyz = (
                (float(world_xyz_arr[0]), float(world_xyz_arr[1]), float(world_xyz_arr[2]))
                if world_xyz_arr is not None
                else None
            )
            combined_score = 0.55 * float(rerank_score) + 0.45 * float(hit.score)
            cand = RetrievalCandidate(
                entity_id=gnode.node_id,
                label=snap.label,
                observation_id=snap.observation_id,
                submap_id=snap.submap_id,
                score=float(combined_score),
                rerank_score=float(rerank_score),
                world_xyz=wxyz,
                hop=hit.hop,
                via_edge_kinds=hit.via_edge_kinds,
                features=feat_by_id[feat_id],
                description=snap.description,
            )
            scored_entries.append(
                (
                    float(combined_score),
                    float(rerank_score),
                    gnode.node_id,
                    cand,
                    cand_evidence_ns,
                    resolved_pose_rev,
                )
            )

        scored_entries.sort(key=lambda item: (-item[0], -item[1], item[2]))
        top_entries = scored_entries[: int(top_k)]
        candidates = [item[3] for item in top_entries]
        emitted: list[SceneDelta] = []

        for _, _, _, cand, cand_evidence_ns, resolved_pose_rev in top_entries:
            if emit_deltas and cand.observation_id:
                obs_rec = self._obs_by_id.get(cand.observation_id)
                obs_ts = int(obs_rec["timestamp_ns"]) if obs_rec is not None else int(cand_evidence_ns)
                delta_learned = max(obs_ts, int(cand_evidence_ns))
                delta_rev = int(resolved_pose_rev)
                emitted.append(
                    self.delta_stream.emit(
                        delta_kind="target_candidate",
                        entity_id=cand.entity_id,
                        label=cand.label,
                        observation_id=cand.observation_id,
                        pose_revision=delta_rev,
                        timestamp_ns=obs_ts,
                        learned_ns=delta_learned,
                        confidence=min(1.0, max(0.0, cand.score)),
                        reason="retrieval_hit",
                        world_xyz=cand.world_xyz,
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
