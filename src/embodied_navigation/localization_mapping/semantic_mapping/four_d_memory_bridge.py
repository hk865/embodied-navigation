"""在同一位姿修订下将四维轨迹状态转换为检索索引、场景变化与动态占据记录。"""

from __future__ import annotations

from embodied_navigation.common.geometry import point_to_segment_dist_2d

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .anchor_contracts import DynamicTrackTagRecord
from .four_d_tracking import FourDInstanceSnapshot, FourDObjectTracker
from .scene_delta import SceneDelta, SceneDeltaStream
from .tree_graph_retrieval import GraphNode, TreeGraphRetriever

FOUR_D_MEMORY_BRIDGE_SCHEMA = "embodied_navigation.four_d_memory_bridge.v1"

_VALID_ARB_SOURCES = frozenset({"lidar_measured", "vision_updated", "predicted"})
_VALID_ARB_OCCUPANCIES = frozenset({"unknown", "occupied", "free"})


def _is_corridor_blocking(
    pos_xyz: Sequence[float],
    *,
    robot_xyz_m: Sequence[float] | None,
    goal_xyz_m: Sequence[float] | None,
    extent_xyz: Sequence[float] | None = None,
    corridor_half_width_m: float = 0.75,
    corridor_block_distance_m: float = 3.5,
) -> tuple[float | None, bool]:
    if robot_xyz_m is None:
        return None, False
    rx, ry, rz = float(robot_xyz_m[0]), float(robot_xyz_m[1]), float(robot_xyz_m[2])
    px, py, pz = float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])
    half_r = 0.0
    if extent_xyz is not None and len(extent_xyz) >= 2:
        half_r = 0.5 * max(float(extent_xyz[0]), float(extent_xyz[1]))
    center_dist = math.hypot(px - rx, py - ry)
    min_dist = max(0.0, center_dist - half_r)
    if abs(pz - rz) > 1.8:
        return min_dist, False
    if goal_xyz_m is None:
        return min_dist, min_dist <= corridor_half_width_m
    gx, gy = float(goal_xyz_m[0]), float(goal_xyz_m[1])
    seg_dist = point_to_segment_dist_2d(px, py, rx, ry, gx, gy)
    blocking = (seg_dist - half_r) <= corridor_half_width_m and min_dist <= corridor_block_distance_m
    return min_dist, blocking


def export_dynamic_occupancy_dicts(
    *,
    imm_records: Sequence[Any] = (),
    four_d_tracker: FourDObjectTracker | None = None,
    as_of_ns: int | None = None,
    pose_revision: int | None = None,
    robot_xyz_m: Sequence[float] | None = None,
    goal_xyz_m: Sequence[float] | None = None,
    corridor_half_width_m: float = 0.75,
    corridor_block_distance_m: float = 3.5,
    default_valid_horizon_s: float = 0.5,
) -> list[dict[str, Any]]:
    """Convert Branch 6 ``DynamicOccupancyRecord`` & Branch 7 active 4D tracks into Branch 2 dicts.

    Enforces strict ``as_of_ns`` causal filtering so future-stamped tracks or delayed
    evidence are never exposed to downstream ``EventDrivenTaskArbiter`` consumers.
    """
    out: list[dict[str, Any]] = []
    seen_track_ids: set[str] = set()
    cutoff_ns = int(as_of_ns) if as_of_ns is not None else None

    for rec in imm_records:
        state_time_s = float(getattr(rec, "state_time_s"))
        last_meas_s = float(getattr(rec, "last_measured_time_s"))
        if cutoff_ns is not None:
            if int(round(state_time_s * 1e9)) > cutoff_ns or int(round(last_meas_s * 1e9)) > cutoff_ns:
                continue

        tid = str(getattr(rec, "track_id")).strip()
        if not tid:
            continue
        raw_occ = str(getattr(rec, "occupancy", "unknown")).strip().lower()
        occ = "free" if raw_occ == "clear" else raw_occ
        if occ not in _VALID_ARB_OCCUPANCIES:
            occ = "unknown"

        raw_src = str(getattr(rec, "source", "lidar_measured")).strip()
        src = raw_src if raw_src in _VALID_ARB_SOURCES else "predicted"

        pos = tuple(float(v) for v in getattr(rec, "position_xyz_m"))
        vel = tuple(float(v) for v in getattr(rec, "velocity_xyz_mps", (0.0, 0.0, 0.0)))
        cov = tuple(float(v) for v in getattr(rec, "covariance", ()))
        valid_until = getattr(rec, "valid_until_s", None)
        valid_until_f = (
            float(valid_until)
            if valid_until is not None
            else state_time_s + float(default_valid_horizon_s)
        )
        raw_dist = getattr(rec, "min_distance_m", None)
        comp_dist, comp_block = _is_corridor_blocking(
            pos,
            robot_xyz_m=robot_xyz_m,
            goal_xyz_m=goal_xyz_m,
            corridor_half_width_m=corridor_half_width_m,
            corridor_block_distance_m=corridor_block_distance_m,
        )
        min_dist = float(raw_dist) if raw_dist is not None else comp_dist
        blocking = bool(getattr(rec, "blocking_corridor", False)) or (
            occ != "free" and comp_block
        )
        conf = float(max(0.0, min(1.0, float(getattr(rec, "confidence", 1.0)))))
        frame_id = str(getattr(rec, "frame_id", "map")).strip() or "map"

        seen_track_ids.add(tid)
        out.append(
            {
                "track_id": tid,
                "frame_id": frame_id,
                "state_time_s": state_time_s,
                "last_measured_time_s": last_meas_s,
                "position_xyz_m": [pos[0], pos[1], pos[2]],
                "velocity_xyz_mps": [vel[0], vel[1], vel[2]],
                "covariance": list(cov),
                "valid_until_s": valid_until_f,
                "source": src,
                "occupancy": occ,
                "min_distance_m": min_dist,
                "blocking_corridor": blocking,
                "confidence": conf,
            }
        )

    if four_d_tracker is not None:
        state = four_d_tracker.query_state(
            as_of_ns=cutoff_ns,
            pose_revision=pose_revision,
            eval_time_ns=cutoff_ns,
        )
        for snap in state["instances"]:
            if snap.last_existence_evidence == "observed_empty_at_old_pose":
                continue
            if (
                snap.last_existence_evidence == "pending_ambiguity"
                and snap.movable_class != "dynamic_agent"
            ):
                continue
            is_active_dynamic = (
                snap.movable_class == "dynamic_agent"
                or snap.current_motion_evidence in ("moving", "occluded_predicted")
                or snap.movable_class == "articulated_part"
            )
            if not is_active_dynamic:
                continue
            if any(tid in seen_track_ids for tid in snap.track_ids):
                continue

            tid = snap.track_ids[-1] if snap.track_ids else f"4d_{snap.instance_id}"
            seen_track_ids.add(tid)
            eval_ns = cutoff_ns if cutoff_ns is not None else snap.last_observation_time_ns
            state_time_s = float(eval_ns) * 1e-9
            last_meas_s = float(snap.last_measured_time_ns) * 1e-9
            pos = snap.predicted_world_center_xyz
            vel = snap.velocity_xyz_mps

            if (
                snap.last_existence_evidence == "present_measured"
                and snap.current_motion_evidence != "occluded_predicted"
            ):
                src = "lidar_measured"
            else:
                src = "predicted"

            if (
                snap.last_existence_evidence == "pending_ambiguity"
                and snap.current_motion_evidence == "unknown"
            ):
                occ = "unknown"
            else:
                occ = "occupied"

            min_dist, blocking = _is_corridor_blocking(
                pos,
                robot_xyz_m=robot_xyz_m,
                goal_xyz_m=goal_xyz_m,
                extent_xyz=snap.extent_xyz,
                corridor_half_width_m=corridor_half_width_m,
                corridor_block_distance_m=corridor_block_distance_m,
            )
            out.append(
                {
                    "track_id": tid,
                    "frame_id": "map",
                    "state_time_s": state_time_s,
                    "last_measured_time_s": last_meas_s,
                    "position_xyz_m": [float(pos[0]), float(pos[1]), float(pos[2])],
                    "velocity_xyz_mps": [float(vel[0]), float(vel[1]), float(vel[2])],
                    "covariance": [],
                    "valid_until_s": state_time_s + float(default_valid_horizon_s),
                    "source": src,
                    "occupancy": occ,
                    "min_distance_m": min_dist,
                    "blocking_corridor": blocking,
                    "confidence": float(max(0.0, min(1.0, snap.confidence))),
                }
            )

    return out


@dataclass
class _SyncedInstanceRecord:
    existence_evidence: str
    pose_revision: int
    world_center_xyz: tuple[float, float, float]
    submap_id: str
    local_center_xyz: tuple[float, float, float]
    existence_changes: tuple[tuple[int, int, bool], ...]
    last_observation_time_ns: int = 0
    last_system_learned_ns: int = 0


class FourDMemoryBridge:
    """Causal bridge syncing 4D instance transitions to ``TreeGraphRetriever`` & ``SceneDeltaStream``."""

    def __init__(
        self,
        *,
        delta_stream: SceneDeltaStream | None = None,
        move_threshold_m: float = 0.22,
    ) -> None:
        self.delta_stream = delta_stream or SceneDeltaStream()
        self.move_threshold_m = float(move_threshold_m)
        self._synced: dict[str, _SyncedInstanceRecord] = {}
        self._emitted_keys: set[tuple[str, str, str, int, str]] = set()
        self._last_pose_revision: int = -1
        self._quarantined_entity_ids: set[str] = set()
        self._dynamic_quarantines: dict[int, tuple[DynamicTrackTagRecord, float | None]] = {}

    def quarantine_entity(self, entity_id: str) -> None:
        """登记需从静态记忆检索中隔离的实体 ID（同时覆盖带/不带 ``inst:`` 前缀写法）。"""
        eid = str(entity_id or "").strip()
        if not eid:
            return
        self._quarantined_entity_ids.add(eid)
        if eid.startswith("inst:"):
            raw = eid[5:]
            if raw:
                self._quarantined_entity_ids.add(raw)
        elif ":" not in eid:
            self._quarantined_entity_ids.add(f"inst:{eid}")

    def is_entity_quarantined(self, entity_id: str) -> bool:
        """判定给定实体 ID 是否已被隔离出静态记忆检索。"""
        eid = str(entity_id or "").strip()
        if not eid:
            return False
        if eid in self._quarantined_entity_ids:
            return True
        raw = eid[5:] if eid.startswith("inst:") else eid
        return raw in self._quarantined_entity_ids or f"inst:{raw}" in self._quarantined_entity_ids

    def register_dynamic_quarantine(
        self,
        records: Sequence[DynamicTrackTagRecord],
        *,
        voxel_size_m: float | None = None,
    ) -> int:
        """登记 Wave 2A 动态隔离区，用于阻止同步与检索泄漏。"""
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

    def is_instance_stale(
        self,
        instance_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> bool:
        key = instance_id[5:] if instance_id.startswith("inst:") else instance_id
        rec = self._synced.get(key)
        if rec is not None:
            for learned_ns, revision, stale in reversed(rec.existence_changes):
                if (as_of_ns is None or learned_ns <= as_of_ns) and (pose_revision is None or revision <= pose_revision):
                    return stale
        return False

    def _emit_once(
        self,
        stream: SceneDeltaStream,
        *,
        instance_id: str,
        delta_kind: str,
        label: str,
        observation_id: str,
        pose_revision: int,
        timestamp_ns: int,
        learned_ns: int,
        confidence: float,
        reason: str,
        world_xyz: tuple[float, float, float],
        entry_id: str,
        action_epoch: int,
        in_fov: bool | None = None,
        occluded: bool | None = None,
        within_range: bool | None = None,
    ) -> SceneDelta | None:
        dedup_key = (instance_id, delta_kind, reason, int(pose_revision), entry_id)
        if dedup_key in self._emitted_keys:
            return None
        delta = stream.emit(
            delta_kind=delta_kind,
            entity_id=f"inst:{instance_id}",
            label=label,
            observation_id=observation_id,
            pose_revision=int(pose_revision),
            timestamp_ns=int(timestamp_ns),
            learned_ns=max(int(timestamp_ns), int(learned_ns)),
            confidence=float(max(0.0, min(1.0, confidence))),
            reason=reason,
            world_xyz=world_xyz,
            action_epoch=int(action_epoch),
            in_fov=in_fov,
            occluded=occluded,
            within_range=within_range,
        )
        self._emitted_keys.add(dedup_key)
        return delta

    def _sync_submap_loop_closures(
        self,
        tracker: FourDObjectTracker,
        retriever: TreeGraphRetriever | None,
        *,
        as_of_ns: int | None,
        pose_revision: int,
        submap_poses: Mapping[str, tuple[int, np.ndarray] | tuple[int, np.ndarray, int]] | None,
    ) -> int:
        if retriever is None:
            return 0
        updates: dict[str, tuple[int, np.ndarray, int]] = {}
        if submap_poses is not None:
            for sid, item in submap_poses.items():
                if len(item) >= 3:
                    rev_i, T_ws, pub_ns = int(item[0]), item[1], int(item[2])
                else:
                    rev_i, T_ws = int(item[0]), item[1]
                    pub_ns = int(as_of_ns) if as_of_ns is not None else 0
                if rev_i <= pose_revision and (as_of_ns is None or pub_ns <= int(as_of_ns)):
                    updates[str(sid)] = (rev_i, np.asarray(T_ws, dtype=np.float64), pub_ns)
        else:
            for revision in tracker.ledger.pose_revisions():
                if revision.pose_revision <= pose_revision and (as_of_ns is None or revision.published_ns <= as_of_ns):
                    updates[revision.submap_id] = (
                        revision.pose_revision, revision.T_world_submap, revision.published_ns,
                    )
        if not updates:
            return 0
        retriever.voxel_index.on_loop_closure(updates, published_ns=None)
        return retriever.graph.on_loop_closure(
            updates, pose_revision=pose_revision, published_ns=None
        )

    def _upsert_retriever_instance(
        self,
        retriever: TreeGraphRetriever,
        snap: FourDInstanceSnapshot,
        *,
        submap_id: str,
        local_center_xyz: tuple[float, float, float],
        pose_revision: int,
        learned_ns: int,
        stale: bool,
    ) -> None:
        inst_nid = f"inst:{snap.instance_id}"
        p_submap = np.asarray(local_center_xyz, dtype=np.float64).reshape(3)
        w_xyz = np.asarray(snap.world_center_xyz, dtype=np.float64).reshape(3)
        obs_id = snap.observation_ids[-1] if snap.observation_ids else f"obs:{snap.instance_id}"
        meta = {
            "existence_evidence": snap.last_existence_evidence,
            "motion_evidence": snap.current_motion_evidence,
            "movable_class": snap.movable_class,
            "stale": stale,
            "pose_revision": int(pose_revision),
            "swapped_with_instance_id": snap.swapped_with_instance_id,
        }
        retriever.graph.upsert_node(
            GraphNode(
                node_id=inst_nid,
                node_kind="instance",
                label=snap.label,
                submap_id=submap_id,
                observation_id=obs_id,
                created_ns=int(learned_ns),
                pose_revision=int(pose_revision),
                p_submap=p_submap,
                world_xyz=w_xyz,
                extent_xyz=snap.extent_xyz,
                view_quality_score=float(snap.confidence),
                metadata=meta,
            )
        )
        retriever.voxel_index.upsert_entity(
            entity_id=inst_nid,
            submap_id=submap_id,
            p_submap=p_submap,
            radius_m=max(0.2, 0.5 * max(snap.extent_xyz)),
            learned_ns=int(learned_ns),
            pose_revision=int(pose_revision),
        )
        retriever.tree.add_node(
            node_id=inst_nid,
            level="leaf",
            label=snap.label,
            created_ns=int(learned_ns),
            parent_ids=retriever.segment_parents_for_observation(obs_id),
            submap_id=submap_id,
            observation_id=obs_id,
            metadata=meta,
        )

    def sync_from_tracker(
        self,
        tracker: FourDObjectTracker,
        *,
        retriever: TreeGraphRetriever | None = None,
        delta_stream: SceneDeltaStream | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        submap_poses: Mapping[str, tuple[int, np.ndarray] | tuple[int, np.ndarray, int]] | None = None,
        action_epoch: int = 0,
    ) -> dict[str, Any]:
        """Synchronize 4D causal instance snapshots into memory graph/tree and ``SceneDeltaStream``."""
        stream = delta_stream or (retriever.delta_stream if retriever is not None else self.delta_stream)

        with tracker.ledger.transaction():
            state = tracker.query_state(
                as_of_ns=as_of_ns,
                pose_revision=pose_revision,
                eval_time_ns=as_of_ns,
            )
            if retriever is not None and self._dynamic_quarantines:
                for q_rec, q_vox_m in self._dynamic_quarantines.values():
                    retriever.register_dynamic_quarantine([q_rec], voxel_size_m=q_vox_m)

            if retriever is not None and tracker.ledger.has_observations:
                retriever.sync_from_sources(
                    tracker.ledger,
                    as_of_ns=as_of_ns,
                    pose_revision=pose_revision,
                )

            rev = int(state["pose_revision"])
            snapshots: list[FourDInstanceSnapshot] = list(state["instances"])

            reprojected = 0
            if submap_poses is not None or rev > self._last_pose_revision:
                reprojected = self._sync_submap_loop_closures(
                    tracker,
                    retriever,
                    as_of_ns=as_of_ns,
                    pose_revision=rev,
                    submap_poses=submap_poses,
                )

        emitted: list[SceneDelta] = []
        marked_stale = 0
        refreshed_nodes = 0

        for snap in snapshots:
            latest = snap.history[-1]
            obs_id = snap.observation_ids[-1] if snap.observation_ids else latest.observation_id
            ts_ns = int(snap.last_observation_time_ns)
            learned_ns = max(ts_ns, int(snap.last_system_learned_ns))
            ev = snap.last_existence_evidence
            inst_nid = f"inst:{snap.instance_id}"
            prev = self._synced.get(snap.instance_id)

            # Enforce per-instance monotonic observation/learned progression so retrospective
            # or out-of-order syncs never emit backward false displacement/stale deltas.
            if prev is not None and (learned_ns, ts_ns, rev) < (
                prev.last_system_learned_ns,
                prev.last_observation_time_ns,
                prev.pose_revision,
            ):
                continue

            # 遮挡与歧义只更新证据，同时保留上次实测锚点用于位移比较。
            unresolved = ev in ("not_visible", "pending_ambiguity")
            keep_anchor = unresolved and prev is not None
            observation = tracker.ledger.get_observation(latest.observation_id)
            anchor = observation.T_submap_obs @ latest.T_submap_obj
            local_center = tuple(anchor[:3, 3])
            current = _SyncedInstanceRecord(
                existence_evidence=ev, pose_revision=rev,
                world_center_xyz=prev.world_center_xyz if keep_anchor else snap.world_center_xyz,
                submap_id=prev.submap_id if keep_anchor else latest.submap_id,
                local_center_xyz=prev.local_center_xyz if keep_anchor else local_center,
                last_observation_time_ns=ts_ns, last_system_learned_ns=learned_ns,
                existence_changes=tuple(
                    (e.system_learned_ns, e.pose_revision, e.last_existence_evidence == "observed_empty_at_old_pose")
                    for e in snap.history if e.last_existence_evidence not in ("not_visible", "pending_ambiguity")
                ),
            )
            # 动态代理（如行人）与落入动态隔离区的实体严禁写入静态检索器，仅由 export_dynamic_occupancy_dicts 供给仲裁器。
            if (
                snap.movable_class == "dynamic_agent"
                or self.is_entity_quarantined(snap.instance_id)
                or self.is_point_in_dynamic_quarantine(snap.world_center_xyz)
            ):
                self.quarantine_entity(snap.instance_id)
                if retriever is not None:
                    retriever.quarantine_entity(inst_nid, as_of_ns=learned_ns)
                self._synced[snap.instance_id] = current
                continue

            if unresolved:
                if retriever is not None:
                    node = retriever.graph.get_node(inst_nid)
                    if node is not None:
                        node.metadata.update(existence_evidence=ev, motion_evidence=snap.current_motion_evidence)
                self._synced[snap.instance_id] = current
                continue

            stale = ev == "observed_empty_at_old_pose"
            if retriever is not None:
                self._upsert_retriever_instance(
                    retriever, snap, submap_id=latest.submap_id,
                    local_center_xyz=local_center, pose_revision=rev,
                    learned_ns=learned_ns, stale=stale,
                )
                refreshed_nodes += int(not stale)
            if ev == "observed_empty_at_old_pose":
                if retriever is not None:
                    retriever.graph.mark_outgoing_edges_stale(inst_nid, stale_since_ns=learned_ns)
                delta = self._emit_once(
                    stream,
                    instance_id=snap.instance_id,
                    delta_kind="target_stale",
                    label=snap.label,
                    observation_id=obs_id,
                    pose_revision=rev,
                    timestamp_ns=ts_ns,
                    learned_ns=learned_ns,
                    confidence=max(0.85, 1.0 - float(snap.confidence)),
                    reason="observed_empty_at_old_pose",
                    world_xyz=snap.world_center_xyz,
                    entry_id=latest.entry_id,
                    action_epoch=action_epoch,
                    in_fov=True,
                    occluded=False,
                    within_range=True,
                )
                if delta is not None:
                    emitted.append(delta)
                    marked_stale += 1
                self._synced[snap.instance_id] = current
                continue

            if ev == "identity_swapped":
                if retriever is not None and snap.swapped_with_instance_id:
                    provisional = retriever.graph.get_node(f"inst:{snap.swapped_with_instance_id}")
                    if provisional is not None:
                        provisional.metadata["swapped_to_instance_id"] = snap.instance_id
                delta = self._emit_once(
                    stream,
                    instance_id=snap.instance_id,
                    delta_kind="target_candidate",
                    label=snap.label,
                    observation_id=obs_id,
                    pose_revision=rev,
                    timestamp_ns=ts_ns,
                    learned_ns=learned_ns,
                    confidence=float(snap.confidence),
                    reason="identity_swapped",
                    world_xyz=snap.world_center_xyz,
                    entry_id=latest.entry_id,
                    action_epoch=action_epoch,
                )
                if delta is not None:
                    emitted.append(delta)
                self._synced[snap.instance_id] = current
                continue

            # ev == "present_measured"
            moved_from_reproj_world: tuple[float, float, float] | None = None
            if prev is not None and snap.movable_class != "dynamic_agent":
                # Resolve previous local center into the CURRENT pose_revision world frame
                # so global loop corrections never pollute old-pose coordinates or trigger false moves.
                T_ws_prev = None
                if retriever is not None:
                    T_ws_prev = retriever.graph.resolve_submap_pose(
                        prev.submap_id, as_of_ns=as_of_ns, pose_revision=rev
                    )
                if T_ws_prev is None:
                    resolved_ledger = tracker.ledger.resolve_submap_pose(
                        prev.submap_id, pose_revision=rev, as_of_ns=as_of_ns
                    )
                    if resolved_ledger is not None:
                        T_ws_prev = resolved_ledger.T_world_submap

                if T_ws_prev is not None:
                    reproj_prev_arr = (
                        T_ws_prev[:3, :3] @ np.asarray(prev.local_center_xyz, dtype=np.float64)
                    ) + T_ws_prev[:3, 3]
                    reproj_prev_world = (
                        float(reproj_prev_arr[0]),
                        float(reproj_prev_arr[1]),
                        float(reproj_prev_arr[2]),
                    )
                else:
                    reproj_prev_world = prev.world_center_xyz

                if prev.submap_id == latest.submap_id:
                    disp_m = float(
                        np.linalg.norm(
                            np.asarray(local_center, dtype=np.float64)
                            - np.asarray(prev.local_center_xyz, dtype=np.float64)
                        )
                    )
                elif T_ws_prev is not None:
                    disp_m = float(
                        np.linalg.norm(
                            np.asarray(snap.world_center_xyz, dtype=np.float64)
                            - np.asarray(reproj_prev_world, dtype=np.float64)
                        )
                    )
                else:
                    disp_m = 0.0
                if disp_m >= self.move_threshold_m:
                    moved_from_reproj_world = reproj_prev_world

            if moved_from_reproj_world is not None:
                stale_delta = self._emit_once(
                    stream,
                    instance_id=snap.instance_id,
                    delta_kind="target_stale",
                    label=snap.label,
                    observation_id=obs_id,
                    pose_revision=rev,
                    timestamp_ns=ts_ns,
                    learned_ns=learned_ns,
                    confidence=float(snap.confidence),
                    reason="moved_from_old_pose",
                    world_xyz=moved_from_reproj_world,
                    entry_id=f"{latest.entry_id}:moved_old",
                    action_epoch=action_epoch,
                )
                if stale_delta is not None:
                    emitted.append(stale_delta)
                    marked_stale += 1

            is_new_or_moved_or_disamb = (
                snap.movable_class != "dynamic_agent"
                and (
                    prev is None
                    or moved_from_reproj_world is not None
                    or prev.existence_evidence == "pending_ambiguity"
                )
            )
            if is_new_or_moved_or_disamb:
                cand_delta = self._emit_once(
                    stream,
                    instance_id=snap.instance_id,
                    delta_kind="target_candidate",
                    label=snap.label,
                    observation_id=obs_id,
                    pose_revision=rev,
                    timestamp_ns=ts_ns,
                    learned_ns=learned_ns,
                    confidence=float(snap.confidence),
                    reason="revisit_confirmed" if prev is not None else "retrieval_hit",
                    world_xyz=snap.world_center_xyz,
                    entry_id=latest.entry_id,
                    action_epoch=action_epoch,
                )
                if cand_delta is not None:
                    emitted.append(cand_delta)
            self._synced[snap.instance_id] = current

        self._last_pose_revision = max(self._last_pose_revision, rev)
        return {
            "schema": FOUR_D_MEMORY_BRIDGE_SCHEMA,
            "pose_revision": rev,
            "instances_synced": len(snapshots),
            "refreshed_nodes": refreshed_nodes,
            "marked_stale": marked_stale,
            "reprojected_edges": reprojected,
            "emitted_deltas": tuple(emitted),
        }

    def retrieve_active_candidates(
        self,
        retriever: TreeGraphRetriever,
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
    ) -> list[Any]:
        """Run ``retriever.retrieve`` and exclude instances marked stale by 4D free-ray clearing."""
        res = retriever.retrieve(
            query_text,
            query_visual_vec=query_visual_vec,
            query_world_xyz=query_world_xyz,
            region_hints=region_hints,
            floor_hints=floor_hints,
            target_extent_xyz=target_extent_xyz,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            max_hops=max_hops,
            top_k=max(top_k, 16),
            emit_deltas=False,
        )
        active = []
        for cand in res.candidates:
            if self.is_entity_quarantined(cand.entity_id) or retriever.is_entity_quarantined(
                cand.entity_id, as_of_ns=as_of_ns
            ):
                continue
            if self.is_instance_stale(
                cand.entity_id, as_of_ns=as_of_ns, pose_revision=pose_revision
            ):
                continue
            gnode = retriever.graph.get_node(cand.entity_id)
            gnode_meta = getattr(gnode, "metadata", None) if gnode is not None else None
            if isinstance(gnode_meta, Mapping):
                if (
                    gnode_meta.get("movable_class") == "dynamic_agent"
                    or gnode_meta.get("quarantined_dynamic") is True
                ):
                    continue
                if gnode_meta.get("stale") is True:
                    if cand.entity_id.removeprefix("inst:") not in self._synced:
                        continue
            if cand.world_xyz is not None and self.is_point_in_dynamic_quarantine(cand.world_xyz):
                continue
            active.append(cand)
            if len(active) >= top_k:
                break
        return active

    @staticmethod
    def export_dynamic_occupancy_dicts(
        *,
        imm_records: Sequence[Any] = (),
        four_d_tracker: FourDObjectTracker | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        robot_xyz_m: Sequence[float] | None = None,
        goal_xyz_m: Sequence[float] | None = None,
        corridor_half_width_m: float = 0.75,
        corridor_block_distance_m: float = 3.5,
        default_valid_horizon_s: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Delegate to module-level ``export_dynamic_occupancy_dicts``."""
        return export_dynamic_occupancy_dicts(
            imm_records=imm_records,
            four_d_tracker=four_d_tracker,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            robot_xyz_m=robot_xyz_m,
            goal_xyz_m=goal_xyz_m,
            corridor_half_width_m=corridor_half_width_m,
            corridor_block_distance_m=corridor_block_distance_m,
            default_valid_horizon_s=default_valid_horizon_s,
        )
