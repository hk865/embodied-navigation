"""在统一因果日志中跟踪物体实例及其运动学状态。"""

from __future__ import annotations

from collections import ChainMap
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..causal_memory import CausalMemoryLedger, ImmutableObservation, InstanceObservationLink
from ..core import validate_rigid_pose
from ..memory_ir import EntityObservationEvent, FourDTrackView, MapEvidenceView
from .history import handoff_entry, track_entries, track_hint, track_transition
from .kinematics import (
    estimate_background_shift,
    evaluate_free_ray_visibility,
    fit_articulated_model_with_heldout_gate,
    fit_person_segmented_skeleton,
    fit_rigid_body_model,
)
from .types import (
    FOUR_D_SCHEMA,
    ArticulatedJointModel,
    BackgroundShiftEstimate,
    FourDInstanceSnapshot,
    FourDObservationInput,
    FourDStateEntry,
    FourDTrackingConfig,
    PersonSegmentedSkeleton,
    RayClearingEvidence,
    RigidBodyModel,
    StaticAnchorObservation,
    _aabb_corners_local,
    _cosine_similarity,
    _l2_normalize_optional,
    _make_pose_from_center,
    _require_nonneg_int,
)

def atomic_tracking(method):
    """关联、延迟消歧和外观写入共用本帧的提交或回滚边界。"""
    @wraps(method)
    def apply(tracker, *args, **kwargs):
        with tracker.tracking_batch() as draft:
            return method(draft, *args, **kwargs)
    return apply


@dataclass
class TrackingAssociations:
    """跟踪器的关联索引及尚未到达学习时刻的测量。"""

    static_anchors: dict = field(default_factory=dict)
    track_to_instance: dict = field(default_factory=dict)
    obs_to_instance: dict = field(default_factory=dict)
    obs_to_instances: dict = field(default_factory=dict)
    deferred_observations: list = field(default_factory=list)
    next_entry_idx: int = 1
    next_instance_idx: int = 1

    @contextmanager
    def staging(self, *, commit=True):
        draft = TrackingAssociations(
            static_anchors=ChainMap({}, self.static_anchors),
            track_to_instance=ChainMap({}, self.track_to_instance),
            obs_to_instance=ChainMap({}, self.obs_to_instance),
            obs_to_instances=ChainMap({}, self.obs_to_instances),
            deferred_observations=list(self.deferred_observations),
            next_entry_idx=self.next_entry_idx, next_instance_idx=self.next_instance_idx,
        )
        yield draft
        if not commit:
            return
        self.static_anchors.update(draft.static_anchors.maps[0])
        self.track_to_instance.update(draft.track_to_instance.maps[0])
        self.obs_to_instance.update(draft.obs_to_instance.maps[0])
        self.obs_to_instances.update(draft.obs_to_instances.maps[0])
        self.deferred_observations = draft.deferred_observations
        self.next_entry_idx = draft.next_entry_idx
        self.next_instance_idx = draft.next_instance_idx


class FourDObjectTracker:
    """Causal 4D object tracker bridging ``track_id`` <-> ``instance_id`` via ``observation_id``."""

    def __init__(
        self,
        *,
        ledger: CausalMemoryLedger | None = None,
        config: FourDTrackingConfig | None = None,
    ) -> None:
        self._owns_default_ledger = ledger is None
        self.ledger = ledger if ledger is not None else CausalMemoryLedger()
        self.config = config or FourDTrackingConfig()
        self._associations = TrackingAssociations()
        if ledger is not None:
            history = self._causal_entries_by_instance(as_of_ns=None, pose_revision=None)
            entries = sorted((e for bucket in history.values() for e in bucket),
                             key=lambda e: int(e.entry_id.rsplit("_", 1)[1]))
            for entry in entries:
                self._associations.next_entry_idx = int(entry.entry_id.rsplit("_", 1)[1]) + 1
                self._associations.next_instance_idx = max(self._associations.next_instance_idx, int(entry.instance_id.split("_")[1]) + 1)
                if entry.event_kind in ("observation", "identity_swapped"):
                    self._record_obs_instance(entry.observation_id, entry.instance_id)
                    if entry.track_id is not None:
                        self._associations.track_to_instance[entry.track_id] = entry.instance_id
            for link in ledger.instance_links():
                suffix = link.link_id.removeprefix("lk_upd:lk_")
                if suffix != link.link_id and suffix.isdecimal():
                    self._associations.next_entry_idx = max(self._associations.next_entry_idx, int(suffix) + 1)

    @contextmanager
    def tracking_batch(self, *, commit=True):
        """使查询与多实体写入共享同一隔离边界，嵌套关联操作沿用外层试算。"""
        with self.ledger.transaction(), self._associations.staging(commit=commit) as associations:
            with self.ledger.tracking_batch(commit=commit) as ledger:
                yield TrackingFrame(ledger, associations, self.config, self._owns_default_ledger)

    def _record_obs_instance(self, obs_id: str, iid: str) -> None:
        self._associations.obs_to_instance[obs_id] = iid
        bucket = self._associations.obs_to_instances.get(obs_id, ())
        if iid not in bucket:
            self._associations.obs_to_instances[obs_id] = (*bucket, iid)

    def _new_instance_id(self) -> str:
        iid = f"inst_{self._associations.next_instance_idx:04d}"
        self._associations.next_instance_idx += 1
        return iid

    def _new_entry_id(self, prefix: str = "4d") -> str:
        eid = f"{prefix}_{self._associations.next_entry_idx:06d}"
        self._associations.next_entry_idx += 1
        return eid

    def _resolve_active_pose_revision(
        self,
        *,
        pose_revision: int | None,
        as_of_ns: int | None,
    ) -> int:
        if pose_revision is not None:
            return _require_nonneg_int(pose_revision, "pose_revision")
        return max(
            (r.pose_revision for r in self.ledger.pose_revisions()
             if as_of_ns is None or r.published_ns <= as_of_ns),
            default=0,
        )

    def _ensure_observation_registered(
        self,
        obs_id: str,
        timestamp_ns: int,
        frame_id: str,
        submap_id: str,
    ) -> None:
        if self._owns_default_ledger and self.ledger.resolve_submap_pose(submap_id) is None:
            self.ledger.publish_submap_pose(
                submap_id,
                0,
                np.eye(4, dtype=np.float64),
                published_ns=0,
                source="standalone_default",
            )
        existing = self.ledger.get_observation(obs_id)
        if existing is not None:
            if (existing.timestamp_ns, existing.frame_id, existing.submap_id) != (timestamp_ns, frame_id, submap_id):
                raise ValueError(f"conflicting observation binding: {obs_id!r}")
            return
        self.ledger.record_observation(
            ImmutableObservation(
                observation_id=obs_id,
                timestamp_ns=timestamp_ns,
                frame_id=frame_id,
                submap_id=submap_id,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )

    @atomic_tracking
    def register_static_anchor(
        self,
        anchor: StaticAnchorObservation,
        *,
        frame_id: str = "map",
    ) -> None:
        """Register or update a static background landmark anchor for shift stripping."""
        self._ensure_observation_registered(
            anchor.observation_id, anchor.observation_time_ns, frame_id, anchor.submap_id
        )
        if anchor.anchor_id not in self._associations.static_anchors:
            self._associations.static_anchors[anchor.anchor_id] = anchor

    @atomic_tracking
    def estimate_background_shift(
        self,
        curr_anchors: Sequence[StaticAnchorObservation],
        *,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
    ) -> BackgroundShiftEstimate:
        """Estimate static background translation residual under one ``pose_revision``."""
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=as_of_ns)
        prev_pts: list[np.ndarray] = []
        curr_pts: list[np.ndarray] = []
        for ca in curr_anchors:
            if as_of_ns is not None and ca.system_learned_ns is not None and ca.system_learned_ns > as_of_ns:
                continue
            self._ensure_observation_registered(
                ca.observation_id, ca.observation_time_ns, "map", ca.submap_id
            )
            pa = self._associations.static_anchors.get(ca.anchor_id)
            if pa is None:
                continue
            if as_of_ns is not None and (
                pa.observation_time_ns > as_of_ns
                or (pa.system_learned_ns is not None and pa.system_learned_ns > as_of_ns)
            ):
                continue
            T_prev, _ = self.ledger.resolve_observation_world_pose(
                pa.observation_id, pose_revision=rev, as_of_ns=as_of_ns
            )
            T_curr, _ = self.ledger.resolve_observation_world_pose(
                ca.observation_id, pose_revision=rev, as_of_ns=as_of_ns
            )
            prev_pts.append((T_prev[:3, :3] @ np.asarray(pa.local_xyz)) + T_prev[:3, 3])
            curr_pts.append((T_curr[:3, :3] @ np.asarray(ca.local_xyz)) + T_curr[:3, 3])

        if not prev_pts:
            return BackgroundShiftEstimate(
                translation_xyz=(0.0, 0.0, 0.0),
                residual_rms_m=0.0,
                num_anchors=0,
                pose_revision=rev,
                is_valid=False,
            )
        return estimate_background_shift(
            np.vstack(prev_pts),
            np.vstack(curr_pts),
            pose_revision=rev,
        )

    def _causal_entries_by_instance(
        self,
        *,
        as_of_ns: int | None,
        pose_revision: int | None,
    ) -> dict[str, list[FourDStateEntry]]:
        prefix = self.ledger.memory_log.slice(as_of_ns, pose_revision)
        view = prefix.materialize(FourDTrackView())
        grouped = {}
        for iid in view.entity_ids():
            entries = track_entries(view, iid, pose_revision)
            if entries:
                grouped[iid] = entries
        return grouped

    def _entry_world_pose(
        self,
        ent: FourDStateEntry,
        *,
        pose_revision: int,
        as_of_ns: int | None,
    ) -> np.ndarray:
        if ent.event_kind == "map_handoff":
            pose = self.ledger.resolve_submap_pose(ent.submap_id, pose_revision=pose_revision, as_of_ns=as_of_ns)
            return pose.T_world_submap @ ent.T_submap_obj
        T_wo, _ = self.ledger.resolve_observation_world_pose(
            ent.observation_id, pose_revision=pose_revision, as_of_ns=as_of_ns
        )
        return T_wo @ ent.T_submap_obj

    def _build_snapshot(
        self,
        instance_id: str,
        entries: list[FourDStateEntry],
        *,
        pose_revision: int,
        as_of_ns: int | None,
        eval_time_ns: int | None = None,
    ) -> FourDInstanceSnapshot:
        latest = entries[-1]
        obs_ids = tuple(dict.fromkeys(e.observation_id for e in entries))
        track_ids = tuple(dict.fromkeys(e.track_id for e in entries if e.track_id is not None))
        app_keys = tuple(dict.fromkeys(e.appearance_key for e in entries if e.appearance_key is not None))

        # Never downgrade a dynamic_agent to static_structure even when stationary
        movable_class = latest.movable_class
        if any(e.movable_class == "dynamic_agent" for e in entries):
            movable_class = "dynamic_agent"

        pose_entries = [e for e in entries if e.event_kind in ("observation", "identity_swapped")]
        if not pose_entries:
            pose_entries = [latest]
        pose_ts = [e.observation_time_ns for e in pose_entries]
        pose_ws = [self._entry_world_pose(e, pose_revision=pose_revision, as_of_ns=as_of_ns) for e in pose_entries]

        rigid_model = fit_rigid_body_model(
            pose_ts,
            pose_ws,
            sample_points_local=_aabb_corners_local(latest.extent_xyz),
        )
        articulated_model: ArticulatedJointModel | None = None
        if movable_class in ("articulated_part", "movable_furniture", "unknown") and len(pose_ts) >= self.config.min_articulation_samples:
            articulated_model = fit_articulated_model_with_heldout_gate(
                pose_ts,
                pose_ws,
                extent_xyz=latest.extent_xyz,
                config=self.config,
            )

        T_latest_world = pose_ws[-1]
        world_center = T_latest_world[:3, 3]
        world_rot = T_latest_world[:3, :3].copy()
        last_measured_ns = pose_entries[-1].observation_time_ns
        measured_bg = (
            pose_entries[-1].background_shift_xyz
            if pose_entries[-1].pose_revision == pose_revision
            else (0.0, 0.0, 0.0)
        )

        # Skeleton only when enabled and full torso+legs measured coverage exists
        skeleton: PersonSegmentedSkeleton | None = None
        if movable_class == "dynamic_agent" and pose_entries[-1].points_local is not None:
            pts_w = pose_entries[-1].points_local @ T_latest_world[:3, :3].T + T_latest_world[:3, 3]
            skeleton = fit_person_segmented_skeleton(
                pts_w,
                observation_id=pose_entries[-1].observation_id,
                observation_time_ns=pose_entries[-1].observation_time_ns,
                config=self.config,
            )

        target_t = eval_time_ns if eval_time_ns is not None else latest.observation_time_ns
        if articulated_model is not None and articulated_model.promoted:
            kin_kind = articulated_model.model_kind
            T_pred = articulated_model.predict_pose(target_t)
            pred_center = T_pred[:3, 3]
            pred_rot = T_pred[:3, :3]
        elif skeleton is not None:
            kin_kind = "person_skeleton"
            dt_s = max(0.0, float(target_t - last_measured_ns) * 1e-9)
            pred_center = world_center + np.asarray(latest.velocity_xyz_mps, dtype=np.float64) * dt_s
            pred_rot = world_rot
        elif movable_class == "dynamic_agent":
            kin_kind = "person_occupancy"
            dt_s = max(0.0, float(target_t - last_measured_ns) * 1e-9)
            pred_center = world_center + np.asarray(latest.velocity_xyz_mps, dtype=np.float64) * dt_s
            pred_rot = world_rot
        elif latest.current_motion_evidence in ("moving", "occluded_predicted") and len(pose_ts) >= 2:
            kin_kind = "rigid_6dof"
            T_pred = rigid_model.predict_pose(target_t)
            pred_center = T_pred[:3, 3]
            pred_rot = T_pred[:3, :3]
        else:
            kin_kind = "static"
            pred_center = world_center
            pred_rot = world_rot

        world_corners = _aabb_corners_local(latest.extent_xyz) @ pred_rot.T + pred_center[None, :]
        bbox_min = np.min(world_corners, axis=0)
        bbox_max = np.max(world_corners, axis=0)

        return FourDInstanceSnapshot(
            instance_id=instance_id,
            label=latest.label,
            movable_class=movable_class,
            current_motion_evidence=latest.current_motion_evidence,
            last_existence_evidence=latest.last_existence_evidence,
            world_center_xyz=(float(world_center[0]), float(world_center[1]), float(world_center[2])),
            extent_xyz=latest.extent_xyz,
            velocity_xyz_mps=latest.velocity_xyz_mps,
            confidence=latest.confidence,
            pose_revision=pose_revision,
            last_observation_time_ns=latest.observation_time_ns,
            last_measured_time_ns=last_measured_ns,
            last_system_learned_ns=latest.system_learned_ns,
            observation_ids=obs_ids,
            track_ids=track_ids,
            appearance_keys=app_keys,
            swapped_with_instance_id=latest.swapped_with_instance_id,
            ambiguity_candidate_ids=latest.ambiguity_candidate_ids,
            kinematic_model_kind=kin_kind,
            rigid_model=rigid_model,
            articulated_model=articulated_model,
            skeleton=skeleton,
            world_rotation=world_rot,
            measured_background_shift_xyz=measured_bg,
            predicted_world_center_xyz=(float(pred_center[0]), float(pred_center[1]), float(pred_center[2])),
            predicted_bbox_min_xyz=(float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
            predicted_bbox_max_xyz=(float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])),
            history=tuple(entries),
        )

    def _pair_affinity(
        self,
        snap: FourDInstanceSnapshot,
        obs: FourDObservationInput,
        obs_world_center: np.ndarray,
        bg_shift: np.ndarray,
        obs_time_ns: int,
    ) -> tuple[float, float]:
        """Return ``(cost, affinity_in_0_1)`` between an active instance and an observation."""
        if snap.label.lower() != obs.label.lower():
            return 1e9, 0.0

        # Predict instance center forward from last actual measurement time
        dt_s = max(0.0, float(obs_time_ns - snap.last_measured_time_ns) * 1e-9)
        if snap.articulated_model is not None and snap.articulated_model.promoted:
            pred_c = snap.articulated_model.predict_center(obs_time_ns)
        elif snap.movable_class == "dynamic_agent" or snap.current_motion_evidence in ("moving", "occluded_predicted"):
            pred_c = np.asarray(snap.world_center_xyz, dtype=np.float64) + np.asarray(snap.velocity_xyz_mps, dtype=np.float64) * dt_s
        else:
            pred_c = np.asarray(snap.world_center_xyz, dtype=np.float64)

        # Strip incremental static background shift between snap's frame and current frame
        prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
        delta_bg = bg_shift - prev_bg
        aligned_dist = float(np.linalg.norm((obs_world_center - delta_bg) - pred_c))
        if aligned_dist > self.config.association_gate_m:
            return 1e9, 0.0

        spatial_sim = math.exp(-(aligned_dist**2) / (2.0 * (0.45 * self.config.association_gate_m) ** 2))
        ext_a = np.asarray(snap.extent_xyz, dtype=np.float64)
        ext_b = np.asarray(obs.extent_xyz, dtype=np.float64)
        ext_ratio = float(np.min(np.minimum(ext_a, ext_b) / np.maximum(ext_a, ext_b)))

        app_a = None
        if snap.appearance_keys:
            app_a = self.ledger.get_appearance_vector(snap.appearance_keys[-1])
        cos_sim = _cosine_similarity(app_a, obs.appearance_vector)
        if cos_sim is not None:
            app_sim = 0.5 * (cos_sim + 1.0)
            affinity = (
                self.config.spatial_weight * spatial_sim
                + self.config.appearance_weight * app_sim
                + self.config.extent_weight * ext_ratio
            )
        else:
            w_sum = self.config.spatial_weight + self.config.extent_weight
            affinity = (self.config.spatial_weight * spatial_sim + self.config.extent_weight * ext_ratio) / max(1e-6, w_sum)

        # Strong boost if track_id already bridges continuously and spatial gate holds
        if obs.track_id is not None and obs.track_id in snap.track_ids:
            affinity = min(1.0, affinity + 0.12)
        return 1.0 - affinity, float(np.clip(affinity, 0.0, 1.0))

    def _flush_deferred_observations(self, up_to_ns: int | None) -> None:
        if not self._associations.deferred_observations:
            return
        ready: list[tuple[FourDObservationInput, int | None]] = []
        remaining: list[tuple[FourDObservationInput, int | None]] = []
        for obs, rev_hint in self._associations.deferred_observations:
            if up_to_ns is None or obs.system_learned_ns <= up_to_ns:
                ready.append((obs, rev_hint))
            else:
                remaining.append((obs, rev_hint))
        if not ready:
            return
        self._associations.deferred_observations = remaining
        ready.sort(key=lambda item: (item[0].system_learned_ns, item[0].observation_time_ns, item[0].observation_id))
        grouped_batches: list[tuple[int, int, int | None, list[FourDObservationInput]]] = []
        for obs, rev_hint in ready:
            if (
                grouped_batches
                and grouped_batches[-1][0] == obs.system_learned_ns
                and grouped_batches[-1][1] == obs.observation_time_ns
                and grouped_batches[-1][2] == rev_hint
            ):
                grouped_batches[-1][3].append(obs)
            else:
                grouped_batches.append((obs.system_learned_ns, obs.observation_time_ns, rev_hint, [obs]))
        for sys_t, _obs_t, rev_hint, batch in grouped_batches:
            self._step_observations_impl(
                batch,
                pose_revision=rev_hint,
                t_step=sys_t,
                mark_unmatched=False,
            )

    @atomic_tracking
    def step_observations(
        self,
        observations: Sequence[FourDObservationInput],
        *,
        static_anchors: Sequence[StaticAnchorObservation] = (),
        free_ray_origins_w: np.ndarray | None = None,
        free_ray_hits_w: np.ndarray | None = None,
        frustum: Mapping[str, Any] | None = None,
        pose_revision: int | None = None,
        step_time_ns: int | None = None,
    ) -> dict[str, Any]:
        """Ingest one synchronized batch of observations + optional static anchors & measured rays."""
        if step_time_ns is None:
            if observations:
                t_step = max(o.observation_time_ns for o in observations)
            elif static_anchors:
                t_step = max(a.observation_time_ns for a in static_anchors)
            else:
                raise ValueError("step_time_ns required when observations and static_anchors are empty")
        else:
            t_step = _require_nonneg_int(step_time_ns, "step_time_ns")

        for obs in observations:
            if obs.observation_time_ns > t_step:
                raise ValueError(
                    f"observation {obs.observation_id!r} timestamp {obs.observation_time_ns} > step_time_ns {t_step}"
                )

        self._flush_deferred_observations(t_step)

        learnable_now: list[FourDObservationInput] = []
        deferred_count = 0
        for obs in observations:
            if obs.system_learned_ns > t_step:
                self._associations.deferred_observations.append((obs, pose_revision))
                deferred_count += 1
            else:
                learnable_now.append(obs)

        res = self._step_observations_impl(
            learnable_now,
            static_anchors=static_anchors,
            free_ray_origins_w=free_ray_origins_w,
            free_ray_hits_w=free_ray_hits_w,
            frustum=frustum,
            pose_revision=pose_revision,
            t_step=t_step,
        )
        res["deferred_observations"] = deferred_count
        return res

    def _step_observations_impl(
        self,
        observations: Sequence[FourDObservationInput],
        *,
        static_anchors: Sequence[StaticAnchorObservation] = (),
        free_ray_origins_w: np.ndarray | None = None,
        free_ray_hits_w: np.ndarray | None = None,
        frustum: Mapping[str, Any] | None = None,
        pose_revision: int | None = None,
        t_step: int,
        mark_unmatched: bool = True,
    ) -> dict[str, Any]:
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=t_step)

        # Register observations & appearances on the causal ledger
        obs_world_poses: list[np.ndarray] = []
        obs_app_keys: list[str | None] = []
        for obs in observations:
            self._ensure_observation_registered(obs.observation_id, obs.observation_time_ns, obs.frame_id, obs.submap_id)
            app_key = obs.appearance_key
            if obs.appearance_vector is not None:
                app_key, _ = self.ledger.attach_appearance_embedding(
                    obs.observation_id,
                    obs.frame_id,
                    "siglip-4d",
                    obs.appearance_vector,
                    produced_ns=obs.system_learned_ns,
                    crop_id=obs.track_id or f"{obs.label}_{len(obs_app_keys)}",
                    source_label=obs.label,
                )
            obs_app_keys.append(app_key)
            T_wo, _ = self.ledger.resolve_observation_world_pose(
                obs.observation_id, pose_revision=rev, as_of_ns=t_step
            )
            obs_world_poses.append(T_wo @ obs.T_submap_obj)

        bg_est = self.estimate_background_shift(static_anchors, pose_revision=rev, as_of_ns=t_step)
        bg_shift = np.asarray(bg_est.translation_xyz, dtype=np.float64)
        for sa in static_anchors:
            self.register_static_anchor(sa)

        # Current causal snapshots before applying this batch
        grouped = self._causal_entries_by_instance(as_of_ns=t_step, pose_revision=rev)
        active_snaps: list[FourDInstanceSnapshot] = [
            self._build_snapshot(iid, grouped[iid], pose_revision=rev, as_of_ns=t_step, eval_time_ns=t_step)
            for iid in grouped
        ]

        n_inst = len(active_snaps)
        n_obs = len(observations)
        cost_mat = np.full((n_inst, n_obs), 1e9, dtype=np.float64)
        aff_mat = np.zeros((n_inst, n_obs), dtype=np.float64)
        for i, snap in enumerate(active_snaps):
            for j, obs in enumerate(observations):
                c, aff = self._pair_affinity(snap, obs, obs_world_poses[j][:3, 3], bg_shift, obs.observation_time_ns)
                cost_mat[i, j] = c
                aff_mat[i, j] = aff

        matched_inst: set[int] = set()
        matched_obs: set[int] = set()
        ambiguous_inst_indices: set[int] = set()
        assignments: list[tuple[int, int]] = []

        if n_inst > 0 and n_obs > 0:
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for i, j in zip(row_ind, col_ind):
                if cost_mat[i, j] >= 1e8:
                    continue
                ii_int, jj_int = int(i), int(j)
                assignments.append((ii_int, jj_int))
                matched_inst.add(ii_int)
                matched_obs.add(jj_int)

                row_affs = sorted([aff_mat[ii_int, jj] for jj in range(n_obs) if cost_mat[ii_int, jj] < 1e8], reverse=True)
                col_affs = sorted([aff_mat[ii, jj_int] for ii in range(n_inst) if cost_mat[ii, jj_int] < 1e8], reverse=True)
                row_margin = (row_affs[0] - row_affs[1]) if len(row_affs) >= 2 else 1.0
                col_margin = (col_affs[0] - col_affs[1]) if len(col_affs) >= 2 else 1.0

                if min(row_margin, col_margin) < self.config.ambiguity_margin:
                    ambiguous_inst_indices.add(ii_int)
                for other_idx, other_snap in enumerate(active_snaps):
                    if other_idx == ii_int or other_snap.label.lower() != active_snaps[ii_int].label.lower():
                        continue
                    dist_inst = float(
                        np.linalg.norm(
                            np.asarray(other_snap.predicted_world_center_xyz)
                            - np.asarray(active_snaps[ii_int].predicted_world_center_xyz)
                        )
                    )
                    if dist_inst <= self.config.crossing_distance_m and min(row_margin, col_margin) < self.config.disambiguation_margin:
                        ambiguous_inst_indices.add(ii_int)
                        ambiguous_inst_indices.add(other_idx)

            for i, j in assignments:
                snap = active_snaps[i]
                obs = observations[j]
                iid = snap.instance_id

                # Determine movable_class (dynamic_agent NEVER downgrades!)
                mc = snap.movable_class
                if mc == "dynamic_agent" or obs.movable_class == "dynamic_agent":
                    mc = "dynamic_agent"
                elif mc == "unknown" and obs.movable_class != "unknown":
                    mc = obs.movable_class

                # Background-stripped incremental displacement check (delta_bg = bg_curr - bg_prev)
                prev_c = np.asarray(snap.world_center_xyz, dtype=np.float64)
                curr_c = obs_world_poses[j][:3, 3]
                prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
                delta_bg = bg_shift - prev_bg
                rel_disp = float(np.linalg.norm((curr_c - prev_c) - delta_bg))
                speed = float(np.linalg.norm(obs.velocity_xyz_mps))
                dt_s = float(obs.observation_time_ns - snap.last_measured_time_ns) * 1e-9
                est_speed = rel_disp / dt_s if dt_s > 1e-3 else speed

                if mc == "dynamic_agent":
                    motion_ev = "moving" if max(speed, est_speed) >= self.config.moving_speed_threshold_mps else "stationary"
                elif rel_disp >= self.config.static_move_threshold_m or speed >= self.config.moving_speed_threshold_mps:
                    motion_ev = "moving"
                    if mc == "static_structure":
                        mc = "movable_furniture"
                else:
                    motion_ev = "stationary"

                exist_ev = "pending_ambiguity" if int(i) in ambiguous_inst_indices else "present_measured"
                cand_ids = (
                    tuple(
                        active_snaps[ii].instance_id
                        for ii in sorted(ambiguous_inst_indices)
                        if active_snaps[ii].label.lower() == snap.label.lower()
                    )
                    if exist_ev == "pending_ambiguity"
                    else ()
                )

                ent = FourDStateEntry(
                    entry_id=self._new_entry_id(),
                    instance_id=iid,
                    observation_id=obs.observation_id,
                    observation_time_ns=obs.observation_time_ns,
                    system_learned_ns=obs.system_learned_ns,
                    pose_revision=rev,
                    submap_id=obs.submap_id,
                    track_id=obs.track_id,
                    label=obs.label,
                    movable_class=mc,
                    current_motion_evidence=motion_ev,
                    last_existence_evidence=exist_ev,
                    local_center_xyz=obs.local_center_xyz,
                    extent_xyz=obs.extent_xyz,
                    T_submap_obj=obs.T_submap_obj,
                    velocity_xyz_mps=obs.velocity_xyz_mps,
                    confidence=obs.confidence,
                    appearance_key=obs_app_keys[j],
                    ambiguity_candidate_ids=cand_ids,
                    background_shift_xyz=bg_est.translation_xyz,
                    event_kind="observation",
                    points_local=obs.points_local,
                )
                self._publish_entry(ent, link_status="observed")
                self._record_obs_instance(obs.observation_id, iid)
                if obs.track_id is not None:
                    self._associations.track_to_instance[obs.track_id] = iid

        # Mark secondary crossing instances as pending_ambiguity if not matched directly
        for ii in sorted(ambiguous_inst_indices):
            if ii in matched_inst:
                continue
            snap = active_snaps[ii]
            cand_ids = tuple(
                active_snaps[k].instance_id
                for k in sorted(ambiguous_inst_indices)
                if active_snaps[k].label.lower() == snap.label.lower()
            )
            last_ent = snap.history[-1]
            self._publish_entry(
                FourDStateEntry(
                    entry_id=self._new_entry_id("amb"),
                    instance_id=snap.instance_id,
                    observation_id=last_ent.observation_id,
                    observation_time_ns=t_step,
                    system_learned_ns=t_step,
                    pose_revision=rev,
                    submap_id=last_ent.submap_id,
                    track_id=last_ent.track_id,
                    label=snap.label,
                    movable_class=snap.movable_class,
                    current_motion_evidence="occluded_predicted"
                    if snap.movable_class == "dynamic_agent"
                    else last_ent.current_motion_evidence,
                    last_existence_evidence="pending_ambiguity",
                    local_center_xyz=last_ent.local_center_xyz,
                    extent_xyz=last_ent.extent_xyz,
                    T_submap_obj=last_ent.T_submap_obj,
                    velocity_xyz_mps=last_ent.velocity_xyz_mps,
                    confidence=snap.confidence,
                    appearance_key=last_ent.appearance_key,
                    ambiguity_candidate_ids=cand_ids,
                    background_shift_xyz=bg_est.translation_xyz,
                    event_kind="ambiguity_entered",
                ),
                previous=last_ent,
            )

        # Unmatched active instances: run oriented 3D Slab free-ray test if rays supplied; else keep not_visible
        ray_evidences: list[RayClearingEvidence] = []
        if mark_unmatched:
            for i, snap in enumerate(active_snaps):
                if i in matched_inst or i in ambiguous_inst_indices:
                    continue
                if snap.last_existence_evidence == "observed_empty_at_old_pose":
                    continue
                last_ent = snap.history[-1]
                prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
                delta_bg = bg_shift - prev_bg
                aligned_center = np.asarray(snap.world_center_xyz, dtype=np.float64) + delta_bg
                if free_ray_origins_w is not None and free_ray_hits_w is not None:
                    ray_ev = evaluate_free_ray_visibility(
                        instance_id=snap.instance_id,
                        observation_id=f"raycheck:{t_step}:{snap.instance_id}",
                        observation_time_ns=t_step,
                        system_learned_ns=t_step,
                        pose_revision=rev,
                        box_center_world=aligned_center,
                        box_extent_xyz=snap.extent_xyz,
                        ray_origins_world=free_ray_origins_w,
                        ray_hits_world=free_ray_hits_w,
                        box_rotation_world=snap.world_rotation,
                        config=self.config,
                        frustum=frustum,
                    )
                    ray_evidences.append(ray_ev)
                    outcome = ray_ev.outcome
                else:
                    outcome = "not_visible"

                if outcome == "observed_empty_at_old_pose":
                    new_conf = max(0.02, snap.confidence * self.config.empty_confidence_decay)
                    self._publish_entry(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("empty"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence="unknown",
                            last_existence_evidence="observed_empty_at_old_pose",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=(0.0, 0.0, 0.0),
                            confidence=new_conf,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="empty_ray_check",
                        ),
                        previous=last_ent, link_status="observed_empty_at_old_pose",
                    )
                elif outcome == "present_measured":
                    self._publish_entry(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("rayhit"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence=last_ent.current_motion_evidence,
                            last_existence_evidence="present_measured",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=last_ent.velocity_xyz_mps,
                            confidence=snap.confidence,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="ray_hit_confirm",
                        ),
                        previous=last_ent,
                    )
                elif outcome == "not_visible":
                    dt_gap_s = float(t_step - snap.last_measured_time_ns) * 1e-9
                    is_moving_occluded = (
                        snap.movable_class == "dynamic_agent" or snap.current_motion_evidence in ("moving", "occluded_predicted")
                    ) and dt_gap_s <= self.config.max_occlusion_gap_s
                    motion_ev = (
                        "occluded_predicted"
                        if is_moving_occluded
                        else (
                            "unknown"
                            if dt_gap_s > self.config.max_occlusion_gap_s
                            and (snap.movable_class == "dynamic_agent" or last_ent.current_motion_evidence == "occluded_predicted")
                            else last_ent.current_motion_evidence
                        )
                    )
                    self._publish_entry(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("occ"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence=motion_ev,
                            last_existence_evidence="not_visible",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=last_ent.velocity_xyz_mps,
                            confidence=snap.confidence,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="occluded_predicted",
                        ),
                        previous=last_ent,
                    )

        # Spawn new instances for unmatched observations
        for j, obs in enumerate(observations):
            if j in matched_obs:
                continue
            iid = self._new_instance_id()
            speed = float(np.linalg.norm(obs.velocity_xyz_mps))
            motion_ev = (
                "moving"
                if speed >= self.config.moving_speed_threshold_mps
                else ("stationary" if obs.movable_class != "unknown" else "unknown")
            )
            ent = FourDStateEntry(
                entry_id=self._new_entry_id(),
                instance_id=iid,
                observation_id=obs.observation_id,
                observation_time_ns=obs.observation_time_ns,
                system_learned_ns=obs.system_learned_ns,
                pose_revision=rev,
                submap_id=obs.submap_id,
                track_id=obs.track_id,
                label=obs.label,
                movable_class=obs.movable_class,
                current_motion_evidence=motion_ev,
                last_existence_evidence="present_measured",
                local_center_xyz=obs.local_center_xyz,
                extent_xyz=obs.extent_xyz,
                T_submap_obj=obs.T_submap_obj,
                velocity_xyz_mps=obs.velocity_xyz_mps,
                confidence=obs.confidence,
                appearance_key=obs_app_keys[j],
                background_shift_xyz=bg_est.translation_xyz,
                event_kind="observation",
                points_local=obs.points_local,
            )
            self._publish_entry(ent, link_status="observed")
            self._record_obs_instance(obs.observation_id, iid)
            if obs.track_id is not None:
                self._associations.track_to_instance[obs.track_id] = iid

        return {
            "step_time_ns": t_step,
            "pose_revision": rev,
            "background_shift": {
                "translation_xyz": list(bg_est.translation_xyz),
                "residual_rms_m": bg_est.residual_rms_m,
                "num_anchors": bg_est.num_anchors,
                "is_valid": bg_est.is_valid,
            },
            "ray_evidences": [
                {
                    "instance_id": r.instance_id,
                    "outcome": r.outcome,
                    "clearing_rays": r.clearing_rays,
                    "hitting_rays": r.hitting_rays,
                    "occluded_before_box_rays": r.occluded_before_box_rays,
                }
                for r in ray_evidences
            ],
        }

    def _publish_entry(
        self, entry: FourDStateEntry, *, previous: FourDStateEntry | None = None,
        link_status: str | None = None,
    ) -> None:
        """一次提交关联测量和对应状态，遮挡或射线检查只引用先前的局部测量。"""
        transition = track_transition(entry, previous)
        hint = track_hint(entry) if previous is None else {"pose_revision": entry.pose_revision}
        if link_status is not None:
            obs = self.ledger.get_observation(entry.observation_id)
            link_id = (f"lk:{entry.entry_id}" if link_status == "observed"
                       else f"lk_upd:{self._new_entry_id('lk')}")
            link = InstanceObservationLink(
                link_id=link_id, instance_id=entry.instance_id,
                observation_id=entry.observation_id, frame_id=obs.frame_id,
                timestamp_ns=obs.timestamp_ns, learned_ns=entry.system_learned_ns,
                local_center_xyz=entry.local_center_xyz, local_extent_xyz=entry.extent_xyz,
                label=entry.label, confidence=entry.confidence,
                feature_model_ver="siglip-4d", appearance_key=entry.appearance_key,
                existence_status=link_status, instance_version=1 if link_status == "observed" else 2,
            )
            self.ledger.attach_instance_observation(link, kinematics_hint=hint, transitions=(transition,))
        elif previous is None:
            measurement = EntityObservationEvent(
                entry.entry_id, entry.instance_id, entry.observation_id,
                entry.observation_time_ns, entry.system_learned_ns, entry.local_center_xyz,
                entry.extent_xyz, entry.label, entry.confidence, entry.appearance_key, {**hint, "tracking_only": True},
            )
            self.ledger.memory_log.append_batch((measurement, transition))
        else:
            self.ledger.memory_log.append_batch((transition,))

    @atomic_tracking
    def submit_delayed_disambiguation(
        self,
        *,
        provisional_instance_id: str,
        true_instance_id: str,
        observation_id: str,
        observation_time_ns: int,
        system_learned_ns: int,
        submap_id: str | None = None,
        local_center_xyz: tuple[float, float, float] | None = None,
        extent_xyz: tuple[float, float, float] | None = None,
        appearance_vector: Sequence[float] | None = None,
        pose_revision: int | None = None,
        confidence: float = 0.95,
    ) -> list[FourDStateEntry]:
        """Resolve a crossing ``pending_ambiguity`` state via delayed visual/geometric evidence.

        Appends new causal entries stamped at ``system_learned_ns`` (never mutating prior
        history), preserving strict zero-future-leakage for queries with ``as_of_ns < system_learned_ns``.
        """
        obs_t = _require_nonneg_int(observation_time_ns, "observation_time_ns")
        sys_t = _require_nonneg_int(system_learned_ns, "system_learned_ns")
        if sys_t < obs_t:
            raise ValueError("system_learned_ns must be >= observation_time_ns")
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=sys_t)

        history = self._causal_entries_by_instance(as_of_ns=sys_t, pose_revision=rev)

        def resolved_entries(iid):
            return [e for e in history.get(iid, ())
                    if e.event_kind != "identity_swapped" and e.observation_time_ns <= obs_t]

        prov_entries = resolved_entries(provisional_instance_id)
        true_entries = resolved_entries(true_instance_id)
        if not prov_entries or not true_entries:
            raise ValueError("both provisional_instance_id and true_instance_id must exist")
        prov_last = prov_entries[-1]
        true_last = true_entries[-1]

        def _latest_app(entries_seq: Sequence[FourDStateEntry]) -> tuple[float, ...] | None:
            for e in reversed(entries_seq):
                if e.appearance_key:
                    vector = self.ledger.get_appearance_vector(e.appearance_key, as_of_ns=sys_t)
                    if vector is not None:
                        return vector
            return None

        swapped = provisional_instance_id != true_instance_id
        norm_app = _l2_normalize_optional(appearance_vector)
        if norm_app is not None:
            true_app = _latest_app(true_entries)
            prov_app = _latest_app(prov_entries)
            if true_app is not None:
                sim_true = _cosine_similarity(true_app, norm_app)
                if sim_true is not None and sim_true < self.config.min_disambiguation_cosine:
                    raise ValueError(
                        f"appearance mismatch for true_instance_id={true_instance_id!r}: cosine={sim_true:.3f} < {self.config.min_disambiguation_cosine:.3f}"
                    )
                if swapped and prov_app is not None and sim_true is not None:
                    sim_prov = _cosine_similarity(prov_app, norm_app)
                    if sim_prov is not None and sim_true <= sim_prov:
                        raise ValueError(
                            f"appearance favors provisional_instance_id={provisional_instance_id!r} ({sim_prov:.3f} >= {sim_true:.3f}); swap rejected"
                        )

        sm_id = submap_id or prov_last.submap_id
        self._ensure_observation_registered(observation_id, obs_t, "map", sm_id)
        app_key = true_last.appearance_key
        if norm_app is not None:
            app_key, _ = self.ledger.attach_appearance_embedding(
                observation_id,
                "map",
                "siglip-4d",
                norm_app,
                produced_ns=sys_t,
                crop_id=true_instance_id,
                source_label=true_last.label,
            )

        exist_ev = "identity_swapped" if swapped else "present_measured"
        center = local_center_xyz if local_center_xyz is not None else prov_last.local_center_xyz
        ext = extent_xyz if extent_xyz is not None else true_last.extent_xyz

        created: list[FourDStateEntry] = []
        ent_true = FourDStateEntry(
            entry_id=self._new_entry_id("swap" if swapped else "disamb"),
            instance_id=true_instance_id,
            observation_id=observation_id,
            observation_time_ns=obs_t,
            system_learned_ns=sys_t,
            pose_revision=rev,
            submap_id=sm_id,
            track_id=prov_last.track_id,
            label=true_last.label,
            movable_class=true_last.movable_class,
            current_motion_evidence=prov_last.current_motion_evidence,
            last_existence_evidence=exist_ev,
            local_center_xyz=center,
            extent_xyz=ext,
            T_submap_obj=_make_pose_from_center(center),
            velocity_xyz_mps=prov_last.velocity_xyz_mps,
            confidence=float(confidence),
            appearance_key=app_key,
            swapped_with_instance_id=provisional_instance_id if swapped else None,
            event_kind="identity_swapped" if swapped else "observation",
        )
        self._publish_entry(ent_true, link_status="identity_swapped" if swapped else None)
        created.append(ent_true)
        self._record_obs_instance(observation_id, true_instance_id)
        if prov_last.track_id is not None:
            self._associations.track_to_instance[prov_last.track_id] = true_instance_id

        return created

    def ingest_dynamic_occupancy_records(
        self,
        records: Sequence[Any],
        *,
        observation_id: str,
        submap_id: str,
        T_world_submap: np.ndarray | None = None,
        appearance_vectors: Mapping[str, Sequence[float]] | None = None,
        system_learned_ns: int | None = None,
        pose_revision: int | None = None,
        state_time_s: float | None = None,
        default_extent_xyz: tuple[float, float, float] = (0.65, 0.65, 1.70),
    ) -> dict[str, Any]:
        """Bridge Mainline 3 ``DynamicOccupancyRecord`` items into 4D causal instances."""
        T_ws = np.eye(4, dtype=np.float64) if T_world_submap is None else validate_rigid_pose(T_world_submap)
        T_sw = invert(T_ws)
        obs_list: list[FourDObservationInput] = []
        app_map = appearance_vectors or {}
        max_ts = 0 if state_time_s is None else max(0, int(round(float(state_time_s) * 1e9)))
        for rec in records:
            ts_ns = max(0, int(round(float(rec.state_time_s) * 1e9)))
            max_ts = max(max_ts, ts_ns)
            pos_w = np.asarray(rec.position_xyz_m, dtype=np.float64)
            pos_sub = (T_sw[:3, :3] @ pos_w) + T_sw[:3, 3]
            obs_list.append(
                FourDObservationInput(
                    observation_id=f"{observation_id}:{rec.track_id}",
                    observation_time_ns=ts_ns,
                    system_learned_ns=system_learned_ns if system_learned_ns is not None else ts_ns,
                    submap_id=submap_id,
                    label="person",
                    local_center_xyz=(float(pos_sub[0]), float(pos_sub[1]), float(pos_sub[2])),
                    extent_xyz=default_extent_xyz,
                    movable_class="dynamic_agent",
                    track_id=str(rec.track_id),
                    confidence=float(rec.confidence),
                    appearance_vector=app_map.get(str(rec.track_id)),
                    velocity_xyz_mps=tuple(float(v) for v in rec.velocity_xyz_mps),
                    frame_id=str(rec.frame_id),
                    pose_revision=pose_revision,
                )
            )
        return self.step_observations(
            obs_list,
            pose_revision=pose_revision,
            step_time_ns=max_ts if (obs_list or state_time_s is not None) else (system_learned_ns or 0),
        )

    def resolve_instance_id_for_track(self, track_id: str) -> str | None:
        with self.ledger.transaction():
            return self._associations.track_to_instance.get(track_id)

    def resolve_instance_id_for_observation(self, observation_id: str) -> str | None:
        with self.ledger.transaction():
            return self._associations.obs_to_instance.get(observation_id)

    def resolve_instances_for_observation(self, observation_id: str) -> tuple[str, ...]:
        with self.ledger.transaction():
            return self._associations.obs_to_instances.get(observation_id, ())

    def query_state(
        self, *, as_of_ns: int | None = None, pose_revision: int | None = None, movable_class: str | None = None,
        include_stale: bool = True, eval_time_ns: int | None = None,
    ) -> dict[str, Any]:
        """固定当前事务读取历史；可见的延迟观测仅在独立的临时帧内预演。"""
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        args = (cutoff, pose_revision, movable_class, include_stale, eval_time_ns)
        with self.ledger.transaction():
            if any(cutoff is None or obs.system_learned_ns <= cutoff
                   for obs, _ in self._associations.deferred_observations):
                with FourDObjectTracker.tracking_batch(self, commit=False) as draft:
                    return draft.preview_deferred_state(*args)
            return self._materialize_state(*args)

    def _materialize_state(self, cutoff, pose_revision, movable_class, include_stale, eval_time_ns):
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=cutoff)
        grouped = self._causal_entries_by_instance(as_of_ns=cutoff, pose_revision=rev)

        map_view = self.ledger.memory_log.slice(cutoff, rev).materialize(MapEvidenceView())
        handoffs = map_view.object_handoffs()
        for event in handoffs:
            entry = handoff_entry(event, map_view.measurements)
            entries = grouped.get(entry.instance_id, ())
            if not entries or entries[-1].system_learned_ns <= entry.system_learned_ns:
                grouped[entry.instance_id] = [entry]

        centers = {}
        instances: list[FourDInstanceSnapshot] = []
        for iid, entries in grouped.items():
            snap = self._build_snapshot(
                iid,
                entries,
                pose_revision=rev,
                as_of_ns=cutoff,
                eval_time_ns=eval_time_ns if eval_time_ns is not None else cutoff,
            )
            if movable_class is not None and snap.movable_class != movable_class:
                continue
            if not include_stale and snap.last_existence_evidence == "observed_empty_at_old_pose":
                continue
            latest = entries[-1]
            local_pose = latest.T_submap_obj
            if latest.event_kind != "map_handoff":
                obs = self.ledger.get_observation(latest.observation_id)
                local_pose = obs.T_submap_obs @ local_pose
            centers[iid] = tuple(local_pose[:3, 3])
            instances.append(snap)

        return {
            "schema": FOUR_D_SCHEMA,
            "as_of_ns": cutoff,
            "pose_revision": rev,
            "instances": instances,
            "map_handoffs": handoffs,
            "withdrawn_handoffs": tuple(map_view.withdrawn_handoffs),
            "anchor_local_centers": centers,
        }

    def query_instance(
        self,
        instance_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        eval_time_ns: int | None = None,
    ) -> FourDInstanceSnapshot | None:
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision, eval_time_ns=eval_time_ns)
        for snap in res["instances"]:
            if snap.instance_id == instance_id:
                return snap
        return None

    def query_static_structure(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> list[FourDInstanceSnapshot]:
        """Return static-structure instances; strictly excludes all ``dynamic_agent`` objects."""
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision)
        return [
            snap
            for snap in res["instances"]
            if snap.movable_class == "static_structure"
        ]

    def to_scene_deltas(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> list[dict[str, Any]]:
        """Emit ADR-0005 ``SceneDelta`` events for downstream Mainline 1 arbiter / Mainline 2 memory."""
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision)
        deltas: list[dict[str, Any]] = []
        for snap in res["instances"]:
            ev = snap.last_existence_evidence
            if ev == "observed_empty_at_old_pose":
                delta_kind = "target_stale"
            elif ev == "identity_swapped":
                delta_kind = "identity_swapped"
            elif ev == "pending_ambiguity":
                delta_kind = "pending_ambiguity"
            elif ev == "present_measured":
                delta_kind = "target_candidate"
            else:
                delta_kind = "not_visible"
            deltas.append(
                {
                    "delta_kind": delta_kind,
                    "instance_id": snap.instance_id,
                    "label": snap.label,
                    "movable_class": snap.movable_class,
                    "current_motion_evidence": snap.current_motion_evidence,
                    "last_existence_evidence": snap.last_existence_evidence,
                    "observation_ids": list(snap.observation_ids),
                    "pose_revision": snap.pose_revision,
                    "world_center_xyz": list(snap.world_center_xyz),
                    "confidence": snap.confidence,
                    "swapped_with_instance_id": snap.swapped_with_instance_id,
                    "observation_time_ns": snap.last_observation_time_ns,
                    "system_learned_ns": snap.last_system_learned_ns,
                }
            )
        return deltas


class TrackingFrame(FourDObjectTracker):
    """帧内的跟踪计算复用外层临时账本与关联，不再递归创建试算。"""

    def __init__(self, ledger, associations, config, owns_default_ledger):
        self.ledger = ledger
        self._associations = associations
        self.config = config
        self._owns_default_ledger = owns_default_ledger

    def preview_deferred_state(self, cutoff, *args):
        """只在隔离帧内关联已到可知时刻的观测，供旧查询接口预演。"""
        self._flush_deferred_observations(cutoff)
        return self._materialize_state(cutoff, *args)

    @contextmanager
    def tracking_batch(self):
        yield self
