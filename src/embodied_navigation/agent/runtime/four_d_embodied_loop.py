"""Full-stack 4D embodied navigation loop orchestrator (L7 runtime).

Unifies Mainline 3 dynamic perception (``PerPointDynamicLidarFilter`` +
``DynamicTrackIMMTracker``), 4D causal object tracking (``FourDObjectTracker``),
Mainline 2 memory retrieval & delta streaming (``FourDMemoryBridge`` +
``TreeGraphRetriever`` + ``SceneDeltaStream``), and Mainline 1 risk gating &
action-epoch mailbox arbitration (``LoopClearanceGate`` +
``EventDrivenTaskArbiter`` + ``DynaNavAdapter``).

Enforces strict non-intrusive control:
- Never publishes ``cmd_vel`` or modifies frozen L5/L6 controllers.
- Mid-run interrupts emit only recoverable ``cancel`` / ``preempt`` / ``yaw``.
- Refuses any ground-truth pose source in ``FORBIDDEN_POSE_SOURCES``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.contracts.fast_harness import (
    FastProbeSignal,
    FastSelectorVerdict,
)
from embodied_navigation.agent.runtime.arbiter import (
    ActiveTaskSegment,
    ArbiterDecision,
    DynamicOccupancy,
    EventDrivenTaskArbiter,
    LocalizationHealth,
    SceneDelta,
)
from embodied_navigation.agent.runtime.loop_clearance_gate import (
    FourDStopValidationResult,
    LoopClearanceDecision,
    LoopClearanceGate,
    _invert_se3,
    _validate_se3_matrix,
    pose_from_xyz_yaw,
    validate_stop_with_4d_memory,
)
from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES

_FORBIDDEN_POSE_SOURCES_LOWER = frozenset(
    str(src).strip().lower() for src in FORBIDDEN_POSE_SOURCES
)


def _validate_pose_source(pose_source: str) -> str:
    if not isinstance(pose_source, str) or not pose_source.strip():
        raise ValueError("pose_source must be a non-empty string")
    cleaned = pose_source.strip()
    if cleaned.lower() in _FORBIDDEN_POSE_SOURCES_LOWER:
        raise ValueError(
            f"forbidden ground-truth pose_source={pose_source!r}; FourDEmbodiedLoop never reads truth"
        )
    return cleaned


@dataclass(frozen=True)
class FourDLoopStepInput:
    """Single synchronized sensor/4D/loop step input into ``FourDEmbodiedLoop``."""

    step_time_s: float
    pose_revision: int
    T_world_body: np.ndarray
    pose_source: str = "livo_post_vio"
    submap_id: str = "submap:0"
    T_world_submap: np.ndarray | None = None
    submap_poses: Mapping[str, tuple[int, np.ndarray] | tuple[int, np.ndarray, int]] | None = None
    lidar_points_lidar: np.ndarray | None = None
    lidar_point_times_s: np.ndarray | None = None
    trajectory: Any | None = None
    T_body_lidar: np.ndarray | None = None
    object_observations: Sequence[Any] = ()
    static_anchors: Sequence[Any] = ()
    free_ray_origins_w: np.ndarray | None = None
    free_ray_hits_w: np.ndarray | None = None
    frustum: Mapping[str, Any] | None = None
    delayed_disambiguations: Sequence[Mapping[str, Any]] = ()
    localization_health: LocalizationHealth | Mapping[str, Any] | None = None
    post_loop_clearance_m: float | None = None
    candidate_clearances_m: Mapping[str, float] | None = None
    local_obstacles_body: Sequence[Sequence[float]] = ()
    dynamic_track_appearances: Mapping[str, Sequence[float]] | None = None
    pre_loop_T_world_body: np.ndarray | None = None
    probe_signal: FastProbeSignal | None = None
    fast_verdict: FastSelectorVerdict | None = None


@dataclass(frozen=True)
class FourDLoopStepReport:
    """Structured telemetry and control result of one ``FourDEmbodiedLoop.step``."""

    step_time_s: float
    pose_revision: int
    dynamic_point_count: int
    dynamic_occupancies: tuple[DynamicOccupancy, ...]
    bridge_sync: dict[str, Any]
    scene_deltas: tuple[SceneDelta, ...]
    loop_gate_decision: LoopClearanceDecision | None
    arbiter_decision: ArbiterDecision | None
    mailbox_payload: dict[str, Any] | None
    action_taken: str
    active_seq: int | None
    active_epoch: int
    active_goal_xyz_m: tuple[float, float, float] | None
    target_instance_id: str | None
    metrics: dict[str, int] = field(default_factory=dict)


class FourDEmbodiedLoop:
    """End-to-end 4D perception -> causal memory -> clearance gate -> arbiter -> mailbox loop."""

    _default_components_builder: Callable[..., dict[str, Any]] | None = None

    @classmethod
    def set_default_components_builder(
        cls, builder: Callable[..., dict[str, Any]]
    ) -> None:
        """Register the L7 adapter factory supplying concrete lower-layer components."""
        cls._default_components_builder = staticmethod(builder)

    def __init__(
        self,
        run_dir: str | Path,
        *,
        mailbox: str | Path | None = None,
        pose_source: str = "livo_post_vio",
        run_id: str | None = None,
        lidar_filter: Any | None = None,
        imm_tracker: Any | None = None,
        four_d_tracker: Any | None = None,
        memory_bridge: Any | None = None,
        retriever: Any | None = None,
        delta_stream: Any | None = None,
        clearance_gate: LoopClearanceGate | None = None,
        arbiter: EventDrivenTaskArbiter | None = None,
        adapter: Any | None = None,
        ttl_s: float = 30.0,
        step_timeout_s: float = 20.0,
        tick_hook: Callable[[], None] | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.pose_source = _validate_pose_source(pose_source)
        self.clearance_gate = clearance_gate or LoopClearanceGate()
        self.arbiter = arbiter or EventDrivenTaskArbiter()

        missing_any = any(
            x is None
            for x in (
                lidar_filter,
                imm_tracker,
                four_d_tracker,
                memory_bridge,
                retriever,
                delta_stream,
                adapter,
            )
        )
        defaults: dict[str, Any] = {}
        builder = FourDEmbodiedLoop._default_components_builder
        if missing_any and builder is not None:
            defaults = builder(
                run_dir=self.run_dir,
                mailbox=mailbox,
                pose_source=self.pose_source,
                run_id=run_id,
                arbiter=self.arbiter,
                ttl_s=ttl_s,
                step_timeout_s=step_timeout_s,
                tick_hook=tick_hook,
            )

        self.lidar_filter = lidar_filter if lidar_filter is not None else defaults.get("lidar_filter")
        self.imm_tracker = imm_tracker if imm_tracker is not None else defaults.get("imm_tracker")
        self.four_d_tracker = four_d_tracker if four_d_tracker is not None else defaults.get("four_d_tracker")
        self.memory_bridge = memory_bridge if memory_bridge is not None else defaults.get("memory_bridge")
        self.retriever = retriever if retriever is not None else defaults.get("retriever")
        self.delta_stream = delta_stream if delta_stream is not None else defaults.get("delta_stream")
        self.adapter = adapter if adapter is not None else defaults.get("adapter")

        if self.four_d_tracker is None or self.memory_bridge is None or self.adapter is None:
            raise ValueError(
                "FourDEmbodiedLoop requires four_d_tracker, memory_bridge, and adapter "
                "(import embodied_navigation.agent or pass components explicitly)"
            )
        if self.delta_stream is None and self.retriever is not None:
            self.delta_stream = getattr(self.retriever, "delta_stream", None)
        if self.delta_stream is None:
            self.delta_stream = getattr(self.memory_bridge, "delta_stream", None)

        self._active_seq: int | None = None
        self._active_goal_xyz_m: tuple[float, float, float] | None = None
        self._active_goal_submap_id: str | None = None
        self._active_goal_local_pose: np.ndarray | None = None
        self._active_target_label: str = ""
        self._active_target_instance_id: str | None = None
        self._available_candidates: list[dict[str, Any]] = []

        self._prev_pose_revision: int = -1
        self._prev_step_time_s: float | None = None
        self._prev_T_world_body: np.ndarray | None = None
        self._prev_T_world_goal: np.ndarray | None = None
        self._nominal_max_speed_mps: float = 0.75
        self._submap_poses: dict[str, np.ndarray] = {}
        self._prev_submap_poses: dict[str, np.ndarray] = {}
        self._submap_pose_revs: dict[str, int] = {}
        self._delta_seen_seqs: set[int] = set()
        self._delta_cursor: int = 0

        self._metrics: dict[str, int] = {
            "steps": 0,
            "static_false_cancels": 0,
            "dynamic_preempts": 0,
            "dynamic_cancels": 0,
            "stale_target_cancels": 0,
            "swap_reroutes": 0,
            "loop_continues": 0,
            "loop_cancels": 0,
            "loop_preempts": 0,
            "stop_checks_passed": 0,
            "stop_checks_rejected": 0,
            "resumes": 0,
        }

    def close(self) -> None:
        if self.adapter is not None and hasattr(self.adapter, "close"):
            self.adapter.close()

    def metrics(self) -> dict[str, int]:
        return dict(self._metrics)

    def set_candidates(self, candidates: Sequence[Mapping[str, Any]]) -> None:
        self._available_candidates = [dict(c) for c in candidates if isinstance(c, Mapping)]

    def dispatch_goal(
        self,
        goal_xyz_m: Sequence[float],
        *,
        target_label: str = "",
        target_instance_id: str | None = None,
        submap_id: str = "submap:0",
        T_world_submap: np.ndarray | None = None,
        preempt: bool = False,
        reverse: bool = False,
        candidates: Sequence[Mapping[str, Any]] | None = None,
        obs: dict[str, Any] | None = None,
        is_resume: bool = False,
    ) -> dict[str, Any]:
        """Submit a goal waypoint to the real DynaNav mailbox and anchor it in submap frame."""
        goal = (float(goal_xyz_m[0]), float(goal_xyz_m[1]), float(goal_xyz_m[2]))
        if not all(math.isfinite(v) for v in goal):
            raise ValueError("goal_xyz_m must contain 3 finite numbers")
        if candidates is not None:
            self.set_candidates(candidates)
        payload = self.adapter.submit_goto(
            list(goal),
            preempt=preempt,
            reverse=reverse,
            obs=obs,
        )
        T_wg = pose_from_xyz_yaw(goal, 0.0)
        if T_world_submap is not None:
            T_ws = _validate_se3_matrix(T_world_submap, "T_world_submap")
            self._submap_poses[submap_id] = T_ws
            T_local = _invert_se3(T_ws) @ T_wg
        elif submap_id in self._submap_poses:
            T_ws = self._submap_poses[submap_id]
            T_local = _invert_se3(T_ws) @ T_wg
        else:
            T_local = T_wg.copy()

        self._active_seq = int(payload["seq"])
        self._active_goal_xyz_m = goal
        self._active_goal_submap_id = submap_id
        self._active_goal_local_pose = T_local
        self._active_target_label = str(target_label).strip()
        self._active_target_instance_id = target_instance_id
        self._prev_T_world_goal = T_wg
        if is_resume:
            self._metrics["resumes"] += 1
        return payload

    def retrieve_targets(
        self,
        query_text: str,
        *,
        query_visual_vec: Sequence[float] | np.ndarray | None = None,
        query_world_xyz: Sequence[float] | np.ndarray | None = None,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        top_k: int = 5,
    ) -> list[Any]:
        """Query active non-stale candidates via ``TreeGraphRetriever`` + ``FourDMemoryBridge``."""
        if self.retriever is None:
            return []
        return self.memory_bridge.retrieve_active_candidates(
            self.retriever,
            query_text,
            query_visual_vec=query_visual_vec,
            query_world_xyz=query_world_xyz,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            top_k=top_k,
        )

    def verify_stop(
        self,
        *,
        T_world_body: np.ndarray,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
        target_instance_id: str | None = None,
        target_label: str | None = None,
        claimed_goal_xyz_m: Sequence[float] | None = None,
        max_stop_distance_m: float = 1.8,
        horizontal_fov_rad: float = math.radians(140.0),
        require_forward_fov: bool = True,
        explicit_occluded: bool = False,
    ) -> FourDStopValidationResult:
        """Run 4D pre-STOP geometric & causal existence verification under one ``pose_revision``."""
        state = self.four_d_tracker.query_state(
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            eval_time_ns=as_of_ns,
        )
        res = validate_stop_with_4d_memory(
            instances=state["instances"],
            T_world_body=T_world_body,
            expected_pose_revision=int(state["pose_revision"]),
            target_instance_id=(
                target_instance_id
                if target_instance_id is not None
                else self._active_target_instance_id
            ),
            target_label=(
                target_label if target_label is not None else self._active_target_label
            ),
            claimed_goal_xyz_m=(
                claimed_goal_xyz_m
                if claimed_goal_xyz_m is not None
                else self._active_goal_xyz_m
            ),
            max_stop_distance_m=max_stop_distance_m,
            horizontal_fov_rad=horizontal_fov_rad,
            require_forward_fov=require_forward_fov,
            explicit_occluded=explicit_occluded,
        )
        if res.allowed:
            self._metrics["stop_checks_passed"] += 1
        else:
            self._metrics["stop_checks_rejected"] += 1
        return res

    def _publish_submap_if_new(
        self, ledger: Any, submap_id: str, pose_revision: int, T_valid: np.ndarray, published_ns: int
    ) -> None:
        if ledger is None:
            return
        revs = getattr(ledger, "_submap_revisions", {}).get(submap_id, ())
        for prior in revs:
            if int(prior.pose_revision) == int(pose_revision):
                if np.allclose(prior.T_world_submap, T_valid, rtol=0.0, atol=1e-7):
                    return
                break
        ledger.publish_submap_pose(
            submap_id, int(pose_revision), T_valid, published_ns=int(published_ns)
        )

    def _sync_submap_poses(
        self, step_input: FourDLoopStepInput, step_ns: int
    ) -> dict[str, tuple[int, np.ndarray, int]] | None:
        self._prev_submap_poses = {k: v.copy() for k, v in self._submap_poses.items()}
        ledger = getattr(self.four_d_tracker, "ledger", None)
        causal_submap_poses: dict[str, tuple[int, np.ndarray, int]] | None = None
        if step_input.submap_poses is not None:
            causal_submap_poses = {}
            for sid, item in step_input.submap_poses.items():
                if len(item) >= 3:
                    rev_i, T_ws, pub_ns = int(item[0]), item[1], int(item[2])
                else:
                    rev_i, T_ws = int(item[0]), item[1]
                    pub_ns = step_ns
                T_valid = _validate_se3_matrix(T_ws, f"submap_poses[{sid!r}]")
                self._publish_submap_if_new(ledger, str(sid), rev_i, T_valid, pub_ns)
                # Strictly gate active runtime poses by published_ns <= step_ns (zero future leak).
                if pub_ns <= step_ns and rev_i >= self._submap_pose_revs.get(str(sid), -1):
                    self._submap_poses[str(sid)] = T_valid
                    self._submap_pose_revs[str(sid)] = rev_i
                    causal_submap_poses[str(sid)] = (rev_i, T_valid, pub_ns)
        elif step_input.T_world_submap is not None:
            T_valid = _validate_se3_matrix(step_input.T_world_submap, "T_world_submap")
            self._submap_poses[step_input.submap_id] = T_valid
            self._submap_pose_revs[step_input.submap_id] = int(step_input.pose_revision)
            self._publish_submap_if_new(
                ledger, step_input.submap_id, int(step_input.pose_revision), T_valid, step_ns
            )
        elif ledger is not None and step_input.submap_id not in self._submap_poses:
            T_id = np.eye(4, dtype=np.float64)
            self._submap_poses[step_input.submap_id] = T_id
            self._submap_pose_revs[step_input.submap_id] = int(step_input.pose_revision)
            self._publish_submap_if_new(
                ledger, step_input.submap_id, int(step_input.pose_revision), T_id, step_ns
            )
        # Activate any previously buffered ledger submap revisions whose published_ns has now matured.
        if ledger is not None:
            for sid, revs in getattr(ledger, "_submap_revisions", {}).items():
                best = None
                for srev in revs:
                    if int(srev.published_ns) <= step_ns and int(srev.pose_revision) <= int(step_input.pose_revision):
                        if best is None or int(srev.pose_revision) >= int(best.pose_revision):
                            best = srev
                if best is not None and int(best.pose_revision) > self._submap_pose_revs.get(sid, -1):
                    T_act = np.asarray(best.T_world_submap, dtype=np.float64).reshape(4, 4).copy()
                    self._submap_poses[sid] = T_act
                    self._submap_pose_revs[sid] = int(best.pose_revision)
                    if causal_submap_poses is None:
                        causal_submap_poses = {}
                    causal_submap_poses[sid] = (int(best.pose_revision), T_act, int(best.published_ns))
        return causal_submap_poses or None

    def _reconcile_active_waypoint_from_obs(self, obs_mb: Mapping[str, Any] | None) -> None:
        if self._active_seq is None or not isinstance(obs_mb, Mapping):
            return
        wps = obs_mb.get("waypoints")
        if not isinstance(wps, Mapping):
            return
        last_res = wps.get("last_result")
        terminal_events = frozenset(
            {
                "waypoint_reached",
                "waypoint_failed",
                "waypoint_dropped",
                "waypoint_expired",
                "action_cancelled",
                "action_expired",
                "request_rejected",
                "waypoint_rejected",
                "terminal",
            }
        )
        should_clear = False
        if isinstance(last_res, Mapping):
            ev_name = str(last_res.get("event") or "")
            if ev_name == "terminal" or (
                last_res.get("seq") == self._active_seq and ev_name in terminal_events
            ):
                should_clear = True
        if not should_clear:
            obs_active_seq = wps.get("active_seq")
            queued = wps.get("queued", 0)
            phase = str(wps.get("phase") or "").lower()
            cur_epoch = wps.get("current_epoch")
            if (
                obs_active_seq is None
                and queued == 0
                and phase in ("idle", "terminal")
                and isinstance(cur_epoch, int)
                and not isinstance(cur_epoch, bool)
                and cur_epoch >= self.adapter.action_epoch
            ):
                should_clear = True
        if should_clear:
            self._active_seq = None
            self._active_goal_xyz_m = None
            self._active_goal_local_pose = None
            self._prev_T_world_goal = None

    def _resolve_current_world_goal(self) -> np.ndarray | None:
        if self._active_goal_local_pose is not None and self._active_goal_submap_id in self._submap_poses:
            return self._submap_poses[self._active_goal_submap_id] @ self._active_goal_local_pose
        if self._active_goal_xyz_m is not None:
            return pose_from_xyz_yaw(self._active_goal_xyz_m, 0.0)
        return None

    def _poll_arbiter_deltas(
        self,
        *,
        step_ns: int,
        pose_revision: int,
        four_d_instances: Sequence[Any],
    ) -> list[SceneDelta]:
        if self.delta_stream is None:
            return []
        raw_deltas, next_cursor = self.delta_stream.poll_causal(
            since_seq=self._delta_cursor,
            seen_seqs=self._delta_seen_seqs,
            as_of_ns=step_ns,
            pose_revision=pose_revision,
        )
        self._delta_cursor = max(self._delta_cursor, int(next_cursor))
        arb_deltas = [event for delta in raw_deltas if (event := delta.as_task_event()) is not None]

        # If our active target instance was identity_swapped to a different true instance,
        # emit a high-confidence observed target_candidate delta so arbiter preempts cleanly.
        if self._active_target_instance_id:
            norm_tid = (
                self._active_target_instance_id[5:]
                if self._active_target_instance_id.startswith("inst:")
                else self._active_target_instance_id
            )
            for snap in four_d_instances:
                if (
                    getattr(snap, "last_existence_evidence", None) == "identity_swapped"
                    and getattr(snap, "swapped_with_instance_id", None) == norm_tid
                    and getattr(snap, "instance_id", None) != norm_tid
                ):
                    obs_ids = getattr(snap, "observation_ids", ())
                    obs_id = obs_ids[-1] if obs_ids else f"swap:{snap.instance_id}:{step_ns}"
                    self._active_target_instance_id = snap.instance_id
                    self._metrics["swap_reroutes"] += 1
                    arb_deltas.append(
                        SceneDelta(
                            kind="target_candidate",
                            observation_id=str(obs_id),
                            pose_revision=int(pose_revision),
                            confidence=max(0.85, float(snap.confidence)),
                            evidence_status="observed",
                            target_id=f"inst:{snap.instance_id}",
                            label=str(snap.label),
                            goal_xyz_m=tuple(float(v) for v in snap.world_center_xyz),
                            causal_valid=True,
                            reason="identity_swapped_reroute",
                        )
                    )
                    break
        arb_deltas.sort(key=lambda d: 0 if d.kind == "target_stale" else 1)
        return arb_deltas

    def step(self, step_input: FourDLoopStepInput) -> FourDLoopStepReport:
        """Execute one synchronized full-stack perception -> 4D -> memory -> gate -> arbiter step."""
        _validate_pose_source(step_input.pose_source)
        T_wb = _validate_se3_matrix(step_input.T_world_body, "T_world_body")
        step_t = float(step_input.step_time_s)
        if not math.isfinite(step_t) or step_t < 0.0:
            raise ValueError("step_time_s must be finite and non-negative")
        step_ns = int(round(step_t * 1e9))
        rev = int(step_input.pose_revision)
        self._metrics["steps"] += 1

        causal_submap_poses = self._sync_submap_poses(step_input, step_ns)
        obs_mb = self.adapter.read_observation()
        self._reconcile_active_waypoint_from_obs(obs_mb)
        T_wg_curr = self._resolve_current_world_goal()
        if self._active_seq is not None and T_wg_curr is not None:
            self._active_goal_xyz_m = (
                float(T_wg_curr[0, 3]),
                float(T_wg_curr[1, 3]),
                float(T_wg_curr[2, 3]),
            )
        effective_rev = min(
            rev,
            self._submap_pose_revs.get(step_input.submap_id, rev),
        )

        # 1) Mainline 3 dynamic perception (deskewed 10 Hz LiDAR + 30 Hz IMM)
        dyn_point_count = 0
        imm_records: list[Any] = []
        if (
            self.lidar_filter is not None
            and step_input.lidar_points_lidar is not None
            and step_input.lidar_point_times_s is not None
            and step_input.trajectory is not None
        ):
            filt_res = self.lidar_filter.filter_scan(
                step_input.lidar_points_lidar,
                step_input.lidar_point_times_s,
                step_input.trajectory,
                T_body_lidar=step_input.T_body_lidar,
                ref_time_s=step_t,
            )
            dyn_point_count = int(len(filt_res.dynamic_points_world))
            if self.imm_tracker is not None:
                imm_records = self.imm_tracker.update_from_lidar(
                    filt_res.dynamic_points_world,
                    step_t,
                    robot_pose_world=T_wb,
                )
        elif self.imm_tracker is not None:
            imm_records = self.imm_tracker.predict_all(step_t, robot_pose_world=T_wb)

        # 2) 4D causal object segmentation, tracking & disambiguation
        if imm_records:
            self.four_d_tracker.ingest_dynamic_occupancy_records(
                imm_records,
                observation_id=f"imm:{step_ns}",
                submap_id=step_input.submap_id,
                T_world_submap=self._submap_poses.get(step_input.submap_id),
                appearance_vectors=step_input.dynamic_track_appearances,
                system_learned_ns=step_ns,
                pose_revision=effective_rev,
                state_time_s=step_t,
            )
        if (
            step_input.object_observations
            or step_input.static_anchors
            or (
                step_input.free_ray_origins_w is not None
                and step_input.free_ray_hits_w is not None
            )
        ):
            self.four_d_tracker.step_observations(
                step_input.object_observations,
                static_anchors=step_input.static_anchors,
                free_ray_origins_w=step_input.free_ray_origins_w,
                free_ray_hits_w=step_input.free_ray_hits_w,
                frustum=step_input.frustum,
                pose_revision=effective_rev,
                step_time_ns=step_ns,
            )
        for disamb in step_input.delayed_disambiguations:
            self.four_d_tracker.submit_delayed_disambiguation(**dict(disamb))

        # 3) Mainline 2 memory bridge + causal SceneDelta & DynamicOccupancy export
        bridge_sync = self.memory_bridge.sync_from_tracker(
            self.four_d_tracker,
            retriever=self.retriever,
            delta_stream=self.delta_stream,
            as_of_ns=step_ns,
            pose_revision=effective_rev,
            submap_poses=causal_submap_poses,
            action_epoch=self.adapter.action_epoch,
        )
        four_d_state = self.four_d_tracker.query_state(
            as_of_ns=step_ns,
            pose_revision=effective_rev,
            eval_time_ns=step_ns,
        )
        arb_deltas = self._poll_arbiter_deltas(
            step_ns=step_ns,
            pose_revision=effective_rev,
            four_d_instances=four_d_state["instances"],
        )

        robot_xyz = (float(T_wb[0, 3]), float(T_wb[1, 3]), float(T_wb[2, 3]))
        occ_dicts = self.memory_bridge.export_dynamic_occupancy_dicts(
            imm_records=imm_records,
            four_d_tracker=self.four_d_tracker,
            as_of_ns=step_ns,
            pose_revision=effective_rev,
            robot_xyz_m=robot_xyz,
            goal_xyz_m=self._active_goal_xyz_m,
        )
        active_target_4d_tid = (
            f"4d_{self._active_target_instance_id}"
            if self._active_target_instance_id
            else None
        )
        arb_occupancies = tuple(
            DynamicOccupancy(**d)
            for d in occ_dicts
            if d.get("track_id") != active_target_4d_tid
        )

        # Parse localization health & observation context once for loop gate + arbiter.
        health: LocalizationHealth | None = None
        if isinstance(step_input.localization_health, LocalizationHealth):
            health = step_input.localization_health
        elif isinstance(step_input.localization_health, Mapping):
            health = LocalizationHealth.from_backend_status(
                dict(step_input.localization_health)
            )
        wps = (
            obs_mb.get("waypoints")
            if isinstance(obs_mb, Mapping) and isinstance(obs_mb.get("waypoints"), Mapping)
            else {}
        )
        tc = (
            obs_mb.get("turning_circle")
            if isinstance(obs_mb, Mapping) and isinstance(obs_mb.get("turning_circle"), Mapping)
            else {}
        )

        # 4) Loop-closure body-frame relative goal & clearance risk gate
        loop_gate_decision: LoopClearanceDecision | None = None
        arb_decision: ArbiterDecision | None = None
        mailbox_payload: dict[str, Any] | None = None
        action_taken = "none"

        T_wb_prev_gate: np.ndarray | None = None
        if step_input.pre_loop_T_world_body is not None:
            T_wb_prev_gate = _validate_se3_matrix(
                step_input.pre_loop_T_world_body, "pre_loop_T_world_body"
            )
        elif self._prev_T_world_body is not None:
            T_wb_prev_gate = self._prev_T_world_body
            T_ws_prev = self._prev_submap_poses.get(step_input.submap_id)
            T_ws_curr = self._submap_poses.get(step_input.submap_id)
            if (
                T_ws_prev is not None
                and T_ws_curr is not None
                and self._prev_step_time_s is not None
            ):
                dt = max(0.0, step_t - self._prev_step_time_s)
                if dt > 0.0:
                    T_sb_prev = _invert_se3(T_ws_prev) @ self._prev_T_world_body
                    T_sb_curr = _invert_se3(T_ws_curr) @ T_wb
                    submap_step_dist = float(np.linalg.norm(T_sb_curr[:3, 3] - T_sb_prev[:3, 3]))
                    if submap_step_dist <= self._nominal_max_speed_mps * dt + 1e-6:
                        T_wb_prev_gate = T_ws_prev @ T_sb_curr

        if (
            self._active_seq is not None
            and effective_rev > self._prev_pose_revision
            and T_wb_prev_gate is not None
            and self._prev_T_world_goal is not None
            and T_wg_curr is not None
        ):
            loop_gate_decision = self.clearance_gate.evaluate(
                T_w_b_prev=T_wb_prev_gate,
                T_w_g_prev=self._prev_T_world_goal,
                T_w_b_curr=T_wb,
                T_w_g_curr=T_wg_curr,
                post_loop_clearance_m=step_input.post_loop_clearance_m,
                alternate_candidates=self._available_candidates,
                candidate_clearances_m=step_input.candidate_clearances_m,
                active_goal_xyz_m=self._active_goal_xyz_m,
                local_obstacles_body=step_input.local_obstacles_body,
            )
            if loop_gate_decision.decision == "continue":
                self._metrics["loop_continues"] += 1
            elif (
                loop_gate_decision.decision == "preempt"
                and loop_gate_decision.selected_goal_xyz_m is not None
            ):
                # Re-verify the loop-gate alternate candidate through EventDrivenTaskArbiter
                # in the SAME frame (so dynamic obstacles blocking that alternate are caught!).
                alt_goal = loop_gate_decision.selected_goal_xyz_m
                alt_id = loop_gate_decision.selected_candidate_id
                remaining_cands = tuple(
                    c for c in self._available_candidates if c.get("id") != alt_id
                )
                preempt_occ_dicts = self.memory_bridge.export_dynamic_occupancy_dicts(
                    imm_records=imm_records,
                    four_d_tracker=self.four_d_tracker,
                    as_of_ns=step_ns,
                    pose_revision=effective_rev,
                    robot_xyz_m=robot_xyz,
                    goal_xyz_m=alt_goal,
                )
                preempt_occs = tuple(
                    DynamicOccupancy(**d)
                    for d in preempt_occ_dicts
                    if d.get("track_id") != active_target_4d_tid
                )
                cand_seg = ActiveTaskSegment(
                    run_id=self.adapter.run_id,
                    action_epoch=self.adapter.action_epoch,
                    active_seq=self._active_seq,
                    target_label=self._active_target_label,
                    goal_xyz_m=alt_goal,
                    robot_xyz_m=robot_xyz,
                    phase=str(wps.get("phase") or "cruise").lower(),
                    turning_circle_safe=(
                        tc.get("safe") if isinstance(tc.get("safe"), bool) else None
                    ),
                    active_pose_revision=effective_rev,
                    frame_id="map",
                    available_candidates=remaining_cands,
                )
                arb_decision = self.arbiter.evaluate(
                    cand_seg,
                    dynamic_occupancies=preempt_occs,
                    localization_health=health,
                    scene_deltas=arb_deltas,
                    now_s=step_t,
                )
                arb_ev = arb_decision.task_event
                if arb_ev.action == "cancel":
                    self._metrics["loop_cancels"] += 1
                    mailbox_payload = self.adapter.submit_cancel(
                        reason=arb_ev.reason,
                        action_epoch=arb_ev.action_epoch,
                        obs=obs_mb,
                    )
                    self._active_seq = None
                    self._active_goal_xyz_m = None
                    self._active_goal_local_pose = None
                    action_taken = "cancel"
                elif arb_ev.action == "preempt" and arb_ev.goal_xyz_m is not None:
                    self._metrics["loop_preempts"] += 1
                    mailbox_payload = self.dispatch_goal(
                        arb_ev.goal_xyz_m,
                        target_label=self._active_target_label,
                        target_instance_id=self._active_target_instance_id,
                        submap_id=step_input.submap_id,
                        T_world_submap=self._submap_poses.get(step_input.submap_id),
                        preempt=True,
                        obs=obs_mb,
                    )
                    action_taken = "preempt"
                else:
                    self._metrics["loop_preempts"] += 1
                    mailbox_payload = self.dispatch_goal(
                        alt_goal,
                        target_label=self._active_target_label,
                        target_instance_id=self._active_target_instance_id,
                        submap_id=step_input.submap_id,
                        T_world_submap=self._submap_poses.get(step_input.submap_id),
                        preempt=True,
                        obs=obs_mb,
                    )
                    action_taken = "preempt"
            else:
                self._metrics["loop_cancels"] += 1
                mailbox_payload = self.adapter.submit_cancel(
                    reason=loop_gate_decision.reason,
                    obs=obs_mb,
                )
                self._active_seq = None
                self._active_goal_xyz_m = None
                self._active_goal_local_pose = None
                action_taken = "cancel"

        # 5) Mainline 1 EventDrivenTaskArbiter -> real mailbox dispatch (recoverable only)
        if action_taken == "none" and self._active_seq is not None:
            # If LoopClearanceGate explicitly cleared a benign loop shift, mask
            # low-amplitude loop_revision_jump so arbiter never false-cancels it.
            eff_health = health
            if (
                loop_gate_decision is not None
                and loop_gate_decision.decision == "continue"
                and eff_health is not None
                and eff_health.status == "loop_revision_jump"
            ):
                eff_health = LocalizationHealth(
                    status="healthy",
                    pose_revision=effective_rev,
                    loop_jump_m=eff_health.loop_jump_m,
                    evidence_reason="body_frame_loop_gate_safe",
                )

            segment = ActiveTaskSegment(
                run_id=self.adapter.run_id,
                action_epoch=self.adapter.action_epoch,
                active_seq=self._active_seq,
                target_label=self._active_target_label,
                goal_xyz_m=self._active_goal_xyz_m,
                robot_xyz_m=robot_xyz,
                phase=str(wps.get("phase") or "cruise").lower(),
                turning_circle_safe=(
                    tc.get("safe") if isinstance(tc.get("safe"), bool) else None
                ),
                active_pose_revision=effective_rev,
                frame_id="map",
                available_candidates=tuple(self._available_candidates),
            )
            arb_kwargs: dict[str, Any] = {
                "dynamic_occupancies": arb_occupancies,
                "localization_health": eff_health,
                "scene_deltas": arb_deltas,
                "now_s": step_t,
            }
            if step_input.probe_signal is not None:
                arb_kwargs["probe_signal"] = step_input.probe_signal
            if step_input.fast_verdict is not None:
                arb_kwargs["fast_verdict"] = step_input.fast_verdict
            arb_decision = self.arbiter.evaluate(segment, **arb_kwargs)
            ev = arb_decision.task_event
            action_taken = ev.action

            if ev.action == "preempt" and ev.goal_xyz_m is not None:
                if ev.triggered_by == "dynamic_occupancy":
                    self._metrics["dynamic_preempts"] += 1
                next_tid = self._active_target_instance_id
                if ev.target_id and ev.target_id.startswith("inst:"):
                    next_tid = ev.target_id[5:]
                mailbox_payload = self.dispatch_goal(
                    ev.goal_xyz_m,
                    target_label=self._active_target_label,
                    target_instance_id=next_tid,
                    submap_id=step_input.submap_id,
                    T_world_submap=self._submap_poses.get(step_input.submap_id),
                    preempt=True,
                    obs=obs_mb,
                )
            elif ev.action == "cancel":
                if ev.triggered_by == "dynamic_occupancy":
                    self._metrics["dynamic_cancels"] += 1
                elif ev.triggered_by == "scene_delta":
                    self._metrics["stale_target_cancels"] += 1
                else:
                    self._metrics["static_false_cancels"] += 1
                mailbox_payload = self.adapter.submit_cancel(
                    reason=ev.reason,
                    action_epoch=ev.action_epoch,
                    obs=obs_mb,
                )
                self._active_seq = None
                self._active_goal_xyz_m = None
                self._active_goal_local_pose = None
            elif ev.action == "yaw":
                mailbox_payload = self.adapter.submit_yaw(
                    delta_yaw_rad=math.pi,
                    preempt=True,
                    action_epoch=ev.action_epoch,
                    obs=obs_mb,
                )
            elif ev.action == "playbook":
                pb_params = dict(ev.maneuver_params or {})
                if ev.goal_xyz_m is not None:
                    mailbox_payload = self.dispatch_goal(
                        ev.goal_xyz_m,
                        target_label=self._active_target_label,
                        target_instance_id=self._active_target_instance_id,
                        submap_id=step_input.submap_id,
                        T_world_submap=self._submap_poses.get(step_input.submap_id),
                        preempt=True,
                        reverse=bool(pb_params.get("reverse", False)),
                        obs=obs_mb,
                    )
                elif float(pb_params.get("duration_s", 0.0)) > 0.0 and hasattr(
                    self.adapter, "submit_maneuver"
                ):
                    fwd = max(-0.8, min(0.8, float(pb_params.get("body_forward_mps", 0.0))))
                    if bool(pb_params.get("reverse", False)) and fwd > 0.0:
                        fwd = -fwd
                    lat = max(-0.05, min(0.05, float(pb_params.get("body_lateral_mps", 0.0))))
                    yaw_r = max(-0.15, min(0.15, float(pb_params.get("yaw_rate_rps", 0.0))))
                    dur = max(0.1, min(2.0, float(pb_params.get("duration_s", 0.5))))
                    mailbox_payload = self.adapter.submit_maneuver(
                        body_forward_mps=fwd,
                        body_lateral_mps=lat,
                        yaw_rate_rps=yaw_r,
                        duration_s=dur,
                        preempt=True,
                        action_epoch=ev.action_epoch,
                        obs=obs_mb,
                    )

        self._prev_pose_revision = effective_rev
        self._prev_step_time_s = step_t
        self._prev_T_world_body = T_wb
        self._prev_T_world_goal = self._resolve_current_world_goal()

        return FourDLoopStepReport(
            step_time_s=step_t,
            pose_revision=effective_rev,
            dynamic_point_count=dyn_point_count,
            dynamic_occupancies=arb_occupancies,
            bridge_sync=bridge_sync,
            scene_deltas=tuple(arb_deltas),
            loop_gate_decision=loop_gate_decision,
            arbiter_decision=arb_decision,
            mailbox_payload=mailbox_payload,
            action_taken=action_taken,
            active_seq=self._active_seq,
            active_epoch=self.adapter.action_epoch,
            active_goal_xyz_m=self._active_goal_xyz_m,
            target_instance_id=self._active_target_instance_id,
            metrics=self.metrics(),
        )
