"""Slim event-driven task arbiter and lightweight cross-mainline contracts (ADR-0005)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Mapping, Sequence

from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastProbeSignal,
    FastSelectorVerdict,
    TacticalPlaybook,
)
from embodied_navigation.agent.runtime.sentinel_transport import AsyncDecisionRunner, SentinelVerdict

from embodied_navigation.common.geometry import point_to_segment_dist_2d
from embodied_navigation.common.spatial_events import (
    SceneDelta, TaskOccupancy as DynamicOccupancy, VALID_OCCUPANCY_SOURCES,
    VALID_SCENE_DELTA_KINDS, VALID_EVIDENCE_STATUSES,
)

VALID_OCCUPANCY_STATES = ("unknown", "occupied", "free")
VALID_HEALTH_STATUSES = (
    "healthy",
    "prior_localization",
    "needs_active_loop",
    "degraded_vio",
    "degraded_lidar",
    "zupt_stationary",
    "loop_revision_jump",
    "unknown",
)
VALID_TASK_ACTIONS = (
    "continue",
    "cancel",
    "preempt",
    "yaw",
    "playbook",
    "escalate",
    "wake_main_agent",
    "fork_query",
    "stop",
)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _finite_vec3(values: Sequence[Any], name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3")
    return (
        _finite_float(values[0], f"{name}[0]"),
        _finite_float(values[1], f"{name}[1]"),
        _finite_float(values[2], f"{name}[2]"),
    )


def _optional_vec3(values: Sequence[Any] | None, name: str) -> tuple[float, float, float] | None:
    if values is None:
        return None
    if len(values) < 2:
        raise ValueError(f"{name} must have at least 2 elements")
    z = 0.0 if len(values) == 2 else values[2]
    return (
        _finite_float(values[0], f"{name}[0]"),
        _finite_float(values[1], f"{name}[1]"),
        _finite_float(z, f"{name}[2]"),
    )


@dataclass(frozen=True)
class LocalizationHealth:
    """Mainline 3 -> Mainline 1 localization degradation and loop revision summary."""

    status: str = "unknown"
    degradation_type: str = "none"
    needs_active_loop: bool = False
    recommended_action: str = "none"
    travel_since_last_loop_m: float | None = None
    last_loop_age_s: float | None = None
    pose_revision: int = 0
    loop_jump_m: float = 0.0
    evidence_reason: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_HEALTH_STATUSES:
            raise ValueError(f"unsupported localization status: {self.status!r}")
        if isinstance(self.pose_revision, bool) or not isinstance(self.pose_revision, int) or self.pose_revision < 0:
            raise ValueError("pose_revision must be a non-negative integer")
        jump = _finite_float(self.loop_jump_m, "loop_jump_m")
        if jump < 0.0:
            raise ValueError("loop_jump_m must be non-negative")
        object.__setattr__(self, "loop_jump_m", jump)

    @classmethod
    def from_backend_status(
        cls,
        backend_status: dict[str, Any] | None,
        *,
        max_travel_since_loop_m: float = 20.0,
        max_loop_age_s: float = 180.0,
    ) -> LocalizationHealth:
        if not isinstance(backend_status, dict) or not backend_status:
            return cls(status="unknown")
        stats = backend_status.get("stats")
        s = stats if isinstance(stats, dict) else backend_status

        raw_rev = s.get("pose_revision", backend_status.get("pose_revision", 0))
        pose_rev = int(raw_rev) if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) and raw_rev >= 0 else 0
        raw_jump = s.get("loop_jump_m", backend_status.get("loop_jump_m", 0.0))
        try:
            loop_jump = max(0.0, float(raw_jump)) if raw_jump is not None and not isinstance(raw_jump, bool) else 0.0
        except (TypeError, ValueError):
            loop_jump = 0.0
        if not math.isfinite(loop_jump):
            loop_jump = 0.0

        degradation = str(
            s.get("degradation_type") or backend_status.get("degradation_type") or "none"
        ).strip()
        explicit_status = s.get("status") or backend_status.get("status")
        raw_travel = s.get("travel_since_last_loop_m", backend_status.get("travel_since_last_loop_m"))
        raw_age = s.get("last_loop_age_s", backend_status.get("last_loop_age_s"))
        travel_m = float(raw_travel) if isinstance(raw_travel, (int, float)) and not isinstance(raw_travel, bool) and math.isfinite(float(raw_travel)) else None
        age_s = float(raw_age) if isinstance(raw_age, (int, float)) and not isinstance(raw_age, bool) and math.isfinite(float(raw_age)) else None

        if isinstance(explicit_status, str) and explicit_status in VALID_HEALTH_STATUSES:
            status = explicit_status
            needs_loop = bool(s.get("needs_active_loop", status == "needs_active_loop"))
        elif degradation in ("degraded_vio", "vio_diverged"):
            status = "degraded_vio"
            needs_loop = False
        elif degradation in ("degraded_lidar", "lidar_degraded"):
            status = "degraded_lidar"
            needs_loop = False
        elif loop_jump > 0.0 and bool(s.get("loop_revised", backend_status.get("loop_revised", False))):
            status = "loop_revision_jump"
            needs_loop = False
        elif (travel_m is not None and travel_m > max_travel_since_loop_m) or (
            age_s is not None and age_s > max_loop_age_s
        ):
            status = "needs_active_loop"
            needs_loop = True
        elif travel_m is not None or age_s is not None:
            status = "healthy"
            needs_loop = False
        else:
            status = "unknown"
            needs_loop = False

        rec = str(
            s.get("recommended_action")
            or backend_status.get("recommended_action")
            or ("active_relocalize_spin" if needs_loop else "replan" if status in ("degraded_vio", "degraded_lidar", "loop_revision_jump") else "none")
        )
        return cls(
            status=status,
            degradation_type=degradation,
            needs_active_loop=needs_loop,
            recommended_action=rec,
            travel_since_last_loop_m=travel_m,
            last_loop_age_s=age_s,
            pose_revision=pose_rev,
            loop_jump_m=loop_jump,
            evidence_reason=str(s.get("reason") or backend_status.get("reason") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "degradation_type": self.degradation_type,
            "needs_active_loop": self.needs_active_loop,
            "recommended_action": self.recommended_action,
            "travel_since_last_loop_m": self.travel_since_last_loop_m,
            "last_loop_age_s": self.last_loop_age_s,
            "pose_revision": self.pose_revision,
            "loop_jump_m": self.loop_jump_m,
            "evidence_reason": self.evidence_reason,
        }


@dataclass(frozen=True)
class TaskEvent:
    """Mainline 1 -> 规划/执行层任务干预契约（向后兼容扩展预案与机动参数）。"""

    run_id: str
    action_epoch: int
    active_seq: int | None
    action: str
    reason: str
    source_frame_seq: int | None = None
    observation_id: str | None = None
    deadline_s: float | None = None
    target_id: str | None = None
    goal_xyz_m: tuple[float, float, float] | None = None
    recoverable: bool = True
    triggered_by: str = "arbiter"
    playbook_id: str | None = None
    maneuver_params: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.action not in VALID_TASK_ACTIONS:
            raise ValueError(f"unsupported task action: {self.action!r}")
        if isinstance(self.action_epoch, bool) or not isinstance(self.action_epoch, int) or self.action_epoch < 0:
            raise ValueError("action_epoch must be a non-negative integer")
        if self.goal_xyz_m is not None:
            object.__setattr__(self, "goal_xyz_m", _finite_vec3(self.goal_xyz_m, "goal_xyz_m"))
        if self.deadline_s is not None:
            object.__setattr__(self, "deadline_s", _finite_float(self.deadline_s, "deadline_s"))
        if self.action == "stop" and self.recoverable:
            object.__setattr__(self, "recoverable", False)
        if self.playbook_id is not None:
            norm_pb = str(self.playbook_id).strip().upper()
            object.__setattr__(self, "playbook_id", norm_pb or None)
        if self.maneuver_params is not None:
            object.__setattr__(self, "maneuver_params", dict(self.maneuver_params))

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "action_epoch": self.action_epoch,
            "active_seq": self.active_seq,
            "action": self.action,
            "reason": self.reason,
            "source_frame_seq": self.source_frame_seq,
            "observation_id": self.observation_id,
            "deadline_s": self.deadline_s,
            "target_id": self.target_id,
            "goal_xyz_m": list(self.goal_xyz_m) if self.goal_xyz_m is not None else None,
            "recoverable": self.recoverable,
            "triggered_by": self.triggered_by,
            "playbook_id": self.playbook_id,
            "maneuver_params": dict(self.maneuver_params) if self.maneuver_params is not None else None,
        }


@dataclass(frozen=True)
class ActiveTaskSegment:
    """Current active task and waypoint segment state consumed by the arbiter."""

    run_id: str
    action_epoch: int
    active_seq: int | None = None
    target_label: str = ""
    goal_xyz_m: tuple[float, float, float] | None = None
    robot_xyz_m: tuple[float, float, float] | None = None
    distance_to_goal_m: float | None = None
    phase: str = "idle"
    turning_circle_safe: bool | None = None
    active_pose_revision: int = 0
    near_junction: bool = False
    semantic_ambiguity: bool = False
    junction_key: str | None = None
    frame_id: str = "map"
    available_candidates: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ArbiterDecision:
    """Structured decision emitted by EventDrivenTaskArbiter."""

    task_event: TaskEvent
    should_fork: bool = False
    wake_main_agent: bool = False
    record_in_main_context: bool = False
    fork_reason: str = ""
    context_summary: str = ""


_BODY_LOCAL_FRAMES = frozenset({"body", "base", "base_link"})


class EventDrivenTaskArbiter:
    """Slim ADR-0005 event-driven arbiter replacing continuous 2-3 Hz fork polling.

    Consumes Mainline 3 (`DynamicOccupancy`, `LocalizationHealth`) and Mainline 2
    (`SceneDelta`) events silently against the active task segment. Triggers a single
    deduplicated lightweight fork only on approaching junctions or semantic ambiguity.
    All mid-run replanning interrupts emit recoverable `cancel` or `preempt` (never
    run-terminating `stop`).
    """

    def __init__(
        self,
        *,
        fork_runner: AsyncDecisionRunner | None = None,
        dynamic_block_distance_m: float = 1.5,
        loop_jump_replan_m: float = 0.75,
        target_preempt_confidence: float = 0.75,
        fork_low_confidence: float = 0.35,
        fork_cooldown_s: float = 2.0,
        spin_cooldown_s: float = 10.0,
        default_event_ttl_s: float = 5.0,
        max_fork_in_flight_s: float = 1.5,
        auto_preempt_on_block: bool = True,
        playbooks: Mapping[str, TacticalPlaybook] = DEFAULT_TACTICAL_PLAYBOOKS,
    ) -> None:
        self.fork_runner = fork_runner
        self.dynamic_block_distance_m = _finite_float(
            dynamic_block_distance_m, "dynamic_block_distance_m"
        )
        self.loop_jump_replan_m = _finite_float(loop_jump_replan_m, "loop_jump_replan_m")
        self.target_preempt_confidence = _finite_float(
            target_preempt_confidence, "target_preempt_confidence"
        )
        self.fork_low_confidence = _finite_float(fork_low_confidence, "fork_low_confidence")
        self.fork_cooldown_s = max(0.0, _finite_float(fork_cooldown_s, "fork_cooldown_s"))
        self.spin_cooldown_s = max(0.0, _finite_float(spin_cooldown_s, "spin_cooldown_s"))
        self.default_event_ttl_s = max(
            0.1, _finite_float(default_event_ttl_s, "default_event_ttl_s")
        )
        self.max_fork_in_flight_s = max(
            0.1, _finite_float(max_fork_in_flight_s, "max_fork_in_flight_s")
        )
        self.auto_preempt_on_block = bool(auto_preempt_on_block)
        self.playbooks = dict(playbooks)

        self._frame_seq = 0
        self._fork_in_flight = False
        self._fork_in_flight_epoch: int | None = None
        self._fork_submitted_at_s: float | None = None
        self._last_fork_time_s: float | None = None
        self._last_spin_time_s: float | None = None
        self._forked_keys: set[tuple[int, str]] = set()
        self._fork_state_by_frame: dict[int, tuple[str, bool | None]] = {}
        self._last_applied_fast_seq: dict[int, int] = {}
        self._metrics: dict[str, int] = {
            "evaluations": 0,
            "fork_triggers": 0,
            "ephemeral_cont_count": 0,
            "dynamic_interventions": 0,
            "health_interventions": 0,
            "scene_interventions": 0,
            "fork_interventions": 0,
            "probe_interventions": 0,
            "playbook_interventions": 0,
            "escalations": 0,
            "stale_fast_verdicts_dropped": 0,
        }

    def metrics(self) -> dict[str, int]:
        return dict(self._metrics)

    @staticmethod
    def _resolve_candidate_goal(
        candidates: Sequence[dict[str, Any]],
        target_id: str | None,
        default_z: float = 0.0,
    ) -> tuple[float, float, float] | None:
        if not target_id:
            return None
        for item in candidates:
            if not isinstance(item, dict) or item.get("id") != target_id:
                continue
            raw_goal = item.get("goal_xyz_m")
            if isinstance(raw_goal, (list, tuple)) and len(raw_goal) == 3:
                return _optional_vec3(raw_goal, "goal_xyz_m")
            raw_xy = item.get("xy")
            if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
                z = item.get("z", default_z)
                return _optional_vec3([raw_xy[0], raw_xy[1], z], "xy")
        return None

    def _pick_alternate_candidate(
        self,
        segment: ActiveTaskSegment,
        blocked_tracks: Sequence[DynamicOccupancy],
    ) -> tuple[str, tuple[float, float, float]] | None:
        seg_frame = segment.frame_id.strip()
        if any(tr.frame_id.strip() != seg_frame for tr in blocked_tracks):
            # Never auto-preempt across mismatched coordinate frames; fall back to cancel.
            return None
        default_z = segment.robot_xyz_m[2] if segment.robot_xyz_m is not None else 0.0
        for cand in segment.available_candidates:
            if not isinstance(cand, dict) or cand.get("blacklisted"):
                continue
            cid = cand.get("id")
            if not isinstance(cid, str) or not cid.strip():
                continue
            goal = self._resolve_candidate_goal([cand], cid.strip(), default_z=default_z)
            if goal is None:
                continue
            if segment.goal_xyz_m is not None and math.dist(goal[:2], segment.goal_xyz_m[:2]) < 0.4:
                continue
            blocked_path = False
            for tr in blocked_tracks:
                if math.dist(goal[:2], tr.position_xyz_m[:2]) < 0.8:
                    blocked_path = True
                    break
                if segment.robot_xyz_m is not None:
                    corridor_d = point_to_segment_dist_2d(
                        tr.position_xyz_m[0],
                        tr.position_xyz_m[1],
                        segment.robot_xyz_m[0],
                        segment.robot_xyz_m[1],
                        goal[0],
                        goal[1],
                    )
                    if corridor_d < 0.8:
                        blocked_path = True
                        break
            if not blocked_path:
                return cid.strip(), goal
        return None

    def _make_decision(
        self,
        segment: ActiveTaskSegment,
        *,
        action: str,
        reason: str,
        now_s: float,
        triggered_by: str,
        wake_main_agent: bool = False,
        record_in_main_context: bool = False,
        should_fork: bool = False,
        fork_reason: str = "",
        context_summary: str = "",
        source_frame_seq: int | None = None,
        observation_id: str | None = None,
        target_id: str | None = None,
        goal_xyz_m: tuple[float, float, float] | None = None,
        playbook_id: str | None = None,
        maneuver_params: dict[str, Any] | None = None,
    ) -> ArbiterDecision:
        next_epoch = (
            segment.action_epoch + 1
            if action in ("cancel", "preempt", "yaw", "playbook")
            else segment.action_epoch
        )
        ev = TaskEvent(
            run_id=segment.run_id,
            action_epoch=next_epoch,
            active_seq=segment.active_seq,
            action=action,
            reason=reason,
            source_frame_seq=source_frame_seq,
            observation_id=observation_id,
            deadline_s=now_s + self.default_event_ttl_s,
            target_id=target_id,
            goal_xyz_m=goal_xyz_m,
            recoverable=(action != "stop"),
            triggered_by=triggered_by,
            playbook_id=playbook_id,
            maneuver_params=maneuver_params,
        )
        return ArbiterDecision(
            task_event=ev,
            should_fork=should_fork,
            wake_main_agent=wake_main_agent,
            record_in_main_context=record_in_main_context,
            fork_reason=fork_reason,
            context_summary=context_summary,
        )

    def _resolve_fast_verdict_decision(
        self,
        segment: ActiveTaskSegment,
        verdict: FastSelectorVerdict,
        now_s: float,
    ) -> ArbiterDecision | None:
        """按单调 `(action_epoch, frame_seq)` 校核并映射 Layer 1 快选预案结果。"""
        if verdict.action_epoch < segment.action_epoch:
            self._metrics["stale_fast_verdicts_dropped"] += 1
            return None
        last_seq = self._last_applied_fast_seq.get(verdict.action_epoch, 0)
        if verdict.frame_seq > 0 and verdict.frame_seq <= last_seq:
            self._metrics["stale_fast_verdicts_dropped"] += 1
            return None
        if verdict.frame_seq > 0:
            self._last_applied_fast_seq[verdict.action_epoch] = verdict.frame_seq
            if len(self._last_applied_fast_seq) > 64:
                oldest_ep = min(self._last_applied_fast_seq)
                self._last_applied_fast_seq.pop(oldest_ep, None)

        if verdict.escalate or verdict.playbook_id == "ESCALATE_SLOW":
            self._metrics["escalations"] += 1
            return self._make_decision(
                segment,
                action="escalate",
                reason=verdict.reason_code or "layer1_escalate_slow",
                now_s=now_s,
                triggered_by="layer1_fast_selector",
                wake_main_agent=True,
                record_in_main_context=True,
                source_frame_seq=verdict.frame_seq or None,
                target_id=verdict.target_id,
                playbook_id=verdict.playbook_id,
                context_summary=(
                    f"[arbiter:layer1_escalate] playbook={verdict.playbook_id} "
                    f"risk={verdict.risk} reason={verdict.reason_code}"
                ),
            )

        if verdict.playbook_id in ("NOOP", "CONT"):
            self._metrics["ephemeral_cont_count"] += 1
            return self._make_decision(
                segment,
                action="continue",
                reason=verdict.reason_code or f"layer1_{verdict.playbook_id.lower()}",
                now_s=now_s,
                triggered_by="layer1_fast_selector",
                wake_main_agent=False,
                record_in_main_context=False,
                source_frame_seq=verdict.frame_seq or None,
                playbook_id=verdict.playbook_id,
            )

        pb = self.playbooks.get(verdict.playbook_id) or DEFAULT_TACTICAL_PLAYBOOKS.get(
            verdict.playbook_id
        )
        if pb is None:
            return None

        if pb.playbook_id == "DETOUR" and verdict.target_id:
            default_z = segment.robot_xyz_m[2] if segment.robot_xyz_m is not None else 0.0
            goal = self._resolve_candidate_goal(
                segment.available_candidates, verdict.target_id, default_z=default_z
            )
            if goal is not None:
                self._metrics["playbook_interventions"] += 1
                if pb.wakes_slow_brain:
                    self._metrics["escalations"] += 1
                return self._make_decision(
                    segment,
                    action="preempt",
                    reason=verdict.reason_code or "layer1_detour_preempt",
                    now_s=now_s,
                    triggered_by="layer1_fast_selector",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    source_frame_seq=verdict.frame_seq or None,
                    target_id=verdict.target_id,
                    goal_xyz_m=goal,
                    playbook_id=pb.playbook_id,
                    maneuver_params=pb.to_maneuver_params(),
                    context_summary=(
                        f"[arbiter:layer1_detour] target={verdict.target_id} "
                        f"reason={verdict.reason_code}"
                    ),
                )

        if pb.requires_clear_side and segment.turning_circle_safe is False:
            hold_pb = self.playbooks.get("HOLD_WAIT") or DEFAULT_TACTICAL_PLAYBOOKS["HOLD_WAIT"]
            self._metrics["playbook_interventions"] += 1
            return self._make_decision(
                segment,
                action="playbook",
                reason=f"{pb.playbook_id.lower()}_unsafe_side_hold",
                now_s=now_s,
                triggered_by="layer1_fast_selector",
                wake_main_agent=hold_pb.wakes_slow_brain,
                record_in_main_context=hold_pb.wakes_slow_brain,
                source_frame_seq=verdict.frame_seq or None,
                target_id=verdict.target_id,
                playbook_id=hold_pb.playbook_id,
                maneuver_params=hold_pb.to_maneuver_params(),
            )

        self._metrics["playbook_interventions"] += 1
        if pb.wakes_slow_brain:
            self._metrics["escalations"] += 1
        return self._make_decision(
            segment,
            action="playbook",
            reason=verdict.reason_code or f"playbook:{pb.playbook_id}",
            now_s=now_s,
            triggered_by="layer1_fast_selector",
            wake_main_agent=pb.wakes_slow_brain,
            record_in_main_context=pb.wakes_slow_brain,
            source_frame_seq=verdict.frame_seq or None,
            target_id=verdict.target_id,
            playbook_id=pb.playbook_id,
            maneuver_params=pb.to_maneuver_params(),
            context_summary=(
                f"[arbiter:playbook] id={pb.playbook_id} risk={verdict.risk} "
                f"reason={verdict.reason_code}"
                if pb.wakes_slow_brain
                else ""
            ),
        )

    def _consume_pending_fork(
        self,
        segment: ActiveTaskSegment,
        now_s: float,
    ) -> ArbiterDecision | None:
        if self.fork_runner is None:
            return None
        verdict: SentinelVerdict | None = self.fork_runner.poll_latest()
        if verdict is None:
            if self._fork_in_flight:
                runner_busy = getattr(self.fork_runner, "has_pending_or_active", None)
                timed_out = (
                    self._fork_submitted_at_s is not None
                    and (now_s - self._fork_submitted_at_s) > self.max_fork_in_flight_s
                )
                if runner_busy is False or timed_out:
                    self._fork_in_flight = False
                    self._fork_in_flight_epoch = None
                    self._fork_submitted_at_s = None
            return None
        self._fork_in_flight = False
        self._fork_in_flight_epoch = None
        self._fork_submitted_at_s = None
        submitted_state = (
            self._fork_state_by_frame.pop(verdict.frame_seq, None)
            if verdict.frame_seq is not None
            else None
        )
        if isinstance(verdict, FastSelectorVerdict):
            return self._resolve_fast_verdict_decision(segment, verdict, now_s)
        if verdict.action_epoch is not None and verdict.action_epoch < segment.action_epoch:
            return None

        if verdict.act == "CONT":
            self._metrics["ephemeral_cont_count"] += 1
            return self._make_decision(
                segment,
                action="continue",
                reason=verdict.reason or "fork_cont",
                now_s=now_s,
                triggered_by="fork_sentinel",
                wake_main_agent=False,
                record_in_main_context=False,
                source_frame_seq=verdict.frame_seq,
            )

        self._metrics["fork_interventions"] += 1
        if verdict.act == "PREEMPT" and not verdict.fallback:
            default_z = segment.robot_xyz_m[2] if segment.robot_xyz_m is not None else 0.0
            goal = self._resolve_candidate_goal(
                segment.available_candidates, verdict.target_id, default_z=default_z
            )
            if goal is not None:
                return self._make_decision(
                    segment,
                    action="preempt",
                    reason=verdict.reason or "fork_preempt",
                    now_s=now_s,
                    triggered_by="fork_sentinel",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    source_frame_seq=verdict.frame_seq,
                    target_id=verdict.target_id,
                    goal_xyz_m=goal,
                    context_summary=f"[arbiter:fork_preempt] target={verdict.target_id} reason={verdict.reason}",
                )

        if verdict.act == "SPIN":
            if segment.turning_circle_safe is False:
                return self._make_decision(
                    segment,
                    action="cancel",
                    reason="fork_spin_blocked_cancel",
                    now_s=now_s,
                    triggered_by="fork_sentinel",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    source_frame_seq=verdict.frame_seq,
                    context_summary=f"[arbiter:fork_cancel] unsafe_spin reason={verdict.reason}",
                )
            self._last_spin_time_s = now_s
            return self._make_decision(
                segment,
                action="yaw",
                reason=verdict.reason or "fork_active_loop_spin",
                now_s=now_s,
                triggered_by="fork_sentinel",
                wake_main_agent=False,
                record_in_main_context=False,
                source_frame_seq=verdict.frame_seq,
            )

        # STOP or CANCEL from a mid-run fork always translates to recoverable cancel,
        # while honoring the safe-brake suppression gate aligned to submission frame_seq.
        v_phase, v_tc_safe = (
            submitted_state
            if submitted_state is not None
            else (segment.phase, segment.turning_circle_safe)
        )
        if (
            verdict.act == "STOP"
            and v_phase in ("brake", "idle")
            and v_tc_safe is True
        ):
            self._metrics["ephemeral_cont_count"] += 1
            return self._make_decision(
                segment,
                action="continue",
                reason="suppressed_stop_safe_brake_phase",
                now_s=now_s,
                triggered_by="fork_sentinel",
                wake_main_agent=False,
                record_in_main_context=False,
                source_frame_seq=verdict.frame_seq,
            )
        return self._make_decision(
            segment,
            action="cancel",
            reason=verdict.reason or f"fork_{verdict.act.lower()}_replan",
            now_s=now_s,
            triggered_by="fork_sentinel",
            wake_main_agent=True,
            record_in_main_context=True,
            source_frame_seq=verdict.frame_seq,
            context_summary=f"[arbiter:fork_cancel] act={verdict.act} reason={verdict.reason}",
        )

    def _matches_active_target(self, segment: ActiveTaskSegment, delta: SceneDelta) -> bool:
        if delta.label and segment.target_label:
            if delta.label.strip().lower() != segment.target_label.strip().lower():
                return False
        if delta.goal_xyz_m is not None and segment.goal_xyz_m is not None:
            return (
                math.dist(delta.goal_xyz_m[:2], segment.goal_xyz_m[:2]) <= 1.2
                and abs(delta.goal_xyz_m[2] - segment.goal_xyz_m[2]) <= 1.5
            )
        return bool(delta.label and segment.target_label)

    def evaluate(
        self,
        segment: ActiveTaskSegment,
        *,
        dynamic_occupancies: Sequence[DynamicOccupancy] = (),
        localization_health: LocalizationHealth | None = None,
        scene_deltas: Sequence[SceneDelta] = (),
        fork_payload: dict[str, Any] | None = None,
        now_s: float | None = None,
        fork_capture_time_s: float | None = None,
        probe_signal: FastProbeSignal | None = None,
        fast_verdict: FastSelectorVerdict | None = None,
    ) -> ArbiterDecision:
        """按严格抢占优先级仲裁：Layer 0 快探针抢占/升级 > 最新代次 Layer 1 > Layer 2。"""
        cur_now = float(now_s) if now_s is not None else time.monotonic()
        self._metrics["evaluations"] += 1

        if self._fork_in_flight and self._fork_in_flight_epoch != segment.action_epoch:
            self._fork_in_flight = False
            self._fork_in_flight_epoch = None
            self._fork_submitted_at_s = None

        fork_decision = self._consume_pending_fork(segment, cur_now)

        # 0) Layer 0 本地快探针抢占与异常升级拥有最高优先级，先于一切 Layer 1/Layer 2 裁决
        if probe_signal is not None and probe_signal.action_epoch >= segment.action_epoch:
            if probe_signal.level == "preempt":
                self._metrics["probe_interventions"] += 1
                if probe_signal.recommended_reflex == "HOLD":
                    hold_pb = (
                        self.playbooks.get("HOLD_WAIT")
                        or DEFAULT_TACTICAL_PLAYBOOKS["HOLD_WAIT"]
                    )
                    self._metrics["playbook_interventions"] += 1
                    return self._make_decision(
                        segment,
                        action="playbook",
                        reason=f"layer0_probe_hold:{','.join(probe_signal.flags) or 'near_obstacle'}",
                        now_s=cur_now,
                        triggered_by="layer0_fast_probe",
                        wake_main_agent=False,
                        record_in_main_context=False,
                        playbook_id=hold_pb.playbook_id,
                        maneuver_params=hold_pb.to_maneuver_params(),
                    )
                return self._make_decision(
                    segment,
                    action="cancel",
                    reason=f"layer0_probe_preempt:{','.join(probe_signal.flags) or 'critical_obstacle'}",
                    now_s=cur_now,
                    triggered_by="layer0_fast_probe",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    context_summary=(
                        f"[layer0:preempt] flags={list(probe_signal.flags)} "
                        f"clr={probe_signal.min_clearance_m} ttc={probe_signal.nearest_ttc_s}"
                    ),
                )
            if probe_signal.level == "escalate":
                self._metrics["probe_interventions"] += 1
                self._metrics["escalations"] += 1
                return self._make_decision(
                    segment,
                    action="escalate",
                    reason=f"layer0_probe_escalate:{','.join(probe_signal.flags) or 'anomaly'}",
                    now_s=cur_now,
                    triggered_by="layer0_fast_probe",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    playbook_id="ESCALATE_SLOW",
                    context_summary=(
                        f"[layer0:escalate] flags={list(probe_signal.flags)} "
                        f"stuck={probe_signal.stuck_duration_s:.2f}s "
                        f"clr={probe_signal.min_clearance_m}"
                    ),
                )

        # 1) LocalizationHealth from Mainline 3 (always checked before any Fork PREEMPT/yaw)
        if localization_health is not None:
            if localization_health.status in ("degraded_vio", "degraded_lidar"):
                self._metrics["health_interventions"] += 1
                return self._make_decision(
                    segment,
                    action="cancel",
                    reason=f"localization_{localization_health.status}",
                    now_s=cur_now,
                    triggered_by="localization_health",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    context_summary=(
                        f"[arbiter:health_cancel] status={localization_health.status} "
                        f"reason={localization_health.evidence_reason}"
                    ),
                )
            if (
                localization_health.status == "loop_revision_jump"
                and localization_health.loop_jump_m >= self.loop_jump_replan_m
            ):
                self._metrics["health_interventions"] += 1
                return self._make_decision(
                    segment,
                    action="cancel",
                    reason=f"loop_revision_jump:{localization_health.loop_jump_m:.2f}m",
                    now_s=cur_now,
                    triggered_by="localization_health",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    context_summary=(
                        f"[arbiter:loop_jump] pose_revision={localization_health.pose_revision} "
                        f"jump_m={localization_health.loop_jump_m:.2f}"
                    ),
                )
            if localization_health.needs_active_loop:
                spin_ready = (
                    self._last_spin_time_s is None
                    or (cur_now - self._last_spin_time_s) >= self.spin_cooldown_s
                )
                if spin_ready and segment.turning_circle_safe is not False:
                    self._last_spin_time_s = cur_now
                    self._metrics["health_interventions"] += 1
                    return self._make_decision(
                        segment,
                        action="yaw",
                        reason="needs_active_loop",
                        now_s=cur_now,
                        triggered_by="localization_health",
                        wake_main_agent=False,
                        record_in_main_context=False,
                    )

        # 2) DynamicOccupancy from Mainline 3 (no independent geometric hazard small model)
        fresh_blocks: list[DynamicOccupancy] = []
        seg_frame = segment.frame_id.strip()
        for occ in dynamic_occupancies:
            if not occ.is_fresh(cur_now):
                continue
            if occ.occupancy == "free":
                continue
            # First-frame unknown foreground is NOT blindly cleared, and only interrupts
            # if it explicitly blocks the corridor within dynamic_block_distance_m.
            dist = occ.min_distance_m
            if dist is None:
                occ_frame = occ.frame_id.strip()
                if occ_frame == seg_frame and segment.robot_xyz_m is not None:
                    dist = math.dist(occ.position_xyz_m[:2], segment.robot_xyz_m[:2])
                elif occ_frame.lower() in _BODY_LOCAL_FRAMES:
                    dist = math.hypot(occ.position_xyz_m[0], occ.position_xyz_m[1])
            close_block = dist is not None and dist <= self.dynamic_block_distance_m
            if (occ.occupancy == "occupied" and (occ.blocking_corridor or close_block)) or (
                occ.occupancy == "unknown" and occ.blocking_corridor and close_block
            ):
                fresh_blocks.append(occ)

        if fresh_blocks:
            self._metrics["dynamic_interventions"] += 1
            if self.auto_preempt_on_block:
                alt = self._pick_alternate_candidate(segment, fresh_blocks)
                if alt is not None:
                    alt_id, alt_goal = alt
                    return self._make_decision(
                        segment,
                        action="preempt",
                        reason=f"dynamic_corridor_block:{fresh_blocks[0].track_id}",
                        now_s=cur_now,
                        triggered_by="dynamic_occupancy",
                        wake_main_agent=True,
                        record_in_main_context=True,
                        target_id=alt_id,
                        goal_xyz_m=alt_goal,
                        context_summary=(
                            f"[arbiter:dynamic_preempt] track={fresh_blocks[0].track_id} "
                            f"source={fresh_blocks[0].source} -> {alt_id}"
                        ),
                    )
            return self._make_decision(
                segment,
                action="cancel",
                reason=f"dynamic_corridor_block:{fresh_blocks[0].track_id}",
                now_s=cur_now,
                triggered_by="dynamic_occupancy",
                wake_main_agent=True,
                record_in_main_context=True,
                context_summary=(
                    f"[arbiter:dynamic_cancel] track={fresh_blocks[0].track_id} "
                    f"source={fresh_blocks[0].source} state={fresh_blocks[0].occupancy}"
                ),
            )

        # 2.5) LatestEpoch Layer 1 快选结果优先于 Layer 2（SceneDelta / 按需慢脑派生）
        layer1_decision = (
            self._resolve_fast_verdict_decision(segment, fast_verdict, cur_now)
            if fast_verdict is not None
            else None
        )
        if layer1_decision is not None and layer1_decision.task_event.action != "continue":
            return layer1_decision
        if (
            fork_decision is not None
            and fork_decision.task_event.triggered_by == "layer1_fast_selector"
            and fork_decision.task_event.action != "continue"
        ):
            return fork_decision

        # 3) SceneDelta from Mainline 2 / 4D
        delta_ambiguous = False
        delta_junction = False
        fork_obs_id: str | None = None
        fork_context_key: str | None = None
        fork_reason = ""

        for delta in scene_deltas:
            if not delta.is_valid(cur_now, min_pose_revision=segment.active_pose_revision):
                continue
            # Per ADR-0005: not_visible NEVER negates an active target or cancels navigation.
            if delta.evidence_status == "not_visible":
                continue

            if delta.kind == "target_stale" or delta.evidence_status == "observed_empty_at_old_pose":
                if self._matches_active_target(segment, delta):
                    self._metrics["scene_interventions"] += 1
                    return self._make_decision(
                        segment,
                        action="cancel",
                        reason=delta.reason or "target_observed_empty_at_old_pose",
                        now_s=cur_now,
                        triggered_by="scene_delta",
                        wake_main_agent=True,
                        record_in_main_context=True,
                        observation_id=delta.observation_id,
                        context_summary=(
                            f"[arbiter:target_stale] obs={delta.observation_id} "
                            f"rev={delta.pose_revision} label={delta.label or segment.target_label}"
                        ),
                    )
                continue

            if delta.kind == "route_blocked":
                self._metrics["scene_interventions"] += 1
                return self._make_decision(
                    segment,
                    action="cancel",
                    reason=delta.reason or "scene_route_blocked",
                    now_s=cur_now,
                    triggered_by="scene_delta",
                    wake_main_agent=True,
                    record_in_main_context=True,
                    observation_id=delta.observation_id,
                    context_summary=f"[arbiter:route_blocked] obs={delta.observation_id}",
                )

            if delta.kind == "target_candidate":
                matches_target = (
                    not segment.target_label
                    or not delta.label
                    or delta.label.strip().lower() == segment.target_label.strip().lower()
                )
                if (
                    matches_target
                    and delta.evidence_status == "observed"
                    and delta.confidence >= self.target_preempt_confidence
                    and delta.goal_xyz_m is not None
                ):
                    self._metrics["scene_interventions"] += 1
                    return self._make_decision(
                        segment,
                        action="preempt",
                        reason=delta.reason or f"target_candidate:{delta.label or delta.target_id}",
                        now_s=cur_now,
                        triggered_by="scene_delta",
                        wake_main_agent=True,
                        record_in_main_context=True,
                        observation_id=delta.observation_id,
                        target_id=delta.target_id,
                        goal_xyz_m=delta.goal_xyz_m,
                        context_summary=(
                            f"[arbiter:target_candidate] label={delta.label} "
                            f"conf={delta.confidence:.2f} obs={delta.observation_id}"
                        ),
                    )
                if (
                    delta.evidence_status in ("identity_swapped", "pending")
                    or (matches_target and delta.confidence >= self.fork_low_confidence)
                ):
                    delta_ambiguous = True
                    fork_obs_id = delta.observation_id
                    fork_context_key = f"ambig:{delta.observation_id}"
                    fork_reason = f"semantic_ambiguity:{delta.evidence_status}:{delta.kind}"

            elif delta.kind in ("place_discovered", "junction_approaching"):
                delta_junction = True
                fork_obs_id = delta.observation_id
                fork_context_key = f"place:{delta.region_id or delta.observation_id}"
                fork_reason = f"junction_or_place:{delta.kind}"

        # Safety gates & hard SceneDeltas passed; now apply any non-continue Fork verdict.
        if fork_decision is not None and fork_decision.task_event.action != "continue":
            return fork_decision

        # 4) On-demand lightweight Fork ONLY near junctions or on semantic ambiguity
        need_fork = bool(segment.near_junction or segment.semantic_ambiguity or delta_junction or delta_ambiguous)
        if need_fork:
            resolved_key = (
                fork_context_key
                or segment.junction_key
                or ("ambiguity" if segment.semantic_ambiguity else "junction")
            )
            if not fork_reason:
                fork_reason = "semantic_ambiguity" if segment.semantic_ambiguity else "approaching_junction"
            dedup_token = (segment.action_epoch, resolved_key)
            cooldown_ok = (
                self._last_fork_time_s is None
                or (cur_now - self._last_fork_time_s) >= self.fork_cooldown_s
            )
            if not self._fork_in_flight and dedup_token not in self._forked_keys and cooldown_ok:
                next_seq = self._frame_seq + 1
                if self.fork_runner is not None and fork_payload is not None:
                    submit_kwargs: dict[str, Any] = {
                        "frame_seq": next_seq,
                        "action_epoch": segment.action_epoch,
                    }
                    if fork_capture_time_s is not None:
                        submit_kwargs["capture_time_s"] = fork_capture_time_s
                    elif now_s is None:
                        submit_kwargs["capture_time_s"] = cur_now
                    submitted = self.fork_runner.submit(fork_payload, **submit_kwargs)
                    if not submitted:
                        return self._make_decision(
                            segment,
                            action="continue",
                            reason="fork_submit_rejected",
                            now_s=cur_now,
                            triggered_by="arbiter",
                            should_fork=False,
                            wake_main_agent=False,
                            record_in_main_context=False,
                        )
                    self._fork_in_flight = True
                    self._fork_in_flight_epoch = segment.action_epoch
                    self._fork_submitted_at_s = cur_now
                self._frame_seq = next_seq
                self._last_fork_time_s = cur_now
                self._forked_keys.add(dedup_token)
                if len(self._forked_keys) > 256:
                    self._forked_keys = set(list(self._forked_keys)[-128:])
                self._fork_state_by_frame[next_seq] = (
                    segment.phase,
                    segment.turning_circle_safe,
                )
                if len(self._fork_state_by_frame) > 64:
                    oldest_seq = min(self._fork_state_by_frame)
                    self._fork_state_by_frame.pop(oldest_seq, None)
                self._metrics["fork_triggers"] += 1
                return self._make_decision(
                    segment,
                    action="fork_query",
                    reason=fork_reason,
                    now_s=cur_now,
                    triggered_by="on_demand_fork",
                    should_fork=True,
                    wake_main_agent=False,
                    record_in_main_context=False,
                    fork_reason=fork_reason,
                    source_frame_seq=self._frame_seq,
                    observation_id=fork_obs_id,
                )

        # Silent continue (no LLM calls, no context writes)
        if fork_decision is not None:
            return fork_decision
        if layer1_decision is not None:
            return layer1_decision
        return self._make_decision(
            segment,
            action="continue",
            reason="nominal_corridor",
            now_s=cur_now,
            triggered_by="arbiter",
            wake_main_agent=False,
            record_in_main_context=False,
        )
