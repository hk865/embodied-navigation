"""Thin Layer-7 adapter connecting EmbodiedAgentRuntime to DynaNav / Isaac Sim mailbox."""

from __future__ import annotations

import fcntl
import json
from dataclasses import replace
from importlib import import_module
import math
from pathlib import Path
import time
from threading import Lock
from typing import Any, Callable, Sequence

from embodied_navigation.agent.contracts import MemoryWorldPort, SpatialMemoryPort, ToolPlugin, ToolRegistry
from embodied_navigation.agent.tools.embodied_tools.builder import build_world_memory_tools
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext
from embodied_navigation.agent.tools.embodied_tools.layout import (
    LAYOUT_NAV_PROPERTIES, LAYOUT_QUERY_PROPERTIES, bind_layout_planner, navigate_layout, query_layout, selector_error,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import LayoutHistory
from embodied_navigation.agent.runtime import (
    ActiveTaskSegment,
    AgentRunResult,
    ArbiterDecision,
    DynamicOccupancy,
    EmbodiedAgentRuntime,
    EventDrivenTaskArbiter,
    BeforeFinishHook,
    FinishCheckResult,
    ImageAttachment,
    LocalizationHealth,
    PrefixStableContextManager,
    SceneDelta,
    TaskEvent,
    ToolCall,
    ToolResult,
    ToolSpec,
    default_after_tool_hook,
)
from embodied_navigation.agent.tools.observation_views import layout_attachments
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import SnapshotKey
from embodied_navigation.common.runtime_io import atomic_write_json, read_json
from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.agent.runtime.arbiter import AsyncDecisionRunner, SentinelVerdict
from embodied_navigation.agent.runtime.sentinel_transport import FastSentinelClient

_FORBIDDEN_POSE_SOURCES_LOWER = frozenset(
    str(src).strip().lower() for src in FORBIDDEN_POSE_SOURCES
)

DYNANAV_AGENT_SYSTEM_PROMPT = (
    "You are an autonomous embodied navigation agent operating a quadruped robot via the "
    "DynaNav action_epoch mailbox interface.\n"
    "Rules:\n"
    "1. Call registered tools (`navigate_to`, `scan_surroundings`, `maneuver`, `query_world`, "
    "`finish_task`) rather than emitting plain prose.\n"
    "2. If `navigate_to` returns `status='interrupted_for_replan'` with `recoverable=true`, "
    "the previous waypoint was cleanly cancelled without ending the run: inspect the updated "
    "pose/candidates/arbiter context and choose a new waypoint or maneuver.\n"
    "3. Query layout or relations to identify rooms and doorways from measured evidence. "
    "Approach a doorway first. Request intent=cross only after inspecting its far side. "
    "Check the execution receipt before reporting entry.\n"
    "4. Use your own judgment about goal identity and position. Calling `finish_task` immediately ends the task."
)


class PublishedRunMap:
    """读取本代核心地图清单及内容寻址数据块，清单原子替换后刷新。"""

    def __init__(self, run_dir, run_id):
        self.directory = Path(run_dir) / "verified_map"
        self.run_id = run_id
        self._signature = None
        self._source = None
        self._lock = Lock()

    def _open(self):
        path = self.directory / "manifest.json"
        with self._lock:
            try:
                stamp = path.stat()
            except FileNotFoundError:
                raise LookupError("verified_map_unpublished") from None
            signature = (stamp.st_ino, stamp.st_mtime_ns, stamp.st_size)
            if signature == self._signature:
                return self._source
            identity = json.loads(path.read_text(encoding="utf-8"))["identity"]
            if identity["session_id"] != self.run_id:
                raise ValueError("verified_map_session_mismatch")
            module = "embodied_navigation.localization_mapping.verified_map"
            try:
                core = import_module(module).VerifiedMapCore
            except ModuleNotFoundError as exc:
                if exc.name != module:
                    raise
                raise LookupError("verified_map_reader_unavailable") from None
            settings = dict(identity["settings"])
            lifecycle = import_module(module + ".lifecycle").LifecycleConfig
            settings["config"] = lifecycle(**settings.pop("lifecycle"))
            source = core(identity["map_id"], identity["session_id"], epoch=identity["epoch"],
                          storage_dir=self.directory, **settings)
            self._signature, self._source = signature, source
            return source

    def latest(self):
        return self._open().latest()

    def slice(self, as_of_ns, pose_revision, *, end_offset=None):
        return self._open().slice(as_of_ns, pose_revision, end_offset=end_offset)

    def changes(self, since, until):
        return self._open().changes(since, until)


class DynaNavAdapter:
    """Bridge L7 EmbodiedAgentRuntime + EventDrivenTaskArbiter into DynaNav's mailbox."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        mailbox: str | Path | None = None,
        pose_source: str = "livo_post_vio",
        run_id: str | None = None,
        arbiter: EventDrivenTaskArbiter | None = None,
        fork_runner: AsyncDecisionRunner | None = None,
        fork_evaluator: FastSentinelClient | Callable[[Any], SentinelVerdict] | None = None,
        max_verdict_age_s: float = 1.2,
        ttl_s: float = 30.0,
        step_timeout_s: float = 20.0,
        poll_interval_s: float = 0.02,
        memory_store: SpatialMemoryPort | None = None,
        memory_world: MemoryWorldPort | None = None,
        map_source=None,
        layout_port=None,
        layout_planner=None,
        layout_executor=None,
        layout_footprint=None,
        body_support_offset_m: float | None = None,
        stop_policy: BeforeFinishHook | None = None,
        tool_plugins: Sequence[ToolPlugin] = (),
        preempt_lead_m: float = 0.0,
        stall_timeout_s: float | None = None,
        backend_status_path: str | Path | None = None,
        candidates_provider: Callable[[dict[str, Any] | None], Sequence[dict[str, Any]]] | None = None,
        dynamic_occupancy_provider: Callable[[dict[str, Any] | None], Sequence[DynamicOccupancy]]
        | None = None,
        localization_health_provider: Callable[
            [dict[str, Any] | None], LocalizationHealth | dict[str, Any] | None
        ]
        | None = None,
        scene_delta_provider: Callable[[dict[str, Any] | None], Sequence[SceneDelta]] | None = None,
        tick_hook: Callable[[], None] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(pose_source, str) or not pose_source.strip():
            raise ValueError("pose_source must be a non-empty string")
        cleaned_pose_source = pose_source.strip()
        if cleaned_pose_source.lower() in _FORBIDDEN_POSE_SOURCES_LOWER:
            raise ValueError(
                f"forbidden ground-truth pose_source={pose_source!r}; DynaNavAdapter never reads truth"
            )
        self.run_dir = Path(run_dir)
        self.mailbox = waypoint_mailbox.mailbox_for(self.run_dir, mailbox)
        self.pose_source = cleaned_pose_source
        self.run_id = run_id or waypoint_mailbox.run_id_for(self.mailbox)
        self.ttl_s = float(ttl_s)
        self.step_timeout_s = float(step_timeout_s)
        self.poll_interval_s = max(0.002, float(poll_interval_s))
        if map_source is None and layout_port is None:
            layout_port = getattr(memory_world, "layout_port", None)
            if layout_port is None:
                map_source = PublishedRunMap(self.run_dir, self.run_id)
            elif layout_planner is None:
                layout_planner = getattr(memory_world, "layout_planner", None)
                if layout_footprint is None:
                    layout_footprint = getattr(memory_world, "layout_footprint", None)
        self.layout_port = layout_port if layout_port is not None else LayoutHistory(map_source)
        self.layout_planner = bind_layout_planner(map_source, layout_footprint, layout_planner)
        self.layout_executor = self if layout_executor is None else layout_executor
        self.layout_route_dispatch = self.submit_goto
        self.body_support_offset_m = body_support_offset_m
        if body_support_offset_m is not None and not math.isfinite(body_support_offset_m):
            raise ValueError("invalid body_support_offset_m")
        self.layout_footprint = layout_footprint
        self.memory_world = memory_world
        self.memory_store = memory_world.memory if memory_store is None and memory_world is not None else memory_store
        self.stop_policy = stop_policy if stop_policy is not None else self._finish_task_verdict
        self.tool_plugins = tuple(tool_plugins)
        self.preempt_lead_m = max(0.0, float(preempt_lead_m))
        self.stall_timeout_s = (
            None if stall_timeout_s is None else max(1.0, float(stall_timeout_s))
        )
        self._dispatch_start_xyz_m: dict[int, tuple[float, float, float]] = {}
        self._last_valid_health_pose: tuple[float, float, float] | None = None
        self.backend_status_path = (
            Path(backend_status_path) if backend_status_path is not None else None
        )
        self.candidates_provider = candidates_provider
        self.dynamic_occupancy_provider = dynamic_occupancy_provider
        self.localization_health_provider = localization_health_provider
        self.scene_delta_provider = scene_delta_provider
        self.tick_hook = tick_hook
        self._poll_clock = clock_fn
        self._poll_sleep = sleep_fn

        self._owns_fork_runner = False
        if fork_runner is not None:
            self.fork_runner: AsyncDecisionRunner | None = fork_runner
        elif fork_evaluator is not None:
            self.fork_runner = AsyncDecisionRunner(
                fork_evaluator,
                stale_policy="completed_watermark",
                max_verdict_age_s=max_verdict_age_s,
            )
            self._owns_fork_runner = True
        else:
            self.fork_runner = None

        self.arbiter = arbiter or EventDrivenTaskArbiter(fork_runner=self.fork_runner)
        if arbiter is not None and self.arbiter.fork_runner is None and self.fork_runner is not None:
            self.arbiter.fork_runner = self.fork_runner

        self._action_epoch = 0
        self._motion_progress = 0
        self._active_target = ""

    @property
    def action_epoch(self) -> int:
        return self._action_epoch

    @staticmethod
    def _finish_task_verdict(call: ToolCall) -> FinishCheckResult:
        """把 Agent 的结束声明交给运行时，保留本代任务摘要。"""
        metadata = {name: call.arguments[name] for name in ("target_label", "summary") if name in call.arguments}
        return FinishCheckResult(True, "finish_task", metadata)

    def close(self) -> None:
        if self._owns_fork_runner and self.fork_runner is not None:
            self.fork_runner.shutdown()

    def _next_epoch(self, obs: dict[str, Any] | None = None) -> int:
        self._sync_epoch_from_obs(obs)
        self._action_epoch += 1
        return self._action_epoch

    def _sync_epoch_from_obs(self, obs: dict[str, Any] | None) -> None:
        if not isinstance(obs, dict):
            return
        top_src = obs.get("pose_source")
        if isinstance(top_src, str) and top_src.strip().lower() in _FORBIDDEN_POSE_SOURCES_LOWER:
            raise ValueError(f"refusing observation with forbidden ground-truth pose source {top_src!r}")
        pose = obs.get("pose")
        if isinstance(pose, dict):
            src = pose.get("source")
            if isinstance(src, str) and src.strip().lower() in _FORBIDDEN_POSE_SOURCES_LOWER:
                raise ValueError(f"refusing observation with forbidden ground-truth pose source {src!r}")
        wps = obs.get("waypoints")
        if isinstance(wps, dict):
            raw_epoch = wps.get("current_epoch")
            if raw_epoch is None:
                raw_epoch = wps.get("action_epoch")
            if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) and raw_epoch > self._action_epoch:
                self._action_epoch = raw_epoch

    def _resolve_epoch(
        self, obs: dict[str, Any] | None, action_epoch: int | None
    ) -> int:
        self._sync_epoch_from_obs(obs)
        if action_epoch is not None:
            if isinstance(action_epoch, bool) or not isinstance(action_epoch, int) or action_epoch < 0:
                raise ValueError("action_epoch must be a non-negative integer")
            if action_epoch < self._action_epoch:
                raise ValueError("stale_action_epoch")
            self._action_epoch = action_epoch
            return action_epoch
        self._action_epoch += 1
        return self._action_epoch

    def read_observation(self) -> dict[str, Any] | None:
        obs = waypoint_mailbox.read_observation(self.mailbox)
        self._sync_epoch_from_obs(obs)
        return obs

    @staticmethod
    def _extract_pose(obs: dict[str, Any] | None) -> tuple[list[float] | None, float | None]:
        if not isinstance(obs, dict):
            return None, None
        pose = obs.get("pose")
        if not isinstance(pose, dict):
            return None, None
        xyz = pose.get("position_xyz_m")
        pos_list: list[float] | None = None
        if isinstance(xyz, (list, tuple)) and len(xyz) >= 3:
            try:
                vals = [float(xyz[0]), float(xyz[1]), float(xyz[2])]
                if all(math.isfinite(v) for v in vals):
                    pos_list = vals
            except (TypeError, ValueError):
                pos_list = None
        yaw_val = pose.get("yaw_rad")
        yaw_rad: float | None = None
        if isinstance(yaw_val, (int, float)) and not isinstance(yaw_val, bool):
            yv = float(yaw_val)
            if math.isfinite(yv):
                yaw_rad = yv
        return pos_list, yaw_rad

    def _current_candidates(self, obs: dict[str, Any] | None) -> list[dict[str, Any]]:
        if self.candidates_provider is None:
            return []
        cands = list(self.candidates_provider(obs) or ())
        if self.memory_store is not None and hasattr(self.memory_store, "filter_candidates"):
            pos, _ = self._extract_pose(obs)
            default_z = pos[2] if pos is not None else 0.0
            allowed, _ = self.memory_store.filter_candidates(cands, default_z=default_z)
            return list(allowed)
        return [dict(c) for c in cands if isinstance(c, dict)]

    def _current_localization_health(self, obs: dict[str, Any] | None) -> LocalizationHealth | None:
        pos_cur, _ = self._extract_pose(obs)
        if pos_cur is not None:
            norm = math.sqrt(pos_cur[0] ** 2 + pos_cur[1] ** 2 + pos_cur[2] ** 2)
            jump = (
                math.dist(pos_cur, self._last_valid_health_pose)
                if self._last_valid_health_pose is not None
                else 0.0
            )
            # 拦截物理上不可能出现的 VIO 发散飞点或单轮瞬移跳变，避免健康指标误报 healthy。
            if not math.isfinite(norm) or norm > 200.0 or jump > 10.0:
                return LocalizationHealth(
                    status="degraded_vio",
                    degradation_type="vio",
                    recommended_action="stop",
                    evidence_reason="vio_pose_runaway" if norm > 200.0 else "vio_pose_jump",
                )
            self._last_valid_health_pose = (float(pos_cur[0]), float(pos_cur[1]), float(pos_cur[2]))
        if self.localization_health_provider is not None:
            raw = self.localization_health_provider(obs)
            if isinstance(raw, LocalizationHealth):
                return raw
            if isinstance(raw, dict):
                return LocalizationHealth.from_backend_status(raw)
        if self.backend_status_path is not None and self.backend_status_path.is_file():
            data = waypoint_mailbox.read_json(self.backend_status_path)
            if isinstance(data, dict):
                return LocalizationHealth.from_backend_status(data)
        return None

    def _current_dynamic_occupancies(
        self, obs: dict[str, Any] | None
    ) -> Sequence[DynamicOccupancy]:
        if self.dynamic_occupancy_provider is not None:
            return list(self.dynamic_occupancy_provider(obs) or ())
        return ()

    def _current_scene_deltas(self, obs: dict[str, Any] | None) -> Sequence[SceneDelta]:
        if self.scene_delta_provider is not None:
            return list(self.scene_delta_provider(obs) or ())
        return ()

    def submit_goto(
        self,
        goal_xyz: Sequence[float],
        *,
        preempt: bool = False,
        reverse: bool = False,
        ttl_s: float | None = None,
        action_epoch: int | None = None,
        obs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cur_obs = self.read_observation() if obs is None else obs
        if obs is not None:
            self._sync_epoch_from_obs(cur_obs)
        epoch = self._resolve_epoch(cur_obs, action_epoch)
        extra: dict[str, Any] = {"action_epoch": epoch}
        if preempt:
            extra["preempt"] = True
        if reverse:
            extra["reverse"] = True
        payload = waypoint_mailbox.submit(
            self.mailbox,
            action="goto",
            goal=list(goal_xyz),
            ttl_s=self.ttl_s if ttl_s is None else float(ttl_s),
            pose_source=self.pose_source,
            run_id=self.run_id,
            extra=extra,
        )
        # 在派发瞬间缓存起点位姿，确保后续抢占前进判据不受派发后位姿刷新漂移。
        dispatch_pos, _ = self._extract_pose(cur_obs)
        if dispatch_pos is not None:
            self._dispatch_start_xyz_m[int(payload["seq"])] = (
                float(dispatch_pos[0]),
                float(dispatch_pos[1]),
                float(dispatch_pos[2]),
            )
        return payload

    def submit_yaw(
        self,
        *,
        delta_yaw_rad: float | None = None,
        target_yaw_rad: float | None = None,
        frame_id: str | None = None,
        preempt: bool = False,
        ttl_s: float | None = None,
        action_epoch: int | None = None,
        obs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cur_obs = self.read_observation() if obs is None else obs
        if obs is not None:
            self._sync_epoch_from_obs(cur_obs)
        epoch = self._resolve_epoch(cur_obs, action_epoch)
        extra: dict[str, Any] = {"action_epoch": epoch}
        if delta_yaw_rad is not None:
            extra["delta_yaw_rad"] = float(delta_yaw_rad)
        else:
            extra["target_yaw_rad"] = float(target_yaw_rad if target_yaw_rad is not None else 0.0)
            if frame_id:
                extra["frame_id"] = frame_id
        if preempt:
            extra["preempt"] = True
        return waypoint_mailbox.submit(
            self.mailbox,
            action="yaw",
            ttl_s=self.ttl_s if ttl_s is None else float(ttl_s),
            pose_source=self.pose_source,
            run_id=self.run_id,
            extra=extra,
        )

    def submit_maneuver(
        self,
        *,
        body_forward_mps: float = 0.0,
        body_lateral_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        duration_s: float = 0.5,
        preempt: bool = False,
        ttl_s: float | None = None,
        action_epoch: int | None = None,
        obs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cur_obs = self.read_observation() if obs is None else obs
        if obs is not None:
            self._sync_epoch_from_obs(cur_obs)
        epoch = self._resolve_epoch(cur_obs, action_epoch)
        extra: dict[str, Any] = {
            "body_forward_mps": float(body_forward_mps),
            "body_lateral_mps": float(body_lateral_mps),
            "yaw_rate_rps": float(yaw_rate_rps),
            "duration_s": float(duration_s),
            "action_epoch": epoch,
        }
        if preempt:
            extra["preempt"] = True
        return waypoint_mailbox.submit(
            self.mailbox,
            action="maneuver",
            ttl_s=self.ttl_s if ttl_s is None else float(ttl_s),
            pose_source=self.pose_source,
            run_id=self.run_id,
            extra=extra,
        )

    def submit_cancel(
        self,
        *,
        reason: str = "replan",
        action_epoch: int | None = None,
        obs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue a recoverable cancel (never latches interactive_stop)."""
        cur_obs = self.read_observation() if obs is None else obs
        if obs is not None:
            self._sync_epoch_from_obs(cur_obs)
        epoch = self._resolve_epoch(cur_obs, action_epoch)
        return waypoint_mailbox.submit(
            self.mailbox,
            action="cancel",
            pose_source=self.pose_source,
            run_id=self.run_id,
            extra={"action_epoch": epoch},
        )

    def _cancel_owned_route(self, seq, epoch):
        """在生产者共用锁内确认路线独占活动位和收件箱尾序，再提交有序取消。"""
        inbox = waypoint_mailbox.inbox_dir_for(self.mailbox)
        state_path = waypoint_mailbox.state_path_for(self.mailbox)
        with waypoint_mailbox.lock_path_for(self.mailbox).open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            obs = self.read_observation() or {}
            wps = obs.get("waypoints") or {}
            if (obs.get("run_id") != self.run_id or wps.get("active_seq") != seq
                    or wps.get("active_action_epoch") != epoch or wps.get("current_epoch") != epoch
                    or wps.get("queued") != 0 or self.action_epoch != epoch):
                return None
            state = read_json(state_path, {}) or {}
            if state.get("last_sequence") != seq or any(
                int(path.stem) > seq for path in inbox.glob("*.json") if path.stem.isdigit()
            ):
                return None
            latest = read_json(self.mailbox / "request.json", {}) or {}
            if (latest.get("run_id"), latest.get("seq"), latest.get("action_epoch")) != (self.run_id, seq, epoch):
                return None
            payload = waypoint_mailbox.build_request(
                seq=seq + 1, action="cancel", pose_source=self.pose_source, run_id=self.run_id,
                created_wall_s=time.perf_counter(), extra={"action_epoch": epoch},
            )
            payload["delivery"] = "inbox"
            atomic_write_json(inbox / f"{seq + 1:06d}.json", payload)
            atomic_write_json(self.mailbox / "request.json", payload)
            atomic_write_json(state_path, dict(last_sequence=seq + 1, last_action="cancel",
                                               submitted_wall_s=payload["created_wall_s"]))
            return payload

    def submit_stop(
        self,
        *,
        reason: str = "task_terminal",
        action_epoch: int | None = None,
        obs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue a terminal stop ONLY when ending the entire run."""
        cur_obs = self.read_observation() if obs is None else obs
        if obs is not None:
            self._sync_epoch_from_obs(cur_obs)
        epoch = self._resolve_epoch(cur_obs, action_epoch)
        return waypoint_mailbox.submit(
            self.mailbox,
            action="stop",
            pose_source=self.pose_source,
            run_id=self.run_id,
            extra={"action_epoch": epoch},
        )

    def _wait_control_receipt(
        self,
        cursor: waypoint_mailbox.ReceiptCursor,
        seq: int,
        expected_events: set[str],
        *,
        since_index: int = 0,
        timeout_s: float = 2.0,
        expected_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        deadline = self._poll_clock() + max(0.05, float(timeout_s))
        rejection_events = {
            "request_rejected",
            "waypoint_rejected",
            "yaw_rejected",
            "maneuver_rejected",
        }
        while self._poll_clock() < deadline:
            if self.tick_hook is not None:
                self.tick_hook()
            rows = cursor.poll()
            for row in rows[since_index:]:
                if not isinstance(row, dict):
                    continue
                if not waypoint_mailbox.receipt_run_matches(row, self.run_id):
                    continue
                ev = row.get("event")
                if expected_epoch is not None and (
                    row.get("run_id") != self.run_id or
                    (ev not in waypoint_mailbox.GLOBAL_ACTION_STATUS and row.get("action_epoch") != expected_epoch)
                ):
                    continue
                if row.get("seq") == seq:
                    if ev in expected_events or ev in rejection_events or ev in waypoint_mailbox.ACTION_FAILURE_STATUS:
                        return row
                if ev in waypoint_mailbox.GLOBAL_ACTION_STATUS:
                    return row
            self._poll_sleep(self.poll_interval_s)
        return None

    @staticmethod
    def _ttl_from_deadline(deadline_s: float | None, default_ttl_s: float) -> tuple[float, bool]:
        if deadline_s is None:
            return default_ttl_s, False
        remaining = float(deadline_s) - time.monotonic()
        if remaining <= 0.0:
            return 0.0, True
        return max(1.0, min(120.0, remaining)), False

    @staticmethod
    def _is_concurrently_taken_over(
        obs: dict[str, Any] | None,
        *,
        expected_seq: int,
        expected_epoch: int,
    ) -> bool:
        if not isinstance(obs, dict):
            return False
        wps = obs.get("waypoints")
        if not isinstance(wps, dict):
            return False
        obs_seq = wps.get("active_seq")
        if isinstance(obs_seq, int) and not isinstance(obs_seq, bool) and obs_seq > expected_seq:
            return True
        obs_epoch = wps.get("current_epoch")
        if obs_epoch is None:
            obs_epoch = wps.get("action_epoch")
        if isinstance(obs_epoch, int) and not isinstance(obs_epoch, bool) and obs_epoch > expected_epoch:
            return True
        return False

    @staticmethod
    def _is_concurrently_superseded(
        obs: dict[str, Any] | None,
        *,
        expected_seq: int,
        event: TaskEvent,
    ) -> bool:
        if not isinstance(obs, dict):
            return False
        wps = obs.get("waypoints")
        if not isinstance(wps, dict):
            return False
        obs_seq = wps.get("active_seq")
        if isinstance(obs_seq, int) and not isinstance(obs_seq, bool) and obs_seq != expected_seq:
            return True
        obs_epoch = wps.get("current_epoch")
        if obs_epoch is None:
            obs_epoch = wps.get("action_epoch")
        if isinstance(obs_epoch, int) and not isinstance(obs_epoch, bool):
            if event.action in ("cancel", "preempt", "yaw"):
                if obs_epoch >= event.action_epoch:
                    return True
            elif obs_epoch > event.action_epoch:
                return True
        return False

    @staticmethod
    def _resolve_sim_frame_for_fork(
        sim_frame: dict[str, Any] | None,
        obs: dict[str, Any] | None,
        *,
        max_future_skew_s: float = 0.05,
    ) -> tuple[str | None, float | None]:
        if not isinstance(sim_frame, dict):
            return None, None
        raw_path = sim_frame.get("latest") or sim_frame.get("rgb_path")
        resolved_rgb = raw_path if isinstance(raw_path, str) and raw_path.strip() else None
        if resolved_rgb is None:
            return None, None

        explicit_mono = sim_frame.get("captured_monotonic_s")
        if isinstance(explicit_mono, (int, float)) and not isinstance(explicit_mono, bool):
            val = float(explicit_mono)
            if math.isfinite(val):
                if val > time.monotonic() + max_future_skew_s:
                    return None, val
                return resolved_rgb, val

        idx_path_raw = sim_frame.get("index")
        has_index = isinstance(idx_path_raw, str) and bool(idx_path_raw.strip())
        obs_sim_s = obs.get("sim_s") if isinstance(obs, dict) else None
        has_obs_sim_s = (
            isinstance(obs_sim_s, (int, float))
            and not isinstance(obs_sim_s, bool)
            and math.isfinite(float(obs_sim_s))
        )
        require_index_match = has_index or (has_obs_sim_s and "index" in sim_frame)

        deltas: list[float] = []
        try:
            st = Path(resolved_rgb).stat()
            deltas.append(time.time() - float(st.st_mtime))
        except OSError:
            pass

        matched_index_stamp: float | None = None
        if has_index and has_obs_sim_s:
            idx_path = Path(str(idx_path_raw))
            if idx_path.is_file():
                try:
                    lines = idx_path.read_text(encoding="utf-8").splitlines()
                except OSError:
                    lines = []
                for line in reversed(lines):
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(rec, dict):
                        continue
                    rec_path = rec.get("path") or rec.get("rgb_path")
                    if rec_path and Path(str(rec_path)).name != Path(resolved_rgb).name:
                        continue
                    stamp = rec.get("source_time_s", rec.get("stamp_s"))
                    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(float(stamp)):
                        matched_index_stamp = float(stamp)
                        deltas.append(float(obs_sim_s) - matched_index_stamp)
                    break

        if require_index_match and matched_index_stamp is None:
            # Index record has not landed yet (or obs.sim_s unavailable): withhold rgb_live
            # rather than falling back to st_mtime and risking a future RGB leak.
            return None, None

        if not deltas:
            return None, None
        # Never clamp future frame deltas (< -max_future_skew_s) to 0.0: preserve future offset
        # so downstream capture-time gates reject future evidence leakage.
        if any(d < -max_future_skew_s for d in deltas):
            return None, time.monotonic() - min(deltas)
        return resolved_rgb, time.monotonic() - max(0.0, max(deltas))

    @classmethod
    def _resolve_sim_frame_capture_time_s(
        cls,
        sim_frame: dict[str, Any] | None,
        obs: dict[str, Any] | None,
        *,
        max_future_skew_s: float = 0.05,
    ) -> float | None:
        _, capture_time = cls._resolve_sim_frame_for_fork(
            sim_frame, obs, max_future_skew_s=max_future_skew_s
        )
        return capture_time

    def _build_task_segment(
        self,
        obs: dict[str, Any] | None,
        *,
        active_seq: int,
        target_label: str,
        goal_xyz: Sequence[float] | None,
        candidates: Sequence[dict[str, Any]],
        near_junction: bool,
        semantic_ambiguity: bool,
        junction_key: str | None,
        health: LocalizationHealth | None,
    ) -> ActiveTaskSegment:
        pos, _ = self._extract_pose(obs)
        pose = obs.get("pose") if isinstance(obs, dict) and isinstance(obs.get("pose"), dict) else {}
        map_frame = pose.get("map_frame")
        frame_id = str(map_frame).strip() if isinstance(map_frame, str) and map_frame.strip() else "map"
        wps = obs.get("waypoints") if isinstance(obs, dict) and isinstance(obs.get("waypoints"), dict) else {}
        tc = obs.get("turning_circle") if isinstance(obs, dict) and isinstance(obs.get("turning_circle"), dict) else {}
        dist_goal = wps.get("distance_to_goal_m")
        if not isinstance(dist_goal, (int, float)) or isinstance(dist_goal, bool):
            dist_goal = None
        resolved_goal: tuple[float, float, float] | None = None
        if goal_xyz is not None and len(goal_xyz) == 3:
            resolved_goal = (float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2]))
        return ActiveTaskSegment(
            run_id=self.run_id,
            action_epoch=self._action_epoch,
            active_seq=active_seq,
            target_label=target_label,
            goal_xyz_m=resolved_goal,
            robot_xyz_m=(pos[0], pos[1], pos[2]) if pos is not None else None,
            distance_to_goal_m=float(dist_goal) if dist_goal is not None else None,
            phase=str(wps.get("phase") or "idle").lower(),
            turning_circle_safe=tc.get("safe") if isinstance(tc.get("safe"), bool) else None,
            active_pose_revision=health.pose_revision if health is not None else 0,
            near_junction=near_junction,
            semantic_ambiguity=semantic_ambiguity,
            junction_key=junction_key,
            frame_id=frame_id,
            available_candidates=tuple(dict(c) for c in candidates if isinstance(c, dict)),
        )

    def wait_for_action_with_arbiter(
        self,
        payload: dict[str, Any],
        *,
        target_label: str = "",
        candidates: Sequence[dict[str, Any]] = (),
        near_junction: bool = False,
        semantic_ambiguity: bool = False,
        junction_key: str | None = None,
        timeout_s: float | None = None,
        route_guard=None,
    ) -> dict[str, Any]:
        """Monitor active waypoint/action with event-driven arbitration until terminal or replan."""
        active_seq = int(payload["seq"])
        active_kind = str(payload.get("action") or "goto")
        active_goal = payload.get("goal_xyz_m")
        saved_goto_goal = list(active_goal) if active_kind == "goto" and active_goal is not None else None
        saved_goto_reverse = bool(payload.get("reverse", False)) if active_kind == "goto" else False
        if (
            isinstance(payload.get("action_epoch"), int)
            and not isinstance(payload.get("action_epoch"), bool)
        ):
            expected_epoch = int(payload["action_epoch"])
        else:
            self.read_observation()
            expected_epoch = self._action_epoch
        relocalize_yaw_seq: int | None = None
        run_id = payload.get("run_id") or self.run_id
        cursor = waypoint_mailbox.ReceiptCursor(self.mailbox)
        deadline = self._poll_clock() + (
            self.step_timeout_s if timeout_s is None else float(timeout_s)
        )
        start_pos = self._dispatch_start_xyz_m.pop(active_seq, None)
        if start_pos is None:
            start_pos, _ = self._extract_pose(self.read_observation())
        last_progress_clock = self._poll_clock()
        last_progress_pos = start_pos
        arbiter_events: list[dict[str, Any]] = []

        def _superseded_result(obs_snap: dict[str, Any] | None, reason: str) -> dict[str, Any]:
            pos_cur, yaw_cur = self._extract_pose(obs_snap)
            return {
                "status": "superseded_by_concurrent_action",
                "event": "stale_concurrent_action",
                "confirmed": False,
                "success": False,
                "recoverable": True,
                "wake_main_agent": True,
                "action_epoch": self._action_epoch,
                "reason": reason,
                "robot_xyz": pos_cur,
                "yaw_rad": yaw_cur,
                "arbiter_events": arbiter_events,
            }

        while self._poll_clock() < deadline:
            if self.tick_hook is not None:
                self.tick_hook()
            rows = cursor.poll()
            if route_guard is not None:
                rows = [row for row in rows if row.get("run_id") == run_id and (
                    row.get("action_epoch") == expected_epoch or row.get("event") in ("terminal", "hold")
                )]
            if relocalize_yaw_seq is not None:
                yaw_res = waypoint_mailbox.match_action_result(
                    rows, seq=relocalize_yaw_seq, run_id=run_id
                )
                if yaw_res is not None:
                    relocalize_yaw_seq = None
                    if yaw_res.get("success") and saved_goto_goal is not None:
                        since_idx = len(rows)
                        obs_resume = self.read_observation()
                        if self._is_concurrently_taken_over(
                            obs_resume, expected_seq=int(yaw_res.get("seq") or active_seq), expected_epoch=expected_epoch
                        ):
                            return _superseded_result(obs_resume, "concurrent_takeover_before_resume")
                        try:
                            resumed_payload = self.submit_goto(
                                saved_goto_goal,
                                reverse=saved_goto_reverse,
                                action_epoch=expected_epoch,
                                obs=obs_resume,
                            )
                        except ValueError as exc:
                            if "stale_action_epoch" in str(exc):
                                return _superseded_result(obs_resume, "concurrent_takeover_before_resume")
                            raise
                        resumed_receipt = self._wait_control_receipt(
                            cursor,
                            int(resumed_payload["seq"]),
                            {"waypoint_accepted"},
                            since_index=since_idx,
                        )
                        if (
                            resumed_receipt is not None
                            and resumed_receipt.get("reason") == "stale_action_epoch"
                        ):
                            return _superseded_result(
                                self.read_observation(), "concurrent_takeover_before_resume"
                            )
                        if (
                            resumed_receipt is not None
                            and resumed_receipt.get("event") == "waypoint_accepted"
                        ):
                            active_seq = int(resumed_payload["seq"])
                            active_goal = list(saved_goto_goal)
                            expected_epoch = self._action_epoch
                            continue
                        pos_cur, yaw_cur = self._extract_pose(self.read_observation())
                        is_terminal = (
                            resumed_receipt is not None
                            and resumed_receipt.get("event") == "terminal"
                        )
                        return {
                            "status": "terminal" if is_terminal else "relocalize_resume_unconfirmed",
                            "event": (
                                resumed_receipt.get("event")
                                if resumed_receipt is not None
                                else "waypoint_resume_timeout"
                            ),
                            "confirmed": False,
                            "success": False,
                            "recoverable": not is_terminal,
                            "wake_main_agent": True,
                            "seq": int(resumed_payload["seq"]),
                            "action_epoch": self._action_epoch,
                            "receipt": resumed_receipt,
                            "robot_xyz": pos_cur,
                            "yaw_rad": yaw_cur,
                            "arbiter_events": arbiter_events,
                        }
                    obs_end = self.read_observation()
                    pos_end, yaw_end = self._extract_pose(obs_end)
                    return {
                        **yaw_res,
                        "status": "relocalize_failed",
                        "success": False,
                        "recoverable": (yaw_res.get("event") != "terminal"),
                        "wake_main_agent": True,
                        "action_epoch": self._action_epoch,
                        "robot_xyz": pos_end,
                        "yaw_rad": yaw_end,
                        "arbiter_events": arbiter_events,
                    }
            else:
                res = waypoint_mailbox.match_action_result(
                    rows, seq=active_seq, run_id=run_id
                )
                if res is not None:
                    if res.get("success"):
                        self._motion_progress += 1
                    obs_end = self.read_observation()
                    pos_end, yaw_end = self._extract_pose(obs_end)
                    return {
                        **res,
                        "recoverable": (res.get("event") != "terminal"),
                        "wake_main_agent": False,
                        "action_epoch": self._action_epoch,
                        "robot_xyz": pos_end,
                        "yaw_rad": yaw_end,
                        "arbiter_events": arbiter_events,
                    }

            obs = self.read_observation()
            monitored_seq = relocalize_yaw_seq if relocalize_yaw_seq is not None else active_seq
            if self._is_concurrently_taken_over(
                obs, expected_seq=monitored_seq, expected_epoch=expected_epoch
            ):
                return _superseded_result(obs, "concurrent_takeover")
            live_cands = list(candidates) if candidates else self._current_candidates(obs)
            health = self._current_localization_health(obs)
            dyn_occ = self._current_dynamic_occupancies(obs)
            deltas = self._current_scene_deltas(obs)
            segment = self._build_task_segment(
                obs,
                active_seq=monitored_seq,
                target_label=target_label,
                goal_xyz=active_goal,
                candidates=live_cands,
                near_junction=near_junction,
                semantic_ambiguity=semantic_ambiguity,
                junction_key=junction_key,
                health=health,
            )
            sim_frame = waypoint_mailbox.latest_sim_frame(self.mailbox.parent)
            rgb_live, fork_capture_time_s = self._resolve_sim_frame_for_fork(sim_frame, obs)
            fork_payload = {
                "observation_summary": obs or {},
                "candidates": live_cands,
                "backend_health": health.to_dict() if health is not None else {},
                "rgb_path": rgb_live,
            }
            decision: ArbiterDecision = self.arbiter.evaluate(
                segment,
                dynamic_occupancies=dyn_occ,
                localization_health=health,
                scene_deltas=deltas,
                fork_payload=fork_payload,
                fork_capture_time_s=fork_capture_time_s,
            )
            ev: TaskEvent = decision.task_event
            if route_guard is not None:
                reason = route_guard(obs)
                if reason or ev.action in ("preempt", "yaw"):
                    ev = replace(ev, action="cancel", reason=reason or ev.reason)
            if ev.action == "continue":
                pos_cur, yaw_cur = self._extract_pose(obs)
                if pos_cur is not None:
                    if last_progress_pos is None or math.dist(pos_cur, last_progress_pos) >= 0.15:
                        last_progress_pos = (float(pos_cur[0]), float(pos_cur[1]), float(pos_cur[2]))
                        last_progress_clock = self._poll_clock()
                if (
                    self.preempt_lead_m > 0.0
                    and active_kind == "goto"
                    and active_goal is not None
                    and relocalize_yaw_seq is None
                    and isinstance(obs, dict)
                    and obs.get("phase") == "cruise"
                    and obs.get("status") not in ("hold", "failed", "terminal")
                    and (health is None or health.status not in ("degraded_vio", "degraded_lidar", "needs_active_loop"))
                    and not any(d.blocking_corridor for d in dyn_occ)
                ):
                    if pos_cur is not None:
                        rem_xy = math.hypot(pos_cur[0] - active_goal[0], pos_cur[1] - active_goal[1])
                        rem_z = abs(pos_cur[2] - active_goal[2])
                        moved_xy = (
                            math.hypot(pos_cur[0] - start_pos[0], pos_cur[1] - start_pos[1])
                            if start_pos is not None
                            else rem_xy
                        )
                        init_xy = (
                            math.hypot(active_goal[0] - start_pos[0], active_goal[1] - start_pos[1])
                            if start_pos is not None
                            else rem_xy + 1.0
                        )
                        min_progress_xy = min(1.0, max(0.55, 0.45 * init_xy))
                        lead_cap_xy = min(self.preempt_lead_m, 0.65 * init_xy)
                        if (
                            moved_xy >= min_progress_xy
                            and rem_xy <= lead_cap_xy
                            and rem_z <= 0.45
                        ):
                            self._motion_progress += 1
                            return {
                                "status": "approaching_goal_preempt_ready",
                                "event": "approaching_goal_preempt_ready",
                                "success": True,
                                "recoverable": True,
                                "preempt_ready": True,
                                "remaining_xy_m": round(rem_xy, 2),
                                "remaining_z_m": round(rem_z, 2),
                                "action_epoch": self._action_epoch,
                                "robot_xyz": pos_cur,
                                "yaw_rad": yaw_cur,
                                "arbiter_events": arbiter_events,
                            }
                if (
                    self.stall_timeout_s is not None
                    and active_kind == "goto"
                    and relocalize_yaw_seq is None
                    and not any(d.blocking_corridor for d in dyn_occ)
                    and (self._poll_clock() - last_progress_clock) >= self.stall_timeout_s
                ):
                    self.submit_cancel(action_epoch=expected_epoch)
                    return {
                        "status": "stalled_no_progress",
                        "event": "stalled_no_progress",
                        "success": False,
                        "recoverable": True,
                        "wake_main_agent": True,
                        "goal_xyz_m": active_goal,
                        "action_epoch": self._action_epoch,
                        "robot_xyz": pos_cur,
                        "yaw_rad": yaw_cur,
                        "arbiter_events": arbiter_events,
                    }
                self._poll_sleep(self.poll_interval_s)
                continue

            arbiter_events.append(ev.to_dict())
            if ev.action == "fork_query":
                self._poll_sleep(self.poll_interval_s)
                continue

            obs_dispatch = self.read_observation()
            if (route_guard is None and self._is_concurrently_superseded(
                obs_dispatch, expected_seq=monitored_seq, event=ev
            )) or self._is_concurrently_taken_over(
                obs_dispatch, expected_seq=monitored_seq, expected_epoch=expected_epoch
            ):
                return _superseded_result(obs_dispatch, ev.reason)

            ev_ttl, ev_expired = self._ttl_from_deadline(ev.deadline_s, self.ttl_s)
            if ev_expired:
                pos_cur, yaw_cur = self._extract_pose(obs_dispatch)
                return {
                    "status": "arbiter_event_expired",
                    "event": "event_expired",
                    "confirmed": False,
                    "success": False,
                    "recoverable": True,
                    "wake_main_agent": True,
                    "action_epoch": self._action_epoch,
                    "reason": ev.reason,
                    "robot_xyz": pos_cur,
                    "yaw_rad": yaw_cur,
                    "arbiter_events": arbiter_events,
                }

            if ev.action == "preempt" and ev.goal_xyz_m is not None:
                since_idx = len(cursor.receipts)
                try:
                    preempt_payload = self.submit_goto(
                        ev.goal_xyz_m,
                        preempt=True,
                        ttl_s=ev_ttl,
                        action_epoch=ev.action_epoch,
                        obs=obs_dispatch,
                    )
                except ValueError as exc:
                    if "stale_action_epoch" in str(exc):
                        return _superseded_result(obs_dispatch, ev.reason)
                    raise
                preempt_receipt = self._wait_control_receipt(
                    cursor,
                    int(preempt_payload["seq"]),
                    {"waypoint_accepted"},
                    since_index=since_idx,
                )
                confirmed = (
                    preempt_receipt is not None
                    and preempt_receipt.get("event") == "waypoint_accepted"
                )
                if not confirmed:
                    if preempt_receipt is not None and preempt_receipt.get("reason") == "stale_action_epoch":
                        return _superseded_result(self.read_observation(), ev.reason)
                    pos_cur, yaw_cur = self._extract_pose(self.read_observation())
                    is_terminal = (
                        preempt_receipt is not None and preempt_receipt.get("event") == "terminal"
                    )
                    return {
                        "status": "terminal" if is_terminal else "preempt_unconfirmed",
                        "event": (
                            preempt_receipt.get("event")
                            if preempt_receipt is not None
                            else "preempt_timeout"
                        ),
                        "confirmed": False,
                        "success": False,
                        "recoverable": not is_terminal,
                        "wake_main_agent": True,
                        "seq": int(preempt_payload["seq"]),
                        "action_epoch": self._action_epoch,
                        "reason": ev.reason,
                        "receipt": preempt_receipt,
                        "robot_xyz": pos_cur,
                        "yaw_rad": yaw_cur,
                        "arbiter_events": arbiter_events,
                    }
                relocalize_yaw_seq = None
                active_seq = int(preempt_payload["seq"])
                active_goal = list(ev.goal_xyz_m)
                saved_goto_goal = list(ev.goal_xyz_m)
                saved_goto_reverse = False
                expected_epoch = self._action_epoch
                if decision.wake_main_agent:
                    pos_cur, yaw_cur = self._extract_pose(obs_dispatch)
                    return {
                        "status": "preempted_to_new_goal",
                        "event": "action_preempted",
                        "confirmed": True,
                        "success": True,
                        "recoverable": True,
                        "wake_main_agent": True,
                        "seq": active_seq,
                        "action_epoch": self._action_epoch,
                        "goal_xyz_m": active_goal,
                        "reason": ev.reason,
                        "context_summary": decision.context_summary,
                        "receipt": preempt_receipt,
                        "robot_xyz": pos_cur,
                        "yaw_rad": yaw_cur,
                        "arbiter_events": arbiter_events,
                    }
                self._poll_sleep(self.poll_interval_s)
                continue

            if ev.action == "yaw":
                since_idx = len(cursor.receipts)
                try:
                    yaw_payload = self.submit_yaw(
                        delta_yaw_rad=math.pi,
                        preempt=True,
                        ttl_s=ev_ttl,
                        action_epoch=ev.action_epoch,
                        obs=obs_dispatch,
                    )
                except ValueError as exc:
                    if "stale_action_epoch" in str(exc):
                        return _superseded_result(obs_dispatch, ev.reason)
                    raise
                yaw_receipt = self._wait_control_receipt(
                    cursor,
                    int(yaw_payload["seq"]),
                    {"yaw_accepted"},
                    since_index=since_idx,
                )
                if yaw_receipt is None or yaw_receipt.get("event") != "yaw_accepted":
                    if yaw_receipt is not None and yaw_receipt.get("reason") == "stale_action_epoch":
                        return _superseded_result(self.read_observation(), ev.reason)
                    pos_cur, yaw_cur = self._extract_pose(self.read_observation())
                    is_terminal = (
                        yaw_receipt is not None and yaw_receipt.get("event") == "terminal"
                    )
                    return {
                        "status": "terminal" if is_terminal else "relocalize_unconfirmed",
                        "event": (
                            yaw_receipt.get("event")
                            if yaw_receipt is not None
                            else "yaw_timeout"
                        ),
                        "confirmed": False,
                        "success": False,
                        "recoverable": not is_terminal,
                        "wake_main_agent": True,
                        "seq": int(yaw_payload["seq"]),
                        "action_epoch": self._action_epoch,
                        "reason": ev.reason,
                        "receipt": yaw_receipt,
                        "robot_xyz": pos_cur,
                        "yaw_rad": yaw_cur,
                        "arbiter_events": arbiter_events,
                    }
                relocalize_yaw_seq = int(yaw_payload["seq"])
                expected_epoch = self._action_epoch
                self._poll_sleep(self.poll_interval_s)
                continue

            if ev.action in ("cancel", "wake_main_agent"):
                since_idx = len(cursor.receipts)
                try:
                    if route_guard is None:
                        cancel_payload = self.submit_cancel(
                            reason=ev.reason, action_epoch=expected_epoch, obs=obs_dispatch
                        )
                    else:
                        cancel_payload = self._cancel_owned_route(monitored_seq, expected_epoch)
                        if cancel_payload is None:
                            return _superseded_result(obs_dispatch, "route_cancel_ownership_unconfirmed")
                except ValueError as exc:
                    if "stale_action_epoch" in str(exc):
                        return _superseded_result(obs_dispatch, ev.reason)
                    raise
                cancel_receipt = self._wait_control_receipt(
                    cursor,
                    int(cancel_payload["seq"]),
                    {"cancel_accepted"},
                    since_index=since_idx,
                    expected_epoch=expected_epoch if route_guard is not None else None,
                )
                if cancel_receipt is not None and cancel_receipt.get("reason") == "stale_action_epoch":
                    return _superseded_result(self.read_observation(), ev.reason)
                confirmed = (
                    cancel_receipt is not None
                    and cancel_receipt.get("event") == "cancel_accepted"
                )
                pos_cur, yaw_cur = self._extract_pose(self.read_observation())
                is_terminal = (
                    cancel_receipt is not None and cancel_receipt.get("event") == "terminal"
                )
                return {
                    "status": (
                        "interrupted_for_replan"
                        if confirmed
                        else ("terminal" if is_terminal else "cancel_unconfirmed")
                    ),
                    "event": (
                        "cancel_accepted"
                        if confirmed
                        else (
                            cancel_receipt.get("event")
                            if cancel_receipt is not None
                            else "cancel_timeout"
                        )
                    ),
                    "confirmed": confirmed,
                    "success": False,
                    "recoverable": not is_terminal,
                    "wake_main_agent": True,
                    "seq": int(cancel_payload["seq"]),
                    "cancelled_seq": monitored_seq,
                    "action_epoch": self._action_epoch,
                    "reason": ev.reason,
                    "context_summary": decision.context_summary,
                    "cancel_receipt": cancel_receipt,
                    "robot_xyz": pos_cur,
                    "yaw_rad": yaw_cur,
                    "arbiter_events": arbiter_events,
                }

            self._poll_sleep(self.poll_interval_s)

        obs_timeout = self.read_observation()
        monitored_seq_timeout = relocalize_yaw_seq if relocalize_yaw_seq is not None else active_seq
        if self._is_concurrently_taken_over(
            obs_timeout, expected_seq=monitored_seq_timeout, expected_epoch=expected_epoch
        ):
            return _superseded_result(obs_timeout, "concurrent_takeover_at_timeout")

        since_idx = len(cursor.receipts)
        try:
            if route_guard is None:
                cancel_payload = self.submit_cancel(
                    reason="step_timeout", action_epoch=expected_epoch, obs=obs_timeout
                )
            else:
                cancel_payload = self._cancel_owned_route(monitored_seq_timeout, expected_epoch)
                if cancel_payload is None:
                    return _superseded_result(obs_timeout, "route_cancel_ownership_unconfirmed")
        except ValueError as exc:
            if "stale_action_epoch" in str(exc):
                return _superseded_result(obs_timeout, "concurrent_takeover_at_timeout")
            raise
        cancel_receipt = self._wait_control_receipt(
            cursor,
            int(cancel_payload["seq"]),
            {"cancel_accepted"},
            since_index=since_idx,
            expected_epoch=expected_epoch if route_guard is not None else None,
        )
        if cancel_receipt is not None and cancel_receipt.get("reason") == "stale_action_epoch":
            return _superseded_result(self.read_observation(), "concurrent_takeover_at_timeout")
        out = waypoint_mailbox.timeout_result(active_seq, self.step_timeout_s, str(run_id))
        out["confirmed"] = (
            cancel_receipt is not None and cancel_receipt.get("event") == "cancel_accepted"
        )
        out["recoverable"] = not (
            cancel_receipt is not None and cancel_receipt.get("event") == "terminal"
        )
        out["wake_main_agent"] = True
        out["action_epoch"] = self._action_epoch
        out["cancel_receipt"] = cancel_receipt
        out["arbiter_events"] = arbiter_events
        return out

    def _latest_image_attachments(
        self, allowed_roots: Sequence[Path]
    ) -> tuple[ImageAttachment, ...]:
        sim_frame = waypoint_mailbox.latest_sim_frame(self.mailbox.parent)
        if not isinstance(sim_frame, dict):
            return ()
        raw_path = sim_frame.get("latest") or sim_frame.get("rgb_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return ()
        try:
            resolved = Path(raw_path).resolve()
        except (OSError, ValueError):
            return ()
        if not resolved.is_file():
            return ()
        for root in allowed_roots:
            try:
                resolved.relative_to(root.resolve())
                return (ImageAttachment(resolved, "front RGB"),)
            except ValueError:
                continue
        return ()

    def execute_route(self, route):
        """逐段提交同一报价内的航点，等待本代带序号回执并检查实测位置。"""
        receipt = dict(run_id=self.run_id, route_id=route.route_id, status="failed",
                       completed_segments=0, first_seq=None, last_seq=None, action_epoch=None,
                       receipts_file="receipts.jsonl")
        offset = self.body_support_offset_m
        if offset is None:
            return dict(receipt, reason="body_support_offset_unknown")
        key = SnapshotKey.from_key(route.snapshot_key)
        points = route.waypoints_xyz
        if (route.status not in ("reachable", "approach_only") or not points
                or tuple(points[0]) != tuple(route.start_pose) or tuple(points[-1]) != tuple(route.goal_pose)):
            return dict(receipt, reason="invalid_route")

        def validity(obs):
            if not obs or obs.get("run_id") != self.run_id:
                return "mailbox_generation_changed"
            try:
                view = self.layout_port.latest()
            except (LookupError, ValueError):
                return "layout_unavailable"
            if view.snapshot_key != key:
                return "route_snapshot_changed"
            pose = obs.get("pose") or {}
            if (pose.get("source") != self.pose_source or not pose.get("fresh")
                    or pose.get("map_frame") != view.frame_id):
                return "pose_or_frame_changed"
            clock = view.source_snapshot.clock_id
            if clock == "monotonic":
                now = time.monotonic_ns()
            elif clock == pose.get("clock_id") or (
                not pose.get("clock_id") and clock in ("ros", "sim", "simulation", "sensor")
            ):
                now = pose.get("stamp_ns")
            else:
                return "unknown_route_clock"
            start_ns, end_ns = route.valid_interval_ns
            if now is None or now < start_ns or (end_ns is not None and now > end_ns):
                return "route_interval_expired"
            return ""

        expected_epoch = self.action_epoch
        for index, start in enumerate(points):
            obs = self.read_observation()
            reason = validity(obs)
            if reason:
                return dict(receipt, status="stale", reason=reason)
            pose, _ = self._extract_pose(obs)
            body_xyz = (start[0], start[1], start[2] + offset)
            tolerance = self.layout_port.latest().source_snapshot.voxel_m / 2
            if pose is None or math.dist(pose, body_xyz) > tolerance:
                return dict(receipt, status="partial" if index else "stale", reason="route_pose_changed")
            if index == len(points) - 1:
                return dict(receipt, status="reached", robot_xyz=pose)
            wps = obs.get("waypoints") or {}
            if self.action_epoch != expected_epoch or wps.get("active_seq") is not None or wps.get("queued"):
                return dict(receipt, status="stale", reason="concurrent_action")
            x, y, z = points[index + 1]
            request = self.layout_route_dispatch((x, y, z + offset), obs=obs)
            if receipt["first_seq"] is None:
                receipt["first_seq"] = request["seq"]
            expected_epoch = request["action_epoch"]
            result = self.wait_for_action_with_arbiter(
                request, target_label=self._active_target, route_guard=validity,
            )
            receipt.update(last_seq=request["seq"], action_epoch=expected_epoch,
                           event=result.get("event"), reason=result.get("reason"))
            if result.get("cancel_receipt"):
                receipt["cancel_seq"] = result["cancel_receipt"].get("seq")
            if (not result.get("success") or result.get("event") != "waypoint_reached"
                    or result.get("seq") != request["seq"] or result.get("run_id") != self.run_id
                    or result.get("action_epoch") != expected_epoch):
                return dict(receipt, status="partial" if index else "failed")
            receipt["completed_segments"] += 1

    def layout_images(self, view, robot_xyz, **options):
        obs = self.read_observation()
        pos, yaw = self._extract_pose(obs)
        if (not obs or obs.get("run_id") != self.run_id or pos is None or yaw is None
                or tuple(pos) != tuple(robot_xyz)):
            return ()
        return layout_attachments(view, self.run_dir / "frames", pos, yaw, **options)

    def _query_layout(self, call):
        pos = None
        if "as_of_ns" not in call.arguments:
            obs = self.read_observation()
            if obs and obs.get("run_id") == self.run_id:
                pos, _ = self._extract_pose(obs)
        return query_layout(self, call, robot_xyz=pos)

    def build_tools(
        self,
        *,
        active_target_getter: Callable[[], str] | None = None,
        allowed_image_roots: Sequence[str | Path] | None = None,
    ) -> list[tuple[ToolSpec, Callable[[ToolCall], ToolResult]]]:
        """Build L7 ToolSpec + handler pairs backed by DynaNav's action_epoch mailbox."""
        target_fn = active_target_getter or (lambda: self._active_target)
        img_roots = (
            [Path(r) for r in allowed_image_roots]
            if allowed_image_roots is not None
            else [self.mailbox.parent]
        )

        def _handle_navigate_to(call: ToolCall) -> ToolResult:
            invalid = selector_error(call)
            if invalid is not None:
                return invalid
            obs = self.read_observation()
            if "doorway_id" in call.arguments or "room_id" in call.arguments:
                pos, _ = self._extract_pose(obs)
                if not obs or obs.get("run_id") != self.run_id or pos is None:
                    return ToolResult(call.call_id, call.name, {
                        "status": "unknown", "reason": "missing_current_run_pose", "geodesic_m": None,
                    })
                if self.layout_executor is self and self.body_support_offset_m is None:
                    return ToolResult(call.call_id, call.name, {
                        "status": "unknown", "reason": "body_support_offset_unknown", "geodesic_m": None,
                    })
                if self.body_support_offset_m is not None:
                    pos = [pos[0], pos[1], pos[2] - self.body_support_offset_m]
                return navigate_layout(self, call, pos)
            cands = self._current_candidates(obs)
            tid = call.arguments.get("target_id")
            raw_xyz = call.arguments.get("xyz")
            goal_xyz: list[float] | None = None
            if isinstance(tid, str) and tid.strip():
                for cand in cands:
                    if cand.get("id") != tid.strip():
                        continue
                    rg = cand.get("goal_xyz_m")
                    if isinstance(rg, (list, tuple)) and len(rg) == 3:
                        goal_xyz = [float(v) for v in rg]
                        break
                    rxy = cand.get("xy")
                    if isinstance(rxy, (list, tuple)) and len(rxy) >= 2:
                        pos, _ = self._extract_pose(obs)
                        z = float(cand.get("z", pos[2] if pos is not None else 0.0))
                        goal_xyz = [float(rxy[0]), float(rxy[1]), z]
                        break
            elif isinstance(raw_xyz, (list, tuple)) and len(raw_xyz) == 3:
                try:
                    vals = [float(v) for v in raw_xyz]
                    if all(math.isfinite(v) for v in vals):
                        goal_xyz = vals
                except (TypeError, ValueError):
                    goal_xyz = None

            if goal_xyz is None:
                return ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={
                        "status": "error",
                        "reason": "unresolved_target_id_or_xyz",
                        "candidates": cands,
                    },
                    is_error=True,
                )

            preempt = bool(call.arguments.get("preempt", False))
            reverse = bool(call.arguments.get("reverse", False))
            near_junction = bool(call.arguments.get("near_junction", False))
            payload = self.submit_goto(goal_xyz, preempt=preempt, reverse=reverse)
            res = self.wait_for_action_with_arbiter(
                payload,
                target_label=target_fn(),
                candidates=cands,
                near_junction=near_junction,
            )
            obs_after = self.read_observation()
            res["candidates"] = self._current_candidates(obs_after)
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload=res,
                images=self._latest_image_attachments(img_roots),
            )

        def _handle_scan_surroundings(call: ToolCall) -> ToolResult:
            direction = str(call.arguments.get("direction", "left")).strip().lower()
            try:
                angle_deg = float(call.arguments.get("angle_deg", 60.0))
            except (TypeError, ValueError):
                angle_deg = 60.0
            delta_rad = math.radians(abs(angle_deg)) * (-1.0 if direction == "right" else 1.0)
            payload = self.submit_yaw(delta_yaw_rad=delta_rad)
            res = self.wait_for_action_with_arbiter(
                payload, target_label=target_fn(), candidates=self._current_candidates(self.read_observation())
            )
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload=res,
                images=self._latest_image_attachments(img_roots),
            )

        def _handle_maneuver(call: ToolCall) -> ToolResult:
            try:
                fwd = float(call.arguments.get("body_forward_mps", 0.0))
                lat = float(call.arguments.get("body_lateral_mps", 0.0))
                yaw_r = float(call.arguments.get("yaw_rate_rps", 0.0))
                dur = float(call.arguments.get("duration_s", 0.5))
            except (TypeError, ValueError):
                return ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={"error": "invalid_maneuver_parameters"},
                    is_error=True,
                )
            payload = self.submit_maneuver(
                body_forward_mps=fwd,
                body_lateral_mps=lat,
                yaw_rate_rps=yaw_r,
                duration_s=dur,
            )
            res = self.wait_for_action_with_arbiter(payload, target_label=target_fn())
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload=res,
                images=self._latest_image_attachments(img_roots),
            )

        def _handle_query_world(call: ToolCall) -> ToolResult:
            if call.arguments.get("mode") in ("layout", "relations"):
                return self._query_layout(call)
            obs = self.read_observation()
            pos, yaw_rad = self._extract_pose(obs)
            health = self._current_localization_health(obs)
            cands = self._current_candidates(obs)
            summary = waypoint_mailbox.summarize_observation(obs)
            out: dict[str, Any] = {
                "pose_xyz": pos,
                "yaw_rad": yaw_rad,
                "action_epoch": self._action_epoch,
                "observation": summary,
                "localization_health": health.to_dict() if health is not None else None,
                "candidates": cands,
                "arbiter_metrics": self.arbiter.metrics(),
            }
            if self.memory_store is not None and hasattr(self.memory_store, "l0_global_topology"):
                out["memory_l0"] = self.memory_store.l0_global_topology()
            return ToolResult(call_id=call.call_id, name=call.name, payload=out)

        def _handle_finish_task(call: ToolCall) -> ToolResult:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={**call.arguments, "allowed": True, "reason": "finish_task"},
            )

        tools = [
            (
                ToolSpec(
                    name="navigate_to",
                    description="Navigate to a candidate target_id or 3D [x,y,z] waypoint via DynaNav mailbox.",
                    parameters={
                        "type": "object",
                        "properties": {
                            **LAYOUT_NAV_PROPERTIES,
                            "target_id": {"type": "string"},
                            "xyz": {"type": "array", "items": {"type": "number"}},
                            "preempt": {"type": "boolean", "default": False},
                            "reverse": {"type": "boolean", "default": False},
                            "near_junction": {"type": "boolean", "default": False},
                        },
                    },
                ),
                _handle_navigate_to,
            ),
            (
                ToolSpec(
                    name="scan_surroundings",
                    description="Turn in place via owned SCAN rotation space to observe surroundings.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "direction": {"type": "string", "enum": ["left", "right"]},
                            "angle_deg": {"type": "number", "default": 60.0},
                        },
                    },
                ),
                _handle_scan_surroundings,
            ),
            (
                ToolSpec(
                    name="maneuver",
                    description="Execute bounded body-frame recovery maneuver without PCT/SCAN dependency.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "body_forward_mps": {"type": "number", "default": 0.0},
                            "body_lateral_mps": {"type": "number", "default": 0.0},
                            "yaw_rate_rps": {"type": "number", "default": 0.0},
                            "duration_s": {"type": "number", "default": 0.5},
                        },
                    },
                ),
                _handle_maneuver,
            ),
            (
                ToolSpec(
                    name="query_world",
                    description="Read current estimator observation, candidates, localization health, and memory L0.",
                    parameters={"type": "object", "properties": {
                        **LAYOUT_QUERY_PROPERTIES,
                        "as_of_ns": {"type": "integer", "minimum": 0},
                        "pose_revision": {"type": "integer", "minimum": 0},
                        "query": {"type": "string"},
                        "include_floorplan": {"type": "boolean"},
                        "include_local_map": {"type": "boolean"},
                    }},
                ),
                _handle_query_world,
            ),
            (
                ToolSpec(
                    name="finish_task",
                    description="Immediately end the current task.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "target_label": {"type": "string"},
                            "summary": {"type": "string"},
                        },
                    },
                ),
                _handle_finish_task,
            ),
        ]


        registry = ToolRegistry.from_pairs(tools)
        if self.memory_world is not None:
            world = self.memory_world
            shared = build_world_memory_tools(MemoryToolContext(
                daemon=world, active_target_getter=target_fn,
                out_root=world.output_dir.resolve(), frames_dir=world.frames_dir,
            ))
            for spec, handler in shared:
                if spec.name == "query_world":
                    def with_layout(call, memory_query=handler):
                        if call.arguments.get("mode") in ("layout", "relations"):
                            return self._query_layout(call)
                        return memory_query(call)
                    registry.register_pair(spec, with_layout)
                else:
                    registry.register_pair(spec, handler)
        for plugin in self.tool_plugins:
            registry.register(plugin)
        return registry.pairs()

    def build_runtime(
        self,
        *,
        chat_client: Any,
        initial_task_prompt: str,
        system_prompt: str = DYNANAV_AGENT_SYSTEM_PROMPT,
        active_target_getter: Callable[[], str] | None = None,
        before_finish_hook: BeforeFinishHook | None = None,
        max_context_tokens: int = 200_000,
        soft_compaction_tokens: int = 155_000,
        allowed_image_roots: Sequence[str | Path] | None = None,
        max_consecutive_zero_motion_turns: int = 12,
    ) -> tuple[EmbodiedAgentRuntime, PrefixStableContextManager]:
        """Instantiate an L7 EmbodiedAgentRuntime wired to DynaNav tools and context."""
        roots = (
            [Path(r) for r in allowed_image_roots]
            if allowed_image_roots is not None
            else [self.mailbox.parent]
        )
        context = PrefixStableContextManager(
            system_prompt=system_prompt,
            initial_task_prompt=initial_task_prompt,
            allowed_image_roots=roots,
            max_context_tokens=max_context_tokens,
            soft_compaction_tokens=soft_compaction_tokens,
        )

        def _before_turn(_turn_idx: int) -> str:
            obs = self.read_observation()
            pos, yaw_rad = self._extract_pose(obs)
            health = self._current_localization_health(obs)
            h_status = health.status if health is not None else "unknown"
            return f"[epoch={self._action_epoch} pose={pos} yaw={yaw_rad} slam={h_status}]"

        runtime = EmbodiedAgentRuntime(
            chat_client=chat_client,
            context=context,
            before_turn_hook=_before_turn,
            after_tool_hook=default_after_tool_hook(),
            before_finish_hook=before_finish_hook if before_finish_hook is not None else self.stop_policy,
            motion_progress_fn=lambda: self._motion_progress,
            max_consecutive_zero_motion_turns=max_consecutive_zero_motion_turns,
        )
        for spec, handler in self.build_tools(
            active_target_getter=active_target_getter,
            allowed_image_roots=roots,
        ):
            runtime.register_tool(spec, handler)
        return runtime, context

    def run_task(
        self,
        *,
        chat_client: Any,
        task_label: str,
        initial_task_prompt: str | None = None,
        initial_observation_text: str = "",
        system_prompt: str = DYNANAV_AGENT_SYSTEM_PROMPT,
        before_finish_hook: BeforeFinishHook | None = None,
        max_turns: int | None = None,
        terminate_on_complete: bool = False,
    ) -> AgentRunResult:
        """Run a closed-loop L7 EmbodiedAgentRuntime task over DynaNav's mailbox."""
        self._active_target = str(task_label)
        prompt = initial_task_prompt or f"Navigate to target: {task_label}"
        runtime, _ = self.build_runtime(
            chat_client=chat_client,
            initial_task_prompt=prompt,
            system_prompt=system_prompt,
            active_target_getter=lambda: self._active_target,
            before_finish_hook=before_finish_hook,
        )
        res = runtime.run_task(
            task_label=task_label,
            initial_observation_text=initial_observation_text or "Session started.",
            max_turns=max_turns,
        )
        if res.completed and terminate_on_complete:
            self.submit_stop(reason="task_completed")
        return res
