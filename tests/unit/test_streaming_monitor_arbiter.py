"""Unit tests for streaming slow-return watermark, recoverable cancel/preempt, ADR-0005 arbiter, and DynaNavAdapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

from embodied_navigation.agent import (
    ActiveTaskSegment,
    AssistantTurn,
    DynaNavAdapter,
    DynamicOccupancy,
    EventDrivenTaskArbiter,
    FinishCheckResult,
    LocalizationHealth,
    SceneDelta,
    TaskEvent,
    ToolCall,
    TurnUsage,
)
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.planning.exploration.llm_agent_client import (
    AsyncDecisionRunner,
    SentinelVerdict,
    parse_sentinel_verdict,
)
from embodied_navigation.planning.exploration.sentinel_coordinator import SentinelCoordinator
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self._lock = threading.Lock()
        self.now = float(initial)

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def advance(self, delta_s: float) -> float:
        with self._lock:
            self.now += float(delta_s)
            return self.now


class TestAsyncRunnerCompletedWatermark(unittest.TestCase):
    def test_slow_in_flight_verdict_not_dropped_when_newer_frame_submitted(self) -> None:
        """Simulate 0.4 s submit cadence < 0.6 s model latency: frame 1 PREEMPT must still fire."""
        clock = _FakeClock(100.0)
        f1_started = threading.Event()
        f1_release = threading.Event()
        f2_started = threading.Event()
        f2_release = threading.Event()

        def eval_fn(payload: dict) -> SentinelVerdict:
            idx = payload["frame"]
            if idx == 1:
                f1_started.set()
                f1_release.wait(timeout=2.0)
                return SentinelVerdict(act="PREEMPT", target_id="F2", reason="doorway_open", latency_ms=600.0)
            f2_started.set()
            f2_release.wait(timeout=2.0)
            return SentinelVerdict(act="CONT", reason="steady", latency_ms=600.0)

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            max_verdict_age_s=1.2,
            clock_fn=clock,
        )
        self.addCleanup(f1_release.set)
        self.addCleanup(f2_release.set)
        self.addCleanup(runner.shutdown)

        self.assertTrue(runner.submit({"frame": 1}, frame_seq=1, action_epoch=1))
        self.assertTrue(f1_started.wait(timeout=1.0))

        # 0.4 s later, frame 2 is submitted while frame 1 is still running.
        clock.advance(0.4)
        self.assertTrue(runner.submit({"frame": 2}, frame_seq=2, action_epoch=1))

        # 0.2 s later (total 0.6 s < 1.2 s), frame 1 completes while frame 2 is starting.
        clock.advance(0.2)
        f1_release.set()
        self.assertTrue(f2_started.wait(timeout=1.0))

        # Even if frame 3 is submitted before poll_latest(), frame 1's unconsumed PREEMPT survives!
        clock.advance(0.1)
        self.assertTrue(runner.submit({"frame": 3}, frame_seq=3, action_epoch=1))

        v1 = runner.poll_latest()
        self.assertIsNotNone(v1)
        self.assertEqual(v1.act, "PREEMPT")
        self.assertEqual(v1.target_id, "F2")
        self.assertEqual(v1.frame_seq, 1)
        self.assertEqual(runner.latest_completed_frame_seq, 1)

        # Frame 2 completes next -> frame 3 dropped/runs; frame 2 CONT is delivered.
        clock.advance(0.2)
        f2_release.set()
        deadline = time.perf_counter() + 2.0
        got_f2 = None
        while time.perf_counter() < deadline:
            cand = runner.poll_latest()
            if cand is not None:
                got_f2 = cand
                if cand.frame_seq >= 2:
                    break
            time.sleep(0.005)
        self.assertIsNotNone(got_f2)
        self.assertGreaterEqual(got_f2.frame_seq, 2)

    def test_completed_watermark_drops_expired_age_and_cross_epoch(self) -> None:
        clock = _FakeClock(200.0)
        f1_started = threading.Event()
        f1_release = threading.Event()

        def eval_fn(payload: dict) -> SentinelVerdict:
            if payload["frame"] == 1:
                f1_started.set()
                f1_release.wait(timeout=2.0)
                return SentinelVerdict(act="PREEMPT", target_id="F1", reason="too_old", latency_ms=1500.0)
            return SentinelVerdict(act="CANCEL", reason="epoch2_cancel", latency_ms=10.0)

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            max_verdict_age_s=1.2,
            clock_fn=clock,
        )
        self.addCleanup(f1_release.set)
        self.addCleanup(runner.shutdown)

        # 1) Exceeding max_verdict_age_s drops verdict at completion.
        self.assertTrue(runner.submit({"frame": 1}, frame_seq=1, action_epoch=1))
        self.assertTrue(f1_started.wait(timeout=1.0))
        clock.advance(1.5)
        f1_release.set()
        deadline = time.perf_counter() + 1.5
        while runner.calls < 1 and time.perf_counter() < deadline:
            time.sleep(0.005)
        self.assertIsNone(runner.poll_latest())
        self.assertEqual(runner.stats()["expired_verdicts_dropped"], 1)

        # 2) Valid verdict becomes expired if poll_latest() happens after max_verdict_age_s.
        self.assertTrue(runner.submit({"frame": 2}, frame_seq=2, action_epoch=2))
        deadline = time.perf_counter() + 1.5
        while runner.calls < 2 and time.perf_counter() < deadline:
            time.sleep(0.005)
        clock.advance(1.3)
        self.assertIsNone(runner.poll_latest())

        # 3) Advancing action_epoch clears any unconsumed older-epoch verdict.
        self.assertTrue(runner.submit({"frame": 3}, frame_seq=3, action_epoch=3))
        deadline = time.perf_counter() + 1.5
        while runner.calls < 3 and time.perf_counter() < deadline:
            time.sleep(0.005)
        self.assertTrue(runner.submit({"frame": 4}, frame_seq=4, action_epoch=4))
        self.assertIsNone(runner.poll_latest())

    def test_parse_sentinel_verdict_supports_cancel(self) -> None:
        v = parse_sentinel_verdict('{"act":"CANCEL","reason":"replan_branch"}', frame_seq=3, action_epoch=2)
        self.assertFalse(v.fallback)
        self.assertEqual(v.act, "CANCEL")
        self.assertEqual(v.frame_seq, 3)
        self.assertEqual(v.action_epoch, 2)


class TestRecoverableCancelAndReplan(unittest.TestCase):
    def _make_tracker(self, mailbox: Path) -> NativeWaypointTracker:
        return NativeWaypointTracker(
            {
                "slam_pose_source": "livo_post_vio",
                "speed_mps": 0.6,
                "motion_end_s": 200.0,
                "interactive_mailbox": str(mailbox),
            }
        )

    @staticmethod
    def _tick_tracker(tracker: NativeWaypointTracker, sim_s: float, pos: list[float]) -> tuple[list[float], dict]:
        now_w = time.perf_counter()
        return tracker.tick(
            current_sim_s=sim_s,
            odom_stamp_s=sim_s,
            position=pos,
            quat_wxyz=[1.0, 0.0, 0.0, 0.0],
            estimated_velocity=None,
            measured_yaw_rate=0.0,
            ready=True,
            now_wall=now_w,
            arrival_wall=now_w,
            frame_id="camera_init",
            child_frame_id="body",
            pose_source="livo_post_vio",
        )

    def test_sentinel_stop_as_cancel_allows_subsequent_waypoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mailbox = Path(tmp) / "run_cancel" / "interactive"
            tracker = self._make_tracker(mailbox)

            p1 = waypoint_mailbox.submit(
                mailbox,
                action="goto",
                goal=[5.0, 0.0, 0.0],
                pose_source="livo_post_vio",
                extra={"action_epoch": 1},
            )
            self._tick_tracker(tracker, 10.0, [0.0, 0.0, 0.0])
            self.assertEqual(tracker.active_waypoint["seq"], p1["seq"])

            verdicts = [SentinelVerdict(act="STOP", reason="doorway_replan", frame_seq=1, action_epoch=1)]

            class _StubRunner:
                def submit(self, payload, **kwargs):
                    return True

                def poll_latest(self):
                    return verdicts.pop(0) if verdicts else None

            coord = SentinelCoordinator(
                mailbox,
                _StubRunner(),
                pose_source="livo_post_vio",
                stop_as_cancel=True,
            )
            coord.submit_observation(
                observation=waypoint_mailbox.read_observation(mailbox),
                candidates=[],
                backend_status={},
            )
            disp = coord.poll_and_dispatch()
            self.assertIsNotNone(disp)
            self.assertTrue(disp["dispatched"])
            self.assertEqual(disp["payload"]["action"], "cancel")

            self._tick_tracker(tracker, 10.1, [0.2, 0.0, 0.0])
            self.assertIsNone(tracker.terminal_reason)
            self.assertEqual(tracker.phase, "idle")

            cancel_receipt = waypoint_mailbox.wait_for_action(
                mailbox, disp["payload"]["seq"], timeout_s=0.5, poll_s=0.01
            )
            self.assertEqual(cancel_receipt["event"], "cancel_accepted")
            self.assertTrue(cancel_receipt["run_continues"])

            # Submit a new replanned waypoint after cancel and verify it runs to arrival.
            p2 = waypoint_mailbox.submit(
                mailbox,
                action="goto",
                goal=[0.45, 0.0, 0.0],
                pose_source="livo_post_vio",
                extra={"action_epoch": coord.action_epoch},
            )
            self._tick_tracker(tracker, 10.2, [0.2, 0.0, 0.0])
            self.assertEqual(tracker.active_waypoint["seq"], p2["seq"])
            self.assertEqual(tracker.phase, "cruise")

            for step in range(1, 30):
                self._tick_tracker(tracker, 10.2 + step * 0.1, [0.4, 0.0, 0.0])
            reached = waypoint_mailbox.wait_for_action(
                mailbox, p2["seq"], timeout_s=0.5, poll_s=0.01
            )
            self.assertTrue(reached["success"])
            self.assertEqual(reached["event"], "waypoint_reached")

    def test_stop_cancels_active_maneuver_with_run_continues_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mailbox = Path(tmp) / "run_stop" / "interactive"
            tracker = self._make_tracker(mailbox)
            waypoint_mailbox.submit(
                mailbox,
                action="maneuver",
                pose_source="livo_post_vio",
                extra={"body_forward_mps": 0.2, "duration_s": 1.0, "action_epoch": 1},
            )
            self._tick_tracker(tracker, 1.0, [0.0, 0.0, 0.0])
            self.assertEqual(tracker.phase, "maneuver")

            p_stop = waypoint_mailbox.submit(
                mailbox,
                action="stop",
                pose_source="livo_post_vio",
                extra={"action_epoch": 2},
            )
            self._tick_tracker(tracker, 1.1, [0.0, 0.0, 0.0])
            self.assertEqual(tracker.terminal_reason, "interactive_stop")

            receipts = [
                json.loads(line)
                for line in (mailbox / "receipts.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cancelled_man = [r for r in receipts if r["event"] == "action_cancelled"]
            self.assertTrue(cancelled_man)
            self.assertFalse(cancelled_man[-1]["run_continues"])
            stop_acc = [r for r in receipts if r["seq"] == p_stop["seq"]]
            self.assertEqual(stop_acc[-1]["event"], "stop_accepted")
            self.assertFalse(stop_acc[-1]["run_continues"])


class TestEventDrivenTaskArbiter(unittest.TestCase):
    def test_silent_corridor_has_zero_forks_and_zero_context_writes(self) -> None:
        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            target_label="chair",
            goal_xyz_m=(6.0, 0.0, 0.0),
            robot_xyz_m=(0.0, 0.0, 0.0),
            phase="cruise",
            turning_circle_safe=True,
        )
        health = LocalizationHealth(status="healthy", pose_revision=1)
        # First-frame unknown non-blocking foreground must NOT blindly cancel.
        unknown_fg = DynamicOccupancy(
            track_id="trk_1",
            position_xyz_m=(3.5, 1.5, 0.0),
            min_distance_m=3.8,
            blocking_corridor=False,
            occupancy="unknown",
            source="lidar_measured",
        )
        for i in range(10):
            dec = arbiter.evaluate(
                seg,
                dynamic_occupancies=[unknown_fg],
                localization_health=health,
                scene_deltas=[
                    SceneDelta(
                        kind="target_candidate",
                        observation_id=f"obs_{i}",
                        pose_revision=1,
                        confidence=0.2,
                        evidence_status="not_visible",
                        label="chair",
                    )
                ],
                now_s=10.0 + i * 0.4,
            )
            self.assertEqual(dec.task_event.action, "continue")
            self.assertFalse(dec.should_fork)
            self.assertFalse(dec.wake_main_agent)
            self.assertFalse(dec.record_in_main_context)
        self.assertEqual(arbiter.metrics()["fork_triggers"], 0)

    def test_dynamic_block_and_health_and_scene_delta_interventions(self) -> None:
        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=2,
            active_seq=4,
            target_label="chair",
            goal_xyz_m=(6.0, 0.0, 0.0),
            robot_xyz_m=(1.0, 0.0, 0.0),
            phase="cruise",
            turning_circle_safe=True,
            active_pose_revision=2,
            available_candidates=({"id": "F2", "xy": [0.0, 3.0], "z": 0.0},),
        )

        # 1) Dynamic block with safe alternate -> preempt
        occ = DynamicOccupancy(
            track_id="ped_1",
            position_xyz_m=(2.0, 0.0, 0.0),
            min_distance_m=1.0,
            blocking_corridor=True,
            occupancy="occupied",
            source="lidar_measured",
            valid_until_s=20.0,
        )
        d1 = arbiter.evaluate(seg, dynamic_occupancies=[occ], now_s=15.0)
        self.assertEqual(d1.task_event.action, "preempt")
        self.assertEqual(d1.task_event.target_id, "F2")
        self.assertTrue(d1.task_event.recoverable)
        self.assertTrue(d1.wake_main_agent)

        # 2) Degraded VIO -> recoverable cancel + wake_main_agent (never stop)
        d2 = arbiter.evaluate(
            seg,
            localization_health=LocalizationHealth(status="degraded_vio", evidence_reason="high_drift"),
            now_s=16.0,
        )
        self.assertEqual(d2.task_event.action, "cancel")
        self.assertTrue(d2.task_event.recoverable)
        self.assertTrue(d2.wake_main_agent)

        # 3) Stale pose_revision SceneDelta ignored; valid observed_empty_at_old_pose cancels
        stale_delta = SceneDelta(
            kind="target_stale",
            observation_id="obs_old",
            pose_revision=1,
            confidence=0.9,
            evidence_status="observed_empty_at_old_pose",
            label="chair",
        )
        d3 = arbiter.evaluate(seg, scene_deltas=[stale_delta], now_s=17.0)
        self.assertEqual(d3.task_event.action, "continue")

        fresh_stale = SceneDelta(
            kind="target_stale",
            observation_id="obs_fresh",
            pose_revision=2,
            confidence=0.95,
            evidence_status="observed_empty_at_old_pose",
            label="chair",
        )
        d4 = arbiter.evaluate(seg, scene_deltas=[fresh_stale], now_s=17.5)
        self.assertEqual(d4.task_event.action, "cancel")
        self.assertTrue(d4.task_event.recoverable)
        self.assertTrue(d4.wake_main_agent)

        # 4) High-confidence target_candidate -> preempt; loop_revision_jump -> cancel
        cand_delta = SceneDelta(
            kind="target_candidate",
            observation_id="obs_target",
            pose_revision=2,
            confidence=0.88,
            evidence_status="observed",
            target_id="M1",
            label="chair",
            goal_xyz_m=(3.2, 1.4, 0.0),
        )
        d5 = arbiter.evaluate(seg, scene_deltas=[cand_delta], now_s=18.0)
        self.assertEqual(d5.task_event.action, "preempt")
        self.assertEqual(d5.task_event.target_id, "M1")
        self.assertEqual(d5.task_event.goal_xyz_m, (3.2, 1.4, 0.0))

        jump_health = LocalizationHealth.from_backend_status(
            {"pose_revision": 3, "loop_revised": True, "loop_jump_m": 1.25}
        )
        self.assertEqual(jump_health.status, "loop_revision_jump")
        d6 = arbiter.evaluate(seg, localization_health=jump_health, now_s=19.0)
        self.assertEqual(d6.task_event.action, "cancel")
        self.assertTrue(d6.task_event.recoverable)

    def test_arbiter_suppresses_false_stop_in_safe_brake_phase(self) -> None:
        verdicts = [SentinelVerdict(act="STOP", reason="brake_empty", frame_seq=1, action_epoch=1)]

        class _StubRunner:
            def submit(self, payload, **kwargs):
                return True

            def poll_latest(self):
                return verdicts.pop(0) if verdicts else None

        arbiter = EventDrivenTaskArbiter(fork_runner=_StubRunner())
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            phase="brake",
            turning_circle_safe=True,
        )
        dec = arbiter.evaluate(seg, now_s=10.0)
        self.assertEqual(dec.task_event.action, "continue")
        self.assertEqual(dec.task_event.reason, "suppressed_stop_safe_brake_phase")
        self.assertFalse(dec.wake_main_agent)
        self.assertFalse(dec.record_in_main_context)

    def test_on_demand_fork_deduplicated_and_slow_verdict_handled(self) -> None:
        clock = _FakeClock(50.0)
        release = threading.Event()

        def eval_fn(payload: dict) -> SentinelVerdict:
            release.wait(timeout=2.0)
            return SentinelVerdict(act="STOP", reason="dead_end_ahead", latency_ms=500.0)

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            max_verdict_age_s=1.2,
            clock_fn=clock,
        )
        self.addCleanup(release.set)
        self.addCleanup(runner.shutdown)

        arbiter = EventDrivenTaskArbiter(fork_runner=runner, fork_cooldown_s=2.0)
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            near_junction=True,
            junction_key="junc_A",
        )

        d_fork = arbiter.evaluate(seg, fork_payload={"observation_summary": {}}, now_s=50.0)
        self.assertEqual(d_fork.task_event.action, "fork_query")
        self.assertTrue(d_fork.should_fork)

        # Repeated poll for the same junction does NOT re-trigger fork.
        d_wait = arbiter.evaluate(seg, fork_payload={"observation_summary": {}}, now_s=50.3)
        self.assertEqual(d_wait.task_event.action, "continue")
        self.assertFalse(d_wait.should_fork)
        self.assertEqual(arbiter.metrics()["fork_triggers"], 1)

        # Release slow fork verdict (0.6 s < 1.2 s) -> translates STOP into recoverable cancel!
        clock.advance(0.6)
        release.set()
        deadline = time.perf_counter() + 1.5
        dec_out = None
        while time.perf_counter() < deadline:
            cand = arbiter.evaluate(seg, now_s=50.6)
            if cand.task_event.action != "continue":
                dec_out = cand
                break
            time.sleep(0.01)
        self.assertIsNotNone(dec_out)
        self.assertEqual(dec_out.task_event.action, "cancel")
        self.assertTrue(dec_out.task_event.recoverable)
        self.assertTrue(dec_out.wake_main_agent)
        self.assertTrue(dec_out.record_in_main_context)


class TestDynaNavAdapterClosedLoop(unittest.TestCase):
    def test_rejects_forbidden_ground_truth_pose_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                DynaNavAdapter(tmp, pose_source="ground_truth")
            adapter = DynaNavAdapter(tmp, pose_source="livo_post_vio")
            self.addCleanup(adapter.close)
            waypoint_mailbox.mailbox_for(tmp).mkdir(parents=True, exist_ok=True)
            (waypoint_mailbox.mailbox_for(tmp) / "observation.json").write_text(
                json.dumps({"pose": {"source": "native_truth", "position_xyz_m": [0, 0, 0]}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                adapter.read_observation()

    def test_runtime_end_to_end_cancel_replan_and_finish_without_stop_lockout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "dynanav_run"
            mailbox = run_dir / "interactive"
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mailbox),
                }
            )
            sim_state = {"sim_s": 1.0, "pos": [0.0, 0.0, 0.0], "blocked": False, "ticks": 0}

            def _tick_hook() -> None:
                sim_state["ticks"] += 1
                sim_state["sim_s"] += 0.1
                if tracker.active_waypoint is not None:
                    goal = tracker.active_waypoint["goal_xyz_m"]
                    if abs(goal[0] - 6.0) < 0.1:
                        # Simulate dynamic pedestrian blocking corridor toward [6, 0, 0]
                        sim_state["pos"] = [min(1.0, sim_state["pos"][0] + 0.3), 0.0, 0.0]
                        if sim_state["ticks"] >= 3:
                            sim_state["blocked"] = True
                    elif abs(goal[1] - 2.0) < 0.1:
                        sim_state["pos"] = [0.9, 2.0, 0.0]
                now_w = time.perf_counter()
                tracker.tick(
                    current_sim_s=sim_state["sim_s"],
                    odom_stamp_s=sim_state["sim_s"],
                    position=sim_state["pos"],
                    quat_wxyz=[1.0, 0.0, 0.0, 0.0],
                    estimated_velocity=None,
                    measured_yaw_rate=0.0,
                    ready=True,
                    now_wall=now_w,
                    arrival_wall=now_w,
                    frame_id="camera_init",
                    child_frame_id="body",
                    pose_source="livo_post_vio",
                )

            def _dyn_provider(_obs):
                if sim_state["blocked"]:
                    return [
                        DynamicOccupancy(
                            track_id="ped_corridor",
                            position_xyz_m=(2.0, 0.0, 0.0),
                            min_distance_m=1.0,
                            blocking_corridor=True,
                            occupancy="occupied",
                            source="lidar_measured",
                        )
                    ]
                return []

            adapter = DynaNavAdapter(
                run_dir,
                pose_source="livo_post_vio",
                arbiter=EventDrivenTaskArbiter(auto_preempt_on_block=False),
                dynamic_occupancy_provider=_dyn_provider,
                candidates_provider=lambda _obs: [
                    {"id": "F1", "xy": [6.0, 0.0], "z": 0.0},
                    {"id": "F2", "xy": [0.9, 2.0], "z": 0.0},
                ],
                tick_hook=_tick_hook,
                poll_interval_s=0.005,
                step_timeout_s=3.0,
            )
            self.addCleanup(adapter.close)
            _tick_hook()

            class _ScriptedChat:
                def __init__(self) -> None:
                    self.calls = 0
                    self.seen_prefixes: list[str] = []

                def complete_turn(self, messages, tools):
                    self.calls += 1
                    self.seen_prefixes.append(json.dumps(messages[:2], sort_keys=True))
                    if self.calls == 1:
                        return AssistantTurn(
                            reasoning_content="Go to F1",
                            tool_calls=(ToolCall("c1", "navigate_to", {"target_id": "F1"}),),
                            usage=TurnUsage(prompt_tokens=100),
                        )
                    if self.calls == 2:
                        # Clear block and replan toward F2 after recoverable cancel!
                        sim_state["blocked"] = False
                        return AssistantTurn(
                            reasoning_content="F1 blocked; replan to F2",
                            tool_calls=(ToolCall("c2", "navigate_to", {"target_id": "F2"}),),
                            usage=TurnUsage(prompt_tokens=150, cached_tokens=90),
                        )
                    return AssistantTurn(
                        reasoning_content="Arrived at F2",
                        tool_calls=(ToolCall("c3", "finish_task", {"target_label": "chair"}),),
                        usage=TurnUsage(prompt_tokens=200, cached_tokens=140),
                    )

            chat = _ScriptedChat()
            res = adapter.run_task(
                chat_client=chat,
                task_label="chair",
                before_finish_hook=lambda _c: FinishCheckResult(allowed=True, reason="arrived"),
                max_turns=5,
                terminate_on_complete=True,
            )
            self.assertTrue(res.completed)
            self.assertEqual(res.turns_used, 3)
            self.assertEqual(len(set(chat.seen_prefixes)), 1)
            self.assertEqual(res.traces[0]["tool_results"][0]["payload"]["status"], "interrupted_for_replan")
            self.assertTrue(res.traces[0]["tool_results"][0]["payload"]["recoverable"])
            self.assertEqual(res.traces[1]["tool_results"][0]["payload"]["event"], "waypoint_reached")
            self.assertEqual(adapter.arbiter.metrics()["fork_triggers"], 0)

            # Verify stop was emitted ONLY on final completion.
            _tick_hook()
            self.assertEqual(tracker.terminal_reason, "interactive_stop")


if __name__ == "__main__":
    unittest.main()
