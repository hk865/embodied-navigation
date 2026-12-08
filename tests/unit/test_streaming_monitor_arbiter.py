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


class TestAstraAuditFixes12Items(unittest.TestCase):
    def test_1_fork_in_flight_resets_after_max_age_expiry(self) -> None:
        clock = _FakeClock(100.0)
        release = threading.Event()

        def eval_fn(payload: dict) -> SentinelVerdict:
            if payload.get("idx") == 1:
                release.wait(timeout=2.0)
            return SentinelVerdict(act="CONT", reason="ok", latency_ms=10.0)

        runner = AsyncDecisionRunner(
            eval_fn,
            stale_policy="completed_watermark",
            max_verdict_age_s=1.2,
            clock_fn=clock,
        )
        self.addCleanup(release.set)
        self.addCleanup(runner.shutdown)

        arbiter = EventDrivenTaskArbiter(fork_runner=runner, fork_cooldown_s=0.5)
        seg_a = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, near_junction=True, junction_key="junc_A"
        )
        d1 = arbiter.evaluate(seg_a, fork_payload={"idx": 1}, now_s=100.0)
        self.assertTrue(d1.should_fork)

        # Expire Fork 1 (> 1.2 s) so poll_latest returns None; runner finishes idle.
        clock.advance(1.5)
        release.set()
        deadline = time.perf_counter() + 1.5
        while runner.calls < 1 and time.perf_counter() < deadline:
            time.sleep(0.005)
        self.assertFalse(runner.has_pending_or_active)

        # Next junction in same action_epoch MUST NOT deadlock!
        seg_b = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, near_junction=True, junction_key="junc_B"
        )
        d2 = arbiter.evaluate(seg_b, fork_payload={"idx": 2}, now_s=101.5)
        self.assertEqual(d2.task_event.action, "fork_query")
        self.assertTrue(d2.should_fork)
        self.assertEqual(arbiter.metrics()["fork_triggers"], 2)

    def test_2_safety_gates_override_fork_preempt_and_yaw(self) -> None:
        verdicts = [
            SentinelVerdict(act="PREEMPT", target_id="F2", reason="branch", frame_seq=1, action_epoch=1),
            SentinelVerdict(act="SPIN", reason="loop", frame_seq=2, action_epoch=1),
        ]

        class _StubRunner:
            has_pending_or_active = False

            def submit(self, payload, **kwargs):
                return True

            def poll_latest(self):
                return verdicts.pop(0) if verdicts else None

        arbiter = EventDrivenTaskArbiter(fork_runner=_StubRunner())
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            robot_xyz_m=(0.0, 0.0, 0.0),
            available_candidates=({"id": "F2", "xy": [2.0, 0.0], "z": 0.0},),
        )
        # Dynamic obstacle blocks corridor while Fork says PREEMPT -> DynamicOccupancy must win!
        occ = DynamicOccupancy(
            track_id="ped_1",
            frame_id="map",
            position_xyz_m=(1.0, 0.0, 0.0),
            min_distance_m=1.0,
            blocking_corridor=True,
            occupancy="occupied",
        )
        d1 = arbiter.evaluate(seg, dynamic_occupancies=[occ], now_s=10.0)
        self.assertEqual(d1.task_event.triggered_by, "dynamic_occupancy")

        # Degraded VIO while Fork says SPIN -> LocalizationHealth cancel must win!
        d2 = arbiter.evaluate(
            seg,
            localization_health=LocalizationHealth(status="degraded_vio", evidence_reason="drift"),
            now_s=11.0,
        )
        self.assertEqual(d2.task_event.action, "cancel")
        self.assertEqual(d2.task_event.triggered_by, "localization_health")

    def test_3_and_4_concurrent_epoch_race_deadline_and_unconfirmed_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_race"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            mb.mkdir(parents=True, exist_ok=True)
            # Concurrent publisher already took seq=99, epoch=5!
            (mb / "observation.json").write_text(
                json.dumps(
                    {
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 99, "current_epoch": 5, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            adapter = DynaNavAdapter(
                run_dir,
                pose_source="livo_post_vio",
                localization_health_provider=lambda _obs: LocalizationHealth(status="degraded_vio"),
                poll_interval_s=0.005,
                step_timeout_s=0.3,
            )
            self.addCleanup(adapter.close)

            res_race = adapter.wait_for_action_with_arbiter(
                {"seq": 1, "action": "goto", "goal_xyz_m": [3.0, 0.0, 0.0], "run_id": adapter.run_id}
            )
            self.assertEqual(res_race["status"], "superseded_by_concurrent_action")
            self.assertFalse(res_race["confirmed"])
            # Must NOT have written a cancel request into the inbox!
            inbox = mb / "waypoint-inbox"
            self.assertFalse(inbox.exists() and any(inbox.iterdir()))

        # Unconfirmed cancel (no tracker running -> timeout) MUST report confirmed=False, not cancel_accepted!
        with tempfile.TemporaryDirectory() as tmp2:
            run_dir2 = Path(tmp2) / "run_unconf"
            mb2 = waypoint_mailbox.mailbox_for(run_dir2)
            mb2.mkdir(parents=True, exist_ok=True)
            (mb2 / "observation.json").write_text(
                json.dumps(
                    {
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 1, "current_epoch": 1, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            # Overwrite _wait_control_receipt timeout by shrinking step_timeout_s & mocking short wait
            adapter2 = DynaNavAdapter(
                run_dir2,
                pose_source="livo_post_vio",
                arbiter=EventDrivenTaskArbiter(default_event_ttl_s=2.0),
                localization_health_provider=lambda _obs: LocalizationHealth(status="degraded_vio"),
                poll_interval_s=0.005,
                step_timeout_s=0.3,
            )
            self.addCleanup(adapter2.close)
            orig_wait = adapter2._wait_control_receipt
            adapter2._wait_control_receipt = lambda c, s, e, since_index=0, timeout_s=0.06: orig_wait(
                c, s, e, since_index=since_index, timeout_s=0.06
            )
            res_unconf = adapter2.wait_for_action_with_arbiter(
                {"seq": 1, "action": "goto", "goal_xyz_m": [3.0, 0.0, 0.0], "run_id": adapter2.run_id}
            )
            self.assertEqual(res_unconf["status"], "cancel_unconfirmed")
            self.assertFalse(res_unconf["confirmed"])
            self.assertFalse(res_unconf["success"])

            # Expired deadline_s must refuse dispatch without touching mailbox
            ttl_val, expired = adapter2._ttl_from_deadline(time.monotonic() - 0.1, 30.0)
            self.assertTrue(expired)
            self.assertEqual(ttl_val, 0.0)
            ttl_clamped, not_exp = adapter2._ttl_from_deadline(time.monotonic() + 3.5, 30.0)
            self.assertFalse(not_exp)
            self.assertGreaterEqual(ttl_clamped, 1.0)
            self.assertLessEqual(ttl_clamped, 4.0)

    def test_5_internal_yaw_relocalization_resumes_original_goto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_relo"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            sim_state = {
                "sim_s": 10.0,
                "pos": [0.0, 0.0, 0.0],
                "need_loop": False,
                "ticks": 0,
                "yaw_done": False,
            }

            def _tick_hook() -> None:
                sim_state["ticks"] += 1
                sim_state["sim_s"] += 0.02
                now_w = time.perf_counter()
                # When yaw action is active, simulate SCAN reply & finish yaw after 0.5 s dwell
                if tracker._action is not None and tracker._action["kind"] == "yaw":
                    q_path = mb / "planner_yaw_query.json"
                    if q_path.is_file():
                        q = json.loads(q_path.read_text(encoding="utf-8"))
                        cur_ns = round(sim_state["sim_s"] * 1e9)
                        (mb / "planner_yaw_space.json").write_text(
                            json.dumps(
                                {
                                    "version": 1,
                                    "run_id": q["run_id"],
                                    "seq": q["seq"],
                                    "query_id": q["query_id"],
                                    "target_yaw_rad": q["target_yaw_rad"],
                                    "status": "clear",
                                    "occupancy": 0,
                                    "body_stamp_ns": cur_ns,
                                    "received_wall_s": now_w,
                                    "source": {
                                        "body_stamp_ns": cur_ns,
                                        "body_frame_id": q["frame_id"],
                                        "body_child_frame_id": q["child_frame_id"],
                                    },
                                }
                            ),
                            encoding="utf-8",
                        )
                    sim_state["need_loop"] = False
                    target_y = tracker._action.get("target_yaw_rad") or math.pi
                    quat = [math.cos(target_y / 2.0), 0.0, 0.0, math.sin(target_y / 2.0)]
                    sim_state["yaw_done"] = True
                else:
                    quat = [1.0, 0.0, 0.0, 0.0]
                    if tracker.active_waypoint is not None:
                        if not sim_state["yaw_done"]:
                            sim_state["need_loop"] = True
                        else:
                            sim_state["pos"] = [0.45, 0.0, 0.0]
                tracker.tick(
                    current_sim_s=sim_state["sim_s"],
                    odom_stamp_s=sim_state["sim_s"],
                    position=sim_state["pos"],
                    quat_wxyz=quat,
                    estimated_velocity=None,
                    measured_yaw_rate=0.0,
                    ready=True,
                    now_wall=now_w,
                    arrival_wall=now_w,
                    frame_id="camera_init",
                    child_frame_id="body",
                    pose_source="livo_post_vio",
                    imu_source_stamp_s=sim_state["sim_s"],
                    imu_arrival_wall_s=now_w,
                    imu_frame="body",
                    imu_valid=True,
                )

            def _health(_obs):
                if sim_state["need_loop"]:
                    return LocalizationHealth(
                        status="needs_active_loop",
                        needs_active_loop=True,
                        travel_since_last_loop_m=25.0,
                    )
                return LocalizationHealth(status="healthy")

            adapter = DynaNavAdapter(
                run_dir,
                pose_source="livo_post_vio",
                localization_health_provider=_health,
                tick_hook=_tick_hook,
                poll_interval_s=0.005,
                step_timeout_s=5.0,
            )
            self.addCleanup(adapter.close)
            _tick_hook()

            p = adapter.submit_goto([0.5, 0.0, 0.0])
            res = adapter.wait_for_action_with_arbiter(p, target_label="chair")
            self.assertTrue(res["success"])
            self.assertEqual(res["event"], "waypoint_reached")
            self.assertTrue(any(ev["action"] == "yaw" for ev in res["arbiter_events"]))
            self.assertGreater(res["seq"], p["seq"])

    def test_6_frame_mismatch_and_corridor_clearance_guard(self) -> None:
        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            frame_id="map",
            robot_xyz_m=(0.0, 0.0, 0.0),
            goal_xyz_m=(5.0, 0.0, 0.0),
            available_candidates=(
                {"id": "F_behind", "xy": [4.0, 0.0], "z": 0.0},
                {"id": "F_side", "xy": [0.0, 3.0], "z": 0.0},
            ),
        )
        # 1) Mismatched sensor/camera_init frame without min_distance_m must NOT subtract against map robot_xyz_m=(0,0,0)
        occ_sensor = DynamicOccupancy(
            track_id="trk_sensor",
            frame_id="sensor",
            position_xyz_m=(0.5, 0.0, 0.0),
            min_distance_m=None,
            blocking_corridor=False,
            occupancy="occupied",
        )
        occ_cam = DynamicOccupancy(
            track_id="trk_cam",
            frame_id="camera_init",
            position_xyz_m=(0.0, 0.0, 0.0),
            min_distance_m=None,
            blocking_corridor=False,
            occupancy="occupied",
        )
        self.assertEqual(
            arbiter.evaluate(seg, dynamic_occupancies=[occ_sensor, occ_cam], now_s=10.0).task_event.action,
            "continue",
        )

        # 2) Same map frame obstacle at (2, 0) blocks corridor to F_behind (4, 0) -> must pick F_side (0, 3)!
        occ_map = DynamicOccupancy(
            track_id="trk_map",
            frame_id="map",
            position_xyz_m=(2.0, 0.0, 0.0),
            min_distance_m=2.0,
            blocking_corridor=True,
            occupancy="occupied",
        )
        d_pre = arbiter.evaluate(seg, dynamic_occupancies=[occ_map], now_s=11.0)
        self.assertEqual(d_pre.task_event.action, "preempt")
        self.assertEqual(d_pre.task_event.target_id, "F_side")

        # 3) Body-frame obstacle with blocking_corridor=True cannot verify map-frame alternate -> safe cancel!
        occ_body = DynamicOccupancy(
            track_id="trk_body",
            frame_id="body",
            position_xyz_m=(0.8, 0.0, 0.0),
            min_distance_m=0.8,
            blocking_corridor=True,
            occupancy="occupied",
        )
        d_can = arbiter.evaluate(seg, dynamic_occupancies=[occ_body], now_s=12.0)
        self.assertEqual(d_can.task_event.action, "cancel")

    def test_7_forbidden_pose_source_case_whitespace_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (" ground_truth ", "Ground_Truth", " NATIVE_TRUTH\t"):
                with self.assertRaises(ValueError):
                    DynaNavAdapter(tmp, pose_source=bad)
            adapter = DynaNavAdapter(tmp, pose_source=" livo_post_vio ")
            self.addCleanup(adapter.close)
            mb = waypoint_mailbox.mailbox_for(tmp)
            mb.mkdir(parents=True, exist_ok=True)
            (mb / "observation.json").write_text(
                json.dumps({"pose": {"source": " Native_Truth ", "position_xyz_m": [0, 0, 0]}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                adapter.read_observation()

    def test_8_stale_rgb_capture_time_and_future_occupancy_rejected(self) -> None:
        # Future DynamicOccupancy rejected
        future_occ = DynamicOccupancy(
            track_id="future",
            state_time_s=200.0,
            last_measured_time_s=200.0,
            occupancy="occupied",
        )
        self.assertFalse(future_occ.is_fresh(10.0))

        # Stale sim_frame RGB (10 s old in index.jsonl vs obs sim_s) rejected by 1.2s max_verdict_age_s
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_stale_rgb"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            mb.mkdir(parents=True, exist_ok=True)
            frames_dir = run_dir / "interactive_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            img = frames_dir / "rgb_000001.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            (frames_dir / "index.jsonl").write_text(
                json.dumps({"frame": 1, "source_time_s": 10.0, "path": str(img)}) + "\n",
                encoding="utf-8",
            )
            (mb / "observation.json").write_text(
                json.dumps(
                    {
                        "sim_s": 20.0,
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0, 0, 0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 1, "current_epoch": 1, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            runner = AsyncDecisionRunner(
                lambda _p: SentinelVerdict(act="STOP", reason="stale_img", latency_ms=5.0),
                stale_policy="completed_watermark",
                max_verdict_age_s=1.2,
            )
            self.addCleanup(runner.shutdown)
            arb = EventDrivenTaskArbiter(fork_runner=runner, fork_cooldown_s=0.0)
            adapter = DynaNavAdapter(
                run_dir,
                pose_source="livo_post_vio",
                arbiter=arb,
                fork_runner=runner,
                poll_interval_s=0.005,
                step_timeout_s=0.15,
            )
            self.addCleanup(adapter.close)
            adapter.wait_for_action_with_arbiter(
                {"seq": 1, "action": "goto", "goal_xyz_m": [2.0, 0.0, 0.0], "run_id": adapter.run_id},
                near_junction=True,
                junction_key="j1",
            )
            self.assertGreaterEqual(runner.stats()["expired_verdicts_dropped"], 1)

    def test_9_safe_brake_suppression_aligned_to_submit_frame_seq(self) -> None:
        verdict_box: list[SentinelVerdict | None] = [None]

        class _StubRunner:
            has_pending_or_active = True

            def submit(self, payload, **kwargs):
                return True

            def poll_latest(self):
                v = verdict_box[0]
                verdict_box[0] = None
                return v

        arbiter = EventDrivenTaskArbiter(fork_runner=_StubRunner(), fork_cooldown_s=0.0)
        # 1) Submit frame_seq=1 in CRUISE; poll later when robot is in BRAKE(safe=True) -> MUST NOT suppress!
        seg_cruise = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, phase="cruise", turning_circle_safe=True,
            near_junction=True, junction_key="j_cruise",
        )
        d_sub1 = arbiter.evaluate(seg_cruise, fork_payload={"x": 1}, now_s=10.0)
        self.assertEqual(d_sub1.task_event.source_frame_seq, 1)

        verdict_box[0] = SentinelVerdict(act="STOP", reason="blocked_while_cruising", frame_seq=1, action_epoch=1)
        seg_brake = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, phase="brake", turning_circle_safe=True,
        )
        d_poll1 = arbiter.evaluate(seg_brake, now_s=10.5)
        self.assertEqual(d_poll1.task_event.action, "cancel")

        # 2) Submit frame_seq=2 in BRAKE(safe=True); poll later in CRUISE -> MUST suppress!
        seg_brake_j = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, phase="brake", turning_circle_safe=True,
            near_junction=True, junction_key="j_brake",
        )
        d_sub2 = arbiter.evaluate(seg_brake_j, fork_payload={"x": 2}, now_s=11.0)
        self.assertEqual(d_sub2.task_event.source_frame_seq, 2)

        verdict_box[0] = SentinelVerdict(act="STOP", reason="false_brake_stop", frame_seq=2, action_epoch=1)
        d_poll2 = arbiter.evaluate(seg_cruise, now_s=11.5)
        self.assertEqual(d_poll2.task_event.action, "continue")
        self.assertEqual(d_poll2.task_event.reason, "suppressed_stop_safe_brake_phase")

    def test_10_same_label_different_object_target_stale_not_cancelled(self) -> None:
        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            target_label="chair",
            goal_xyz_m=(1.0, 1.0, 0.0),
        )
        far_chair_stale = SceneDelta(
            kind="target_stale",
            observation_id="obs_far",
            pose_revision=0,
            confidence=0.95,
            evidence_status="observed_empty_at_old_pose",
            label="chair",
            goal_xyz_m=(9.0, 9.0, 0.0),
        )
        self.assertEqual(arbiter.evaluate(seg, scene_deltas=[far_chair_stale], now_s=10.0).task_event.action, "continue")

        near_chair_stale = SceneDelta(
            kind="target_stale",
            observation_id="obs_near",
            pose_revision=0,
            confidence=0.95,
            evidence_status="observed_empty_at_old_pose",
            label="chair",
            goal_xyz_m=(1.4, 1.2, 0.0),
        )
        self.assertEqual(arbiter.evaluate(seg, scene_deltas=[near_chair_stale], now_s=10.1).task_event.action, "cancel")

    def test_11_latest_submitted_honors_explicit_max_verdict_age_s(self) -> None:
        clock = _FakeClock(100.0)
        runner = AsyncDecisionRunner(
            lambda _p: SentinelVerdict(act="STOP", reason="lingering", latency_ms=5.0),
            stale_policy="latest_submitted",
            max_verdict_age_s=0.5,
            clock_fn=clock,
        )
        self.addCleanup(runner.shutdown)
        self.assertTrue(runner.submit({"frame": 1}, frame_seq=1, action_epoch=1))
        deadline = time.perf_counter() + 1.5
        while runner.calls < 1 and time.perf_counter() < deadline:
            time.sleep(0.005)
        clock.advance(0.6)
        self.assertIsNone(runner.poll_latest())
        self.assertEqual(runner.stats()["expired_verdicts_dropped"], 1)

    def test_12_rejected_submit_does_not_consume_dedup_or_cooldown(self) -> None:
        allow_submit = [False]

        class _ToggleRunner:
            has_pending_or_active = False

            def submit(self, payload, **kwargs):
                return allow_submit[0]

            def poll_latest(self):
                return None

        arbiter = EventDrivenTaskArbiter(fork_runner=_ToggleRunner(), fork_cooldown_s=5.0)
        seg = ActiveTaskSegment(
            run_id="r1", action_epoch=1, active_seq=1, near_junction=True, junction_key="j_retry"
        )
        d_rej = arbiter.evaluate(seg, fork_payload={"x": 1}, now_s=10.0)
        self.assertFalse(d_rej.should_fork)
        self.assertEqual(d_rej.task_event.reason, "fork_submit_rejected")
        self.assertEqual(arbiter.metrics()["fork_triggers"], 0)

        allow_submit[0] = True
        d_ok = arbiter.evaluate(seg, fork_payload={"x": 2}, now_s=10.1)
        self.assertTrue(d_ok.should_fork)
        self.assertEqual(d_ok.task_event.action, "fork_query")
        self.assertEqual(arbiter.metrics()["fork_triggers"], 1)


class TestAstraRound2Fixes6Items(unittest.TestCase):
    def test_1_and_2_timeout_and_toctou_takeover_never_cancel_or_crash(self) -> None:
        # 1) During continue/timeout, concurrent publisher takes over active_seq -> must NOT cancel!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_to"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            mb.mkdir(parents=True, exist_ok=True)
            (mb / "observation.json").write_text(
                json.dumps(
                    {
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0, 0, 0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 1, "current_epoch": 1, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            ticks = [0]

            def _takeover_on_tick() -> None:
                ticks[0] += 1
                if ticks[0] == 2:
                    (mb / "observation.json").write_text(
                        json.dumps(
                            {
                                "pose": {"source": "livo_post_vio", "position_xyz_m": [0, 0, 0], "yaw_rad": 0.0},
                                "waypoints": {"active_seq": 99, "current_epoch": 5, "phase": "cruise"},
                            }
                        ),
                        encoding="utf-8",
                    )

            adapter = DynaNavAdapter(
                run_dir,
                pose_source="livo_post_vio",
                tick_hook=_takeover_on_tick,
                poll_interval_s=0.005,
                step_timeout_s=0.3,
            )
            self.addCleanup(adapter.close)
            res = adapter.wait_for_action_with_arbiter(
                {"seq": 1, "action": "goto", "goal_xyz_m": [3.0, 0.0, 0.0], "action_epoch": 1, "run_id": adapter.run_id}
            )
            self.assertEqual(res["status"], "superseded_by_concurrent_action")
            self.assertFalse(res["confirmed"])
            inbox = mb / "waypoint-inbox"
            self.assertFalse(inbox.exists() and any(inbox.iterdir()))

        # 2) TOCTOU race between obs_dispatch check and submit_* when another publisher jumps epoch:
        #    must return superseded_by_concurrent_action instead of raising ValueError!
        with tempfile.TemporaryDirectory() as tmp2:
            run_dir2 = Path(tmp2) / "run_toctou"
            mb2 = waypoint_mailbox.mailbox_for(run_dir2)
            mb2.mkdir(parents=True, exist_ok=True)
            (mb2 / "observation.json").write_text(
                json.dumps(
                    {
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0, 0, 0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 1, "current_epoch": 1, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            adapter2 = DynaNavAdapter(
                run_dir2,
                pose_source="livo_post_vio",
                localization_health_provider=lambda _obs: LocalizationHealth(status="degraded_vio"),
                poll_interval_s=0.005,
                step_timeout_s=0.3,
            )
            self.addCleanup(adapter2.close)
            orig_submit_cancel = adapter2.submit_cancel

            def _raced_submit_cancel(**kwargs):
                adapter2._action_epoch = 10
                return orig_submit_cancel(**kwargs)

            adapter2.submit_cancel = _raced_submit_cancel  # type: ignore[method-assign]
            res_race = adapter2.wait_for_action_with_arbiter(
                {"seq": 1, "action": "goto", "goal_xyz_m": [3.0, 0.0, 0.0], "action_epoch": 1, "run_id": adapter2.run_id}
            )
            self.assertEqual(res_race["status"], "superseded_by_concurrent_action")
            self.assertFalse(res_race["confirmed"])

    def test_3_future_rgb_frame_and_future_capture_time_rejected(self) -> None:
        clock = _FakeClock(100.0)
        runner = AsyncDecisionRunner(
            lambda _p: SentinelVerdict(act="STOP", reason="future_leak", latency_ms=5.0),
            stale_policy="completed_watermark",
            max_verdict_age_s=1.2,
            clock_fn=clock,
        )
        self.addCleanup(runner.shutdown)
        self.assertFalse(runner.submit({"frame": 1}, frame_seq=1, action_epoch=1, capture_time_s=105.0))
        self.assertEqual(runner.stats()["future_verdicts_dropped"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "interactive_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            img = frames_dir / "rgb_000001.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfuture")
            (frames_dir / "index.jsonl").write_text(
                json.dumps({"frame": 1, "source_time_s": 50.0, "path": str(img)}) + "\n",
                encoding="utf-8",
            )
            sim_frame = {"latest": str(img), "index": str(frames_dir / "index.jsonl")}
            cap = DynaNavAdapter._resolve_sim_frame_capture_time_s(sim_frame, {"sim_s": 20.0})
            self.assertIsNotNone(cap)
            self.assertGreater(cap, time.monotonic() + 20.0)
            # Explicit future captured_monotonic_s is preserved and rejected by AsyncDecisionRunner
            self.assertFalse(
                runner.submit({"frame": 2}, frame_seq=2, action_epoch=1, capture_time_s=clock() + 10.0)
            )

    def test_4_and_6_relocalize_resume_preserves_reverse_and_handles_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_rev"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            mb.mkdir(parents=True, exist_ok=True)
            (mb / "observation.json").write_text(
                json.dumps(
                    {
                        "pose": {"source": "livo_post_vio", "position_xyz_m": [0, 0, 0], "yaw_rad": 0.0},
                        "waypoints": {"active_seq": 1, "current_epoch": 1, "phase": "cruise"},
                    }
                ),
                encoding="utf-8",
            )
            adapter = DynaNavAdapter(run_dir, pose_source="livo_post_vio", poll_interval_s=0.005, step_timeout_s=1.0)
            self.addCleanup(adapter.close)

            # Seed seq=1 reverse=True goto -> seq=2 yaw_accepted + yaw_complete -> check resumed goto has reverse=True!
            submitted_gotos: list[dict] = []
            orig_submit_goto = adapter.submit_goto

            def _capture_goto(goal_xyz, **kwargs):
                res_p = orig_submit_goto(goal_xyz, **kwargs)
                submitted_gotos.append(res_p)
                return res_p

            adapter.submit_goto = _capture_goto  # type: ignore[method-assign]
            p1 = adapter.submit_goto([1.0, 0.0, 0.0], reverse=True)
            self.assertTrue(p1["reverse"])

            # Fake arbiter triggering yaw once, then healthy, and writing receipts
            health_calls = [0]

            def _health(_obs):
                health_calls[0] += 1
                if health_calls[0] == 1:
                    return LocalizationHealth(status="needs_active_loop", needs_active_loop=True)
                return LocalizationHealth(status="healthy")

            adapter.localization_health_provider = _health
            step_cnt = [0]

            def _tick() -> None:
                step_cnt[0] += 1
                if step_cnt[0] == 2:
                    # Accept seq=2 yaw AND complete seq=2 yaw
                    with (mb / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"run_id": adapter.run_id, "seq": 2, "event": "yaw_accepted"}) + "\n")
                        fh.write(json.dumps({"run_id": adapter.run_id, "seq": 2, "event": "yaw_complete"}) + "\n")
                elif len(submitted_gotos) >= 2:
                    # On resumed goto (seq=3), emit terminal to test Item 6 (recoverable=False, status='terminal')!
                    with (mb / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"run_id": adapter.run_id, "event": "terminal", "reason": "estop"}) + "\n")

            adapter.tick_hook = _tick
            res = adapter.wait_for_action_with_arbiter(p1, target_label="chair")
            self.assertGreaterEqual(len(submitted_gotos), 2)
            self.assertTrue(submitted_gotos[-1]["reverse"])
            self.assertEqual(res["status"], "terminal")
            self.assertFalse(res["recoverable"])
            self.assertFalse(res["confirmed"])

    def test_5_wait_control_receipt_filters_by_run_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_alpha"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            mb.mkdir(parents=True, exist_ok=True)
            adapter = DynaNavAdapter(run_dir, pose_source="livo_post_vio", run_id="run_alpha", poll_interval_s=0.005)
            self.addCleanup(adapter.close)

            # Write foreign run_id terminal & matching seq cancel_accepted BEFORE valid run_alpha cancel_accepted
            with (mb / "receipts.jsonl").open("w", encoding="utf-8") as fh:
                fh.write(json.dumps({"run_id": "run_beta", "event": "terminal", "reason": "other_run"}) + "\n")
                fh.write(json.dumps({"run_id": "run_beta", "seq": 7, "event": "cancel_accepted"}) + "\n")
                fh.write(json.dumps({"run_id": "run_alpha", "seq": 7, "event": "waypoint_rejected"}) + "\n")

            cursor = waypoint_mailbox.ReceiptCursor(mb)
            row = adapter._wait_control_receipt(cursor, 7, {"cancel_accepted"}, since_index=0, timeout_s=0.1)
            self.assertIsNotNone(row)
            self.assertEqual(row["run_id"], "run_alpha")
            self.assertEqual(row["event"], "waypoint_rejected")


class TestAstraRound3Fixes3Items(unittest.TestCase):
    def test_1_cross_publisher_post_check_race_rejected_at_consumer_for_timeout_and_resume(self) -> None:
        # 1A) Timeout cancel raced by Publisher B advancing epoch between obs_timeout and submit_cancel
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_r3_timeout"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            sim_s = [10.0]

            def _tick() -> None:
                sim_s[0] += 0.05
                now_w = time.perf_counter()
                tracker.tick(
                    current_sim_s=sim_s[0],
                    odom_stamp_s=sim_s[0],
                    position=[0.0, 0.0, 0.0],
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

            adapter = DynaNavAdapter(
                run_dir, pose_source="livo_post_vio", tick_hook=_tick, poll_interval_s=0.005, step_timeout_s=0.08
            )
            self.addCleanup(adapter.close)
            _tick()
            p1 = adapter.submit_goto([5.0, 0.0, 0.0])
            _tick()
            self.assertEqual(tracker.active_waypoint["seq"], p1["seq"])

            # Inject Publisher B's takeover right when adapter calls submit_cancel at timeout!
            orig_submit_cancel = adapter.submit_cancel
            raced = [False]

            def _raced_timeout_cancel(**kwargs):
                if not raced[0]:
                    raced[0] = True
                    # Publisher B submits epoch=2 preempt=True and tracker consumes it BEFORE adapter's cancel lands!
                    waypoint_mailbox.submit(
                        mb,
                        action="goto",
                        goal=[0.0, 4.0, 0.0],
                        pose_source="livo_post_vio",
                        extra={"preempt": True, "action_epoch": 2},
                    )
                    _tick()
                return orig_submit_cancel(**kwargs)

            adapter.submit_cancel = _raced_timeout_cancel  # type: ignore[method-assign]
            res = adapter.wait_for_action_with_arbiter(p1)
            self.assertEqual(res["status"], "superseded_by_concurrent_action")
            self.assertFalse(res["confirmed"])
            # Publisher B's waypoint MUST still be active and untouched!
            self.assertIsNotNone(tracker.active_waypoint)
            self.assertEqual(tracker.active_waypoint["goal_xyz_m"], [0.0, 4.0, 0.0])
            self.assertEqual(tracker._action_epoch, 2)

        # 1B) Relocalize-resume goto raced by Publisher B advancing epoch between obs_resume and submit_goto
        with tempfile.TemporaryDirectory() as tmp2:
            run_dir2 = Path(tmp2) / "run_r3_resume"
            mb2 = waypoint_mailbox.mailbox_for(run_dir2)
            tracker2 = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb2),
                }
            )
            sim_s2 = [10.0]

            def _tick2() -> None:
                sim_s2[0] += 0.05
                now_w = time.perf_counter()
                tracker2.tick(
                    current_sim_s=sim_s2[0],
                    odom_stamp_s=sim_s2[0],
                    position=[0.0, 0.0, 0.0],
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

            adapter2 = DynaNavAdapter(
                run_dir2,
                pose_source="livo_post_vio",
                localization_health_provider=lambda _o: (
                    LocalizationHealth(status="needs_active_loop", needs_active_loop=True)
                    if tracker2.active_waypoint is not None
                    else LocalizationHealth(status="healthy")
                ),
                tick_hook=_tick2,
                poll_interval_s=0.005,
                step_timeout_s=1.0,
            )
            self.addCleanup(adapter2.close)
            _tick2()
            p_init = adapter2.submit_goto([5.0, 0.0, 0.0])
            _tick2()

            orig_submit_goto2 = adapter2.submit_goto
            injected_yaw_done = [False]
            raced_resume = [False]

            def _raced_resume_goto(goal_xyz, **kwargs):
                if not raced_resume[0]:
                    raced_resume[0] = True
                    # Publisher B takes over with epoch=3 BEFORE resumed goto is submitted!
                    waypoint_mailbox.submit(
                        mb2,
                        action="goto",
                        goal=[0.0, 6.0, 0.0],
                        pose_source="livo_post_vio",
                        extra={"preempt": True, "action_epoch": 3},
                    )
                    _tick2()
                return orig_submit_goto2(goal_xyz, **kwargs)

            def _tick_with_yaw_complete() -> None:
                _tick2()
                if tracker2._action is not None and tracker2._action["kind"] == "yaw" and not injected_yaw_done[0]:
                    injected_yaw_done[0] = True
                    # Close yaw cleanly on tracker2 & emit yaw_complete receipt
                    y_seq = tracker2._action["seq"]
                    tracker2._action = None
                    tracker2._receipt("yaw_complete", seq=y_seq, action="yaw", action_epoch=tracker2._action_epoch)
                    adapter2.submit_goto = _raced_resume_goto  # type: ignore[method-assign]

            adapter2.tick_hook = _tick_with_yaw_complete
            res2 = adapter2.wait_for_action_with_arbiter(p_init)
            self.assertEqual(res2["status"], "superseded_by_concurrent_action")
            self.assertFalse(res2["confirmed"])
            self.assertIsNotNone(tracker2.active_waypoint)
            self.assertEqual(tracker2.active_waypoint["goal_xyz_m"], [0.0, 6.0, 0.0])
            self.assertEqual(tracker2._action_epoch, 3)

    def test_2_lagged_obs_seq_below_monitored_still_cancels_at_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_lagged"
            mb = waypoint_mailbox.mailbox_for(run_dir)
            tracker = NativeWaypointTracker(
                {
                    "slam_pose_source": "livo_post_vio",
                    "speed_mps": 0.6,
                    "motion_end_s": 200.0,
                    "interactive_mailbox": str(mb),
                }
            )
            now_w = time.perf_counter()
            tracker.tick(
                10.0, 10.0, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], None, 0.0, True,
                now_w, now_w, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"
            )
            # Submit seq=1, then overwrite observation.json with lagged active_seq=1 while monitoring seq=2!
            p1 = waypoint_mailbox.submit(mb, action="goto", goal=[3.0, 0.0, 0.0], pose_source="livo_post_vio", extra={"action_epoch": 1})
            now_w = time.perf_counter()
            tracker.tick(
                10.05, 10.05, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], None, 0.0, True,
                now_w, now_w, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"
            )
            adapter = DynaNavAdapter(run_dir, pose_source="livo_post_vio", poll_interval_s=0.005, step_timeout_s=0.05)
            self.addCleanup(adapter.close)
            p2 = adapter.submit_goto([4.0, 0.0, 0.0])  # seq=2, action_epoch=2 (not yet ticked -> obs still shows active_seq=1 < 2!)
            adapter.tick_hook = None
            res = adapter.wait_for_action_with_arbiter(p2)
            # Wait for tracker to consume both p2 and timeout cancel!
            now_w = time.perf_counter()
            tracker.tick(
                10.1, 10.1, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], None, 0.0, True,
                now_w, now_w, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"
            )
            self.assertEqual(res["status"], "timeout")
            self.assertIsNone(tracker.active_waypoint)
            self.assertEqual(len(tracker._pending), 0)

    def test_3_unindexed_rgb_does_not_fallback_to_mtime_when_index_expected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames_dir = Path(tmp) / "interactive_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            img1 = frames_dir / "rgb_000001.png"
            img2 = frames_dir / "rgb_000002.png"
            img1.write_bytes(b"\x89PNG\r\n\x1a\n1")
            img2.write_bytes(b"\x89PNG\r\n\x1a\n2")
            # index.jsonl only contains rgb_000001.png; rgb_000002.png has NOT landed in index yet!
            idx_path = frames_dir / "index.jsonl"
            idx_path.write_text(
                json.dumps({"frame": 1, "source_time_s": 19.5, "path": str(img1)}) + "\n",
                encoding="utf-8",
            )
            sim_frame = {"latest": str(img2), "index": str(idx_path)}
            rgb_live, cap = DynaNavAdapter._resolve_sim_frame_for_fork(sim_frame, {"sim_s": 20.0})
            self.assertIsNone(rgb_live)
            self.assertIsNone(cap)

            # Once index.jsonl has matching non-future record for rgb_000002.png, rgb_live is admitted!
            with idx_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"frame": 2, "source_time_s": 19.9, "path": str(img2)}) + "\n")
            rgb_ok, cap_ok = DynaNavAdapter._resolve_sim_frame_for_fork(sim_frame, {"sim_s": 20.0})
            self.assertEqual(rgb_ok, str(img2))
            self.assertIsNotNone(cap_ok)


if __name__ == "__main__":
    unittest.main()
