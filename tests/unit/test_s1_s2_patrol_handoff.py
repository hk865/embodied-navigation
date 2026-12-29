"""S1 内环续航、沿途关键帧交接、S2 只追加会话、4D 台账折叠与沙盘重访卡单元测试。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.backend_change_curator import (
    BackendChangeCurator,
    execute_memory_recall_helper,
)
from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import (
    OpenCodeTaskPlanner,
    TaskDecision,
)
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    EgoDynamicOverlay,
    LiveDynamicClusterTracker,
    StaticFloorGrid,
    compute_action_feasibility,
    load_static_grid_for_floor,
    sanitize_static_grid_with_live_points,
    summarize_tracks_body,
)
from embodied_navigation.agent.adapters.living_patrol_exam import (
    build_memory_summary,
)
from embodied_navigation.agent.adapters.patrol_action_lifecycle import (
    execute_preemption_helper,
    poll_and_preempt_helper,
)
from embodied_navigation.agent.adapters.patrol_recovery import (
    execute_patrol_self_recovery,
    filter_exploration_candidates_helper,
    run_maneuver_pulse_helper,
    run_panoramic_scan_helper,
    run_stuck_recovery_helper,
)
from embodied_navigation.agent.adapters.s1_patrol_handoff import (
    S1SubgoalKeyframeBuffer,
    arbitrate_s1_verdict_for_inner_loop,
    build_sandtable_and_revisit_cards,
    estimate_target_event_xyz,
    extract_sanitized_step_candidates_helper,
    handle_s1_verdict_side_effects,
    handle_urgent_wakeup_helper,
    ingest_s2_signage_observations,
    is_navigation_chatter_anomaly,
    maybe_resume_goto_after_preempt,
    record_s1_event_to_ledger_and_curator,
    record_s1_signal_helper,
    should_trigger_urgent_s1_wakeup,
)
from embodied_navigation.agent.adapters.street_patrol_config import (
    freeze_street_patrol_config,
    load_street_patrol_config,
)
from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.agent.runtime.append_only_slow_session import AppendOnlySlowBrainSession
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    MemoryAnchorRecord,
)
from embodied_navigation.planning.exploration import waypoint_mailbox


def _make_open_grid(*, half_cells: int = 30, res: float = 0.10, level_z_m: float = 0.0) -> StaticFloorGrid:
    """构造以原点为中心的均匀空地占据栅格。"""
    xs, ys = np.meshgrid(
        np.arange(-half_cells, half_cells + 1, dtype=np.int32),
        np.arange(-half_cells, half_cells + 1, dtype=np.int32),
    )
    return StaticFloorGrid(
        ix=xs.ravel(),
        iy=ys.ravel(),
        code=np.zeros(xs.size, dtype=np.int32),
        resolution_m=res,
        level_z_m=level_z_m,
    )


def _init_mailbox(run_dir: Path, *, sim_s: float = 10.0, xyz=(0.0, 0.0, 0.0), yaw_rad: float = 0.0) -> tuple[Path, str]:
    """初始化包含新鲜位姿与仿真时间戳的桩邮箱。"""
    mailbox = waypoint_mailbox.mailbox_for(run_dir / "capture")
    mailbox.mkdir(parents=True, exist_ok=True)
    run_id = waypoint_mailbox.run_id_for(mailbox)
    (mailbox / "observation.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "sim_s": sim_s,
                "poses": {"backend_corrected": {"position_xyz_m": list(xyz), "yaw_rad": yaw_rad}},
            }
        ),
        encoding="utf-8",
    )
    return mailbox, run_id


class _StubPlanner:
    """最小确定性慢脑桩。"""

    def __init__(self, decisions: list[TaskDecision] | None = None) -> None:
        self.allowed_image_roots = None
        self.system_prompt = "STUB_SYS"
        self.decisions = list(decisions or [TaskDecision(action="stop_claim", reason="done")])
        self.calls: list[dict] = []

    def decide(self, **kwargs) -> TaskDecision:
        self.calls.append(kwargs)
        if self.decisions:
            return self.decisions.pop(0)
        return TaskDecision(action="stop_claim", reason="done")


class _SequencePoller:
    """按队列顺序返回指定快选裁决的离线桩。"""

    def __init__(self, items: list[FastSelectorVerdict]) -> None:
        self._items = list(items)
        self._last_epoch = 1

    def submit(self, _payload, *, action_epoch=0, frame_seq=0) -> bool:
        del frame_seq
        self._last_epoch = int(action_epoch)
        return True

    def poll_latest(self) -> FastSelectorVerdict | None:
        if not self._items:
            return None
        raw = self._items.pop(0)
        return FastSelectorVerdict(
            playbook_id=raw.playbook_id,
            risk=raw.risk,
            target_id=raw.target_id,
            reason_code=raw.reason_code,
            action_epoch=self._last_epoch,
            state_epoch=raw.state_epoch,
            frame_seq=raw.frame_seq,
            capture_time_s=time.monotonic(),
            latency_ms=raw.latency_ms,
            escalate=raw.escalate,
            pace=raw.pace,
            direction_act=raw.direction_act,
            signal=raw.signal,
            signal_note=raw.signal_note,
        )

    def metrics(self) -> dict:
        return {}

    def shutdown(self) -> None:
        return None


class S1S2PatrolHandoffTests(unittest.TestCase):
    """覆盖 S1 内环续航、沿途关键帧、S2 只追加会话、4D 台账折叠与沙盘重访卡。"""

    def test_s1_arbitration_suppresses_static_hold_and_bypasses_stationary_blocker(self) -> None:
        open_grid = _make_open_grid()
        feas_open = compute_action_feasibility(open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True)
        hold_v = FastSelectorVerdict(
            playbook_id="HOLD_WAIT", risk=2, direction_act="HOLD", pace="cautious", reason_code="rear_wall_0.6m", frame_seq=1
        )
        # 1) 无逼近动态目标且前向空旷 -> 抑制误报静态墙 HOLD
        v_cont, tag_cont = arbitrate_s1_verdict_for_inner_loop(
            hold_v, active_goto=True, dynamic_tracks_body=[], action_feasibility=feas_open
        )
        self.assertEqual(tag_cont, "suppressed_false_static_hold")
        self.assertEqual(v_cont.direction_act, "CONT")
        self.assertEqual(v_cont.risk, 0)

        # 2) 动态逼近冲突（closing=True, ttc<=3.0）-> 保留短暂 HOLD
        v_close, tag_close = arbitrate_s1_verdict_for_inner_loop(
            hold_v,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T1", "dist_m": 2.0, "bearing_deg": 5.0, "rel_speed_mps": 1.0, "closing": True, "ttc_s": 1.5}],
            action_feasibility=feas_open,
        )
        self.assertEqual(tag_close, "closing_conflict_hold")
        self.assertEqual(v_close.direction_act, "HOLD")

        # 3) 前方左侧静止行人阻挡 -> 改写为右侧斜前绕行短跳
        v_byp, tag_byp = arbitrate_s1_verdict_for_inner_loop(
            hold_v,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T2", "dist_m": 1.5, "bearing_deg": 10.0, "rel_speed_mps": 0.02, "closing": False, "ttc_s": None}],
            action_feasibility=feas_open,
        )
        self.assertEqual(tag_byp, "stationary_lateral_bypass")
        self.assertEqual(v_byp.direction_act, "DIAG_RIGHT")
        self.assertEqual(v_byp.playbook_id, "YIELD_RIGHT")

    def test_s1_inner_loop_resumes_goto_and_keeps_prefix_b_pinned_then_wakes_on_anomaly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (110, 120, 130)).save(rgb_path)
            receipts_path = mailbox / "receipts.jsonl"
            stop_evt = threading.Event()
            seen_actions: list[str] = []

            def _responder() -> None:
                handled: set[int] = set()
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.005)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = str(req.get("action"))
                            seen_actions.append(act)
                            if act == "goto":
                                # 确定性挂起首个 goto (seq=1) 等待 S1 避让；续走的新 goto (seq>=3) 立即完成
                                if seq == 1:
                                    continue
                                ev = "waypoint_reached"
                            elif act == "cancel":
                                ev = "cancel_accepted"
                            elif act == "stop":
                                ev = "stop_accepted"
                            else:
                                ev = "maneuver_complete"
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.005)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            planner = _StubPlanner(
                decisions=[
                    TaskDecision(action="goto_candidate", target_id="F1", reason="go_f1"),
                    TaskDecision(action="stop_claim", reason="done"),
                ]
            )
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Patrol",
                    planner=planner,  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=True,
                    enable_fast_preemption=True,
                    preemption_cooldown_s=0.0,
                    step_timeout_s=8.0,
                    fast_action_schema="direction12",
                    snapshot_fn=lambda _tag: {
                        "products": {
                            "rgb": str(rgb_path),
                            "height_charts": [{"z_center_m": 0.0, "candidates": [{"id": "F1", "xy": [4.0, 0.0], "z": 0.0}]}],
                        }
                    },
                )
                runner._latest_dynamic_tracks_body = [
                    {"track_id": "T1", "center_xyz": [1.8, 0.0, 0.0], "dist_m": 1.8, "bearing_deg": 0.0, "rel_speed_mps": 0.8, "closing": True, "ttc_s": 1.5}
                ]
                runner._fast_runner = _SequencePoller(  # type: ignore[assignment]
                    [
                        FastSelectorVerdict(
                            playbook_id="HOLD_WAIT",
                            risk=2,
                            direction_act="HOLD",
                            pace="cautious",
                            reason_code="ped_closing",
                            frame_seq=1,
                        )
                    ]
                )
                # 提前冻结一个 S2 锚点以验证内环续走不覆写 _s2_subgoal_epoch
                report = runner.run(max_steps=2)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertIn("cancel", seen_actions)
            self.assertIn("stop", seen_actions)
            self.assertGreaterEqual(seen_actions.count("goto"), 1)
            self.assertEqual(report["terminal_status"], "stop_claim")
            self.assertEqual(report["accepted_goals"], 1)
            self.assertEqual(report["reached_goals"], 1)
            self.assertEqual(report["s1_inner_loop_resumes"], 1)
            # 验证 S2 子目标锚点仅创建一次且未被内环续走覆盖
            anchors = sorted((run_dir / "phase5_frames").glob("anchor_ep_*.jpg"))
            self.assertEqual(len(anchors), 1)

    def test_narrow_gap_scan_sidesteps_before_yaw(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))
            receipts_path = mailbox / "receipts.jsonl"
            stop_evt = threading.Event()
            seen_actions: list[str] = []

            def _responder() -> None:
                handled: set[int] = set()
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.01)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = str(req.get("action"))
                            seen_actions.append(act)
                            ev = {"goto": "waypoint_reached", "yaw": "yaw_complete"}.get(act, "maneuver_complete")
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.01)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Patrol",
                    planner=_StubPlanner(),  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=False,
                )
                runner._last_turning_circle_safe = False
                runner._latest_sector_clearance = {"front": 0.45, "left": 2.0, "right": 2.0, "back": 1.0}
                runner._latest_action_feasibility = {
                    "DIAG_LEFT": {"status": "observed_free", "safe_step_m": 0.8},
                }
                ok = run_panoramic_scan_helper(runner, run_id, steps=1, step_deg=45.0)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(ok, 1)
            self.assertEqual(seen_actions, ["goto", "yaw"])

    def test_s1_keyframe_buffer_and_s2_signage_ingestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            frames_dir = run_dir / "phase5_frames"
            rgb_path = run_dir / "live.jpg"
            Image.new("RGB", (320, 180), (80, 120, 160)).save(rgb_path)
            buf = S1SubgoalKeyframeBuffer(frames_dir, max_keyframes=4, baseline_dist_m=3.2)
            buf.reset(step_index=1, start_xyz=(0.0, 0.0, 0.0), start_yaw_rad=0.0, start_sim_s=10.0)

            # 第 1 帧：基线未达阈值，不采样
            v_cont = FastSelectorVerdict(playbook_id="CONT", risk=0, direction_act="CONT", frame_seq=1)
            self.assertIsNone(
                buf.maybe_sample(rgb_path=rgb_path, verdict=v_cont, robot_xyz=(0.5, 0.0, 0.0), yaw_rad=0.0, sim_time_s=10.5)
            )
            # 第 2 帧：非 CONT 动作变化触发采样
            v_byp = FastSelectorVerdict(playbook_id="YIELD_LEFT", risk=2, direction_act="DIAG_LEFT", reason_code="static_person", frame_seq=2)
            s1 = buf.maybe_sample(rgb_path=rgb_path, verdict=v_byp, robot_xyz=(0.6, 0.0, 0.0), yaw_rad=0.0, sim_time_s=11.0)
            self.assertIsNotNone(s1)
            # 第 3 帧：同一动作在 4s/1.2m 内去重跳过
            self.assertIsNone(
                buf.maybe_sample(rgb_path=rgb_path, verdict=v_byp, robot_xyz=(0.8, 0.0, 0.0), yaw_rad=0.0, sim_time_s=12.0)
            )
            # 第 4 帧：位移 >= 3.2m 触发基线采样
            s2 = buf.maybe_sample(rgb_path=rgb_path, verdict=v_cont, robot_xyz=(4.0, 0.0, 0.0), yaw_rad=0.0, sim_time_s=14.0)
            self.assertIsNotNone(s2)

            captions, paths = buf.drain_handoff()
            self.assertEqual(len(captions), 2)
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(p.is_file() for p in paths))

            # 验证 S2 signage_texts 去重写入 AnchorIndex
            _init_mailbox(run_dir)
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=_StubPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                inline_step_ocr=False,
            )
            ocr_events: list[dict] = []
            dec = TaskDecision(
                action="goto_xyz",
                xyz=(2.0, 0.0, 0.0),
                signage_texts=("TIDELINE PHARMACY", "TIDELINE PHARMACY"),
                observed_objects=({"label": "pharmacy sign", "dist_m": 3.0, "bearing_deg": 15.0, "confidence": 0.9},),
            )
            added = ingest_s2_signage_observations(
                runner, dec, step=1, robot_xyz=(0.0, 0.0, 0.0), yaw_rad=0.0, rgb_path=rgb_path, floor_id="F1", ocr_events=ocr_events
            )
            self.assertEqual(added, 1)
            self.assertEqual(len(ocr_events), 1)
            self.assertEqual(runner.anchor_index.size, 1)

    def test_s1_events_fold_into_ledger_hint_curator_and_exam_reads_digests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _init_mailbox(run_dir)
            ledger = FourDCurationLedger()
            lock = threading.Lock()
            hints: list[tuple[str, float]] = []

            class _FakeCurator:
                def attach_runner_sinks(self, **_kw) -> None:
                    return None

                def notify_external_hint(self, reason: str, sim_s: float) -> None:
                    hints.append((reason, sim_s))

                def query_episodic_memory(self, _q: str = "", top_k: int = 5):
                    del top_k
                    return []

            curator = _FakeCurator()
            # 安全 CONT 绝不写入台账
            self.assertIsNone(
                record_s1_event_to_ledger_and_curator(
                    ledger=ledger,
                    curation_lock=lock,
                    curator=curator,
                    verdict=FastSelectorVerdict(playbook_id="CONT", risk=0, direction_act="CONT", frame_seq=1),
                    sim_time_s=10.0,
                    robot_xyz=(0.0, 0.0, 0.0),
                    yaw_rad=0.0,
                    floor_id="F1",
                )
            )
            self.assertEqual(len(ledger.events), 0)

            track = [{"track_id": "T3", "center_xyz": [2.2, 0.6, 0.2], "dist_m": 2.28, "bearing_deg": 15.2, "closing": False}]
            v_hold = FastSelectorVerdict(playbook_id="HOLD_WAIT", risk=2, direction_act="HOLD", reason_code="person_crouch_box", frame_seq=2)
            r1 = record_s1_event_to_ledger_and_curator(
                ledger=ledger, curation_lock=lock, curator=curator, verdict=v_hold,
                sim_time_s=12.0, robot_xyz=(0.0, 0.0, 0.0), yaw_rad=0.0, floor_id="F1", dynamic_tracks_body=track,
            )
            r2 = record_s1_event_to_ledger_and_curator(
                ledger=ledger, curation_lock=lock, curator=curator, verdict=v_hold,
                sim_time_s=15.0, robot_xyz=(0.2, 0.0, 0.0), yaw_rad=0.0, floor_id="F1", dynamic_tracks_body=track,
            )
            assert r1 is not None and r2 is not None
            self.assertFalse(r1["deduplicated"])
            self.assertTrue(r2["deduplicated"])
            self.assertEqual(len(ledger.events), 1)
            self.assertEqual(ledger.events[0]["repeat_count"], 2)
            self.assertEqual(ledger.events[0]["track_id"], "T3")
            # 投影目标坐标应落在 [2.2, 0.6, 0.2] 而非自车 [0, 0, 0]
            self.assertEqual(ledger.events[0]["xyz_m"], [2.2, 0.6, 0.2])
            self.assertEqual(len(hints), 1)
            self.assertIn("2.3m", hints[0][0])

            # 校验 query_memory 读取折叠台账与磁盘 episodic_digests.jsonl
            bc_dir = run_dir / "backend_curation"
            bc_dir.mkdir(parents=True, exist_ok=True)
            (bc_dir / "episodic_digests.jsonl").write_text(
                json.dumps({"win_id": 1, "change_kind": "routine_pedestrian", "summary": "worker crouching near bench", "floor_id": "F1", "event_xyz": [2.2, 0.6, 0.2]}) + "\n",
                encoding="utf-8",
            )
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=_StubPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                backend_curator=curator,
            )
            runner.curation_ledger = ledger
            recall, _imgs = execute_memory_recall_helper(runner, "T3")
            self.assertTrue(any(ev.get("track_id") == "T3" for ev in recall["episodic_events"]))
            recall_disk, _imgs2 = execute_memory_recall_helper(runner, "bench")
            self.assertTrue(any("bench" in str(ev.get("summary", "")) for ev in recall_disk["episodic_events"]))

            # 校验终局问卷记忆摘要包含 s1_keyframe_digests 与 event_xyz
            exam_mem = build_memory_summary(
                {"curation_events": ledger.query_events(), "s1_keyframe_digests": [{"kf_tag": "S1_KF1", "act": "DIAG_RIGHT"}]},
                [{"win_id": 1, "event_xyz": [2.2, 0.6, 0.2], "change_kind": "routine_pedestrian"}],
            )
            self.assertEqual(len(exam_mem["s1_keyframe_digests"]), 1)
            self.assertEqual(exam_mem["episodic_digests"][0]["event_xyz"], [2.2, 0.6, 0.2])

    def test_append_only_slow_session_wired_into_opencode_planner_and_compacts(self) -> None:
        cfg = LlmClientConfig(
            provider="deepseek_official",
            api_key="sk-test",
            timeout_s=10.0,
            supports_vision=False,
        )
        planner = OpenCodeTaskPlanner(cfg)
        session = AppendOnlySlowBrainSession(compaction_threshold_tokens=5000)
        captured_requests: list[list[dict]] = []
        usage_seq = [
            {"prompt_tokens": 1000, "completion_tokens": 60, "cache_hit_tokens": 0, "total_tokens": 1060},
            {"prompt_tokens": 1800, "completion_tokens": 60, "cache_hit_tokens": 900, "total_tokens": 1860},
            {"prompt_tokens": 6000, "completion_tokens": 60, "cache_hit_tokens": 1700, "total_tokens": 6060},
        ]

        def _fake_stream(messages: list[dict]) -> str:
            captured_requests.append(json.loads(json.dumps(messages)))
            planner.transport.last_usage = usage_seq[len(captured_requests) - 1]
            return json.dumps({"action": "scan", "reason": f"step_{len(captured_requests)}"})

        with mock.patch.object(planner, "stream_completion", side_effect=_fake_stream):
            for idx in range(1, 4):
                dec = planner.decide(
                    task_instruction="Patrol street",
                    step_index=idx,
                    robot_xyz=(float(idx), 0.0, 0.0),
                    yaw_rad=0.0,
                    candidates=[],
                    slow_session=session,
                )
                self.assertEqual(dec.action, "scan")

        # 第 2、3 轮必须严格追加于前轮消息前缀之后，字节完全一致
        self.assertEqual(captured_requests[1][: len(captured_requests[0])], captured_requests[0])
        self.assertEqual(captured_requests[2][: len(captured_requests[1])], captured_requests[1])
        st = session.stats()
        self.assertEqual(st["turn_count"], 3)
        self.assertEqual(st["total_cache_hit_tokens"], 2600)
        self.assertGreater(st["overall_cache_hit_rate_pct"], 0.0)
        self.assertEqual(st["compaction_count"], 0)

        # 第 4 轮应因上一轮 prompt_tokens=6000 >= 5000 触发一次检查点压缩
        self.assertTrue(session.maybe_compact("checkpoint after step 3"))
        self.assertEqual(session.compaction_count, 1)
        self.assertIn("[COMPACTION_CHECKPOINT #1]", session.messages[1]["content"])

    def test_sandtable_overlay_event_xyz_and_revisit_card(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            frames_dir = run_dir / "phase5_frames"
            ev_img = run_dir / "strip_001.jpg"
            Image.new("RGB", (64, 48), (120, 60, 60)).save(ev_img)

            # 验证基于点云锥体的 3D 目标坐标投影
            pts = np.array(
                [
                    [3.0, 0.1, 0.5],
                    [3.1, -0.1, 0.6],
                    [3.2, 0.0, 0.7],
                    [3.3, 0.2, 0.4],
                    [0.2, 3.0, 0.8],
                ],
                dtype=np.float64,
            )
            proj = estimate_target_event_xyz(
                (0.0, 0.0, 0.0), 0.0, roi_box_norm=(0.35, 0.35, 0.65, 0.65), measured_points_xyz=pts
            )
            self.assertIsNotNone(proj)
            assert proj is not None
            self.assertGreater(proj[0], 2.5)
            self.assertLess(abs(proj[1]), 0.5)

            ledger = FourDCurationLedger()
            ledger.record_event(
                event_type="person_fall",
                summary="Person fell near shop",
                xyz_m=(3.0, 1.0, 0.2),
                floor_id="F1",
                room_id="F1",
                evidence_ref=str(ev_img),
                severity="critical",
                sim_time_s=15.0,
            )
            _init_mailbox(run_dir)
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=_StubPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
            )
            runner.anchor_index.upsert_anchor(
                MemoryAnchorRecord(
                    anchor_id="sign_1",
                    anchor_kind="signage",
                    room_id="F1",
                    floor_id="F1",
                    label="CAFE",
                    world_center_xyz=(2.0, -1.0, 0.8),
                    world_extent_xyz=(0.4, 0.1, 0.3),
                    best_keyframe_id="kf_1",
                    ocr_text="CAFE",
                )
            )
            grid = _make_open_grid(half_cells=35, res=0.10, level_z_m=0.0)
            sandtable_path, cards, revisit_imgs = build_sandtable_and_revisit_cards(
                run_dir=run_dir,
                frames_dir=frames_dir,
                step=5,
                robot_xyz=(0.5, 0.0, 0.0),
                yaw_rad=0.0,
                sim_time_s=45.0,
                floor_id="F1",
                visited_xyz=[(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.5, 0.0)],
                ledger=ledger,
                anchor_index=runner.anchor_index,
                static_grid=grid,
            )
            self.assertIsNotNone(sandtable_path)
            self.assertTrue(Path(str(sandtable_path)).is_file())
            self.assertTrue((frames_dir / "sandtable_step_005_global.png").is_file())
            self.assertTrue(any(c["pin_id"] == "E1" and float(c["dist_now_m"]) < 8.0 for c in cards))
            self.assertEqual(revisit_imgs, [str(ev_img)])

    def test_live_floor_ray_scrubs_dynamic_ghosts_and_fills_blind_ring_preserving_walls(self) -> None:
        res = 0.12
        floor_z = -0.34
        xs, ys = np.meshgrid(np.arange(-20, 46, dtype=np.int32), np.arange(-25, 26, dtype=np.int32))
        ix_all = xs.ravel()
        iy_all = ys.ravel()
        cx_m = (ix_all + 0.5) * res
        cy_m = (iy_all + 0.5) * res
        dist_origin = np.hypot(cx_m, cy_m)

        # 构造 r=1.4m 未知盲区环、x=2.04..2.28m/y=±0.12m 的小簇行人鬼影（<=9格）、
        # x=2.64..3.12m/y=±0.24m 的大簇静态障碍（>=12格），以及 y=±2.2m 的真实路缘墙体。
        in_blind = dist_origin < 1.40
        in_ghost = (cx_m >= 2.04) & (cx_m <= 2.34) & (np.abs(cy_m) <= 0.14)
        in_wall_cluster = (cx_m >= 2.64) & (cx_m <= 3.12) & (np.abs(cy_m) <= 0.28)
        in_curb = np.abs(cy_m) >= 2.15
        code = np.zeros(ix_all.size, dtype=np.int32)
        code[in_ghost | in_wall_cluster | in_curb] = 1
        keep = ~in_blind
        grid = StaticFloorGrid(
            ix=ix_all[keep],
            iy=iy_all[keep],
            code=code[keep],
            resolution_m=res,
            level_z_m=0.0,
            floor_z_m=floor_z,
        )

        # 生成覆盖 360° 周边道路的近期纯地面点云（模拟真实 OS1 雷达盲区外圈），并在两侧路缘保留近期高程障碍回波
        fx_all, fy_all = np.meshgrid(np.linspace(-2.5, 4.5, 41), np.linspace(-1.9, 1.9, 25))
        f_dist = np.hypot(fx_all, fy_all)
        ring_mask = f_dist >= 1.5
        floor_pts = np.column_stack([fx_all[ring_mask], fy_all[ring_mask], np.full(int(np.sum(ring_mask)), floor_z + 0.01)])
        wx = np.linspace(-2.0, 5.0, 60)
        curb_pos = np.column_stack([wx, np.full(wx.size, 2.25), np.full(wx.size, floor_z + 0.45)])
        curb_neg = np.column_stack([wx, np.full(wx.size, -2.25), np.full(wx.size, floor_z + 0.45)])
        pts = np.vstack([floor_pts, curb_pos, curb_neg])
        stamps = np.full(pts.shape[0], 10_000_000_000, dtype=np.int64)

        cleaned = sanitize_static_grid_with_live_points(
            grid,
            pts,
            stamps,
            robot_xyz=(0.0, 0.0, 0.0),
        )
        assert cleaned is not None
        cmap = {(int(x), int(y)): int(c) for x, y, c in zip(cleaned.ix.tolist(), cleaned.iy.tolist(), cleaned.code.tolist())}
        # 小簇动态鬼影与近场盲区应被清为 0（空地），>=12 格静态障碍簇及真实路缘应保持 1（占据）。
        ghost_ix = int(math.floor(2.1 / res))
        ghost_iy = int(math.floor(0.0 / res))
        wall_ix = int(math.floor(2.85 / res))
        wall_iy = int(math.floor(0.0 / res))
        blind_ix = int(math.floor(0.7 / res))
        blind_iy = int(math.floor(0.0 / res))
        curb_ix = int(math.floor(2.0 / res))
        curb_iy = int(math.floor(2.25 / res))
        self.assertEqual(cmap.get((ghost_ix, ghost_iy)), 0)
        self.assertEqual(cmap.get((wall_ix, wall_iy)), 1)
        self.assertEqual(cmap.get((blind_ix, blind_iy)), 0)
        self.assertEqual(cmap.get((curb_ix, curb_iy)), 1)
        self.assertEqual(cmap.get((curb_ix, int(math.floor(-2.25 / res)))), 1)

        feas = compute_action_feasibility(cleaned, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True)
        self.assertEqual(feas["FWD"]["status"], "observed_free")
        self.assertGreaterEqual(float(feas["FWD"]["safe_step_m"]), 1.8)

    def test_live_dynamic_tracker_detects_compact_occupied_person_island_not_wall(self) -> None:
        res = 0.12
        xs, ys = np.meshgrid(np.arange(-10, 45, dtype=np.int32), np.arange(-25, 26, dtype=np.int32))
        ix_all = xs.ravel()
        iy_all = ys.ravel()
        code = np.zeros(ix_all.size, dtype=np.int32)
        # 在 (2.0, 0.0) 构造移动行人小岛，在 (3.5, 1.2) 构造静止路牌小岛，在 y=-1.6 构造 35 格长墙
        person_mask = (ix_all >= 16) & (ix_all <= 21) & (iy_all >= -1) & (iy_all <= 1)
        sign_mask = (ix_all >= 29) & (ix_all <= 30) & (iy_all >= 9) & (iy_all <= 10)
        wall_mask = (ix_all >= 0) & (ix_all <= 34) & (iy_all == -13)
        code[person_mask | sign_mask | wall_mask] = 1
        grid = StaticFloorGrid(
            ix=ix_all,
            iy=iy_all,
            code=code,
            resolution_m=res,
            level_z_m=0.0,
            floor_z_m=-0.34,
        )
        person_pts = np.array(
            [
                [2.05, 0.02, 0.4],
                [2.10, -0.05, 0.7],
                [2.00, 0.08, 1.0],
                [2.08, 0.04, 1.2],
            ],
            dtype=np.float64,
        )
        sign_pts = np.array(
            [
                [3.52, 1.16, 0.4],
                [3.56, 1.20, 0.7],
                [3.50, 1.22, 1.0],
                [3.58, 1.18, 1.2],
            ],
            dtype=np.float64,
        )
        wall_pts = np.array(
            [
                [1.80, -1.52, 0.5],
                [1.90, -1.52, 0.7],
                [2.00, -1.52, 0.9],
                [2.10, -1.52, 1.1],
            ],
            dtype=np.float64,
        )
        tracker = LiveDynamicClusterTracker(min_points=4)
        # 首帧全部静止于 code==1 上 -> 不发射虚假动态覆盖层
        ov1 = tracker.update(np.vstack([person_pts, sign_pts, wall_pts]), grid, robot_xyz=(0.0, 0.0, 0.0), stamp_s=1.0)
        self.assertEqual(len(ov1), 0)
        # 第二帧行人移动 +0.30m，路牌与墙体保持静止 -> 仅输出移动行人轨迹
        moved_person = person_pts + np.array([0.30, 0.0, 0.0])
        ov2 = tracker.update(np.vstack([moved_person, sign_pts, wall_pts]), grid, robot_xyz=(0.0, 0.0, 0.0), stamp_s=1.5)
        self.assertEqual(len(ov2), 1)
        self.assertAlmostEqual(ov2[0].xyz_m[0], 2.36, delta=0.15)
        self.assertAlmostEqual(ov2[0].xyz_m[1], 0.02, delta=0.15)
        self.assertGreater(ov2[0].vel_xyz_mps[0], 0.15)

    def test_s1_arbitration_suppresses_static_wall_detour_but_allows_human_detour(self) -> None:
        open_grid = _make_open_grid()
        feas_open = compute_action_feasibility(open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True)
        # 1) 无动态轨且无人员语义的纯静态路牌绕行 -> 抑制为 CONT，避免打断 PCT+SCAN
        v_static = FastSelectorVerdict(
            playbook_id="YIELD_LEFT",
            risk=2,
            direction_act="DIAG_LEFT",
            pace="cautious",
            reason_code="FWD blocked by static sign; DIAG_LEFT free 4.5m",
            frame_seq=1,
        )
        out_static, tag_static = arbitrate_s1_verdict_for_inner_loop(
            v_static, active_goto=True, dynamic_tracks_body=[], action_feasibility=feas_open
        )
        self.assertEqual(tag_static, "suppressed_false_static_hold")
        self.assertEqual(out_static.direction_act, "CONT")
        self.assertEqual(out_static.playbook_id, "CONT")

        # 2) 无 LiDAR 轨迹但视觉识别出人员挡路 -> 必须原样放行绕行
        v_human = FastSelectorVerdict(
            playbook_id="YIELD_LEFT",
            risk=2,
            direction_act="DIAG_LEFT",
            pace="cautious",
            reason_code="crouched person blocking FWD, detour left",
            frame_seq=2,
        )
        out_human, tag_human = arbitrate_s1_verdict_for_inner_loop(
            v_human, active_goto=True, dynamic_tracks_body=[], action_feasibility=feas_open
        )
        self.assertEqual(tag_human, "passthrough")
        self.assertEqual(out_human.direction_act, "DIAG_LEFT")

        # 3) 存在逼近动态轨迹 -> 必须原样放行避让
        v_track = FastSelectorVerdict(
            playbook_id="YIELD_LEFT",
            risk=2,
            direction_act="DIAG_LEFT",
            pace="cautious",
            reason_code="avoid_track",
            frame_seq=3,
        )
        out_track, tag_track = arbitrate_s1_verdict_for_inner_loop(
            v_track,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T2", "dist_m": 1.8, "bearing_deg": 5.0, "closing": True, "ttc_s": 1.6}],
            action_feasibility=feas_open,
        )
        self.assertEqual(tag_track, "passthrough")
        self.assertEqual(out_track.direction_act, "DIAG_LEFT")

    def test_navigation_chatter_anomaly_does_not_abort_goto_while_real_emergency_wakes(self) -> None:
        v_stuck = FastSelectorVerdict(
            playbook_id="HOLD_WAIT",
            risk=3,
            direction_act="HOLD",
            signal="ANOMALY",
            signal_note="STUCK_4.3s LOW_CLEARANCE",
            reason_code="stuck 4.3s, clearance 0.78m",
            frame_seq=1,
        )
        v_fwd = FastSelectorVerdict(
            playbook_id="HOLD_WAIT",
            risk=2,
            direction_act="HOLD",
            signal="ANOMALY",
            signal_note="FWD blocked 0.6m, low clearance",
            reason_code="front wall/vehicle 0.6m",
            frame_seq=2,
        )
        v_real = FastSelectorVerdict(
            playbook_id="HOLD_WAIT",
            risk=3,
            direction_act="HOLD",
            signal="ANOMALY",
            signal_note="person fallen on sidewalk",
            reason_code="fall_detected",
            frame_seq=3,
        )
        self.assertTrue(is_navigation_chatter_anomaly(v_stuck))
        self.assertTrue(is_navigation_chatter_anomaly(v_fwd))
        self.assertFalse(should_trigger_urgent_s1_wakeup(v_stuck))
        self.assertFalse(should_trigger_urgent_s1_wakeup(v_fwd))
        self.assertFalse(is_navigation_chatter_anomaly(v_real))
        self.assertTrue(should_trigger_urgent_s1_wakeup(v_real))

        ledger = FourDCurationLedger()
        lock = threading.Lock()
        self.assertIsNone(
            record_s1_event_to_ledger_and_curator(
                ledger=ledger,
                curation_lock=lock,
                curator=None,
                verdict=v_stuck,
                sim_time_s=10.0,
                robot_xyz=(0.0, 0.0, 0.0),
                yaw_rad=0.0,
                floor_id="F1",
                dynamic_tracks_body=[],
            )
        )
        self.assertEqual(len(ledger.events), 0)

        # 前向空旷时仲裁应抑制误标为 ANOMALY 的低净空唠叨并恢复 CONT
        open_grid = _make_open_grid()
        feas_open = compute_action_feasibility(open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True)
        v_rewritten, arb_tag = arbitrate_s1_verdict_for_inner_loop(
            v_fwd, active_goto=True, dynamic_tracks_body=[], action_feasibility=feas_open
        )
        self.assertEqual(arb_tag, "suppressed_false_static_hold")
        self.assertEqual(v_rewritten.direction_act, "CONT")
        self.assertEqual(v_rewritten.signal, "NONE")

    def test_self_recovery_escape_rotates_to_open_side_instead_of_blind_back_fallback(self) -> None:
        calls: list[dict] = []

        class _FakeRunner:
            _latest_action_feasibility: dict = {}
            _latest_sector_clearance = {"front": 0.62, "left": 1.98, "right": 2.26, "back": 3.48}
            _last_turning_circle_safe = True
            _consec_preempt_hits = 2
            _urgent_s1_wakeup = True
            bridge = None

            def _run_maneuver_pulse(self, _run_id, *, forward, yaw_rate, duration_s, pump_fast=False):
                calls.append({"forward": forward, "yaw_rate": yaw_rate, "duration_s": duration_s, "pump_fast": pump_fast})
                return {"status": "completed", "success": True}

        res = execute_patrol_self_recovery(_FakeRunner(), "run_x", 1, "escape_open_sector")
        self.assertTrue(res["success"])
        self.assertEqual(res["chosen_sector"], "TURN_RIGHT_SCAN")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["forward"], 0.0)
        self.assertLess(calls[0]["yaw_rate"], 0.0)

    def test_street_patrol_config_merges_base_living_overlay_cli_and_freezes(self) -> None:
        base_cfg = load_street_patrol_config()
        self.assertEqual(base_cfg.motion.speed_mps, 0.50)
        self.assertEqual(base_cfg.motion.step_timeout_s, 120.0)

        living_cfg = load_street_patrol_config(living="living_patrol_full_loop")
        self.assertEqual(living_cfg.motion.speed_mps, 0.70)
        self.assertEqual(living_cfg.motion.stop_margin_s, 15.0)
        self.assertEqual(living_cfg.motion.route_yaw_rate_rps, 0.35)
        self.assertEqual(living_cfg.motion.short_hop_ttl_s, 7.5)
        self.assertEqual(living_cfg.motion.max_steps, 24)
        self.assertEqual(living_cfg.motion.step_timeout_s, 120.0)
        self.assertEqual(living_cfg.target_travel_m, 55.0)
        self.assertEqual(living_cfg.perception_and_curator.curator_cooldown_s, 4.5)
        self.assertEqual(living_cfg.simulation.operator_resolution_m, 0.12)
        self.assertEqual(living_cfg.simulation.lio_threads, 1)

        with tempfile.TemporaryDirectory() as tmp:
            ov_path = Path(tmp) / "overlay.json"
            ov_path.write_text(
                json.dumps({"motion": {"step_timeout_s": 140.0, "speed_mps": 0.72}}),
                encoding="utf-8",
            )
            merged = load_street_patrol_config(
                living="living_patrol_full_loop",
                overlay_path=ov_path,
                overrides={"motion": {"speed_mps": 0.90, "max_steps": None}},
            )
            self.assertEqual(merged.motion.step_timeout_s, 140.0)
            self.assertEqual(merged.motion.speed_mps, 0.90)
            self.assertEqual(merged.motion.max_steps, 24)

            frozen = freeze_street_patrol_config(merged, Path(tmp) / "agent_config_frozen.json")
            loaded = json.loads(frozen.read_text(encoding="utf-8"))
            self.assertEqual(loaded["motion"]["speed_mps"], 0.90)
            self.assertEqual(loaded["living_profile"], "living_patrol_full_loop")

            bad_ov = Path(tmp) / "bad.json"
            bad_ov.write_text(json.dumps({"motion": {"speed_mps": 1.8}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_street_patrol_config(overlay_path=bad_ov)

    def test_s1_arbitration_ignores_non_closing_rear_track_but_keeps_closing_rear_track(self) -> None:
        open_grid = _make_open_grid()
        feas_open = compute_action_feasibility(open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True)
        v_right = FastSelectorVerdict(
            playbook_id="YIELD_RIGHT",
            risk=2,
            direction_act="DIAG_RIGHT",
            pace="cautious",
            reason_code="FWD blocked by parked car",
            frame_seq=1,
        )
        out_rear_static, tag_rear_static = arbitrate_s1_verdict_for_inner_loop(
            v_right,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T29", "dist_m": 2.2, "bearing_deg": 135.0, "closing": False, "ttc_s": None}],
            action_feasibility=feas_open,
        )
        self.assertEqual(tag_rear_static, "suppressed_false_static_hold")
        self.assertEqual(out_rear_static.direction_act, "CONT")

        out_rear_closing, tag_rear_closing = arbitrate_s1_verdict_for_inner_loop(
            v_right,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T30", "dist_m": 2.5, "bearing_deg": 135.0, "closing": True, "ttc_s": 1.8}],
            action_feasibility=feas_open,
        )
        self.assertEqual(tag_rear_closing, "passthrough")
        self.assertEqual(out_rear_closing.direction_act, "DIAG_RIGHT")

    def test_filter_exploration_candidates_prefers_forward_heading_frontiers(self) -> None:
        class _FakeRunner:
            _blacklist: dict[str, int] = {}
            _visited_xyz: list[list[float]] = []
            two_floor_explore = False
            _latest_yaw_rad = 0.0
            patrol_config = load_street_patrol_config()

        cands = [
            {"id": "BACK_BIG", "goal_xyz_m": [-5.0, 0.0, 0.0], "dist_m": 5.0, "frontier_cells": 200},
            {"id": "FWD_OK", "goal_xyz_m": [5.0, 0.8, 0.0], "dist_m": 5.1, "frontier_cells": 40},
        ]
        ordered = filter_exploration_candidates_helper(_FakeRunner(), cands, [0.0, 0.0, 0.0], 1)
        self.assertEqual(ordered[0]["id"], "FWD_OK")
        self.assertLess(ordered[0]["heading_err_deg"], 15.0)
        self.assertGreater(ordered[1]["heading_err_deg"], 160.0)

    def test_progressed_timeout_skips_blacklist_and_stuck_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (100, 110, 120)).save(rgb_path)
            planner = _StubPlanner(
                decisions=[
                    TaskDecision(action="goto_candidate", target_id="F1", reason="forward"),
                    TaskDecision(action="stop_claim", reason="done"),
                ]
            )
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=planner,  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                step_timeout_s=1.0,
                patrol_config=load_street_patrol_config(),
                snapshot_fn=lambda _tag: {
                    "products": {
                        "rgb": str(rgb_path),
                        "height_charts": [{"z_center_m": 0.0, "candidates": [{"id": "F1", "xy": [10.0, 0.0], "z": 0.0}]}],
                    }
                },
            )
            stop_evt = threading.Event()
            seen_actions: list[str] = []

            def _responder() -> None:
                moved = False
                handled: set[int] = set()
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.01)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = str(req.get("action"))
                            seen_actions.append(act)
                            if act == "goto" and not moved:
                                # 模拟航段在超时期内持续前进 2.5m 但尚未抵达终点
                                moved = True
                                (mailbox / "observation.json").write_text(
                                    json.dumps(
                                        {
                                            "run_id": run_id,
                                            "sim_s": 25.0,
                                            "poses": {"backend_corrected": {"position_xyz_m": [2.5, 0.0, 0.0], "yaw_rad": 0.0}},
                                        }
                                    ),
                                    encoding="utf-8",
                                )
                    time.sleep(0.01)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                report = runner.run(max_steps=2)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(seen_actions, ["goto"])
            self.assertNotIn("F1", runner._blacklist)
            self.assertEqual(report["steps"][0]["exec"]["status"], "progressed")

    def test_frontier_ranking_prefers_forward_long_frontier_over_short_waypoint_and_reverse(self) -> None:
        class _FakeRunner:
            _blacklist: dict[str, int] = {}
            _visited_xyz: list[list[float]] = []
            two_floor_explore = False
            _latest_yaw_rad = 0.0
            patrol_config = load_street_patrol_config()

        cands = [
            {"id": "W1", "kind": "waypoint", "goal_xyz_m": [3.0, 0.0, 0.0], "dist_m": 3.0, "frontier_cells": 80},
            {"id": "F_BACK", "kind": "frontier", "goal_xyz_m": [-8.0, 0.0, 0.0], "dist_m": 8.0, "frontier_cells": 200},
            {"id": "F_LONG", "kind": "frontier", "goal_xyz_m": [8.5, 0.5, 0.0], "dist_m": 8.5, "frontier_cells": 45},
        ]
        ordered = filter_exploration_candidates_helper(_FakeRunner(), cands, [0.0, 0.0, 0.0], 1)
        self.assertEqual([c["id"] for c in ordered], ["F_LONG", "W1", "F_BACK"])

    def test_subgoal_done_and_anomaly_spatial_cooldown_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=20.0, xyz=(0.0, 0.0, 0.0))
            cfg = load_street_patrol_config()

            class _SignalRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self.patrol_config = cfg
                    self.backend_curator = None
                    self._last_signal_wake_mono: dict[tuple[str, str], float] = {}
                    self._s1_signal_cooldown_s = 0.0
                    self._pending_s1_signals: list[dict[str, object]] = []
                    self._current_goal_xyz: list[float] | None = [5.0, 0.0, 0.0]
                    self._urgent_s1_wakeup = False
                    self._urgent_backend_wakeup = False
                    self._s1_subgoal_done_wakeup = False
                    self._last_s1_wakeup_mono = 0.0
                    self._last_anomaly_wakeup_xyz: list[float] | None = None
                    self._action_epoch = 1

                def _wait_for_action(self, *_args: object, **_kwargs: object) -> dict[str, object]:
                    return {"status": "completed", "success": True}

            def _pose_fn(obs: dict[str, object], src: str):
                p = (obs.get("poses") or {}).get(src)  # type: ignore[union-attr]
                return (p["position_xyz_m"], p["yaw_rad"]) if isinstance(p, dict) else None

            sr = _SignalRunner()
            v_done = FastSelectorVerdict(
                playbook_id="CONT",
                risk=0,
                target_id=None,
                reason_code="near_goal",
                action_epoch=1,
                state_epoch=1,
                frame_seq=1,
                capture_time_s=20.0,
                latency_ms=10.0,
                signal="SUBGOAL_DONE",
                signal_note="reached_subgoal",
            )
            # 距离目标 5.0m 时的早报 SUBGOAL_DONE 应被抑制，不得提前截断航段。
            self.assertTrue(
                record_s1_signal_helper(
                    sr, v_done, extract_pose_fn=_pose_fn, extract_sim_time_fn=lambda o: float(o.get("sim_s", 0.0)), mailbox_mod=waypoint_mailbox
                )
            )
            self.assertFalse(sr._s1_subgoal_done_wakeup)
            self.assertFalse(sr._urgent_s1_wakeup)

            # 距目标 <= 1.0m（此处 0.8m）时的 SUBGOAL_DONE 正常触发平滑交接。
            (mailbox / "observation.json").write_text(
                json.dumps({"run_id": run_id, "sim_s": 20.5, "poses": {"backend_corrected": {"position_xyz_m": [4.2, 0.0, 0.0], "yaw_rad": 0.0}}}),
                encoding="utf-8",
            )
            v_done2 = FastSelectorVerdict(
                playbook_id="CONT",
                risk=0,
                target_id=None,
                reason_code="near_goal",
                action_epoch=1,
                state_epoch=1,
                frame_seq=2,
                capture_time_s=20.5,
                latency_ms=10.0,
                signal="SUBGOAL_DONE",
                signal_note="arrived_subgoal",
            )
            self.assertTrue(
                record_s1_signal_helper(
                    sr, v_done2, extract_pose_fn=_pose_fn, extract_sim_time_fn=lambda o: float(o.get("sim_s", 0.0)), mailbox_mod=waypoint_mailbox
                )
            )
            self.assertTrue(sr._s1_subgoal_done_wakeup)
            self.assertFalse(sr._urgent_s1_wakeup)
            res = handle_urgent_wakeup_helper(sr, run_id, mailbox_mod=waypoint_mailbox)
            self.assertEqual(
                res,
                {"status": "subgoal_done", "success": True, "preempted": False, "reason": "s1_subgoal_done"},
            )
            self.assertFalse(sr._s1_subgoal_done_wakeup)

            # 首次真实险情 ANOMALY 触发唤醒并记录当前坐标 [4.2, 0.0, 0.0]。
            v_anom1 = FastSelectorVerdict(
                playbook_id="HOLD_WAIT",
                risk=3,
                target_id=None,
                reason_code="person_fall",
                action_epoch=2,
                state_epoch=1,
                frame_seq=3,
                capture_time_s=21.0,
                latency_ms=10.0,
                signal="ANOMALY",
                signal_note="person_fallen",
            )
            record_s1_signal_helper(
                sr, v_anom1, extract_pose_fn=_pose_fn, extract_sim_time_fn=lambda o: float(o.get("sim_s", 0.0)), mailbox_mod=waypoint_mailbox
            )
            self.assertTrue(sr._urgent_s1_wakeup)
            self.assertEqual(sr._last_anomaly_wakeup_xyz, [4.2, 0.0, 0.0])

            # 同一位置（1m 内）且在冷却与 45s 空间窗内应被抑制。
            sr._urgent_s1_wakeup = False
            sr._last_s1_wakeup_mono = time.monotonic() - 20.0
            (mailbox / "observation.json").write_text(
                json.dumps({"run_id": run_id, "sim_s": 41.0, "poses": {"backend_corrected": {"position_xyz_m": [5.0, 0.0, 0.0], "yaw_rad": 0.0}}}),
                encoding="utf-8",
            )
            record_s1_signal_helper(
                sr, v_anom1, extract_pose_fn=_pose_fn, extract_sim_time_fn=lambda o: float(o.get("sim_s", 0.0)), mailbox_mod=waypoint_mailbox
            )
            self.assertFalse(sr._urgent_s1_wakeup)

            # 移动 > 3.0m 且超过 15s 冷却后应重新放行唤醒。
            (mailbox / "observation.json").write_text(
                json.dumps({"run_id": run_id, "sim_s": 45.0, "poses": {"backend_corrected": {"position_xyz_m": [8.5, 0.0, 0.0], "yaw_rad": 0.0}}}),
                encoding="utf-8",
            )
            record_s1_signal_helper(
                sr, v_anom1, extract_pose_fn=_pose_fn, extract_sim_time_fn=lambda o: float(o.get("sim_s", 0.0)), mailbox_mod=waypoint_mailbox
            )
            self.assertTrue(sr._urgent_s1_wakeup)
            self.assertEqual(sr._last_anomaly_wakeup_xyz, [8.5, 0.0, 0.0])

    def test_maneuver_pulse_clamps_blind_reverse_and_forward_clearance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))

            class _FakeManeuverRunner:
                def __init__(self, sec: dict[str, float]) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self._action_epoch = 0
                    self._latest_sector_clearance = sec
                    self.submitted: list[dict[str, object]] = []

                def _wait_for_action(self, *_args: object, **_kwargs: object) -> dict[str, object]:
                    req = json.loads((mailbox / "request.json").read_text(encoding="utf-8"))
                    self.submitted.append(req)
                    return {"status": "completed", "success": True}

            # 后方仅 0.29m 时严禁盲倒，但保留原地微转。
            r_back = _FakeManeuverRunner({"back": 0.29, "front": 2.0})
            run_maneuver_pulse_helper(r_back, run_id, forward=-0.35, yaw_rate=0.15, duration_s=1.2)
            self.assertEqual(r_back.submitted[-1]["body_forward_mps"], 0.0)
            self.assertEqual(r_back.submitted[-1]["yaw_rate_rps"], 0.15)

            # 前方仅 0.40m 且无旋转时直接拦截，不发空指令。
            r_fwd = _FakeManeuverRunner({"front": 0.40, "back": 2.0})
            blocked = run_maneuver_pulse_helper(r_fwd, run_id, forward=0.35, yaw_rate=0.0, duration_s=1.2)
            self.assertEqual(blocked["status"], "blocked_by_clearance")
            self.assertEqual(r_fwd.submitted, [])

    def test_wait_for_action_cancels_non_preemptable_yaw_on_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=213.5, xyz=(0.0, 0.0, 0.0))
            planner = _StubPlanner(decisions=[])
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=planner,  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                patrol_deadline_sim_s=213.0,
                patrol_config=load_street_patrol_config(),
                snapshot_fn=lambda _tag: {"products": {}},
            )
            seen_actions: list[str] = []
            stop_evt = threading.Event()

            def _responder() -> None:
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.01)
                            continue
                        act = str(req.get("action"))
                        seen_actions.append(act)
                        if act == "cancel":
                            with (mailbox / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                                fh.write(
                                    json.dumps({"run_id": run_id, "seq": req.get("seq"), "event": "cancel_accepted"}) + "\n"
                                )
                            return
                    time.sleep(0.01)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                res = runner._wait_for_action(
                    99,
                    run_id,
                    timeout_s=2.0,
                    pump_fast_selector=False,
                    allow_preemption=False,
                    abort_on_deadline=True,
                )
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(res["status"], "patrol_time_budget")
            self.assertIn("cancel", seen_actions)

    def test_patrol_deadline_triggers_graceful_stop_before_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=213.5, xyz=(0.0, 0.0, 0.0))
            planner = _StubPlanner(decisions=[TaskDecision(action="scan", reason="never_called")])
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Patrol",
                planner=planner,  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=True,
                control_receipt_timeout_s=0.3,
                patrol_deadline_sim_s=213.0,
                patrol_config=load_street_patrol_config(),
                snapshot_fn=lambda _tag: {"products": {}},
            )
            seen_actions: list[str] = []
            stop_evt = threading.Event()

            def _responder() -> None:
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.01)
                            continue
                        act = str(req.get("action"))
                        if act not in seen_actions:
                            seen_actions.append(act)
                        if act == "stop":
                            with (mailbox / "receipts.jsonl").open("a", encoding="utf-8") as fh:
                                fh.write(
                                    json.dumps({"run_id": run_id, "seq": req.get("seq"), "event": "stop_accepted"}) + "\n"
                                )
                            return
                    time.sleep(0.01)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                report = runner.run(max_steps=5)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(report["terminal_status"], "patrol_time_budget")
            self.assertEqual(report["steps_executed"], 0)
            self.assertEqual(seen_actions, ["stop"])
            self.assertIsNotNone(report["stop_receipt"])
            self.assertEqual(report["stop_receipt"]["event"], "stop_accepted")

    def test_behind_only_person_suppressed_and_stalled_short_hops_escalate(self) -> None:
        v_behind = FastSelectorVerdict(
            playbook_id="YIELD_RIGHT",
            risk=1,
            target_id=None,
            reason_code="static person behind, back-right free",
            action_epoch=1,
            state_epoch=1,
            frame_seq=1,
            capture_time_s=10.0,
            latency_ms=10.0,
            direction_act="BACK_RIGHT",
            signal="NONE",
        )
        out_b, tag_b = arbitrate_s1_verdict_for_inner_loop(
            v_behind,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T24", "dist_m": 1.46, "bearing_deg": 166.7, "closing": False}],
            action_feasibility={"FWD": {"status": "observed_free", "safe_step_m": 2.0}},
        )
        self.assertEqual(tag_b, "suppressed_false_static_hold")
        self.assertEqual(out_b.direction_act, "CONT")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))

            class _ResumeRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self._consecutive_boxed_holds = 0
                    self._consecutive_stalled_preempts = 0
                    self._urgent_s1_wakeup = False
                    self._urgent_backend_wakeup = False
                    self._s1_subgoal_done_wakeup = False
                    self.max_subgoal_preempt_resumes = 3
                    self._inner_loop_resumes = 0
                    self._action_epoch = 1
                    self.bridge = type("_B", (), {"fast_probe": None})()

            def _pose_fn(obs: dict[str, object], src: str):
                p = (obs.get("poses") or {}).get(src)  # type: ignore[union-attr]
                return (p["position_xyz_m"], p["yaw_rad"]) if isinstance(p, dict) else None

            rr = _ResumeRunner()
            stall_ev = {"maneuver_status": "timeout", "displacement_m": 0.02, "arb_tag": "passthrough"}
            resumed1, _s1, _c1, _d1 = maybe_resume_goto_after_preempt(
                runner=rr, preempt_res=stall_ev, seq=1, run_id=run_id, deadline=time.monotonic() + 20.0,
                resume_count=0, resume_goal_xyz=[10.0, 0.0, 0.0], extract_pose_fn=_pose_fn, mailbox_mod=waypoint_mailbox,
            )
            self.assertTrue(resumed1)
            self.assertEqual(rr._consecutive_stalled_preempts, 1)
            resumed2, _s2, _c2, _d2 = maybe_resume_goto_after_preempt(
                runner=rr, preempt_res=stall_ev, seq=2, run_id=run_id, deadline=time.monotonic() + 20.0,
                resume_count=1, resume_goal_xyz=[10.0, 0.0, 0.0], extract_pose_fn=_pose_fn, mailbox_mod=waypoint_mailbox,
            )
            self.assertFalse(resumed2)
            self.assertEqual(rr._consecutive_stalled_preempts, 2)

    def test_maneuver_pulse_clamps_forward_when_dynamic_track_nearby(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))

            class _DynRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self._action_epoch = 0
                    self._latest_sector_clearance = {"front": 3.0, "back": 3.0}
                    self._latest_dynamic_tracks_body = [{"track_id": "T1", "dist_m": 1.05}]
                    self.submitted: list[dict[str, object]] = []

                def _wait_for_action(self, *_args: object, **_kwargs: object) -> dict[str, object]:
                    self.submitted.append(json.loads((mailbox / "request.json").read_text(encoding="utf-8")))
                    return {"status": "completed", "success": True}

            dr = _DynRunner()
            run_maneuver_pulse_helper(dr, run_id, forward=0.35, yaw_rate=0.15, duration_s=1.0)
            self.assertEqual(dr.submitted[-1]["body_forward_mps"], 0.0)
            self.assertEqual(dr.submitted[-1]["yaw_rate_rps"], 0.15)

    def test_sanitized_candidates_real_npz_only_runs_when_empty(self) -> None:
        res = 0.12
        xs, ys = np.meshgrid(np.arange(0, 45, dtype=np.int32), np.arange(-12, 13, dtype=np.int32))
        ix = xs.ravel()
        iy = ys.ravel()
        code = np.zeros(ix.size, dtype=np.int8)
        code[(ix == 0) | (np.abs(iy) == 12)] = 1
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            chart_npz = run_dir / "chart.npz"
            np.savez(chart_npz, ix=ix, iy=iy, code=code)
            meas_dir = run_dir / "capture" / "interactive"
            meas_dir.mkdir(parents=True)
            pts = np.column_stack([np.linspace(0.5, 4.0, 20), np.zeros(20), np.full(20, -0.34)])
            stamps = np.full(20, 10_000_000_000, dtype=np.int64)
            np.savez(meas_dir / "planner_measured_map.npz", points_xyz_m=pts, point_source_stamp_ns=stamps)
            runner = type("_R", (), {"run_dir": run_dir, "patrol_config": None, "_visited_xyz": []})()

            raw_nonempty = [{"id": "F1", "xy": [5.0, 0.0]}]
            kept = extract_sanitized_step_candidates_helper(
                runner, chart_npz, robot_xyz=[1.0, 0.0, 0.0], raw_candidates=raw_nonempty
            )
            self.assertIs(kept, raw_nonempty)

            recovered = extract_sanitized_step_candidates_helper(
                runner, chart_npz, robot_xyz=[1.0, 0.0, 0.0], raw_candidates=[]
            )
            self.assertGreaterEqual(len(recovered), 1)

    def test_p0_behind_only_blocks_risk3_ahead_and_execute_preemption_returns_stall_fields(self) -> None:
        v_ahead_risk3 = FastSelectorVerdict(
            playbook_id="YIELD_LEFT",
            risk=3,
            direction_act="DIAG_LEFT",
            pace="urgent",
            reason_code="person ahead at 2.7m",
            frame_seq=1,
        )
        out_a, tag_a = arbitrate_s1_verdict_for_inner_loop(
            v_ahead_risk3,
            active_goto=True,
            dynamic_tracks_body=[{"track_id": "T1", "dist_m": 2.7, "bearing_deg": 0.0, "closing": False}],
            action_feasibility={"FWD": {"status": "observed_free", "safe_step_m": 2.0}},
        )
        self.assertEqual(tag_a, "passthrough")
        self.assertEqual(out_a.direction_act, "DIAG_LEFT")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))

            class _PreemptRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self.short_hop_ttl_s = 4.5
                    self._action_epoch = 1
                    self._last_preempt_time = 0.0
                    self._consec_preempt_hits = 0
                    self._consecutive_boxed_holds = 0
                    self._consecutive_stalled_preempts = 0
                    self._urgent_s1_wakeup = False
                    self._urgent_backend_wakeup = False
                    self._s1_subgoal_done_wakeup = False
                    self.max_subgoal_preempt_resumes = 3
                    self._inner_loop_resumes = 0
                    self._last_turning_circle_safe = True
                    self._last_fast_rgb_path = None
                    self._latest_sector_clearance = {"front": 2.0, "back": 2.0}
                    self._latest_sector8_clearance = {"FWD": 2.0, "DIAG_LEFT": 2.0}
                    self._latest_action_feasibility = {
                        "DIAG_LEFT": {"status": "observed_free", "safe_step_m": 1.2}
                    }
                    self._preemption_events: list[dict[str, object]] = []
                    self.hedged_dispatcher = None
                    self.bridge = type("_B", (), {"fast_probe": None})()
                    self._wait_calls = 0

                def _select_safe_preempt_playbook(self, pb: str) -> str:
                    return pb

                def _wait_for_pose(self, timeout_s: float = 1.0):
                    return (10.0, [0.0, 0.0, 0.0], 0.0)

                def _is_verdict_time_fresh(self, _v, max_age_s: float = 2.0) -> bool:
                    return True

                def _wait_for_action(self, *_args, **_kwargs):
                    self._wait_calls += 1
                    if self._wait_calls == 1:
                        return {"status": "completed", "success": True}
                    return {"status": "timeout", "success": False}

            pr = _PreemptRunner()
            v_diag = FastSelectorVerdict(
                playbook_id="YIELD_LEFT",
                risk=2,
                direction_act="DIAG_LEFT",
                pace="normal",
                reason_code="yield_left",
                frame_seq=2,
            )
            real_res = execute_preemption_helper(pr, run_id, v_diag, active_goto=True)
            self.assertIn("maneuver_status", real_res)
            self.assertIn("displacement_m", real_res)
            self.assertEqual(real_res["maneuver_status"], "timeout")
            self.assertEqual(real_res["displacement_m"], 0.0)

            def _pose_fn(obs: dict[str, object], src: str):
                p = (obs.get("poses") or {}).get(src)  # type: ignore[union-attr]
                return (p["position_xyz_m"], p["yaw_rad"]) if isinstance(p, dict) else None

            maybe_resume_goto_after_preempt(
                runner=pr, preempt_res=real_res, seq=1, run_id=run_id, deadline=time.monotonic() + 20.0,
                resume_count=0, resume_goal_xyz=[10.0, 0.0, 0.0], extract_pose_fn=_pose_fn, mailbox_mod=waypoint_mailbox,
            )
            self.assertEqual(pr._consecutive_stalled_preempts, 1)

    def test_p0_relative_velocity_urgent_bypass_and_immutable_ring_copy(self) -> None:
        # 机器人以 0.70 m/s 朝静止障碍前进，相对逼近速度必须为正且生成有限 TTC。
        tracks = summarize_tracks_body(
            [EgoDynamicOverlay(track_id="T1", xyz_m=(2.0, 0.0, 0.0), vel_xyz_mps=(0.0, 0.0, 0.0))],
            (0.0, 0.0, 0.0),
            0.0,
            robot_vel_xy_mps=(0.70, 0.0),
        )
        self.assertTrue(tracks[0]["closing"])
        self.assertAlmostEqual(tracks[0]["closing_mps"], 0.70, places=2)
        self.assertIsNotNone(tracks[0]["ttc_s"])

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))
            ring_dir = run_dir / "capture" / "interactive_ring"
            ring_dir.mkdir(parents=True)
            slot_img = ring_dir / "slot_074.jpg"
            Image.new("RGB", (32, 32), (80, 90, 100)).save(slot_img)
            frames_dir = run_dir / "phase5_frames"
            kf = S1SubgoalKeyframeBuffer(frames_dir)
            ledger = FourDCurationLedger()
            v_hold = FastSelectorVerdict(
                playbook_id="HOLD_WAIT",
                risk=2,
                direction_act="HOLD",
                pace="urgent",
                reason_code="dynamic_person_close",
                action_epoch=1,
                frame_seq=5,
                signal="ANOMALY",
                signal_note="person fall",
            )
            handle_s1_verdict_side_effects(
                verdict=v_hold,
                active_goto=True,
                resume_subgoal_on_preempt=True,
                pose_now=([0.0, 0.0, 0.0], 0.0),
                sim_time_s=10.0,
                floor_id="F1",
                rgb_path=slot_img,
                keyframe_buf=kf,
                ledger=ledger,
                curation_lock=threading.Lock(),
                curator=None,
                dynamic_tracks_body=tracks,
                action_feasibility={},
                measured_points_xyz=None,
                static_grid=None,
            )
            evs = ledger.query_events(max_results=5)
            self.assertEqual(len(evs["events"]), 1)
            ev_ref = str(evs["events"][0].get("evidence_ref") or "")
            self.assertIn("phase5_frames", ev_ref)
            self.assertTrue(Path(ev_ref).name.startswith("s1_ev_"))
            self.assertTrue(Path(ev_ref).is_file())

            # 验证 urgent 动态目标绕过冷却与 min_hits 门限触发抢占。
            executed: list[FastSelectorVerdict] = []

            class _UrgentRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self.enable_fast_preemption = True
                    self.resume_subgoal_on_preempt = True
                    self.preemption_cooldown_s = 60.0
                    self.preemption_min_hits = 3
                    self._last_preempt_time = time.monotonic()
                    self._consec_preempt_hits = 0
                    self._consecutive_boxed_holds = 0
                    self._action_epoch = 1
                    self._last_preempt_verdict_seq = 0
                    self._current_floor_id = "F1"
                    self._last_fast_rgb_path = None
                    self._s1_keyframe_buf = kf
                    self.curation_ledger = ledger
                    self._curation_lock = threading.Lock()
                    self.backend_curator = None
                    self._latest_dynamic_tracks_body = [
                        {"track_id": "T9", "dist_m": 0.95, "bearing_deg": 20.0, "closing_mps": 0.5, "ttc_s": 1.2}
                    ]
                    self._latest_action_feasibility = {}
                    self._last_measured_pts = None
                    self._latest_static_grid = None
                    self.patrol_config = None
                    self.hedged_dispatcher = None
                    self._fast_runner = type(
                        "_FR",
                        (),
                        {"poll_latest": lambda _s: v_hold},
                    )()

                def _is_verdict_time_fresh(self, _v, max_age_s: float = 2.0) -> bool:
                    return True

                def _record_s1_signal(self, _v) -> None:
                    pass

                def _execute_preemption(self, _rid: str, v: FastSelectorVerdict, active_goto: bool = True):
                    executed.append(v)
                    return {"status": "preempted", "success": False, "preempted": True}

            ur = _UrgentRunner()
            res = poll_and_preempt_helper(
                ur,
                run_id,
                active_goto=True,
                extract_pose_fn=lambda obs, src: ([0.0, 0.0, 0.0], 0.0),
            )
            self.assertIsNotNone(res)
            self.assertEqual(len(executed), 1)

    def test_p0_unknown_back_blocks_reverse_and_subgoal_done_requires_pose_and_dist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir, sim_s=10.0, xyz=(0.0, 0.0, 0.0))

            class _BackRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self._action_epoch = 0
                    self._latest_sector_clearance = {"front": 2.0}
                    self._latest_action_feasibility = {}
                    self._latest_dynamic_tracks_body = []
                    self._last_turning_circle_safe = False
                    self.calls = 0

                def _run_maneuver_pulse(self, *_a, **_kw):
                    self.calls += 1
                    return {"status": "completed", "success": True}

                def _wait_for_action(self, *_a, **_kw):
                    self.calls += 1
                    return {"status": "completed", "success": True}

            br = _BackRunner()
            pulse_res = run_maneuver_pulse_helper(br, run_id, forward=-0.35, yaw_rate=0.15, duration_s=1.0)
            self.assertEqual(pulse_res["status"], "blocked_by_clearance")
            stuck_res = run_stuck_recovery_helper(br, run_id, step=1)
            self.assertEqual(stuck_res["status"], "blocked_by_clearance")
            self.assertEqual(br.calls, 0)

            class _SigRunner:
                def __init__(self) -> None:
                    self.mailbox = mailbox
                    self.pose_source = "backend_corrected"
                    self._last_signal_wake_mono: dict[tuple[str, str], float] = {}
                    self._s1_signal_cooldown_s = 0.0
                    self._pending_s1_signals: list[dict[str, object]] = []
                    self.backend_curator = None
                    self._current_goal_xyz = [5.0, 0.0, 0.0]
                    self._s1_subgoal_done_wakeup = False
                    self._urgent_s1_wakeup = False
                    self._urgent_backend_wakeup = False

            sr = _SigRunner()
            v_done = FastSelectorVerdict(
                playbook_id="CONT", risk=0, direction_act="CONT", pace="normal",
                reason_code="done", frame_seq=1, signal="SUBGOAL_DONE", signal_note="arrived",
            )
            record_s1_signal_helper(
                sr, v_done,
                extract_pose_fn=lambda _o, _s: None,
                extract_sim_time_fn=lambda _o: 10.0,
                mailbox_mod=waypoint_mailbox,
            )
            self.assertFalse(sr._s1_subgoal_done_wakeup)
            record_s1_signal_helper(
                sr, v_done,
                extract_pose_fn=lambda _o, _s: ([4.0, 0.0, 0.0], 0.0),
                extract_sim_time_fn=lambda _o: 10.0,
                mailbox_mod=waypoint_mailbox,
            )
            self.assertFalse(sr._s1_subgoal_done_wakeup)
            record_s1_signal_helper(
                sr, v_done,
                extract_pose_fn=lambda _o, _s: ([4.5, 0.0, 0.0], 0.0),
                extract_sim_time_fn=lambda _o: 10.0,
                mailbox_mod=waypoint_mailbox,
            )
            self.assertTrue(sr._s1_subgoal_done_wakeup)


if __name__ == "__main__":
    unittest.main()
