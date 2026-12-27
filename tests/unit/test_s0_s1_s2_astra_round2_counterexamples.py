"""Astra 第 2 轮复审 11 项必过反例测试（纯 CPU 离线确定性验证）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import TaskDecision
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    EgoDynamicOverlay,
    StaticFloorGrid,
    compute_action_feasibility,
)
from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.agent.runtime.hedged_fast_dispatch import (
    HedgedDispatchConfig,
    HedgedFastDispatcher,
)
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.planning.exploration import waypoint_mailbox


class _DummyPlanner:
    """最小慢脑桩：默认返回 stop_claim，可按需在首次调用抛异常。"""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.allowed_image_roots = None
        self.calls: list[dict] = []
        self._fail_first = fail_first
        self._failed = False

    def decide(self, **kwargs):
        self.calls.append(kwargs)
        if self._fail_first and not self._failed:
            self._failed = True
            raise RuntimeError("transient_s2_failure")
        return TaskDecision(action="stop_claim", target_label="desk", reason="ok", latency_ms=1.0)


def _make_open_grid(
    *,
    half_cells: int = 35,
    res: float = 0.10,
    level_z_m: float = 0.3,
    occ_cells: tuple[tuple[int, int], ...] = (),
) -> StaticFloorGrid:
    """构造以原点为中心、可指定障碍单元的静态占据栅格。"""
    occ = set(occ_cells)
    xs, ys = np.meshgrid(
        np.arange(-half_cells, half_cells + 1, dtype=np.int32),
        np.arange(-half_cells, half_cells + 1, dtype=np.int32),
    )
    ix = xs.ravel()
    iy = ys.ravel()
    code = np.zeros(ix.size, dtype=np.int32)
    if occ:
        for i in range(ix.size):
            if (int(ix[i]), int(iy[i])) in occ:
                code[i] = 1
    return StaticFloorGrid(ix=ix, iy=iy, code=code, resolution_m=res, level_z_m=level_z_m)


def _init_mailbox(run_dir: Path) -> tuple[Path, str]:
    """初始化带新鲜位姿观测的桩邮箱。"""
    mailbox = waypoint_mailbox.mailbox_for(run_dir / "capture")
    mailbox.mkdir(parents=True, exist_ok=True)
    run_id = waypoint_mailbox.run_id_for(mailbox)
    (mailbox / "observation.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "poses": {"backend_corrected": {"position_xyz_m": [0.0, 0.0, 0.3], "yaw_rad": 0.0}},
            }
        ),
        encoding="utf-8",
    )
    return mailbox, run_id


class TestAstraRound2Counterexamples(unittest.TestCase):
    """覆盖几何走廊、多速度 TTC、源观测/栅格新鲜度、回执确认、去重保错与 S1 优先级出队。"""

    def test_r2_01_corridor_hole_at_ix9_caps_safe_step(self) -> None:
        # 完整 2.0m×1.0m 空地栅格挖掉 ix==9（x∈[0.90, 1.00)），扣除 0.45m 前向包络后 safe_step_m <= 0.45
        xs, ys = np.meshgrid(np.arange(0, 20, dtype=np.int32), np.arange(-5, 5, dtype=np.int32))
        keep = xs.ravel() != 9
        grid = StaticFloorGrid(
            ix=xs.ravel()[keep],
            iy=ys.ravel()[keep],
            code=np.zeros(int(np.sum(keep)), dtype=np.int32),
            resolution_m=0.10,
            level_z_m=0.0,
        )
        feas = compute_action_feasibility(grid, (), (0.0, 0.0, 0.0), 0.0, radius_m=2.0)
        self.assertLessEqual(feas["FWD"]["safe_step_m"], 0.45)

    def test_r2_02_diag_left_45deg_cell_corner_intrusion_blocked(self) -> None:
        # res=0.10, robot=(0.022, 0.0), 障碍单元 (0, 7) 中心 (0.05, 0.75)：
        # 垂直距离 c_c=0.51053m，满足 0.5*res < (c_c - 0.45) < 0.7071*res，仅角点侵入 45° 走廊
        grid = _make_open_grid(half_cells=25, res=0.10, level_z_m=0.0, occ_cells=((0, 7),))
        feas = compute_action_feasibility(grid, (), (0.022, 0.0, 0.0), 0.0, radius_m=2.5)
        self.assertEqual(feas["DIAG_LEFT"]["status"], "occupied")
        self.assertEqual(feas["DIAG_LEFT"]["blocked_by"], "wall")
        self.assertEqual(feas["DIAG_LEFT"]["safe_step_m"], 0.0)

    def test_r2_03_low_speed_030_crossing_dynamic_collision_caught(self) -> None:
        grid = _make_open_grid(half_cells=35, res=0.10, level_z_m=0.0)
        ped = EgoDynamicOverlay(
            track_id="T_SLOW_CROSS",
            xyz_m=(0.0, 1.30, 0.0),
            vel_xyz_mps=(0.0, -1.0, 0.0),
            radius_m=0.30,
        )
        feas = compute_action_feasibility(grid, [ped], (0.0, 0.0, 0.0), 0.0, radius_m=3.0)
        self.assertIsNotNone(feas["FWD"]["min_ttc_s"])
        self.assertLessEqual(feas["FWD"]["min_ttc_s"], 0.8)
        self.assertEqual(feas["FWD"]["status"], "occupied")
        self.assertEqual(feas["FWD"]["blocked_by"], "dynamic")

    def test_r2_04_chase_084m_exact_quadratic_root_ttc_060s(self) -> None:
        grid = _make_open_grid(half_cells=35, res=0.10, level_z_m=0.0)
        chased = EgoDynamicOverlay(
            track_id="T_CHASE",
            xyz_m=(0.84, 0.0, 0.0),
            vel_xyz_mps=(0.75, 0.0, 0.0),
            radius_m=0.30,
        )
        feas = compute_action_feasibility(grid, [chased], (0.0, 0.0, 0.0), 0.0, radius_m=3.0)
        self.assertIsNotNone(feas["FWD"]["min_ttc_s"])
        self.assertAlmostEqual(feas["FWD"]["min_ttc_s"], 0.60, delta=0.05)
        self.assertEqual(feas["FWD"]["status"], "occupied")
        self.assertEqual(feas["FWD"]["blocked_by"], "dynamic")

    def test_r2_05_frozen_observation_mtime_and_invalid_timestamps_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir)
            obs_path = mailbox / "observation.json"
            old_wall = time.time() - 4.0
            os.utime(obs_path, (old_wall, old_wall))
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (100, 110, 120)).save(rgb_path)

            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Test R2-05",
                planner=_DummyPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                enable_fast_preemption=True,
                preemption_cooldown_s=0.0,
            )
            obs = waypoint_mailbox.read_observation(mailbox)
            m1 = runner._resolve_observation_capture_mono(obs)
            self.assertIsNotNone(m1)
            time.sleep(0.05)
            m2 = runner._resolve_observation_capture_mono(obs)
            self.assertEqual(m1, m2)
            assert m2 is not None
            self.assertGreaterEqual(time.monotonic() - m2, 3.5)

            # 非法/未来显式时间戳必须返回 None 且不得刷新 _last_obs_source_mono
            for bad_ts in (float("nan"), -1.0, time.time() + 10.0):
                bad_obs = {**obs, "updated_wall_s": bad_ts}  # type: ignore[dict-item]
                self.assertIsNone(runner._resolve_observation_capture_mono(bad_obs))
                self.assertEqual(runner._last_obs_source_mono, m1)

            # 过期 observation 派生出的 verdict 必须被 _poll_and_preempt_if_needed 拒收
            stale_verdict = FastSelectorVerdict(
                playbook_id="YIELD_LEFT",
                risk=2,
                action_epoch=runner._action_epoch,
                frame_seq=5,
                capture_time_s=m2,
            )

            class _Poller:
                def poll_latest(self):
                    return stale_verdict

            runner._fast_runner = _Poller()  # type: ignore[assignment]
            self.assertIsNone(runner._poll_and_preempt_if_needed(run_id, active_goto=True))
            self.assertEqual(runner._last_preempt_verdict_seq, -1)

            # 拒绝 NaN / 负值 / 未来 capture_time_s；挂载 hedged_dispatcher 时拒绝 capture_time_s==0.0
            for bad_cap in (float("nan"), -0.5, time.monotonic() + 5.0):
                bad_v = FastSelectorVerdict(
                    playbook_id="HOLD_WAIT",
                    risk=2,
                    action_epoch=runner._action_epoch,
                    frame_seq=6,
                    capture_time_s=bad_cap,
                )
                self.assertFalse(runner._is_verdict_time_fresh(bad_v))

            disp = HedgedFastDispatcher(
                config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=0.3),
                request_fn=lambda _m, _s, _q, _c: '{"act":"CONT","pace":"normal"}',
            )
            try:
                runner.hedged_dispatcher = disp
                zero_v = FastSelectorVerdict(
                    playbook_id="HOLD_WAIT", risk=2, action_epoch=runner._action_epoch, frame_seq=7, capture_time_s=0.0
                )
                self.assertFalse(runner._is_verdict_time_fresh(zero_v))
            finally:
                disp.close()

            # 未来时间戳写入 observation.json 时 _pump_fast_selector_once 不得提交新请求
            obs_path.write_text(
                json.dumps({**obs, "updated_wall_s": time.time() + 10.0}),  # type: ignore[dict-item]
                encoding="utf-8",
            )
            submitted_calls: list[dict] = []

            class _CaptureRunner:
                def submit(self, payload, **_kw):
                    submitted_calls.append(payload)
                    return True

            runner.hedged_dispatcher = None
            runner._fast_runner = _CaptureRunner()  # type: ignore[assignment]
            runner._pump_fast_selector_once(fallback_rgb=rgb_path)
            self.assertEqual(submitted_calls, [])

    def test_r2_06_cancel_failure_completed_false_and_safe_cont_no_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir)
            disp = HedgedFastDispatcher(
                config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=0.3),
                request_fn=lambda _m, _s, _q, _c: '{"act":"CONT","pace":"normal"}',
            )
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Test R2-06",
                    planner=_DummyPlanner(),  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=False,
                    hedged_dispatcher=disp,
                    fast_action_schema="direction12",
                )
                open_grid = _make_open_grid(half_cells=35, res=0.10, level_z_m=0.3)
                runner._latest_action_feasibility = compute_action_feasibility(
                    open_grid, (), (0.0, 0.0, 0.3), 0.0, turning_circle_safe=True
                )

                def _fake_submit(_mb, **kwargs):
                    return {"seq": 1, **kwargs}

                # 场景 A：HOLD 之前 cancel 超时失败 -> 不推进 last_executed_seq 且标记 unconfirmed_motion_risk
                v_hold = FastSelectorVerdict(
                    playbook_id="HOLD_WAIT",
                    risk=2,
                    direction_act="HOLD",
                    pace="normal",
                    frame_seq=31,
                    capture_time_s=time.monotonic(),
                )
                with (
                    mock.patch.object(waypoint_mailbox, "submit", side_effect=_fake_submit),
                    mock.patch.object(
                        runner,
                        "_wait_for_action",
                        return_value={"seq": 1, "status": "timeout", "success": False},
                    ),
                ):
                    res_a = runner._execute_preemption(run_id, v_hold, active_goto=True)
                self.assertTrue(res_a["unconfirmed_motion_risk"])
                self.assertTrue(runner._preemption_events[-1]["unconfirmed_motion_risk"])
                self.assertEqual(runner._preemption_events[-1]["maneuver_status"], "hold_unconfirmed_cancel_failed")
                self.assertEqual(disp.last_executed_seq, 0)

                # 场景 B：HOLD 之前 cancel 返回 {"status":"completed","success":False} -> 同样拒绝提交
                with (
                    mock.patch.object(waypoint_mailbox, "submit", side_effect=_fake_submit),
                    mock.patch.object(
                        runner,
                        "_wait_for_action",
                        return_value={"seq": 1, "status": "completed", "success": False},
                    ),
                ):
                    res_b = runner._execute_preemption(run_id, v_hold, active_goto=True)
                self.assertTrue(res_b["unconfirmed_motion_risk"])
                self.assertEqual(disp.last_executed_seq, 0)

                # 场景 C：短跳 goto 返回 completed+success=False 且补偿 cancel 也失败 -> unconfirmed_motion_risk=True
                v_diag = FastSelectorVerdict(
                    playbook_id="YIELD_LEFT",
                    risk=2,
                    direction_act="DIAG_LEFT",
                    pace="normal",
                    frame_seq=32,
                    capture_time_s=time.monotonic(),
                )
                with (
                    mock.patch.object(waypoint_mailbox, "submit", side_effect=_fake_submit),
                    mock.patch.object(
                        runner,
                        "_wait_for_action",
                        return_value={"seq": 1, "status": "completed", "success": False},
                    ),
                ):
                    res_c = runner._execute_preemption(run_id, v_diag, active_goto=False)
                self.assertTrue(res_c["unconfirmed_motion_risk"])
                self.assertEqual(runner._preemption_events[-1]["timeout_cancel_status"], "completed")
                self.assertEqual(disp.last_executed_seq, 0)

                # 场景 D：安全 CONT 正例绝不得下发 cancel
                v_cont = FastSelectorVerdict(
                    playbook_id="CONT",
                    risk=0,
                    direction_act="CONT",
                    pace="normal",
                    frame_seq=33,
                    capture_time_s=time.monotonic(),
                )
                res_cont = runner._execute_preemption(run_id, v_cont, active_goto=True)
                self.assertEqual(res_cont["status"], "no_preempt_continue")
                self.assertFalse(res_cont["preempted"])
                self.assertFalse((mailbox / "request.json").exists())
            finally:
                disp.close()

    def test_r2_07_continuous_30ms_async_dispatch_wins_before_stop(self) -> None:
        def _rtt_90ms(_msgs, _slot, _seq, cancel_ev):
            if cancel_ev.wait(timeout=0.09):
                return ""
            return '{"act":"CONT","pace":"normal","signal":"NONE","reason":"ok"}'

        disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=10.0, max_hedges=1, timeout_s=0.6),
            request_fn=_rtt_90ms,
        )
        outcomes = []
        try:
            for seq in range(1, 20):
                disp.submit_epoch_async(
                    frame_supplier=lambda _slot, s=seq: ([{"role": "user", "content": f"f{s}"}], s, time.monotonic()),
                    action_epoch=9,
                    state_epoch=seq,
                    base_frame_seq=seq,
                )
                time.sleep(0.03)
                got = disp.poll_latest_outcome()
                if got is not None and got.verdict is not None:
                    outcomes.append(got)
            # 不做任何收尾等待，必须在持续提交循环结束前即已产出至少 1 个胜出结果
            self.assertGreaterEqual(len(outcomes), 1)
            self.assertEqual(outcomes[-1].verdict.direction_act, "CONT")  # type: ignore[union-attr]
        finally:
            disp.close()

    def test_r2_08_direct_request_json_pace_and_speed_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = _init_mailbox(run_dir)
            receipts_path = mailbox / "receipts.jsonl"
            stop_evt = threading.Event()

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
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": run_id, "seq": seq, "event": "waypoint_reached"}) + "\n")
                    time.sleep(0.01)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Test R2-08",
                    planner=_DummyPlanner(),  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=False,
                    fast_action_schema="direction12",
                )
                grid = _make_open_grid(half_cells=35, res=0.10, level_z_m=0.3)
                runner._latest_action_feasibility = compute_action_feasibility(
                    grid, (), (0.0, 0.0, 0.3), 0.0, turning_circle_safe=True
                )
                for pace, expected_speed in (("urgent", 0.90), ("cautious", 0.35)):
                    verdict = FastSelectorVerdict(
                        playbook_id="YIELD_LEFT",
                        risk=2,
                        direction_act="DIAG_LEFT",
                        pace=pace,
                        frame_seq=41,
                        capture_time_s=time.monotonic(),
                    )
                    runner._execute_preemption(run_id, verdict, active_goto=False)
                    req = json.loads((mailbox / "request.json").read_text(encoding="utf-8"))
                    self.assertEqual(req["action"], "goto")
                    self.assertEqual(req["pace"], pace)
                    self.assertEqual(req["speed_limit_mps"], expected_speed)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

    def test_r2_09_missing_grid_stale_rejected_and_identical_grid_keeps_age(self) -> None:
        ledger = FourDCurationLedger(
            recent_lidar_support_fn=lambda _xyz, _r: {
                "checked": True,
                "recent_close_hits": 0,
                "is_strong_static_support": False,
                "observed_free_cells": 5,
            }
        )
        res_missing = ledger.propose_ghost_removal(xyz_m=(1.0, 1.0, 0.3), reason="missing_grid_stale")
        self.assertFalse(res_missing["allowed"])
        self.assertEqual(res_missing["status"], "rejected_incomplete_support_check")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _init_mailbox(run_dir)
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Test R2-09",
                planner=_DummyPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
            )
            grid_1 = _make_open_grid(half_cells=15, res=0.10, level_z_m=0.3)
            runner._latest_static_grid = grid_1
            assert runner._latest_static_grid_mono is not None
            aged_mono = runner._latest_static_grid_mono - 25.0
            runner._latest_static_grid_mono = aged_mono

            # 重新赋值内容完全相同的栅格绝不得重置陈旧计时
            grid_2 = _make_open_grid(half_cells=15, res=0.10, level_z_m=0.3)
            runner._latest_static_grid = grid_2
            self.assertEqual(runner._latest_static_grid_mono, aged_mono)
            res_stale = runner.curation_ledger.propose_ghost_removal(xyz_m=(0.0, 0.0, 0.3), reason="unchanged_grid")
            self.assertFalse(res_stale["allowed"])
            self.assertTrue(res_stale["support_check"]["grid_stale"])

    def test_r2_10_dedup_event_preserves_sink_failure(self) -> None:
        def _boom(_payload: dict) -> None:
            raise OSError("disk_full")

        ledger = FourDCurationLedger(event_sink_fn=_boom)
        e1 = ledger.record_event(
            event_type="fall",
            summary="person fell",
            room_id="lobby",
            floor_id="F1",
            track_id="T1",
            sim_time_s=10.0,
        )
        e2 = ledger.record_event(
            event_type="fall",
            summary="person fell",
            room_id="lobby",
            floor_id="F1",
            track_id="T1",
            sim_time_s=12.0,
        )
        self.assertFalse(e1["sink_ok"])
        self.assertIsNotNone(e1["sink_error"])
        self.assertTrue(e2["deduplicated"])
        self.assertFalse(e2["sink_ok"])
        self.assertEqual(e2["sink_error"], e1["sink_error"])

    def test_r2_11_priority_s1_signals_retry_safety_and_partial_dequeue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            _init_mailbox(run_dir)
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (90, 100, 110)).save(rgb_path)
            planner = _DummyPlanner(fail_first=True)
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Test R2-11",
                planner=planner,  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
                snapshot_fn=lambda _tag: {"products": {"rgb": str(rgb_path), "height_charts": []}},
            )
            # 队首放 1 条 ANOMALY，其后放 6 条 SUBGOAL_DONE（共 7 条不同信号）
            runner._pending_s1_signals = [
                {
                    "signal": "ANOMALY",
                    "signal_note": "critical_spill",
                    "reason_code": "spill",
                    "frame_seq": 1,
                    "capture_time_s": 1.0,
                    "act": "HOLD",
                },
                *[
                    {
                        "signal": "SUBGOAL_DONE",
                        "signal_note": f"sub_{i}",
                        "reason_code": f"r_{i}",
                        "frame_seq": i + 1,
                        "capture_time_s": float(i + 1),
                        "act": "CONT",
                    }
                    for i in range(1, 7)
                ],
            ]
            runner._urgent_s1_wakeup = True

            # 第 1 次规划抛异常 -> 7 条信号必须一条不丢
            with self.assertRaises(RuntimeError):
                runner.run(max_steps=1)
            self.assertEqual(len(runner._pending_s1_signals), 7)

            # 第 2 次规划成功 -> 交付优先级最高的 6 条（含 ANOMALY），保留第 7 条待下次消费
            report = runner.run(max_steps=1)
            self.assertEqual(report["terminal_status"], "stop_claim")
            delivered = [ev for ev in planner.calls[1]["dynamic_events"] if ev.get("kind") == "s1_signal"]
            self.assertEqual(len(delivered), 6)
            self.assertEqual(delivered[0]["signal"], "ANOMALY")
            self.assertEqual(delivered[0]["signal_note"], "critical_spill")
            self.assertEqual(len(runner._pending_s1_signals), 1)
            self.assertEqual(runner._pending_s1_signals[0]["signal_note"], "sub_6")
            self.assertTrue(runner._urgent_s1_wakeup)


if __name__ == "__main__":
    unittest.main()
