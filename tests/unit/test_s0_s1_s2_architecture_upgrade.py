"""S0/S1/S2 架构升级与 Phase 5 运行器全链路单元测试。

覆盖：
1. S0 膨胀走廊几何可行性、未知≠安全、动态 TTC 与 12 动作钳位（含 BACK 位移自洽、TURN_LEFT/RIGHT）。
2. S1 三段式 direction12 上下文（省略冗余 4/8 扇区）、严格字段解析、4 态信号与多槽位对冲并发/非阻塞异步派发。
3. S2 4D 策展严格门控、事件去重与 sink 错误透传、统一预算查询、builder 转发与只追加会话深拷贝隔离。
4. Phase5EmbodiedLiveRunner 实机级集成：P0-3 HOLD_WAIT 仲裁、P1-11 静态栅格支撑门、S1 信号冷却消费与异步对冲泵。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import TaskDecision
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    EgoDynamicOverlay,
    StaticFloorGrid,
    clamp_direction_action_to_safe_goal,
    compute_action_feasibility,
)
from embodied_navigation.agent.contracts.fast_harness import (
    DIRECTION_ACTIONS,
    FastSelectorVerdict,
    PACE_PROFILES,
    S1IntentContext,
    VALID_PACES,
    VALID_S1_SIGNALS,
)
from embodied_navigation.agent.contracts.tools import capabilities_for
from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.runtime.append_only_slow_session import AppendOnlySlowBrainSession
from embodied_navigation.agent.runtime.context_bundle import (
    ThreeSegmentContextBuilder,
    parse_fast_selector_verdict,
)
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.hedged_fast_dispatch import (
    HedgedDispatchConfig,
    HedgedFastDispatcher,
)
from embodied_navigation.agent.tools.embodied_tools.builder import build_agent_tools
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.planning.exploration import waypoint_mailbox


class _FakeWorld:
    """最小桩世界对象，满足 build_agent_tools 构造需求。"""

    def __init__(self, out_dir: Path) -> None:
        self.output_dir = out_dir
        self.frames_dir = out_dir / "frames"
        self.vision_has_seg = False
        self.vision_backend = "none"


class _StubSlowPlanner:
    """记录 S2 调用参数的确定性慢脑桩。"""

    def __init__(self) -> None:
        self.allowed_image_roots = None
        self.calls: list[dict] = []

    def decide(self, **kwargs):
        self.calls.append(kwargs)
        n = len(self.calls)
        cands = kwargs.get("candidates") or ()
        if n == 1 and cands:
            return TaskDecision(
                action="goto_candidate",
                target_id=str(cands[0]["id"]),
                reason="go_first",
                latency_ms=1.0,
            )
        return TaskDecision(action="stop_claim", target_label="desk", reason="done", latency_ms=1.0)


def _make_open_floor_grid(
    *,
    half_cells: int = 30,
    res: float = 0.10,
    level_z_m: float = 0.3,
    occ_cells: tuple[tuple[int, int], ...] = (),
    unknown_cells: tuple[tuple[int, int], ...] = (),
) -> StaticFloorGrid:
    """构造以原点为中心、可指定障碍与未知单元的静态占据栅格。"""
    occ_set = set(occ_cells)
    unk_set = set(unknown_cells)
    ixs: list[int] = []
    iys: list[int] = []
    codes: list[int] = []
    for gx in range(-half_cells, half_cells + 1):
        for gy in range(-half_cells, half_cells + 1):
            if (gx, gy) in occ_set:
                code = 1
            elif (gx, gy) in unk_set:
                code = -1
            else:
                code = 0
            ixs.append(gx)
            iys.append(gy)
            codes.append(code)
    return StaticFloorGrid(
        ix=np.asarray(ixs, dtype=np.int32),
        iy=np.asarray(iys, dtype=np.int32),
        code=np.asarray(codes, dtype=np.int32),
        resolution_m=res,
        level_z_m=level_z_m,
    )


class TestS0ActionFeasibilityAndProbe(unittest.TestCase):
    """验证 S0 几何可行性、未知不等于安全、膨胀走廊、动态 TTC 与 12 动作钳位。"""

    def test_unknown_never_treated_as_safe(self) -> None:
        # 1. grid=None 时所有平移方向均应标为 unknown 且 safe_step_m=0.0
        feas_none = compute_action_feasibility(None, (), (0.0, 0.0, 0.0), 0.0)
        for d_name in ("FWD", "DIAG_LEFT", "DIAG_RIGHT", "LEFT", "RIGHT", "BACK_LEFT", "BACK_RIGHT", "BACK"):
            self.assertEqual(feas_none[d_name]["status"], "unknown")
            self.assertEqual(feas_none[d_name]["safe_step_m"], 0.0)
            self.assertEqual(feas_none[d_name]["blocked_by"], "unknown")

        # 2. 未建图区域（全 -1 / 无空地单元）同样不得放行
        unk_grid = _make_open_floor_grid(
            half_cells=5,
            res=0.10,
            unknown_cells=tuple((x, y) for x in range(-5, 6) for y in range(-5, 6)),
        )
        feas_unk = compute_action_feasibility(unk_grid, (), (0.0, 0.0, 0.0), 0.0)
        self.assertEqual(feas_unk["FWD"]["status"], "unknown")
        self.assertEqual(feas_unk["FWD"]["safe_step_m"], 0.0)

        # 3. 钳位器在可行性未知或 sector8 全 None 时必须拒绝移动（返回 HOLD）
        hold_feas = clamp_direction_action_to_safe_goal(
            "FWD", "urgent", {}, (0.0, 0.0, 0.0), 0.0, action_feasibility=feas_none
        )
        self.assertEqual(hold_feas["mode"], "hold")
        self.assertEqual(hold_feas["reason"], "all_adjacent_blocked_or_unknown")

        all_none_sec8 = {
            k: None for k in ("FWD", "DIAG_LEFT", "DIAG_RIGHT", "LEFT", "RIGHT", "BACK_LEFT", "BACK_RIGHT", "BACK")
        }
        hold_sec8 = clamp_direction_action_to_safe_goal(
            "FWD", "normal", all_none_sec8, (0.0, 0.0, 0.0), 0.0
        )
        self.assertEqual(hold_sec8["mode"], "hold")
        self.assertEqual(hold_sec8["reason"], "all_adjacent_blocked_or_unknown")

        # 4. LocalFastProbe 绝不能对 None 或 unknown 发出 escape:<DIR>
        probe = LocalFastProbe(robot_radius_m=0.30, preempt_clearance_m=0.55)
        sig_none = probe.probe(
            stamp_ns=1_000_000_000,
            robot_xyz=(0.0, 0.0, 0.0),
            min_clearance_m=0.35,
            sector8_clearance_m=all_none_sec8,
        )
        self.assertEqual(sig_none.level, "preempt")
        self.assertFalse(any(f.startswith("escape:") for f in sig_none.flags))

        sig_unk = probe.probe(
            stamp_ns=1_100_000_000,
            robot_xyz=(0.0, 0.0, 0.0),
            min_clearance_m=0.35,
            action_feasibility=feas_none,
        )
        self.assertEqual(sig_unk.level, "preempt")
        self.assertFalse(any(f.startswith("escape:") for f in sig_unk.flags))

        # 仅当明确存在 observed_free 且 safe_step_m >= 0.45 时才发射 escape:<DIR>
        feas_escape = dict(feas_none)
        feas_escape["DIAG_LEFT"] = {
            "status": "observed_free",
            "safe_step_m": 1.35,
            "static_occ_dist_m": 2.0,
        }
        sig_ok = probe.probe(
            stamp_ns=1_200_000_000,
            robot_xyz=(0.0, 0.0, 0.0),
            min_clearance_m=0.35,
            action_feasibility=feas_escape,
        )
        self.assertIn("escape:DIAG_LEFT", sig_ok.flags)

    def test_swept_inflated_corridor_and_dynamic_ttc(self) -> None:
        # 在 (0.59, 0.27) 放置障碍：方位角 atan2(0.27, 0.59) = 24.6° 落在 ±22.5° 锥外，但处于 0.45m 膨胀走廊内
        res = 0.02
        xs, ys = np.meshgrid(np.arange(-60, 120, dtype=np.int32), np.arange(-60, 61, dtype=np.int32))
        ix = xs.ravel()
        iy = ys.ravel()
        code = np.zeros(ix.size, dtype=np.int32)
        target_ix = int(round((0.59 / res) - 0.5))
        target_iy = int(round((0.27 / res) - 0.5))
        hit = (ix == target_ix) & (iy == target_iy)
        code[hit] = 1
        fine_grid = StaticFloorGrid(ix=ix, iy=iy, code=code, resolution_m=res, level_z_m=0.0)

        feas_static = compute_action_feasibility(fine_grid, (), (0.0, 0.0, 0.0), 0.0, radius_m=2.2)
        self.assertEqual(feas_static["FWD"]["status"], "occupied")
        self.assertEqual(feas_static["FWD"]["blocked_by"], "wall")
        self.assertEqual(feas_static["FWD"]["safe_step_m"], 0.0)
        self.assertEqual(feas_static["BACK"]["status"], "observed_free")

        # 无静态墙但有横穿行人经过 FWD 走廊 -> blocked_by="dynamic"
        open_grid = _make_open_floor_grid(half_cells=40, res=0.10)
        crossing_ped = EgoDynamicOverlay(
            track_id="T_CROSS",
            xyz_m=(0.75, -0.40, 0.0),
            vel_xyz_mps=(0.0, 0.80, 0.0),
            radius_m=0.30,
        )
        feas_dyn = compute_action_feasibility(
            open_grid, [crossing_ped], (0.0, 0.0, 0.0), 0.0, radius_m=3.5
        )
        self.assertEqual(feas_dyn["FWD"]["status"], "occupied")
        self.assertEqual(feas_dyn["FWD"]["blocked_by"], "dynamic")
        self.assertEqual(feas_dyn["FWD"]["safe_step_m"], 0.0)

    def test_12_actions_turning_circle_and_back_displacement_consistency(self) -> None:
        self.assertEqual(len(DIRECTION_ACTIONS), 12)
        self.assertIn("TURN_LEFT", DIRECTION_ACTIONS)
        self.assertIn("TURN_RIGHT", DIRECTION_ACTIONS)
        self.assertEqual(PACE_PROFILES["urgent"], {"step_m": 1.0, "speed_mps": 0.90})

        open_grid = _make_open_floor_grid(half_cells=35, res=0.10)
        feas_safe = compute_action_feasibility(
            open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=True
        )
        t_left = clamp_direction_action_to_safe_goal(
            "TURN_LEFT", "normal", {}, (0.0, 0.0, 0.0), 0.0, action_feasibility=feas_safe, turning_circle_safe=True
        )
        self.assertEqual(t_left["mode"], "turn")
        self.assertEqual(t_left["yaw_deg"], 45.0)

        feas_tight = compute_action_feasibility(
            open_grid, (), (0.0, 0.0, 0.0), 0.0, turning_circle_safe=False
        )
        t_right_blocked = clamp_direction_action_to_safe_goal(
            "TURN_RIGHT", "normal", {}, (0.0, 0.0, 0.0), 0.0, action_feasibility=feas_tight, turning_circle_safe=False
        )
        self.assertEqual(t_right_blocked["mode"], "hold")
        self.assertEqual(t_right_blocked["reason"], "turning_circle_unsafe")

        # BACK 物理位移与 forward_mps * duration_s 严格一致
        for pace in VALID_PACES:
            back = clamp_direction_action_to_safe_goal(
                "BACK", pace, {}, (0.0, 0.0, 0.0), 0.0, action_feasibility=feas_safe
            )
            self.assertEqual(back["mode"], "maneuver")
            self.assertEqual(back["direction"], "BACK")
            self.assertAlmostEqual(
                back["step_m"],
                round(abs(back["forward_mps"]) * back["duration_s"], 3),
                places=3,
            )


class TestS1ContextSignalsAndHedgedDispatch(unittest.TestCase):
    """验证 S1 12 动作上下文裁剪、严格协议解析及多槽位对冲异步并发正确性。"""

    def test_direction12_omits_redundant_sectors_and_strict_verdict_parsing(self) -> None:
        builder = ThreeSegmentContextBuilder(action_schema="direction12")
        feas = {
            "FWD": {"status": "observed_free", "safe_m": 1.6, "ttc": None, "blk": None},
            "HOLD": {"status": "observed_free", "ok": True},
        }
        bundle = builder.build_bundle(
            topology_summary={"floors": ["F1"]},
            submap_summary={"pose_revision": 2},
            intent_context=S1IntentContext(
                mission_mode="NAVIGATE",
                target_hint="red sofa",
                stop_dist_m=1.2,
                ignore_checked=("obj_01",),
            ),
            sector_clearance_m={"front": 2.0, "left": 1.0, "right": 1.0, "back": 2.0},
            sector8_clearance_m={"FWD": 2.0},
            action_feasibility=feas,
            mode_progress={"mission_mode": "NAVIGATE", "elapsed_s": 3.5, "scanned_yaw_deg": 0.0},
            stamp_ns=500,
        )
        for act in DIRECTION_ACTIONS:
            self.assertIn(act, bundle.prefix_a_frozen)
        for sig in VALID_S1_SIGNALS:
            self.assertIn(sig, bundle.prefix_a_frozen)
        tail = json.loads(bundle.delta_tail_text)
        self.assertIn("action_feasibility", tail)
        self.assertIn("mode_progress", tail)
        self.assertNotIn("sector_clearance_m", tail)
        self.assertNotIn("sector8_clearance_m", tail)

        # 严格校验非布尔 escalate、非法 pace 与非法 signal
        bad_esc = parse_fast_selector_verdict('{"act":"FWD","pace":"normal","escalate":"false"}')
        self.assertEqual(bad_esc.reason_code, "invalid_escalate_type")
        self.assertIsNone(bad_esc.direction_act)

        bad_pace = parse_fast_selector_verdict('{"act":"FWD","pace":"turbo"}')
        self.assertTrue(bad_pace.reason_code.startswith("invalid_pace:"))
        self.assertIsNone(bad_pace.direction_act)

        bad_sig = parse_fast_selector_verdict('{"act":"HOLD","pace":"normal","signal":"EXPLODE"}')
        self.assertTrue(bad_sig.reason_code.startswith("invalid_signal:"))

        good = parse_fast_selector_verdict(
            '{"act":"TURN_LEFT","pace":"cautious","signal":"NEED_INSPECT","signal_note":"check sofa","reason":"occluded"}',
            frame_seq=12,
        )
        self.assertEqual(good.direction_act, "TURN_LEFT")
        self.assertEqual(good.pace, "cautious")
        self.assertEqual(good.signal, "NEED_INSPECT")
        self.assertEqual(good.signal_note, "check sofa")
        self.assertTrue(good.escalate)

    def test_multi_hedge_never_forges_seq_and_straggler_cannot_mutate_watermark(self) -> None:
        # 1. max_hedges=3 且帧 100 胜出后，绝不伪造 101/102；随后帧 101 不得被误判过期
        disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=10.0, max_hedges=3, timeout_s=1.0),
            request_fn=lambda _m, slot, _seq, _c: (
                '{"act":"FWD","pace":"normal","signal":"NONE","reason":"ok"}'
                if slot == 0
                else ""
            ),
        )
        out_100 = disp.dispatch_epoch(lambda _s, _q: [], base_frame_seq=100)
        self.assertIsNotNone(out_100.verdict)
        self.assertEqual(out_100.winner_frame_seq, 100)
        self.assertEqual(disp.last_accepted_seq, 100)

        out_101 = disp.dispatch_epoch(lambda _s, _q: [], base_frame_seq=101)
        self.assertIsNotNone(out_101.verdict)
        self.assertEqual(out_101.winner_frame_seq, 101)
        self.assertEqual(disp.last_accepted_seq, 101)
        disp.close()

        # 2. 超时关闭后的迟到掉队线程绝不能事后篡改 last_accepted_seq
        straggler_release = threading.Event()
        straggler_done = threading.Event()

        def _straggler_fn(_msgs, _slot, _seq, _cancel):
            straggler_release.wait(timeout=1.0)
            straggler_done.set()
            return '{"act":"HOLD","pace":"cautious","signal":"ANOMALY","reason":"late"}'

        late_disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=0.08),
            request_fn=_straggler_fn,
        )
        try:
            out_timeout = late_disp.dispatch_epoch(lambda _s, _q: [], base_frame_seq=55)
            self.assertIsNone(out_timeout.verdict)
            self.assertEqual(late_disp.last_accepted_seq, 0)
            straggler_release.set()
            self.assertTrue(straggler_done.wait(timeout=1.0))
            time.sleep(0.03)
            self.assertEqual(late_disp.last_accepted_seq, 0)
        finally:
            late_disp.close()

    def test_nonblocking_submit_epoch_async_poll_and_commit_executed_seq(self) -> None:
        release = threading.Event()

        def _slow_valid(_msgs, _slot, _seq, _cancel):
            release.wait(timeout=0.5)
            return '{"act":"DIAG_RIGHT","pace":"urgent","signal":"SUBGOAL_DONE","signal_note":"clear"}'

        disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=5.0, max_hedges=2, timeout_s=1.0),
            request_fn=_slow_valid,
        )
        try:
            t0 = time.perf_counter()
            disp.submit_epoch_async(
                frame_supplier=lambda _slot: ([{"role": "user", "content": "f20"}], 20, 12.34),
                action_epoch=3,
                state_epoch=20,
                base_frame_seq=20,
            )
            submit_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(submit_ms, 50.0)
            release.set()

            outcome = None
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and outcome is None:
                outcome = disp.poll_latest_outcome()
                if outcome is None:
                    time.sleep(0.01)

            self.assertIsNotNone(outcome)
            assert outcome is not None and outcome.verdict is not None
            self.assertEqual(outcome.verdict.direction_act, "DIAG_RIGHT")
            self.assertEqual(outcome.verdict.signal, "SUBGOAL_DONE")
            self.assertEqual(disp.last_accepted_seq, 20)
            self.assertEqual(disp.last_executed_seq, 0)

            disp.commit_executed_obs_seq(20)
            self.assertEqual(disp.last_executed_seq, 20)
        finally:
            release.set()
            disp.close()


class TestS2FourDCurationAndAppendOnlySession(unittest.TestCase):
    """验证 S2 4D 策展门控、builder 开关与只追加会话深拷贝隔离。"""

    def test_four_d_curation_strict_gates_dedup_sink_and_builder_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. include_four_d_curation_tools=False 必须彻底排除 4 个工具
            ledger_hidden = FourDCurationLedger()
            tools_off = build_agent_tools(
                daemon=_FakeWorld(Path(tmp)),
                active_target_getter=lambda: "desk",
                step_goal_fn=lambda _xy: {},
                step_primitives_fn=lambda _act, _n: {},
                curation_ledger=ledger_hidden,
                include_four_d_curation_tools=False,
            )
            names_off = {spec.name for spec, _ in tools_off}
            for name in ("label_4d_entity", "flag_map_ghost", "log_4d_event", "query_4d_events"):
                self.assertNotIn(name, names_off)

            # 2. 缺失 support_checker -> queued_pending_lidar_gate (allowed=False)
            tools_missing = build_agent_tools(
                daemon=_FakeWorld(Path(tmp)),
                active_target_getter=lambda: "desk",
                step_goal_fn=lambda _xy: {},
                step_primitives_fn=lambda _act, _n: {},
                curation_ledger=ledger_hidden,
                include_four_d_curation_tools=True,
            )
            by_missing = {spec.name: h for spec, h in tools_missing}
            r_queued = by_missing["flag_map_ghost"](
                ToolCall(
                    call_id="q1",
                    name="flag_map_ghost",
                    arguments={"xyz_m": [1.0, 2.0, 0.5], "ghost_kind": "disputed", "reason": "no_checker"},
                )
            )
            self.assertFalse(r_queued.payload["allowed"])
            self.assertEqual(r_queued.payload["status"], "queued_pending_lidar_gate")

            # 3. 空字典 {} 返回值同样必须拒绝；仅 checked=True 且零支撑才放行
            def _checker(xyz: tuple[float, float, float], _rad: float) -> dict:
                if xyz[0] < 0.0:
                    return {}
                if xyz[0] > 5.0:
                    return {"checked": True, "recent_close_hits": 4, "is_strong_static_support": True}
                return {"checked": True, "recent_close_hits": 0, "is_strong_static_support": False}

            def _failing_sink(_payload: dict) -> None:
                raise RuntimeError("sink_io_down")

            ledger = FourDCurationLedger(recent_lidar_support_fn=_checker, event_sink_fn=_failing_sink)
            tools = build_agent_tools(
                daemon=_FakeWorld(Path(tmp)),
                active_target_getter=lambda: "desk",
                step_goal_fn=lambda _xy: {},
                step_primitives_fn=lambda _act, _n: {},
                curation_ledger=ledger,
                include_four_d_curation_tools=True,
            )
            by_name = {spec.name: handler for spec, handler in tools}
            for name in ("label_4d_entity", "flag_map_ghost", "log_4d_event", "query_4d_events"):
                self.assertIn(name, by_name)
                self.assertIn("four_d", capabilities_for(name))

            # 无锚点 label_4d_entity 拒绝
            r_unanchored = by_name["label_4d_entity"](
                ToolCall(
                    call_id="u1",
                    name="label_4d_entity",
                    arguments={"label": "mystery", "movability": "unknown", "optical_trust": "solid"},
                )
            )
            self.assertTrue(r_unanchored.is_error)

            # 2D flag_map_ghost 拒绝
            r_2d = by_name["flag_map_ghost"](
                ToolCall(
                    call_id="g2d",
                    name="flag_map_ghost",
                    arguments={"xyz_m": [1.0, 2.0], "ghost_kind": "disputed", "reason": "bad_2d"},
                )
            )
            self.assertTrue(r_2d.is_error)

            # 空字典 {} support checker -> allowed=False
            r_empty_sup = by_name["flag_map_ghost"](
                ToolCall(
                    call_id="g_empty",
                    name="flag_map_ghost",
                    arguments={"xyz_m": [-1.0, 0.0, 0.5], "ghost_kind": "disputed", "reason": "empty_dict"},
                )
            )
            self.assertFalse(r_empty_sup.payload["allowed"])
            self.assertEqual(r_empty_sup.payload["status"], "rejected_by_lidar_gate")

            # checked=True 且 0 近距支撑 -> 放行
            r_ok = by_name["flag_map_ghost"](
                ToolCall(
                    call_id="g_ok",
                    name="flag_map_ghost",
                    arguments={
                        "xyz_m": [1.5, 2.0, 0.5],
                        "ghost_kind": "sky_nan",
                        "reason": "clear_sky",
                        "room_id": "F1_hall",
                        "floor_id": "F1",
                    },
                )
            )
            self.assertTrue(r_ok.payload["allowed"])
            self.assertEqual(r_ok.payload["status"], "approved_soft_retire")
            self.assertFalse(r_ok.payload["sink_ok"])

            # 事件时间窗内去重 + sink_ok=False 透传
            ev1 = by_name["log_4d_event"](
                ToolCall(
                    call_id="e1",
                    name="log_4d_event",
                    arguments={
                        "event_type": "fall",
                        "summary": "person fell",
                        "room_id": "F1_hall",
                        "floor_id": "F1",
                        "track_id": "T1",
                        "sim_time_s": 10.0,
                    },
                )
            )
            self.assertFalse(ev1.payload["deduplicated"])
            self.assertFalse(ev1.payload["sink_ok"])

            ev2 = by_name["log_4d_event"](
                ToolCall(
                    call_id="e2",
                    name="log_4d_event",
                    arguments={
                        "event_type": "fall",
                        "summary": "person fell",
                        "room_id": "F1_hall",
                        "floor_id": "F1",
                        "track_id": "T1",
                        "sim_time_s": 12.0,
                    },
                )
            )
            self.assertTrue(ev2.payload["deduplicated"])
            self.assertEqual(ev2.payload["event"]["repeat_count"], 2)

            # 增加更多记录并测试 room_id / floor_id 与统一 max_results 总预算上限
            by_name["label_4d_entity"](
                ToolCall(
                    call_id="l1",
                    name="label_4d_entity",
                    arguments={
                        "entity_id": "glass_1",
                        "label": "glass",
                        "movability": "static_structure",
                        "optical_trust": "transmissive_glass",
                        "room_id": "F1_hall",
                        "floor_id": "F1",
                    },
                )
            )
            by_name["log_4d_event"](
                ToolCall(
                    call_id="e3",
                    name="log_4d_event",
                    arguments={
                        "event_type": "spill",
                        "summary": "water spill",
                        "room_id": "F2_lab",
                        "floor_id": "F2",
                        "sim_time_s": 20.0,
                    },
                )
            )
            q_cap = by_name["query_4d_events"](
                ToolCall(
                    call_id="q_cap",
                    name="query_4d_events",
                    arguments={"room_id": "F1_hall", "floor_id": "F1", "max_results": 2},
                )
            )
            self.assertLessEqual(q_cap.payload["counts"]["total"], 2)
            for item in q_cap.payload["events"] + q_cap.payload["entity_labels"] + q_cap.payload["ghost_proposals"]:
                self.assertEqual(item.get("room_id"), "F1_hall")
                self.assertEqual(item.get("floor_id"), "F1")

    def test_append_only_session_deepcopy_immutability_and_intent_updates(self) -> None:
        session = AppendOnlySlowBrainSession("SYS_FROZEN", compaction_threshold_tokens=10_000)
        session.append_user_turn(
            "observe",
            image_parts=[{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc", "detail": "low"}}],
        )
        exported = session.export_forkable_prefix_messages()
        # 篡改导出副本内部的嵌套字典，内部 session.messages 必须丝毫不受影响
        exported[1]["content"][1]["image_url"]["detail"] = "tampered"
        exported[1]["content"].append({"type": "text", "text": "injected"})
        self.assertEqual(session.messages[1]["content"][1]["image_url"]["detail"], "low")
        self.assertEqual(len(session.messages[1]["content"]), 2)

        # clear_goal / clear_stop_dist / append_ignore_checked
        session.update_intent_context(
            mission_mode="NAVIGATE",
            goal_rel_m=(2.0, 1.0, 0.0),
            stop_dist_m=1.1,
            append_ignore_checked="chair_1",
        )
        session.update_intent_context(append_ignore_checked="chair_2", clear_goal=True, clear_stop_dist=True)
        intent = session.export_intent_context()
        self.assertIsNone(intent.goal_rel_m)
        self.assertIsNone(intent.stop_dist_m)
        self.assertEqual(intent.ignore_checked, ("chair_1", "chair_2"))


class TestPhase5RunnerIntegrationUpgrades(unittest.TestCase):
    """验证 Phase5EmbodiedLiveRunner 的 P0-3 仲裁、P1-11 静态栅格门、S1 信号与异步对冲泵。"""

    @staticmethod
    def _init_mailbox(run_dir: Path) -> tuple[Path, str]:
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

    def test_runner_p0_3_hold_wait_overrides_direction_act_fwd_and_commits_seq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = self._init_mailbox(run_dir)
            disp = HedgedFastDispatcher(
                config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=0.5),
                request_fn=lambda _m, _s, _q, _c: '{"act":"FWD","pace":"urgent"}',
            )
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Test P0-3",
                    planner=_StubSlowPlanner(),  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=False,
                    hedged_dispatcher=disp,
                    fast_action_schema="direction12",
                )
                # 即使局部扇区/可行性显示 FWD 空旷，只要上游四向净空将 YIELD_LEFT 收紧为 HOLD_WAIT，也必须强制 HOLD
                runner._latest_sector_clearance = {"front": 0.25, "left": 0.25, "right": 0.25, "back": 0.25}
                runner._latest_sector8_clearance = {"FWD": 3.0, "DIAG_LEFT": 2.0, "DIAG_RIGHT": 2.0}
                runner._latest_action_feasibility = {
                    "FWD": {"status": "observed_free", "safe_step_m": 2.0, "static_occ_dist_m": 3.0},
                }
                verdict = FastSelectorVerdict(
                    playbook_id="YIELD_LEFT",
                    risk=2,
                    direction_act="FWD",
                    pace="urgent",
                    reason_code="adversarial_fwd",
                    frame_seq=9,
                )
                res = runner._execute_preemption(run_id, verdict, active_goto=False)
                self.assertEqual(res["playbook_id"], "HOLD_WAIT")
                self.assertEqual(len(runner._preemption_events), 1)
                ev = runner._preemption_events[0]
                self.assertEqual(ev["clamped_goal"]["mode"], "hold")
                self.assertEqual(ev["clamped_goal"]["reason"], "upstream_hold_wait_override")
                # 绝不能向 mailbox 下发任何 goto 或向前 maneuver
                self.assertFalse((mailbox / "request.json").exists())
                self.assertEqual(disp.last_executed_seq, 9)
            finally:
                disp.close()

    def test_runner_execute_preemption_modes_local_waypoint_turn_and_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, run_id = self._init_mailbox(run_dir)
            receipts_path = mailbox / "receipts.jsonl"
            stop_evt = threading.Event()
            submitted_payloads: list[dict] = []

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
                            submitted_payloads.append(req)
                            ev = {
                                "goto": "waypoint_reached",
                                "yaw": "yaw_complete",
                                "maneuver": "maneuver_complete",
                            }.get(str(req.get("action")), "cancel_accepted")
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.01)

            disp = HedgedFastDispatcher(
                config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=0.5),
                request_fn=lambda _m, _s, _q, _c: '{"act":"CONT","pace":"normal"}',
            )
            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Test preemption modes",
                    planner=_StubSlowPlanner(),  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=False,
                    hedged_dispatcher=disp,
                    fast_action_schema="direction12",
                )
                grid = _make_open_floor_grid(half_cells=35, res=0.10, level_z_m=0.3)
                runner._latest_action_feasibility = compute_action_feasibility(
                    grid, (), (0.0, 0.0, 0.3), 0.0, turning_circle_safe=True
                )

                # 1. local_waypoint（DIAG_LEFT urgent）
                v_diag = FastSelectorVerdict(
                    playbook_id="YIELD_LEFT", risk=2, direction_act="DIAG_LEFT", pace="urgent", frame_seq=11
                )
                runner._execute_preemption(run_id, v_diag, active_goto=False)
                self.assertEqual(disp.last_executed_seq, 11)
                self.assertEqual(submitted_payloads[-1]["action"], "goto")
                self.assertEqual(runner._preemption_events[-1]["clamped_goal"]["speed_limit_mps"], 0.90)

                # 2. turn（TURN_LEFT）
                v_turn = FastSelectorVerdict(
                    playbook_id="HOLD_WAIT", risk=2, direction_act="TURN_LEFT", pace="normal", frame_seq=12
                )
                runner._execute_preemption(run_id, v_turn, active_goto=False)
                self.assertEqual(disp.last_executed_seq, 12)
                self.assertEqual(submitted_payloads[-1]["action"], "yaw")

                # 3. maneuver（BACK）
                v_back = FastSelectorVerdict(
                    playbook_id="STEP_BACK", risk=2, direction_act="BACK", pace="cautious", frame_seq=13
                )
                runner._execute_preemption(run_id, v_back, active_goto=False)
                self.assertEqual(disp.last_executed_seq, 13)
                self.assertEqual(submitted_payloads[-1]["action"], "maneuver")
                self.assertLess(submitted_payloads[-1]["body_forward_mps"], 0.0)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)
                disp.close()

    def test_runner_curation_ledger_real_static_grid_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self._init_mailbox(run_dir)
            runner = Phase5EmbodiedLiveRunner(
                run_dir,
                task_instruction="Test P1-11",
                planner=_StubSlowPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
            )
            # 1. grid=None 时拒绝放行（checked=False）
            res_none = runner.curation_ledger.propose_ghost_removal(
                xyz_m=(1.0, 1.0, 0.3), ghost_kind="disputed", reason="no_grid"
            )
            self.assertFalse(res_none["allowed"])
            self.assertFalse(res_none["support_check"]["checked"])

            # 2. 注入真实 StaticFloorGrid：(1.0, 1.0) 有墙（cell (10, 10)），(2.5, 2.5) 为空地
            runner._latest_static_grid = _make_open_floor_grid(
                half_cells=35, res=0.10, level_z_m=0.3, occ_cells=((10, 10), (10, 11), (11, 10))
            )
            res_occ = runner.curation_ledger.propose_ghost_removal(
                xyz_m=(1.05, 1.05, 0.3), ghost_kind="disputed", reason="on_wall"
            )
            self.assertFalse(res_occ["allowed"])
            self.assertEqual(res_occ["gate_reason"], "blocked_by_recent_lidar_support")
            self.assertGreaterEqual(res_occ["support_check"]["recent_close_hits"], 3)

            res_free = runner.curation_ledger.propose_ghost_removal(
                xyz_m=(2.5, 2.5, 0.3), radius_m=0.4, ghost_kind="sky_nan", reason="empty_space"
            )
            self.assertTrue(res_free["allowed"])
            self.assertEqual(res_free["status"], "approved_soft_retire")
            self.assertEqual(res_free["support_check"]["recent_close_hits"], 0)

    def test_runner_s1_signal_cooldown_and_async_hedged_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox, expected_run_id = self._init_mailbox(run_dir)
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (110, 120, 130)).save(rgb_path)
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
                            time.sleep(0.02)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = req.get("action")
                            # 让第 1 个 goto 短暂延时以便测试主循环至少泵送并回收一次异步对冲帧
                            if act == "goto":
                                time.sleep(0.45)
                            ev = {
                                "goto": "waypoint_reached",
                                "stop": "stop_accepted",
                                "maneuver": "maneuver_complete",
                            }.get(str(act), "cancel_accepted")
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": expected_run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.02)

            disp = HedgedFastDispatcher(
                config=HedgedDispatchConfig(stagger_ms=10.0, max_hedges=2, timeout_s=0.8),
                request_fn=lambda _m, _s, _q, _c: (
                    '{"act":"CONT","pace":"normal","signal":"NEED_INSPECT","signal_note":"table_far"}'
                ),
            )
            planner = _StubSlowPlanner()
            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Inspect office desk",
                    planner=planner,  # type: ignore[arg-type]
                    run_yield_drill=False,
                    stop_on_exit=True,
                    enable_fast_preemption=True,
                    hedged_dispatcher=disp,
                    fast_action_schema="direction12",
                    fast_selector_hz=5.0,
                    snapshot_fn=lambda _tag: {
                        "products": {
                            "rgb": str(rgb_path),
                            "height_charts": [{"z_center_m": 0.3, "candidates": [{"id": "F1", "xy": [1.2, 0.0], "z": 0.3}]}],
                        }
                    },
                )
                # 先验证 _record_s1_signal 2.5s 冷却去重
                v1 = FastSelectorVerdict(
                    playbook_id="CONT", risk=0, direction_act="CONT", signal="NEED_INSPECT", signal_note="n1", frame_seq=1
                )
                v2 = FastSelectorVerdict(
                    playbook_id="CONT", risk=0, direction_act="CONT", signal="NEED_INSPECT", signal_note="n2", frame_seq=2
                )
                v3 = FastSelectorVerdict(
                    playbook_id="HOLD_WAIT", risk=2, direction_act="HOLD", signal="ANOMALY", signal_note="blocked", frame_seq=3
                )
                self.assertTrue(runner._record_s1_signal(v1))
                self.assertFalse(runner._record_s1_signal(v2))
                self.assertTrue(runner._record_s1_signal(v3))
                self.assertEqual(len(runner._pending_s1_signals), 2)

                report = runner.run(max_steps=3)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)
                disp.close()

            self.assertEqual(report["terminal_status"], "stop_claim")
            self.assertEqual(runner._pending_s1_signals, [])
            self.assertGreaterEqual(runner.slow_session.stats()["turn_count"], 2)
            # 第 1 步 S2 应收到预设信号，后续异步对冲泵也应至少完成 1 帧
            self.assertTrue(any(ev.get("kind") == "s1_signal" for ev in planner.calls[0]["dynamic_events"]))
            self.assertGreaterEqual(report["fast_selector"]["submitted_frames"], 1)
            self.assertIsNotNone(runner._latest_fast_bundle_snapshot)
            self.assertTrue(runner._latest_action_feasibility)


if __name__ == "__main__":
    unittest.main()
