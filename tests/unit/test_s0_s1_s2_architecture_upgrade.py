"""S0/S1/S2 架构升级单元测试：8 扇区钳位、对冲 Fork、4D 策展工具与只追加会话。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np

from embodied_navigation.agent.adapters.ego_bev_renderer import (
    StaticFloorGrid,
    clamp_direction_action_to_safe_goal,
    compute_sector8_clearances,
)
from embodied_navigation.agent.contracts.fast_harness import (
    DIRECTION_ACTIONS,
    S1IntentContext,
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


class _FakeWorld:
    def __init__(self, out_dir: Path) -> None:
        self.output_dir = out_dir
        self.frames_dir = out_dir / "frames"
        self.vision_has_seg = False
        self.vision_backend = "none"


class TestS0Sector8AndClamping(unittest.TestCase):
    def test_compute_sector8_clearances_and_clamping(self) -> None:
        # 机器人位于原点朝 +x；在前方 0.35m（FWD）与斜左 1.0m（DIAG_LEFT）放障碍
        res = 0.05
        cells = [
            (int(0.35 / res), 0),          # FWD ~0.375m（触发防撞墙 < 0.45m）
            (int(0.75 / res), int(0.75 / res)),  # DIAG_LEFT ~1.09m（>= 0.80m 可绕行）
            (int(-2.0 / res), 0),          # BACK ~1.975m
        ]
        ix = np.array([c[0] for c in cells], dtype=np.int32)
        iy = np.array([c[1] for c in cells], dtype=np.int32)
        code = np.ones(len(cells), dtype=np.int32)
        grid = StaticFloorGrid(ix=ix, iy=iy, code=code, resolution_m=res, level_z_m=0.0)

        sec8, min_clr = compute_sector8_clearances(grid, (0.0, 0.0, 0.0), 0.0, radius_m=5.0)
        self.assertEqual(set(sec8.keys()), {
            "FWD", "DIAG_LEFT", "DIAG_RIGHT", "LEFT", "RIGHT", "BACK_LEFT", "BACK_RIGHT", "BACK",
        })
        self.assertIsNotNone(sec8["FWD"])
        self.assertLess(sec8["FWD"], 0.45)
        self.assertIsNotNone(sec8["DIAG_LEFT"])
        self.assertGreater(sec8["DIAG_LEFT"], 0.90)
        self.assertIsNone(sec8["DIAG_RIGHT"])
        self.assertEqual(min_clr, sec8["FWD"])

        # FWD 被挡时自动偏转至 DIAG_LEFT，并按 clear_m - 0.45 钳位步长
        redirected = clamp_direction_action_to_safe_goal(
            "FWD", "normal", sec8, (0.0, 0.0, 0.0), 0.0
        )
        self.assertEqual(redirected["mode"], "local_waypoint")
        self.assertEqual(redirected["redirected_from"], "FWD")
        self.assertEqual(redirected["direction"], "DIAG_LEFT")
        self.assertAlmostEqual(redirected["step_m"], sec8["DIAG_LEFT"] - 0.45, places=2)

        # 全向被围死时安全降级为 HOLD
        enclosed = {k: 0.30 for k in sec8}
        hold = clamp_direction_action_to_safe_goal(
            "FWD", "urgent", enclosed, (0.0, 0.0, 0.0), 0.0
        )
        self.assertEqual(hold["mode"], "hold")
        self.assertEqual(hold["reason"], "all_adjacent_blocked")

        # 后退输出有界倒车机动
        back = clamp_direction_action_to_safe_goal(
            "BACK", "cautious", sec8, (0.0, 0.0, 0.0), 0.0
        )
        self.assertEqual(back["mode"], "maneuver")
        self.assertLess(back["forward_mps"], 0.0)
        self.assertLessEqual(back["duration_s"], 0.8)

    def test_fast_probe_uses_sector8_escape_flag(self) -> None:
        probe = LocalFastProbe(robot_radius_m=0.30, preempt_clearance_m=0.55)
        sig = probe.probe(
            stamp_ns=1_000_000_000,
            robot_xyz=(0.0, 0.0, 0.0),
            sector8_clearance_m={
                "FWD": 0.40,
                "DIAG_LEFT": 2.40,
                "DIAG_RIGHT": 1.10,
                "LEFT": None,
                "RIGHT": 0.90,
                "BACK_LEFT": 1.50,
                "BACK_RIGHT": 1.20,
                "BACK": 2.00,
            },
        )
        self.assertEqual(sig.level, "preempt")
        self.assertEqual(sig.min_clearance_m, 0.4)
        self.assertIn("escape:LEFT", sig.flags)


class TestS1ContextAndHedgedDispatch(unittest.TestCase):
    def test_direction8_context_bundle_prefix_b_stability_and_dual_parse(self) -> None:
        builder = ThreeSegmentContextBuilder(action_schema="direction8")
        intent = S1IntentContext(
            mission_mode="PATROL_WATCH",
            intent_brief="留意摔倒与危险品倾倒",
            watch_rules=("fall=>escalate",),
        )
        b1 = builder.build_bundle(
            topology_summary={"floors": ["F1"]},
            submap_summary={"pose_revision": 3, "dynamic_track_count": 1},
            intent_context=intent,
            sector8_clearance_m={"FWD": 1.8, "DIAG_LEFT": 2.2},
            stamp_ns=100,
        )
        b2 = builder.build_bundle(
            topology_summary={"floors": ["F1"]},
            submap_summary={"pose_revision": 3, "dynamic_track_count": 1},
            intent_context=intent,
            sector8_clearance_m={"FWD": 1.5, "DIAG_LEFT": 2.1},
            stamp_ns=200,
        )
        self.assertEqual(b1.prefix_a_frozen, b2.prefix_a_frozen)
        self.assertEqual(b1.prefix_b_warm, b2.prefix_b_warm)
        self.assertIn("PATROL_WATCH", b1.prefix_b_warm)
        for act in DIRECTION_ACTIONS:
            self.assertIn(act, b1.prefix_a_frozen)

        v_new = parse_fast_selector_verdict(
            '{"act":"DIAG_LEFT","pace":"cautious","escalate":true,"reason":"ped_close"}',
            frame_seq=7,
        )
        self.assertEqual(v_new.direction_act, "DIAG_LEFT")
        self.assertEqual(v_new.pace, "cautious")
        self.assertTrue(v_new.escalate)
        self.assertEqual(v_new.playbook_id, "YIELD_LEFT")

        v_old = parse_fast_selector_verdict(
            '{"playbook_id":"HOLD_WAIT","risk":2,"reason_code":"legacy_ok"}',
            frame_seq=8,
        )
        self.assertEqual(v_old.playbook_id, "HOLD_WAIT")
        self.assertEqual(v_old.risk, 2)
        self.assertIsNone(v_old.direction_act)

    def test_hedged_dispatcher_overtake_failover_and_stale_drop(self) -> None:
        # 1. 慢槽位 S0 被快槽位 S1 超车且不阻塞返回
        def slow_slot0(_msgs, slot, _seq, cancel_ev):
            if slot == 0:
                cancel_ev.wait(timeout=1.5)
                return '{"act":"CONT","pace":"normal","escalate":false,"reason":"late_s0"}'
            return '{"act":"DIAG_RIGHT","pace":"urgent","escalate":false,"reason":"fast_s1"}'

        disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=40.0, max_hedges=3, timeout_s=2.0),
            request_fn=slow_slot0,
        )
        t0 = time.perf_counter()
        out = disp.dispatch_epoch(lambda slot, seq: [{"role": "user", "content": f"s{slot}:{seq}"}])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNotNone(out.verdict)
        self.assertTrue(out.overtook_slot0)
        self.assertEqual(out.winner_slot, 1)
        self.assertEqual(out.verdict.direction_act, "DIAG_RIGHT")
        self.assertLess(elapsed_ms, 800.0)

        # 2. 坏 JSON 自动由下一对冲槽位无感接管（First-Valid-Wins）
        def bad_slot0(_msgs, slot, _seq, _cancel):
            if slot == 0:
                return "{not valid json!!!"
            return '{"act":"HOLD","pace":"cautious","escalate":true,"reason":"fallback_s1"}'

        disp_bad = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=20.0, max_hedges=2, timeout_s=1.0),
            request_fn=bad_slot0,
        )
        out_bad = disp_bad.dispatch_epoch(lambda _s, _q: [])
        self.assertIsNotNone(out_bad.verdict)
        self.assertEqual(out_bad.winner_slot, 1)
        self.assertEqual(out_bad.verdict.direction_act, "HOLD")
        self.assertTrue(out_bad.verdict.escalate)

        # 3. 显式传入过期 base_frame_seq <= last_executed_seq 时丢弃
        stale_disp = HedgedFastDispatcher(
            config=HedgedDispatchConfig(stagger_ms=0.0, max_hedges=1, timeout_s=1.0),
            request_fn=lambda _m, _s, _q, _c: '{"act":"FWD","pace":"normal","escalate":false}',
        )
        ok_first = stale_disp.dispatch_epoch(lambda _s, _q: [], base_frame_seq=10)
        self.assertIsNotNone(ok_first.verdict)
        stale_out = stale_disp.dispatch_epoch(lambda _s, _q: [], base_frame_seq=9)
        self.assertIsNone(stale_out.verdict)
        self.assertGreaterEqual(stale_out.dropped_stale_count, 1)


class TestS2FourDCurationAndAppendOnlySession(unittest.TestCase):
    def test_four_d_curation_tools_and_safety_gate(self) -> None:
        def support_checker(xyz: tuple[float, float, float], _rad: float) -> dict:
            if xyz[0] > 5.0:
                return {"recent_close_hits": 12, "is_strong_static_support": True}
            return {"recent_close_hits": 0, "is_strong_static_support": False}

        ledger = FourDCurationLedger(recent_lidar_support_fn=support_checker)
        with tempfile.TemporaryDirectory() as tmp:
            tools = build_agent_tools(
                daemon=_FakeWorld(Path(tmp)),
                active_target_getter=lambda: "box",
                step_goal_fn=lambda _xy: {},
                step_primitives_fn=lambda _act, _n: {},
                curation_ledger=ledger,
                include_four_d_curation_tools=True,
            )
            by_name = {spec.name: handler for spec, handler in tools}
            for name in ("label_4d_entity", "flag_map_ghost", "log_4d_event", "query_4d_events"):
                self.assertIn(name, by_name)
                self.assertIn("four_d", capabilities_for(name))

            # 标注实体
            r_lbl = by_name["label_4d_entity"](
                ToolCall(
                    call_id="c1",
                    name="label_4d_entity",
                    arguments={
                        "entity_id": "glass_wall_1",
                        "label": "shopfront glass",
                        "movability": "static_structure",
                        "optical_trust": "transmissive_glass",
                    },
                )
            )
            self.assertFalse(r_lbl.is_error)
            self.assertTrue(r_lbl.payload["ok"])

            # 近距强支撑墙体必须被门控拦下
            r_block = by_name["flag_map_ghost"](
                ToolCall(
                    call_id="c2",
                    name="flag_map_ghost",
                    arguments={"xyz_m": [8.0, 1.0, 0.5], "ghost_kind": "disputed", "reason": "suspect"},
                )
            )
            payload_block = r_block.payload
            self.assertFalse(payload_block["allowed"])
            self.assertEqual(payload_block["proposal"]["gate_reason"], "blocked_by_recent_lidar_support")

            # 无强支撑天空/争议残影允许软清退提案
            r_allow = by_name["flag_map_ghost"](
                ToolCall(
                    call_id="c3",
                    name="flag_map_ghost",
                    arguments={"xyz_m": [1.0, 2.0, 1.5], "ghost_kind": "sky_nan", "reason": "ped_afterimage"},
                )
            )
            self.assertTrue(r_allow.payload["allowed"])

            # 记录并查询事件
            r_ev = by_name["log_4d_event"](
                ToolCall(
                    call_id="c4",
                    name="log_4d_event",
                    arguments={
                        "event_type": "fall",
                        "summary": "红衣行人在一楼大厅摔倒",
                        "room_id": "F1_lobby",
                        "floor_id": "F1",
                        "severity": "critical",
                    },
                )
            )
            self.assertFalse(r_ev.is_error)

            r_q = by_name["query_4d_events"](
                ToolCall(
                    call_id="c5",
                    name="query_4d_events",
                    arguments={"event_type": "fall", "room_id": "F1_lobby", "text_query": "红衣"},
                )
            )
            q_data = r_q.payload
            self.assertEqual(q_data["counts"]["events"], 1)
            self.assertEqual(q_data["events"][0]["severity"], "critical")

    def test_append_only_slow_session_prefix_identity_and_compaction(self) -> None:
        session = AppendOnlySlowBrainSession(
            "SYS_FROZEN",
            compaction_threshold_tokens=10_000,
        )
        session.append_user_turn("turn 1 text")
        snap1 = session.export_forkable_prefix_messages()
        session.append_assistant_and_tool_results(
            {"role": "assistant", "content": "calling query_world"},
            [{"role": "tool", "tool_call_id": "tc1", "content": '{"ok":true}'}],
        )
        snap2 = session.export_forkable_prefix_messages()
        # 严格只追加：既有前缀对象与内容逐条字节级不变
        self.assertEqual(snap2[: len(snap1)], snap1)
        self.assertGreater(len(snap2), len(snap1))

        # 意图更新不破坏历史消息
        intent = session.update_intent_context(mission_mode="FOLLOW", follow_track_id="T2")
        self.assertEqual(intent.mission_mode, "FOLLOW")
        self.assertEqual(session.export_forkable_prefix_messages(), snap2)

        # 未达阈值不压缩；达到阈值后执行一次性检查点压缩
        session.record_usage(prompt_tokens=5_000, cache_hit_tokens=4_500)
        self.assertFalse(session.maybe_compact("summary_too_early"))
        session.record_usage(prompt_tokens=12_000, cache_hit_tokens=11_500)
        self.assertTrue(session.maybe_compact("checkpoint summary"))
        self.assertEqual(session.compaction_count, 1)
        self.assertEqual(len(session.messages), 3)
        self.assertEqual(session.messages[0]["content"], "SYS_FROZEN")


if __name__ == "__main__":
    unittest.main()
