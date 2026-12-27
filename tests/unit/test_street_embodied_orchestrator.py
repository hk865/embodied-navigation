"""街区单指令具身闭环编排器与 S2->S1/4D 可选字段契约的离线单元测试。"""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import (
    TaskDecision,
    ingest_s2_curation_and_intent as streaming_ingest,
    parse_task_decision,
)
from embodied_navigation.agent.adapters.patrol_recovery import execute_patrol_self_recovery
from embodied_navigation.agent.adapters.street_embodied_orchestrator import (
    build_hedged_street_runner,
    ingest_s2_curation_and_intent,
)
from embodied_navigation.agent.runtime.append_only_slow_session import AppendOnlySlowBrainSession
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.hedged_fast_dispatch import HedgedFastDispatcher
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.simulation.street.native import run_go2

REPO_ROOT = Path(__file__).resolve().parents[2]


class StreetEmbodiedOrchestratorTests(unittest.TestCase):
    """验证单指令闭环决策解析、4D 台账落盘、对冲运行器装配与 CLI 入口。"""

    def test_parse_task_decision_optional_fields_and_invalid_entries(self) -> None:
        raw = json.dumps(
            {
                "action": "goto_candidate",
                "target_id": "F1",
                "mission_mode": "patrol_watch",
                "events_to_log": [
                    {"event_type": "fall", "summary": "Visitor fell near door", "severity": "critical"},
                    {"event_type": "hazard", "summary": "Wet floor", "severity": "unknown_lvl", "xyz": [1.2, 2.3, 0.0]},
                    {"event_type": "", "summary": "missing type"},
                    {"event_type": "signage", "summary": ""},
                    "not_a_dict",
                ],
                "ghost_flags": [
                    {"xyz": [3.5, -1.2, 0.4], "reason": "dynamic residue"},
                    {"xyz": [1.0, 2.0], "reason": "reject 2d"},
                    {"xyz": [float("nan"), 0.0, 0.0], "reason": "reject nan"},
                    {"xyz": [True, 0.0, 0.0], "reason": "reject bool"},
                ],
                "reason": "inspect storefront",
            }
        )
        decision = parse_task_decision(raw, valid_candidate_ids=("F1",))
        self.assertFalse(decision.fallback)
        self.assertEqual(decision.action, "goto_candidate")
        self.assertEqual(decision.mission_mode, "PATROL_WATCH")
        self.assertEqual(len(decision.events_to_log), 2)
        self.assertEqual(decision.events_to_log[0]["severity"], "critical")
        self.assertEqual(decision.events_to_log[1]["severity"], "info")
        self.assertEqual(decision.events_to_log[1]["xyz"], [1.2, 2.3, 0.0])
        self.assertEqual(decision.ghost_flags, ({"xyz": [3.5, -1.2, 0.4], "reason": "dynamic residue"},))
        serialized = decision.to_dict()
        self.assertEqual(serialized["mission_mode"], "PATROL_WATCH")
        self.assertEqual(len(serialized["events_to_log"]), 2)
        self.assertEqual(len(serialized["ghost_flags"]), 1)

        # 非法 mission_mode 与缺省字段应保持向后兼容。
        legacy = parse_task_decision(
            json.dumps({"action": "scan", "mission_mode": "BAD_MODE", "reason": "look around"})
        )
        self.assertFalse(legacy.fallback)
        self.assertIsNone(legacy.mission_mode)
        self.assertEqual(legacy.events_to_log, ())
        self.assertEqual(legacy.ghost_flags, ())
        legacy_dict = legacy.to_dict()
        self.assertNotIn("mission_mode", legacy_dict)
        self.assertNotIn("events_to_log", legacy_dict)
        self.assertNotIn("ghost_flags", legacy_dict)

    def test_ingest_s2_curation_and_intent_updates_session_ledger_and_jsonl(self) -> None:
        self.assertIs(ingest_s2_curation_and_intent, streaming_ingest)

        def _static_gate(xyz: tuple[float, float, float], _radius_m: float) -> dict[str, object]:
            # 近距静态支撑拦截 x < 5 的提案，放行其余已验证空地。
            strong = xyz[0] < 5.0
            return {
                "checked": True,
                "grid_stale": False,
                "recent_close_hits": 2 if strong else 0,
                "is_strong_static_support": strong,
                "observed_free_cells": 6,
            }

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            runner = SimpleNamespace(
                run_dir=run_dir,
                slow_session=AppendOnlySlowBrainSession(),
                curation_ledger=FourDCurationLedger(recent_lidar_support_fn=_static_gate),
            )
            decision = TaskDecision(
                action="scan",
                mission_mode="APPROACH",
                events_to_log=(
                    {"event_type": "parcel_taken", "summary": "Parcel picked up at entrance", "severity": "warning"},
                ),
                ghost_flags=(
                    {"xyz": [2.0, 1.0, 0.2], "reason": "wall check"},
                    {"xyz": [8.0, 1.0, 0.2], "reason": "cleared ghost"},
                ),
            )
            summary = ingest_s2_curation_and_intent(
                runner,
                decision,
                step=3,
                sim_time_s=42.5,
                robot_xyz=[1.0, 2.0, 0.0],
                floor_id="F1",
            )
            self.assertEqual(summary["mission_mode"], "APPROACH")
            self.assertEqual(summary["events_logged"], 1)
            self.assertEqual(summary["ghost_flags_processed"], 2)
            self.assertEqual(runner.slow_session.export_intent_context().mission_mode, "APPROACH")

            queried = runner.curation_ledger.query_events(max_results=10)
            self.assertEqual(queried["counts"]["events"], 1)
            self.assertEqual(queried["counts"]["ghost_proposals"], 2)
            by_reason = {item["reason"]: item for item in runner.curation_ledger.ghost_proposals}
            self.assertFalse(by_reason["wall check"]["allowed"])
            self.assertEqual(by_reason["wall check"]["status"], "rejected_by_lidar_gate")
            self.assertTrue(by_reason["cleared ghost"]["allowed"])
            self.assertEqual(by_reason["cleared ghost"]["status"], "approved_soft_retire")

            lines = (run_dir / "agent_4d_events.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual(parsed[0]["kind"], "event")
            self.assertEqual(parsed[0]["step"], 3)
            self.assertEqual(parsed[0]["robot_xyz"], [1.0, 2.0, 0.0])
            self.assertEqual(parsed[1]["kind"], "ghost_flag")
            self.assertEqual(parsed[2]["kind"], "ghost_flag")

            # 非法 mission_mode 不应抛异常也不覆盖当前模式。
            noop_summary = ingest_s2_curation_and_intent(
                runner,
                TaskDecision(action="noop", mission_mode="INVALID"),
                step=4,
                sim_time_s=45.0,
                robot_xyz=[1.0, 2.0, 0.0],
                floor_id="F1",
            )
            self.assertIsNone(noop_summary["mission_mode"])
            self.assertEqual(runner.slow_session.export_intent_context().mission_mode, "APPROACH")

    def test_build_hedged_street_runner_configures_direction12_and_preemption(self) -> None:
        with TemporaryDirectory() as tmp:
            native_dir = Path(tmp) / "native"
            native_dir.mkdir()
            runner = build_hedged_street_runner(
                native_dir,
                task_instruction="巡逻商铺并报告异常",
                provider="deepseek_official",
                max_hedges=2,
                stagger_ms=100.0,
            )
            try:
                self.assertIsInstance(runner, Phase5EmbodiedLiveRunner)
                self.assertEqual(runner.context_builder.action_schema, "direction12")
                self.assertIsInstance(runner.hedged_dispatcher, HedgedFastDispatcher)
                self.assertEqual(runner.hedged_dispatcher.config.max_hedges, 2)
                self.assertEqual(runner.hedged_dispatcher.config.stagger_ms, 100.0)
                self.assertEqual(runner.pose_source, "livo_post_vio")
                self.assertTrue(runner.enable_fast_preemption)
                self.assertEqual(runner.preemption_min_hits, 2)
                assert runner.bridge.fast_probe is not None
                self.assertEqual(runner.bridge.fast_probe.stuck_watch_s, 3.5)
                self.assertEqual(runner.bridge.fast_probe.stuck_escalate_s, 6.5)
                self.assertTrue(runner.stop_on_exit)
                self.assertFalse(runner.run_yield_drill)
                self.assertIsNotNone(runner.ocr_backend)
            finally:
                assert runner.hedged_dispatcher is not None
                runner.hedged_dispatcher.close()

    def test_cli_help_and_native_mutually_exclusive_callbacks(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "scripts/run_street_embodied_agent.py", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--task", "--domain", "--scan-prefix", "--lio-prefix", "--max-hedges", "--stagger-ms"):
            self.assertIn(flag, proc.stdout)

        with self.assertRaises(ValueError):
            run_go2(
                domain=1,
                seconds=30,
                speed=0.5,
                scan_prefix=REPO_ROOT,
                lio_prefix=REPO_ROOT,
                request_stop=lambda _p: None,
                agent_runner=lambda _p: {},
            )

    def test_fast_probe_tracks_yaw_progress_and_resets_when_idle(self) -> None:
        probe = LocalFastProbe(stuck_watch_s=3.5, stuck_escalate_s=6.5)
        s0 = probe.probe(stamp_ns=0, robot_xyz=(0.0, 0.0, 0.0), robot_yaw_rad=0.0, motion_active=True)
        self.assertEqual(s0.stuck_duration_s, 0.0)
        s1 = probe.probe(
            stamp_ns=int(2.0e9), robot_xyz=(0.0, 0.0, 0.0), robot_yaw_rad=0.05, motion_active=True
        )
        self.assertAlmostEqual(s1.stuck_duration_s, 2.0, places=3)
        # 航向变化 >= 0.08 rad 时应视为有效进度并重置卡滞计时锚点。
        s2 = probe.probe(
            stamp_ns=int(2.5e9), robot_xyz=(0.0, 0.0, 0.0), robot_yaw_rad=0.10, motion_active=True
        )
        self.assertEqual(s2.stuck_duration_s, 0.0)

        # 跨越 ±pi 边界时仍应按最小角差判断是否取得进展。
        probe.reset_stuck_timer(int(3.0e9), (0.0, 0.0, 0.0), math.pi - 0.03)
        s3 = probe.probe(
            stamp_ns=int(4.0e9),
            robot_xyz=(0.0, 0.0, 0.0),
            robot_yaw_rad=-math.pi + 0.02,
            motion_active=True,
        )
        self.assertAlmostEqual(s3.stuck_duration_s, 1.0, places=3)
        s4 = probe.probe(
            stamp_ns=int(5.0e9),
            robot_xyz=(0.0, 0.0, 0.0),
            robot_yaw_rad=-math.pi + 0.06,
            motion_active=True,
        )
        self.assertEqual(s4.stuck_duration_s, 0.0)

        # 非运动态应刷新锚点，避免慢脑思考或空闲等待累积虚假卡滞时长。
        s5 = probe.probe(
            stamp_ns=int(10.0e9),
            robot_xyz=(0.0, 0.0, 0.0),
            robot_yaw_rad=-math.pi + 0.06,
            motion_active=False,
        )
        self.assertEqual(s5.stuck_duration_s, 0.0)
        s6 = probe.probe(
            stamp_ns=int(10.5e9),
            robot_xyz=(0.0, 0.0, 0.0),
            robot_yaw_rad=-math.pi + 0.06,
            motion_active=True,
        )
        self.assertAlmostEqual(s6.stuck_duration_s, 0.5, places=3)

    def test_parse_self_recover_and_contacts_skips_malformed(self) -> None:
        raw = json.dumps(
            {
                "action": "self_recover",
                "recovery_strategy": "ESCAPE_OPEN_SECTOR",
                "contacts_to_send": [
                    {
                        "channel": "medical_emergency",
                        "urgency": "critical",
                        "message": "Person lying unresponsive near doorway",
                        "location_hint": "Main lobby",
                        "hold_position": True,
                    },
                    {
                        "channel": "operator",
                        "urgency": "unknown",
                        "message": "Minor obstacle noted",
                        "hold_position": "true",
                    },
                    {"channel": "invalid_channel", "urgency": "high", "message": "drop me"},
                    {"channel": "security_dispatch", "urgency": "high", "message": "   "},
                    "not_a_dict",
                ],
                "reason": "recover and notify",
            }
        )
        decision = parse_task_decision(raw)
        self.assertFalse(decision.fallback)
        self.assertEqual(decision.action, "self_recover")
        self.assertEqual(decision.recovery_strategy, "escape_open_sector")
        self.assertEqual(len(decision.contacts_to_send), 2)
        self.assertEqual(decision.contacts_to_send[0]["channel"], "medical_emergency")
        self.assertEqual(decision.contacts_to_send[0]["urgency"], "critical")
        self.assertTrue(decision.contacts_to_send[0]["hold_position"])
        self.assertEqual(decision.contacts_to_send[1]["urgency"], "normal")
        self.assertFalse(decision.contacts_to_send[1]["hold_position"])
        serialized = decision.to_dict()
        self.assertEqual(serialized["recovery_strategy"], "escape_open_sector")
        self.assertEqual(len(serialized["contacts_to_send"]), 2)

        bad_strat = parse_task_decision(
            json.dumps({"action": "self_recover", "recovery_strategy": "bogus"})
        )
        self.assertFalse(bad_strat.fallback)
        self.assertIsNone(bad_strat.recovery_strategy)
        self.assertNotIn("recovery_strategy", bad_strat.to_dict())
        self.assertNotIn("contacts_to_send", bad_strat.to_dict())

    def test_ingest_persists_dispatch_contacts_to_jsonl_runner_and_ledger(self) -> None:
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            runner = SimpleNamespace(
                run_dir=run_dir,
                slow_session=AppendOnlySlowBrainSession(),
                curation_ledger=FourDCurationLedger(),
                _dispatch_contacts=[],
            )
            decision = TaskDecision(
                action="stop_claim",
                contacts_to_send=(
                    {
                        "channel": "security_dispatch",
                        "urgency": "high",
                        "message": "Blocked fire exit corridor",
                        "location_hint": "East wing",
                        "hold_position": True,
                    },
                    {"channel": "bad", "urgency": "critical", "message": "ignore"},
                ),
            )
            summary = ingest_s2_curation_and_intent(
                runner,
                decision,
                step=7,
                sim_time_s=18.25,
                robot_xyz=[2.0, -1.0, 0.0],
                floor_id="F1",
            )
            self.assertEqual(summary["contacts_sent"], 1)
            self.assertEqual(len(runner._dispatch_contacts), 1)
            rec = runner._dispatch_contacts[0]
            self.assertTrue(rec["dispatch_id"].startswith("disp_7_0_"))
            self.assertEqual(rec["channel"], "security_dispatch")
            self.assertEqual(rec["urgency"], "high")
            self.assertTrue(rec["hold_position"])
            self.assertEqual(rec["robot_xyz"], [2.0, -1.0, 0.0])

            lines = (run_dir / "agent_dispatch_calls.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["dispatch_id"], rec["dispatch_id"])

            queried = runner.curation_ledger.query_events(max_results=10)
            self.assertEqual(queried["counts"]["events"], 1)
            self.assertEqual(queried["events"][0]["event_type"], "dispatch:security_dispatch")
            self.assertEqual(queried["events"][0]["severity"], "warning")

    def test_execute_patrol_self_recovery_open_sector_and_clear_blacklist(self) -> None:
        pulses: list[dict[str, object]] = []
        probe = LocalFastProbe()
        probe.probe(stamp_ns=0, robot_xyz=(0.0, 0.0, 0.0), robot_yaw_rad=0.0, motion_active=True)

        def _fake_pulse(
            _run_id: str,
            *,
            forward: float,
            yaw_rate: float,
            duration_s: float,
            pump_fast: bool,
        ) -> dict[str, object]:
            pulses.append(
                {
                    "forward": forward,
                    "yaw_rate": yaw_rate,
                    "duration_s": duration_s,
                    "pump_fast": pump_fast,
                }
            )
            return {"status": "completed", "success": True}

        runner = SimpleNamespace(
            _blacklist={"F1": 10},
            _consec_preempt_hits=3,
            _urgent_s1_wakeup=True,
            _latest_action_feasibility={
                "FWD": {"status": "blocked", "safe_step_m": 0.2},
                "LEFT": {"status": "observed_free", "safe_step_m": 1.6},
                "DIAG_RIGHT": {"status": "observed_free", "safe_step_m": 1.1},
                "BACK": {"status": "unknown", "safe_step_m": 2.5},
            },
            bridge=SimpleNamespace(fast_probe=probe),
            _run_maneuver_pulse=_fake_pulse,
        )

        rec_open = execute_patrol_self_recovery(runner, "run1", 2, "escape_open_sector")
        self.assertEqual(rec_open["status"], "recovered")
        self.assertTrue(rec_open["success"])
        self.assertEqual(rec_open["chosen_sector"], "LEFT")
        self.assertEqual(len(pulses), 1)
        self.assertEqual(pulses[0]["forward"], 0.0)
        self.assertEqual(pulses[0]["yaw_rate"], 0.15)
        self.assertEqual(runner._consec_preempt_hits, 0)
        self.assertFalse(runner._urgent_s1_wakeup)
        self.assertIsNone(probe._stuck_anchor_xyz)

        runner._consec_preempt_hits = 2
        runner._urgent_s1_wakeup = True
        rec_clear = execute_patrol_self_recovery(runner, "run1", 3, "clear_blacklist_replan")
        self.assertEqual(rec_clear["status"], "recovered")
        self.assertTrue(rec_clear["success"])
        self.assertEqual(rec_clear["chosen_sector"], "blacklist_cleared")
        self.assertEqual(runner._blacklist, {})
        self.assertEqual(runner._consec_preempt_hits, 0)
        self.assertFalse(runner._urgent_s1_wakeup)

    def test_cli_accepts_missing_task_with_generic_default(self) -> None:
        script_path = REPO_ROOT / "scripts" / "run_street_embodied_agent.py"
        spec = spec_from_file_location("run_street_embodied_agent_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        captured: dict[str, object] = {}

        def _fake_run(**kwargs: object) -> dict[str, object]:
            captured.update(kwargs)
            return {"ok": True}

        argv = [
            "run_street_embodied_agent.py",
            "--domain",
            "1",
            "--scan-prefix",
            str(REPO_ROOT),
            "--lio-prefix",
            str(REPO_ROOT),
        ]
        with patch.object(sys, "argv", argv), patch.object(
            mod, "run_single_prompt_street_episode", side_effect=_fake_run
        ):
            rc = mod.main()
        self.assertEqual(rc, 0)
        self.assertEqual(captured["task_instruction"], "执行日常巡查任务并保障现场人员安全。")


if __name__ == "__main__":
    unittest.main()
