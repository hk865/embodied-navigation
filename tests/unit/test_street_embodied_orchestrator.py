"""街区单指令具身闭环编排器与 S2->S1/4D 可选字段契约的离线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import (
    TaskDecision,
    ingest_s2_curation_and_intent as streaming_ingest,
    parse_task_decision,
)
from embodied_navigation.agent.adapters.street_embodied_orchestrator import (
    build_hedged_street_runner,
    ingest_s2_curation_and_intent,
)
from embodied_navigation.agent.runtime.append_only_slow_session import AppendOnlySlowBrainSession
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


if __name__ == "__main__":
    unittest.main()
