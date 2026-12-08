from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    DEFAULT_PARITY_PROFILES,
    aggregate_dual_gate_metadata,
    build_academic_protocol,
    evaluate_subtask_parity,
    replay_run_directory,
)


class TestEvalHabitatScorerProtocol(unittest.TestCase):
    @staticmethod
    def _write_report(root: Path, dirname: str, report: dict) -> None:
        report_dir = root / dirname
        report_dir.mkdir(parents=True)
        (report_dir / "habitat_eval_report.json").write_text(
            json.dumps(report), encoding="utf-8"
        )

    def test_replay_honors_legacy_stretch_profile_fields(self) -> None:
        cases = (
            ("summary_parity_profile", {"parity_profile": "objectnav_v2_stretch"}, {}),
            ("summary_generic_name", {"name": "run_x", "parity_profile": "objectnav_v2_stretch"}, {}),
            ("summary_profile_definition", {"profile_definition": {
                "name": "objectnav_v2_stretch", "success_distance_m": 0.1,
            }}, {}),
            ("summary_radius_only", {"profile_definition": {"success_distance_m": 0.1}}, {}),
            ("report_run_config", {}, {"parity_profile": {
                "name": "objectnav_v2_stretch", "success_distance_m": 0.1,
            }}),
        )
        for name, summary, run_config in cases:
            with self.subTest(source=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                self._write_report(root, "episode", {
                    "benchmark": "objectnav_v2",
                    "scene_id": "00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                    "episode_id": "ep1",
                    "run_config": run_config,
                    "subtasks": [{
                        "subtask_id": "g1", "stop_called": True,
                        "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1,
                    }],
                })
                report = replay_run_directory(root)
            self.assertEqual(report["official_profile_name"], "objectnav_v2_stretch")
            self.assertEqual(report["official_success_distance_m"], 0.1)

    def test_default_objectnav_profile_and_dual_gate_metadata(self) -> None:
        self.assertEqual(DEFAULT_PARITY_PROFILES["objectnav_v2"], "hm3d_objectnav_v2")
        self.assertEqual(BENCHMARK_PROFILES["hm3d_objectnav_v2"].success_distance_m, 0.25)
        base = {"stop_called": True, "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}
        legacy = evaluate_subtask_parity(base, scene_id="00800-test")
        measured = evaluate_subtask_parity(
            {**base, "surface_distance_source": "measured_surface"}, scene_id="00800-test"
        )
        crash = evaluate_subtask_parity(
            {"surface_distance_source": "measured_surface",
             "termination_reason": "scene_initialization_failed"},
            scene_id="00800-test", scene_status="crashed",
        )
        self.assertEqual(
            legacy["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "center_fallback"},
        )
        self.assertEqual(
            measured["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "measured_surface"},
        )
        self.assertEqual(
            crash["metric_metadata"]["dual_gate_1_8m"]["surface_distance_source"], "no_evidence"
        )
        self.assertEqual(aggregate_dual_gate_metadata([crash])["surface_distance_source"], "no_evidence")
        self.assertEqual(
            aggregate_dual_gate_metadata([measured, legacy])["surface_distance_source"], "mixed"
        )

    def test_dual_gate_metadata_ignores_distanceless_crash(self) -> None:
        measured_row = {
            "subtask_id": "ep1_g1", "stop_called": True,
            "optimal_geodesic_m": 1.0, "traveled_m": 1.0,
            "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1,
            "surface_distance_source": "measured_surface",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_report(root, "ep1", {
                "benchmark": "objectnav_v2", "scene_id": "00800-test",
                "episode_id": "ep1", "status": "ok", "run_config": {},
                "subtasks": [measured_row],
            })
            self._write_report(root, "ep2", {
                "benchmark": "objectnav_v2", "scene_id": "00800-test",
                "episode_id": "ep2", "status": "crashed", "run_config": {},
                "subtasks": [{
                    "subtask_id": "ep2_g1", "valid_gt": True,
                    "termination_reason": "scene_initialization_failed",
                    "surface_distance_source": "measured_surface",
                }],
            })
            replay = replay_run_directory(root)
        column = replay["splits"]["all"]["overall"]["columns"]["vp_geo_0_25m"]
        self.assertEqual(column["sr_including_crashed"], 0.5)
        self.assertEqual(column["spl_including_crashed"], 0.5)
        self.assertEqual(
            replay["splits"]["all"]["overall"]["columns"]["dual_gate_1_8m"]
            ["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "measured_surface"},
        )

    def test_pre_execution_crash_has_no_stop_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_report(root, "ep0", {
                "benchmark": "objectnav_v2", "scene_id": "00800-test",
                "episode_id": "ep0", "status": "crashed",
                "error": "scene_initialization_failed", "run_config": {},
                "subtasks_count": 0, "subtasks": [],
            })
            replay = replay_run_directory(root)
        self.assertEqual(replay["academic_protocol"]["stop_event_source"], "no_stop_evidence")
        self.assertEqual(replay["academic_protocol"]["sample_scope"]["num_runs"], 1)

    def test_replay_mixed_coupling_and_duplicate_slots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "summary.json").write_text(json.dumps({
                "academic_protocol": {"view_memory_coupled": False},
            }), encoding="utf-8")
            reports = (
                ("a", "ep1", "source1", "ok",
                 {"strict_ingest_parity": True, "ingest_views": "surround4", "surround_mode": "separate4"},
                 [{"subtask_id": "g1", "stop_called": True, "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}]),
                ("b", "ep1__dup2", "source1", "ok",
                 {"strict_ingest_parity": True, "ingest_views": "front", "surround_mode": "none"},
                 [{"subtask_id": "g1", "stop_called": True, "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}]),
                ("c", "ep2", "ep2", "crashed",
                 {"strict_ingest_parity": True, "ingest_views": "surround4", "surround_mode": "separate4"},
                 []),
            )
            for dirname, episode_id, source_id, status, run_config, subtasks in reports:
                self._write_report(root, dirname, {
                    "benchmark": "objectnav_v2", "scene_id": "00800-test",
                    "episode_id": episode_id, "source_episode_id": source_id,
                    "status": status,
                    "error": "scene_initialization_failed" if status == "crashed" else "",
                    "run_config": run_config, "subtasks": subtasks,
                })
            replay = replay_run_directory(root)
        scope = replay["academic_protocol"]["sample_scope"]
        self.assertEqual(scope, {
            "num_episodes": 2, "num_runs": 3, "num_scenes": 1,
            "is_full_official_split": False,
        })
        self.assertEqual(replay["academic_protocol"]["stop_event_source"], "mixed")
        self.assertEqual(replay["academic_protocol"]["view_memory_coupled"], "mixed")

    def test_academic_protocol_counts_source_episodes_and_runs(self) -> None:
        runs = [
            {"scene_code": "00800", "episode_id": "ep1__run1", "source_episode_id": "ep1",
             "run_config": {"strict_ingest_parity": True, "ingest_views": "surround4"},
             "subtasks": [{"stop_called": True}]},
            {"scene_code": "00800", "episode_id": "ep1__run2", "source_episode_id": "ep1",
             "run_config": {"strict_ingest_parity": True, "ingest_views": "front"},
             "subtasks": [{"stop_called": True}]},
            {"scene_code": "00800", "episode_id": "ep2", "source_episode_id": "ep2",
             "run_config": {"strict_ingest_parity": True, "ingest_views": "front"},
             "subtasks": [{"stop_called": True}]},
        ]
        protocol = build_academic_protocol([], episode_runs=runs)
        self.assertEqual(protocol["sample_scope"]["num_episodes"], 2)
        self.assertEqual(protocol["sample_scope"]["num_runs"], 3)
        self.assertEqual(protocol["view_memory_coupled"], "mixed")
        self.assertFalse(protocol["comparable_to_unprivileged_leaderboard"])

    def test_scorer_cli_help_declares_profile_defaults(self) -> None:
        from scripts.eval_habitat_scorer import parse_args

        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exc:
            parse_args(["--help"])
        self.assertEqual(exc.exception.code, 0)
        help_text = " ".join(output.getvalue().split())
        self.assertIn("hm3d_objectnav_v2 (0.25 m)", help_text)
        self.assertIn("objectnav_v2_stretch for Stretch (0.1 m)", help_text)


if __name__ == "__main__":
    unittest.main()
