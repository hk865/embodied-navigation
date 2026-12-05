from __future__ import annotations

import contextlib
import gzip
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from embodied_navigation.agent.adapters.habitat_official_episodes import (
    OfficialEpisodeSpec,
    OfficialGoalObject,
    OfficialSubtaskGoal,
    _enrich_episode_record,
    _expand_goat_object_category_pool,
    evaluate_official_viewpoints_geodesic,
    export_episodes_manifest,
    load_official_episodes,
    official_subtask_to_private_gt,
    summarize_official_benchmark_records,
)
from embodied_navigation.agent.tools.habitat_scorer import (
    build_academic_protocol,
    evaluate_subtask_parity,
    replay_run_directory,
)


class _FakeShortestPath:
    def __init__(self) -> None:
        self.requested_start = [0.0, 0.0, 0.0]
        self.requested_end = [0.0, 0.0, 0.0]
        self.geodesic_distance = float("inf")


class _FakePathfinder:
    def find_path(self, path: _FakeShortestPath) -> bool:
        path.geodesic_distance = math.dist(path.requested_start, path.requested_end)
        return True


class TestEvalHabitatAcademicProtocol(unittest.TestCase):
    def _write_goat(self, root: Path) -> Path:
        path = root / "goat.json.gz"
        goals = [
            {
                "object_id": object_id,
                "object_category": "chair",
                "position": position,
                "view_points": [{"agent_state": {"position": viewpoint}}],
            }
            for object_id, position, viewpoint in (
                ("obj_target", [10.0, 0.0, 0.0], [9.9, 0.0, 0.0]),
                ("obj_wrong_same_cat", [0.0, 0.0, 0.0], [-0.1, 0.0, 0.0]),
            )
        ]
        payload = {
            "episodes": [{
                "episode_id": "goat_1",
                "scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                "start_position": [0.0, 0.0, 0.0],
                "start_rotation": [0.0, 0.0, 0.0, 1.0],
                "tasks": [
                    ["chair", "object", "obj_target"],
                    ["chair", "image", "obj_target"],
                    ["chair", "language", {"object_id": "obj_target", "lang_desc": "target chair"}],
                    ["chair", "description", {"object_id": "obj_target", "lang_desc": "target chair"}],
                ],
            }],
            "goals_by_category": {"TEEsavR23oF.basis.glb_chair": goals},
        }
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)
        return path

    def test_goat_category_pool_is_isolated_by_modality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            episodes = load_official_episodes(
                self._write_goat(Path(tmp)), benchmark="goat", stop_radius_m=0.25,
                goat_object_category_pool=True,
            )
        episodes = _expand_goat_object_category_pool(episodes, enabled=True)
        subtasks = episodes[0].subtasks
        self.assertEqual(
            {goal.object_id for goal in subtasks[0].goals},
            {"obj_target", "obj_wrong_same_cat"},
        )
        for subtask in subtasks[1:]:
            self.assertEqual([goal.object_id for goal in subtask.goals], ["obj_target"])

        fake_sim = types.SimpleNamespace(pathfinder=_FakePathfinder())
        fake_habitat = types.SimpleNamespace(ShortestPath=_FakeShortestPath)
        with mock.patch.dict(sys.modules, {"habitat_sim": fake_habitat}):
            for subtask in subtasks:
                private_gt = official_subtask_to_private_gt(subtasks)[subtask.subtask_id]
                for robot, expected in (([0.0, 0.0, 0.0], subtask.goal_type == "object"),
                                        ([10.0, 0.0, 0.0], True)):
                    proximity = evaluate_official_viewpoints_geodesic(
                        fake_sim, robot, subtask.goals, radius_m=0.25,
                    )
                    target = min(private_gt, key=lambda gt: math.dist(robot, gt.center_hab))
                    parity = evaluate_subtask_parity(
                        {
                            "subtask_id": subtask.subtask_id,
                            "stop_called": True,
                            "end_gt_geo_m": proximity["best_geodesic_m"],
                            "end_gt_euc_m": math.dist(robot, target.center_hab),
                        },
                        scene_id=episodes[0].scene_id,
                    )
                    self.assertEqual(parity["metrics"]["vp_geo_0_25m"]["sr"], float(expected))

    def test_default_profile_manifest_and_summary_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = export_episodes_manifest(
                [], Path(tmp) / "episodes.json", metadata={"benchmark": "objectnav_v2"},
            )
            manifest = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["official_profile_name"], "hm3d_objectnav_v2")
        self.assertEqual(manifest["official_success_distance_m"], 0.25)
        summary = summarize_official_benchmark_records(
            [], benchmark="objectnav_v2", total_target_episodes=0,
        )
        self.assertEqual(summary["official_profile_name"], "hm3d_objectnav_v2")
        self.assertEqual(summary["official_success_distance_m"], 0.25)
        self.assertEqual(summary["academic_protocol"]["sample_scope"]["num_episodes"], 0)

    def test_cli_default_help_and_stretch_switch(self) -> None:
        from scripts.run_habitat_official_benchmark import parse_args

        required = ["--benchmark", "objectnav_v2", "--episodes", "episodes.json.gz",
                    "--scene-dataset", "scene.json", "--output-dir", "out"]
        self.assertIsNone(parse_args(required).parity_profile)
        self.assertEqual(
            parse_args([*required, "--parity-profile", "objectnav_v2_stretch"]).parity_profile,
            "objectnav_v2_stretch",
        )
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exc:
            parse_args(["--help"])
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("hm3d_objectnav_v2 (0.25 m)", output.getvalue())
        self.assertIn("objectnav_v2_stretch for Stretch (0.1 m)", output.getvalue())

    def test_online_summary_uses_explicit_stop_and_unique_episode_scope(self) -> None:
        summary = summarize_official_benchmark_records(
            [{
                "status": "ok", "scene_id": "00800-test", "episode_id": "ep1",
                "run_config": {"strict_ingest_parity": True, "ingest_views": "surround4",
                               "surround_mode": "separate4"},
                "subtasks": [{"subtask_id": "ep1_g1", "stop_called": True,
                              "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1,
                              "surface_distance_source": "measured_surface"}],
            }],
            benchmark="objectnav_v2", total_target_episodes=1,
        )
        self.assertEqual(summary["academic_protocol"]["stop_event_source"], "explicit_env_stop")
        self.assertEqual(summary["academic_protocol"]["sample_scope"]["num_episodes"], 1)
        self.assertTrue(summary["academic_protocol"]["view_memory_coupled"])
        self.assertEqual(
            summary["dual_radius_summary"]["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "measured_surface"},
        )

    def test_episode_artifact_declares_protocol_and_profile(self) -> None:
        goal = OfficialGoalObject(
            object_id="obj_target", category="chair", position_hab=(1.0, 0.0, 0.0),
            view_points_hab=((0.9, 0.0, 0.0),),
        )
        subtask = OfficialSubtaskGoal(
            subtask_index=1, subtask_id="g1", target_category="chair", goal_type="object",
            instruction="find chair", goals=(goal,), stop_radius_m=0.25,
        )
        episode = OfficialEpisodeSpec(
            benchmark="objectnav_v2", episode_id="ep1", scene_id="00800-test", scene_code="00800",
            scene_dataset_config="", start_position_hab=(0.0, 0.0, 0.0),
            start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0), subtasks=(subtask,),
        )
        record = _enrich_episode_record(
            episode,
            {"subtasks": [{"subtask_id": "g1", "stop_called": True,
                           "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}]},
            resolved_scene="scene.glb",
            run_config={"parity_profile": {"name": "hm3d_objectnav_v2"},
                        "strict_ingest_parity": True, "ingest_views": "front", "surround_mode": "none"},
        )
        self.assertEqual(record["official_profile_name"], "hm3d_objectnav_v2")
        self.assertEqual(record["official_success_distance_m"], 0.25)
        self.assertEqual(record["academic_protocol"]["sample_scope"]["num_episodes"], 1)
        self.assertEqual(record["academic_protocol"]["stop_event_source"], "explicit_env_stop")
        self.assertEqual(
            record["dual_radius_summary"]["metric_metadata"]["dual_gate_1_8m"]["surface_distance_source"],
            "center_fallback",
        )

    def test_dual_gate_metadata_distinguishes_surface_and_center(self) -> None:
        base = {"stop_called": True, "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}
        legacy = evaluate_subtask_parity(base, scene_id="00800-test")
        measured = evaluate_subtask_parity(
            {**base, "surface_distance_source": "measured_surface"}, scene_id="00800-test",
        )
        self.assertEqual(
            legacy["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "center_fallback"},
        )
        self.assertEqual(
            measured["metric_metadata"]["dual_gate_1_8m"],
            {"diagnostic_only": True, "surface_distance_source": "measured_surface"},
        )

    def test_academic_protocol_counts_unique_episodes_and_coupling(self) -> None:
        rows = [
            {"scene_id": "00800-a", "scene_code": "00800", "episode_id": "ep1",
             "stop_event_source": "explicit_env_stop"},
            {"scene_id": "00800-a", "scene_code": "00800", "episode_id": "ep1",
             "stop_event_source": "explicit_env_stop"},
            {"scene_id": "00800-a", "scene_code": "00800", "episode_id": "ep2",
             "stop_event_source": "legacy_inferred"},
        ]
        protocol = build_academic_protocol(rows, run_configs=[{
            "strict_ingest_parity": True, "ingest_views": "surround4", "surround_mode": "separate4",
        }])
        self.assertEqual(protocol["sample_scope"], {
            "num_scenes": 1, "num_episodes": 2, "is_full_official_split": False,
        })
        self.assertEqual(protocol["stop_event_source"], "mixed")
        self.assertTrue(protocol["view_memory_coupled"])
        self.assertFalse(protocol["comparable_to_unprivileged_leaderboard"])
        explicit = build_academic_protocol([
            {"scene_id": "00800-a", "episode_id": "ep1", "stop_called": True},
        ])
        self.assertEqual(explicit["stop_event_source"], "explicit_env_stop")

    def test_replay_fills_protocol_for_historical_and_explicit_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({
                "official_profile_name": "hm3d_objectnav_v2",
                "official_success_distance_m": 0.25,
            }), encoding="utf-8")
            for episode_id, row in (
                ("legacy", {"termination_reason": "task_finished", "end_gt_geo_m": 0.1,
                            "end_gt_euc_m": 0.1}),
                ("explicit", {"stop_called": True, "end_gt_geo_m": 0.1, "end_gt_euc_m": 0.1}),
            ):
                report_dir = root / episode_id
                report_dir.mkdir()
                (report_dir / "habitat_eval_report.json").write_text(json.dumps({
                    "benchmark": "objectnav_v2",
                    "scene_id": "00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
                    "episode_id": episode_id,
                    "run_config": {"strict_ingest_parity": True, "ingest_views": "surround4",
                                   "surround_mode": "separate4"},
                    "subtasks": [{"subtask_id": f"{episode_id}_g1", **row}],
                }), encoding="utf-8")
            report = replay_run_directory(root)
        self.assertEqual(report["official_profile_name"], "hm3d_objectnav_v2")
        self.assertEqual(report["official_success_distance_m"], 0.25)
        self.assertEqual(report["academic_protocol"]["stop_event_source"], "mixed")
        self.assertEqual(report["academic_protocol"]["sample_scope"]["num_episodes"], 2)
        self.assertEqual(report["academic_protocol"]["sample_scope"]["num_scenes"], 1)
        self.assertTrue(report["academic_protocol"]["view_memory_coupled"])
        self.assertEqual(
            report["splits"]["all"]["overall"]["metric_metadata"]["dual_gate_1_8m"]["surface_distance_source"],
            "center_fallback",
        )


if __name__ == "__main__":
    unittest.main()
