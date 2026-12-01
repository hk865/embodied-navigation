"""CPU fixtures for Habitat scoring evidence and planned-denominator reconciliation."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    eval_gt_proximity, render_reference_goal_image,
)
from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES, evaluate_subtask_parity, replay_run_directory,
)
from embodied_navigation.planning.exploration.habitat_memory_runner import HabitatObjectGT


class HabitatScoreEvidenceTests(unittest.TestCase):
    def test_instance_predicate_and_exact_path_pruning(self):
        def goal(name, euc, views):
            return HabitatObjectGT(name, "chair", (euc, 0, 0), (euc, 0, 0),
                                   tuple((v, 0, 0) for v in views))

        goals = [goal("a", 1.6, [5, 0.3, 2]), goal("b", 0.7, [2, 3])]
        queries = []
        def distance(sim, start, end):
            queries.append(end)
            return float(np.linalg.norm(np.asarray(start) - end))

        euc, geo, reached, best, flags = eval_gt_proximity(
            object(), (0, 0, 0), goals, 1.0, geodesic_dist_fn=distance,
        )
        self.assertEqual((euc, geo, best.object_id), (0.7, 0.3, "a"))
        self.assertFalse(reached)
        self.assertFalse(flags["dual_gate_1_0m"])
        self.assertTrue(flags["dual_gate_1_8m"])
        self.assertEqual(len(queries), 2)
        row = {"stop_called": True, "end_gt_geo_m": geo, "end_gt_euc_m": euc,
               "end_radius_flags": flags, "reached_by_radius": flags}
        compared = evaluate_subtask_parity(row, scene_id="00800")["metrics"]
        self.assertEqual(compared["dual_gate_1_0m"]["sr_bounds"], [0.0, 0.0])
        self.assertEqual(compared["dual_gate_1_0m"]["osr_bounds"], [0.0, 0.0])
        self.assertEqual(compared["dual_gate_1_8m"]["sr"], 1.0)

    def test_independent_legacy_minima_do_not_override_scored_miss(self):
        row = dict(stop_called=True, end_gt_geo_m=0.3, end_gt_euc_m=0.7)
        uncertain = evaluate_subtask_parity(row, scene_id="00800")["metrics"]["dual_gate_1_0m"]
        self.assertEqual(uncertain["sr"], 0)
        self.assertEqual(uncertain["sr_bounds"], [0, 1])
        row.update(stop_radius_m=1.0, sr=0)
        known = evaluate_subtask_parity(row, scene_id="00800")["metrics"]["dual_gate_1_0m"]
        self.assertEqual(known["sr_bounds"], [0, 0])

    def test_navmesh_projection_can_shorten_endpoint_bound(self):
        sim = SimpleNamespace(pathfinder=SimpleNamespace(snap_point=lambda p: (p[0], 0, p[2])))
        goal = HabitatObjectGT("a", "chair", (0, 0, 0), (0, 0, 0), ((0.2, 0, 0), (0, 1, 0)))
        _, geo, _, _, _ = eval_gt_proximity(
            sim, (0, 0, 0), [goal], 1, geodesic_dist_fn=lambda _, start, end: abs(end[0])
        )
        self.assertEqual(geo, 0.0)

    def test_unreachable_dynamic_start_remains_a_scored_failure(self):
        row = dict(valid_gt=True, stop_called=False, skipped_reason="unreachable_from_start")
        result = evaluate_subtask_parity(row, scene_id="00800")
        self.assertTrue(result["included"])
        self.assertEqual(result["outcome_bucket"], "unreachable_from_start")
        self.assertEqual(result["metrics"]["vp_geo_0_1m"]["sr"], 0)

    def test_rejected_invalid_claim_does_not_truncate_official_prefix(self):
        row = dict(first_stop_attempted=False, first_stop_status="not_attempted",
                   stop_called=False, reached_by_radius={"vp_geo_0_1m": True})
        parity = evaluate_subtask_parity(row, scene_id="00800",
                                         trace_audit={"finish_rejected_count": 1})
        metrics = parity["metrics"]["vp_geo_0_1m"]
        self.assertEqual(metrics["sr"], 0)
        self.assertEqual(metrics["osr_bounds"], [1, 1])

    def test_unreachable_first_stop_and_missing_prefix(self):
        row = {"first_stop_attempted": True, "stop_called": True,
               "first_stop_status": "unreachable", "first_stop_gt_geo_m": None,
               "end_gt_geo_m": 0.01, "min_gt_geo_m": 0.01,
               "reached_by_radius": {"vp_geo_0_25m": True}}
        metrics = evaluate_subtask_parity(row, scene_id="00800")["metrics"]["vp_geo_0_25m"]
        self.assertEqual(metrics["sr_bounds"], [0.0, 0.0])
        self.assertEqual(metrics["osr_bounds"], [0.0, 1.0])
        self.assertEqual(metrics["osr"], 0.0)

    def test_stretch_boundary_and_full_precision_first_stop(self):
        column = BENCHMARK_PROFILES["objectnav_v2_stretch"].column
        for radius, name in ((0.1, column), (0.25, "vp_geo_0_25m")):
            for distance, expected in ((radius, 0), (radius - 4e-7, 1)):
                row = {"first_stop_attempted": True, "first_stop_gt_geo_m": distance,
                       "first_stop_traveled_m": 2.123456789, "optimal_geodesic_m": 1.987654321}
                metrics = evaluate_subtask_parity(json.loads(json.dumps(row)), scene_id="00800")["metrics"][name]
                self.assertEqual(metrics["sr"], expected)
                self.assertEqual(metrics["spl"], expected * (1.987654321 / 2.123456789))

    def test_parity_record_preserves_measurements_and_absent_fields(self):
        flags = {"vp_geo_0_1m": True}
        row = dict(first_stop_attempted=True, first_stop_status="reachable",
                   first_stop_gt_geo_m=0.0999999994, first_stop_gt_euc_m=0.234567891,
                   first_stop_traveled_m=1.23456789, first_stop_radius_flags=flags,
                   first_stop_reached_by_radius=flags, reached_by_radius=flags,
                   end_radius_flags=flags, traveled_m=1.23456789)
        result = evaluate_subtask_parity(row, scene_id="00800")
        for field, evidence in row.items():
            self.assertEqual(result[field], evidence)
        missing = evaluate_subtask_parity({}, scene_id="00800")
        for field in row:
            self.assertIsNone(missing[field])

    def test_report_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planned = []
            for episode in ("ok", "dup", "broken", "absent"):
                f = f"episodes/unknown/{episode}.json"
                key = dict(benchmark="goat", scene_id="unidentified", episode_id=episode,
                           subtask_id="t1", report_path=f)
                planned.append(key)
                path = root / f
                path.parent.mkdir(parents=True, exist_ok=True)
                if episode == "absent":
                    continue
                if episode == "broken":
                    path.write_text("{", encoding="utf-8")
                    continue
                data = json.dumps({**key, "subtasks": [{"subtask_id": "t1", "valid_gt": True}]})
                path.write_text(data, encoding="utf-8")
                if episode == "dup":
                    path.with_name("extra.json").write_text(data, encoding="utf-8")
            (root / "manifest.json").write_text(json.dumps({"planned_subtasks": planned}), encoding="utf-8")
            report = replay_run_directory(root)
            d = report["denominator_reconciliation"]
            self.assertEqual((d["subtasks_planned"], d["subtasks_read"], d["subtasks_valid_gt"]), (4, 1, 1))
            self.assertEqual({r["episode_id"]: r["status"] for r in d["subtask_receipts"]},
                             {"ok": "read", "dup": "duplicate", "broken": "corrupt", "absent": "missing"})
            self.assertEqual(report["splits"]["unknown"]["overall"]["n_total"], 1)

    def test_fov_restore_error_still_restores_body_pose(self):
        from embodied_navigation.agent.adapters.habitat_scene_pool import ReferenceStateRestoreError

        class Sensor:
            _fov = 90
            @property
            def fov(self):
                return self._fov

            @fov.setter
            def fov(self, value):
                if value == 90:
                    raise RuntimeError("FOV restoration failed")
                self._fov = value

        class Agent:
            state = SimpleNamespace(position=np.zeros(3), rotation=None)
            _sensors = {"color_sensor": Sensor()}

            def get_state(self):
                return deepcopy(self.state)

            def set_state(self, state):
                self.state = state

        agent = Agent()
        sim = SimpleNamespace(agents=[agent], get_sensor_observations=lambda: {})
        with self.assertRaises(ReferenceStateRestoreError):
            render_reference_goal_image(sim, cam_pos_hab=(4, 2, 1), cam_rot_xyzw=(0, 0, 0, 1),
                                        hfov_deg=60, out_path=Path("unused.jpg"))
        np.testing.assert_array_equal(agent.state.position, np.zeros(3))
