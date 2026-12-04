"""Regression tests for frozen local occlusion evidence and the ADR enablement gate."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import occlusion_eval as ev
from embodied_navigation.localization_mapping.semantic_mapping.occlusion_dataset import FrozenBenchmark


def dataset():
    pose = np.eye(4)
    obs = {"timestamp_ns": 1, "available_ns": 2, "submap_id": "s", "points_local": [[2., 0., 0.]],
           "calibration": {"calibration_id": "cam", "width": 4, "height": 4,
                           "hfov_deg": 90., "camera_height_m": 0., "model": "body_forward_axial_depth_m"},
           "depth_view": {"observation_id": "o", "timestamp_ns": 1, "calibration_id": "cam",
                          "depth_m": [[2.] * 4 for _ in range(4)]}}
    scene = {"split": "held_out", "observations": {"o": obs}, "pose_snapshots": {
        "original": {"published_ns": 2, "obs_poses_world": {"o": pose.tolist()}}}}
    candidate = {"source_observation_id": "o", "feature_available_ns": 2, "geometry_available_ns": 2,
                 "candidate_id": "target", "instance_id": "mug", "gt_visible": True, "patch_score": .8,
                 "target_surface_points_local": [[2., 0., 0.], [2., .02, 0.]]}
    sample = {"scene_id": "room", "query_id": "q", "viewpoint_observation_id": "o",
              "sample_id": "first", "query_timestamp_ns": 9, "as_of_ns": 3,
              "pose_snapshot_id": "original", "candidates": [candidate],
              "viewpoint_origin_local": [0., 0., 0.], "gt_instance_id": "mug"}
    return {"schema": "embodied_navigation.occlusion_dataset.v2", "scenes": {"room": scene}, "samples": [sample]}


class FrozenBenchmarkTests(unittest.TestCase):
    def test_published_snapshot_and_late_feature(self):
        raw = dataset()
        before = FrozenBenchmark.load(raw)
        shifted = np.eye(4)
        shifted[0, 3] = 10
        raw["scenes"]["room"]["pose_snapshots"]["final"] = {
            "published_ns": 7, "obs_poses_world": {"o": shifted.tolist()}}
        candidates = raw["samples"][0]["candidates"]
        candidates.append(dict(candidates[0], candidate_id="future", feature_available_ns=7))
        after = FrozenBenchmark.load(raw)
        self.assertEqual(after.samples, before.samples)
        voxel, mesh, views = ev._frozen_prefix(after, after.samples[0])
        self.assertEqual(voxel.occupied, {(20, 0, 0)})
        self.assertEqual(views[0].T_world_body[0, 3], 0)
        with self.assertRaises(ValueError):
            views[0].depth_m.setflags(write=True)
        raw["samples"][0]["pose_snapshot_id"] = "final"
        with self.assertRaisesRegex(ValueError, "published"):
            FrozenBenchmark.load(raw)
        raw["samples"][0]["as_of_ns"] = 9
        later = FrozenBenchmark.load(raw)
        sample = later.samples[0]
        self.assertEqual(sample.viewpoint_origin_w, (10., 0., 0.))
        self.assertEqual(len(sample.candidates), 2)
        self.assertEqual(sample.candidates[0].target_xyz_w, (12., 0., 0.))
        voxel, mesh, views = ev._frozen_prefix(later, sample)
        self.assertEqual(voxel.occupied, {(120, 0, 0)})
        self.assertEqual(views[0].T_world_body[0, 3], 10)

    def test_backdated_depth_and_calibration_mismatch(self):
        for key, value in (("timestamp_ns", 0), ("observation_id", "another"),
                           ("calibration_id", "different"), ("depth_m", [[2.]]),
                           ("T_world_body", np.eye(4).tolist())):
            with self.subTest(key=key), self.assertRaises(ValueError):
                raw = dataset()
                raw["scenes"]["room"]["observations"]["o"]["depth_view"][key] = value
                FrozenBenchmark.load(raw)

    def test_duplicate_query_viewpoint_counted_once_through_cli(self):
        raw = dataset()
        raw["samples"].append(dict(raw["samples"][0], sample_id="renamed"))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dataset.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            cli = Path(__file__).resolve().parents[2] / "scripts" / "eval_mesh_occlusion_rerank.py"
            output = subprocess.check_output([sys.executable, "-B", str(cli), "--dataset", str(path)])
            report = json.loads(output)
        self.assertEqual(report["prefix_provenance"], "verified")
        self.assertEqual(report["num_evaluated_pairs"], 1)
        self.assertEqual(report["adr0005_gate"]["valid_held_out_pairs"], 1)
        self.assertFalse(report["adr0005_gate"]["eligible_for_enable"])
        raw["samples"][1]["gt_instance_id"] = "other"
        dataset_obj = FrozenBenchmark.load(raw)
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            ev.evaluate_occlusion_rerank_benchmark(dataset_obj.samples, causal_scene=dataset_obj)

    def test_enable_gate_requires_coverage_and_raw_metrics(self):
        base = ev.MethodEvalMetrics("voxel_ray", 120, 240, 1., .5, .8, .1, 0., 1., 10.,
                                    visible_query_denominator=120, visible_candidate_denominator=120,
                                    occluded_candidate_denominator=120)
        mesh = replace(base, method="mesh_first_hit", visible_top1=.55, occluded_false_keep_rate=.5)
        metrics = {"voxel_ray": base, "depth_reproj": replace(base, method="depth_reproj"),
                   "mesh_first_hit": mesh}
        pairs = [(str(i % 3), str(i), "v") for i in range(120)]
        def gate(rows):
            return ev.check_adr0005_mesh_occlusion_gate(metrics, held_out_pairs=rows, verified_holdout=True)
        self.assertTrue(gate(pairs)["eligible_for_enable"])
        self.assertTrue(gate(pairs[:1])["metrics_pass"])
        for too_few in (pairs[:1] * 120, pairs[:119], [("same", p[1], p[2]) for p in pairs]):
            self.assertFalse(gate(too_few)["eligible_for_enable"])
        metrics["mesh_first_hit"] = replace(mesh, visible_top1=.549999)
        self.assertFalse(gate(pairs)["metrics_pass"])
        metrics["mesh_first_hit"] = replace(mesh, visible_candidate_denominator=0)
        self.assertFalse(gate(pairs)["eligible_for_enable"])

    def test_clear_path_surface_match_and_partial_ray_coverage(self):
        depth = np.full((16, 16), 5.)
        view = ev.CausalDepthView("o", 1, np.eye(4), depth, camera_height_m=0.)
        self.assertEqual(ev._depth_ray((0, 0, 0), (2, 0, 0), [view]), "visible_clear")
        depth[:] = 2.
        self.assertEqual(ev._depth_ray((0, 0, 0), (2, 0, 0), [view]), "surface_match")
        depth[:] = 0.
        depth[8, 8] = 1.
        candidate = ev.CandidateOcclusionInput("c", "i", (2., 0., 0.), .9, True,
                            surface_points_w=((2., 0., 0.), (2., 1., 0.), (2., -1., 0.)))
        evidence = ev._candidate_evidence("depth_reproj", (0., 0., 0.), candidate, None, None, [view], .3)
        self.assertEqual(evidence, ("unknown", 3, 1, 1, 0))
        depth[8, 4] = 1.
        self.assertEqual(ev._candidate_evidence(
            "depth_reproj", (0., 0., 0.), candidate, None, None, [view], .3)[0], "occluded")
