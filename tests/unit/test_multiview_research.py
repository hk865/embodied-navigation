"""验证跨扫留一统计、固定预算和受控位姿扰动。"""

from pathlib import Path
import sys
import unittest

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import transform_points

_EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "slam-multiview-visual-surfaces"
sys.path.insert(0, str(_EXPERIMENT))
try:
    from static_pose_probe import one_step, perturbations, pose_error, summarize
    from static_stability import scan_sensitivity, select_planes
finally:
    sys.path.pop(0)


class ScanStabilityTests(unittest.TestCase):
    def test_leave_scan_out_matches_variance_of_mean(self):
        z = np.array([-0.015, -0.005, 0.005, 0.015])
        moments = np.zeros((4, 10))
        moments[:, 0] = 4
        moments[:, 3] = 4 * z
        moments[:, [4, 7]] = 0.04
        moments[:, 9] = 4 * z**2
        pairs = np.column_stack((np.zeros(4, int), np.arange(4)))
        initial = moments.copy()
        result = scan_sensitivity(np.array([0]), pairs, moments)
        np.testing.assert_array_equal(initial, moments)
        np.testing.assert_allclose(result["risk"], np.var(z, ddof=1) / len(z))
        np.testing.assert_allclose(result["scatter"], np.var(z))
        # 两扫时保留缺测，不能将缺测当成方差为零。
        missing = scan_sensitivity(np.array([0]), pairs[:2], moments[:2])
        selected, minima = select_planes(missing)
        self.assertEqual(len(selected["all"]), 0)
        self.assertIsNone(minima["sum"])

    def test_orientation_independent_budget(self):
        rng = np.random.default_rng(24)
        normal = rng.normal(size=(31, 3))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        stat = dict(normal=normal, center=rng.normal(size=(31, 3)),
                    scatter=rng.random(31) * 1e-3, risk=rng.random(31) * 1e-4)
        initial, _ = select_planes(stat)
        normal[::2] *= -1
        alternate, _ = select_planes(stat)
        for key, ids in initial.items():
            self.assertEqual(len(np.unique(ids)), 31 if key == "all" else 15)
            np.testing.assert_array_equal(ids, alternate[key])


class PoseProbeTests(unittest.TestCase):
    def test_known_offset_and_degenerate_scene(self):
        rng = np.random.default_rng(19)
        points, normals = rng.normal(size=(2, 50, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.assertIsNone(one_step(points, points, np.tile([0, 0, 1], (50, 1)), np.eye(4)))
        for kind, delta in perturbations():
            initial = se3_exp(delta)
            moved = transform_points(initial, points)
            mm, deg = pose_error(one_step(moved, points, normals, initial))
            self.assertLess(mm, 0.5 if kind == "rotation" else 1e-8)
            self.assertLess(deg, 0.01)

    def test_pairwise_denominator_reports_missing_scans(self):
        rows = [dict(kind="zero", support=dict(a=10, b=10), errors=dict(a=[i, 0], b=other))
                for i, other in [(1, [1, 0]), (100, None)]]
        report = summarize(rows, ["a", "b"])["zero"]
        self.assertEqual((report["total"], report["common"]), (2, 1))
        self.assertEqual(report["arms"]["b"]["fail"], 1)
        self.assertEqual(report["arms"]["a"]["rms"], [1, 0])
