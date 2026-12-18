"""验证静态重访的可见性、位姿更新、隔离与评分契约。"""
import unittest

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.localization_mapping.consensus_benchmark import replay, summarize
from embodied_navigation.localization_mapping.consensus_cases import synthetic
from embodied_navigation.localization_mapping.static_consensus import (
    ARMS, DepthScan, Evidence, StaticConsensus, SurfaceView, classify, expand_components, folds,
)


class TestVisibility(unittest.TestCase):
    def test_occlusion_and_missing_rays(self):
        old = np.array([[4, 0, 0], [4, .025, 0], [4, -.025, 0]])
        history = [DepthScan(np.eye(4), old), DepthScan(np.eye(4), old.copy())]
        queries = np.array([[1, 0, 0], [6, 0, 0], [4, 0, 0], [0, 1, 0]])
        self.assertFalse(classify(history[:1], queries).any())
        self.assertFalse(classify(history, queries).any())
        history.append(DepthScan(np.eye(4), old.copy()))
        np.testing.assert_array_equal(classify(history, queries), [
            Evidence.FOREGROUND, Evidence.CLEARED, Evidence.SUPPORT, Evidence.UNKNOWN])

    def test_mixed_depth_boundary(self):
        pts = np.array([[4, 0, 0], [4, .025, 0], [1, -.005, 0]])
        self.assertEqual(DepthScan(np.eye(4), pts).compare(np.array([[2, 0, 0]]))[0], Evidence.UNKNOWN)

    def test_component_extent_and_floor(self):
        z = np.arange(-.8, .86, .08)
        compact = np.column_stack([2 + z*0, z*0, z])
        wall = np.array([[4, y, t] for y in np.arange(-2, 2, .08) for t in z])
        floor = np.array([[x, y, -1.0] for x in np.arange(1, 5, .1) for y in np.arange(-1, 1, .1)])
        seeds = np.zeros(len(compact)+len(wall)+len(floor), bool)
        seeds[:2] = seeds[len(compact):len(compact)+2] = True
        out = expand_components(np.vstack([compact, wall, floor]), seeds)
        self.assertEqual(out.sum(), len(compact)+2)
        self.assertTrue(out[:len(compact)].all())


class TestConsensus(unittest.TestCase):
    def test_jacobian_right_perturbation(self):
        cloud = np.random.default_rng(19).normal(size=(100, 3))
        view = SurfaceView(cloud, np.ones(100, bool))
        pose = se3_exp(np.array([.01, 0, 0, .02, .01, 0]))
        jac, _, _ = view.rows(pose, cloud, False, False)
        for i, axis in enumerate(np.eye(6)):
            plus = view.rows(pose @ se3_exp(axis*1e-6), cloud, False, False)[1]
            minus = view.rows(pose @ se3_exp(-axis*1e-6), cloud, False, False)[1]
            np.testing.assert_allclose(jac[:, i], (plus-minus)/2e-6, atol=1e-8)

    def test_held_out_points_cannot_move_their_probe(self):
        seq = synthetic("cross", 31)
        estimator = StaticConsensus("both")
        for points in seq.scans[:6]:
            state = estimator.update(np.eye(4), points)
        view = estimator.view
        mask = folds(seq.scans[6])
        old = estimator.probe(state.pose, seq.scans[6])[0]
        extra = seq.scans[6][mask] * 1.2
        new = estimator.probe(state.pose, np.vstack([seq.scans[6], extra]))[0]
        np.testing.assert_array_equal(old[mask], new[:len(mask)][mask])
        self.assertIs(estimator.view, view)
        self.assertEqual(len(estimator.history), 6)
        self.assertGreater((old == Evidence.FOREGROUND).sum(), 0)

    def test_empty_and_failed_scan_do_not_update(self):
        estimator = StaticConsensus("robust")
        pose = np.eye(4)
        self.assertFalse(estimator.update(pose, np.empty((0, 3))).success)
        self.assertIsNone(estimator.view)
        estimator.update(pose, synthetic("still", 31).scans[0])
        view = estimator.view
        failed = estimator.update(pose, np.empty((0, 3)))
        self.assertFalse(failed.insert.any())
        self.assertIs(estimator.view, view)
        self.assertEqual(len(estimator.history), 1)

    def test_long_chain_rotation_and_retry(self):
        scans = [x[::10] for x in synthetic("motion", 31).scans]
        states, _ = replay("static", scans + [scans[-1]] * 60)
        self.assertGreater(states[1].fallback, 0)
        for result in states:
            rot = result.pose[:3, :3]
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(rot), 1, places=10)

    def test_write_and_fit_masks(self):
        scans = synthetic("cross", 31).scans[:8]
        both, _ = replay("both", scans)
        rays, _ = replay("rays", scans)
        self.assertTrue(any(x.excluded.any() for x in both))
        for x in both:
            self.assertFalse(x.weight[x.excluded].any())
            self.assertFalse(x.insert[x.excluded].any())
        for x in rays:
            self.assertTrue(x.insert.all())
            self.assertFalse(x.weight[x.excluded].any())

    def test_factorial_interaction(self):
        cells = {arm: {"error": 10} for arm in ARMS}
        cells["static_rays"]["error"] = 8
        cells["both"]["error"] = 4
        cells["map"]["error"] = 7
        summary = summarize([dict(case="fixture", arms=cells)])["fixture"]
        self.assertEqual(summary["selector_interaction"]["error"], -2)
        self.assertEqual(summary["write_interaction"]["error"], -1)
