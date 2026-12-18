"""历史有限面反证、时间连续性、公共修正和独立未来评分的边界测试。"""

from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.localization_mapping.temporal_ghost.alignment import refit
from embodied_navigation.localization_mapping.temporal_ghost.background import (
    guard, perspectives, witness,
)
from embodied_navigation.localization_mapping.temporal_ghost.components import (
    adjacency, compare, evidence_first, fit_gradient,
)
from embodied_navigation.localization_mapping.temporal_ghost.evaluation import classify, persistence
from embodied_navigation.localization_mapping.temporal_ghost.heldout import assess
from embodied_navigation.localization_mapping.temporal_ghost.long_history import version_start
from embodied_navigation.localization_mapping.temporal_ghost.profile import benchmark
from embodied_navigation.localization_mapping.temporal_ghost.recording import FrameIndex, sample_indices
from embodied_navigation.localization_mapping.temporal_ghost.synthetic import (
    TIMES, classify_sweep, drift_case, drift_scan, faces, gradient_cases, sweep,
)
from embodied_navigation.localization_mapping.temporal_ghost.visibility import (
    FREE, HIT, OCCLUDED, UNKNOWN, Ledger, Scan, free_endpoints, intersect, measure, normalize,
)


def _scan(*depths):
    return Scan(1., np.zeros(3), np.array([[x, 0., 0.] for x in depths]).reshape(-1, 3))


def _wall(x=2.0):
    return faces(np.array([[x, 0., 0.]]), [1., 0., 0.])


class VisibilityTests(unittest.TestCase):
    def test_frame_states_and_conflicting_edges(self):
        for depths, expected in [
            ((2.,), HIT), ((3.,), FREE), ((1.,), OCCLUDED), ((), UNKNOWN),
            ((2.14,), UNKNOWN), ((1., 3.), UNKNOWN), ((2., 3., 1.), HIT),
        ]:
            with self.subTest(depths=depths):
                fixed, adaptive = intersect(_scan(*depths), _wall(), age=0.1)
                self.assertEqual(fixed[0], expected)
                self.assertEqual(adaptive[0], expected)

    def test_adaptive_and_fixed_can_disagree(self):
        fixed, adaptive = intersect(_scan(2.29), _wall(), age=0.)
        self.assertEqual(fixed[0], UNKNOWN)
        self.assertEqual(adaptive[0], FREE)
        np.testing.assert_allclose(free_endpoints(_scan(4.), _wall(), 0.), [[4., 0., 0.]])

    def test_sidelobe_outside_leaf_and_grazing_are_unknown(self):
        side = Scan(1., np.zeros(3), np.array([[4., 0.25, 0.]]))
        self.assertEqual(intersect(side, _wall())[0][0], UNKNOWN)
        grazing = _wall()
        grazing[:, 3:6] = [0., 1., 0.]
        self.assertEqual(intersect(_scan(4.), grazing)[0][0], UNKNOWN)
        outside = _wall()
        outside[:, 7] = 0.08
        self.assertEqual(intersect(_scan(4.), outside)[0][0], UNKNOWN)

    def test_invalid_leaf(self):
        invalid = _wall()
        invalid[:, 3:6] = 0
        with self.assertRaises(ValueError):
            normalize(invalid)

    def test_causal_split_and_no_double_count(self):
        with self.assertRaises(ValueError):
            measure([_scan(2.)], _wall(), 0.9)
        with self.assertRaises(ValueError):
            measure([_scan(2.)], _wall(), 1., historical=False)
        samples = np.arange(0., 1.1, 0.125)
        np.testing.assert_array_equal(sample_indices(samples, 0., 4), [2, 4, 6, 8])
        with self.assertRaises(ValueError):
            sample_indices(samples[:3], 0., 4)

    def test_left_censoring_and_reactivation(self):
        votes = np.array([[FREE, FREE, FREE, HIT, FREE],
                          [FREE, FREE, OCCLUDED, FREE, UNKNOWN]])
        times = np.arange(5) * 0.25
        origins = np.column_stack([times, times * 0, times * 0])
        ledger = Ledger(1., votes, times, origins)
        np.testing.assert_array_equal(ledger.test()[0], [False, True])
        self.assertTrue(np.isnan(ledger.last_hit[1]))
        self.assertEqual(ledger.first_free[0], 1.)
        self.assertEqual(ledger.first_free[1], 0.)
        static = Ledger(1., votes, times, origins * 0)
        self.assertFalse(static.test()[0].any())

    def test_no_echo_is_not_occlusion(self):
        votes = np.array([[UNKNOWN] * 3, [OCCLUDED] * 3, [FREE] * 3,
                          [HIT] * 3, [FREE, HIT, UNKNOWN], [HIT, UNKNOWN, UNKNOWN]])
        states = classify(votes)
        self.assertEqual({k: int(v.sum()) for k, v in states.items()}, {k: 1 for k in states})
        np.testing.assert_array_equal(sum(states.values()), np.ones(6))


class GeometryTests(unittest.TestCase):
    def test_separate_parallel_walls(self):
        pairs, filtered = adjacency(np.vstack([_wall(), _wall(2.18)]))
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(filtered), 0)

    def test_weak_extension_not_recursive(self):
        links = np.column_stack([np.arange(6), np.arange(1, 7)])
        votes = np.full((7, 4), FREE)
        history = Ledger(1., votes, np.arange(4) / 4, np.zeros((4, 3)))
        strong = np.arange(7) < 5
        _, selected, _ = evidence_first(links, strong, np.ones(7, bool), history)
        np.testing.assert_array_equal(selected, np.arange(7) < 6)
        votes[5, 1] = HIT
        refreshed = Ledger(1., votes, history.times, history.origins)
        _, selected, _ = evidence_first(links, strong, np.ones(7, bool), refreshed)
        np.testing.assert_array_equal(selected, strong)

    def test_no_velocity_from_missing_hit(self):
        points = np.column_stack([np.ones(10), np.arange(10) * 0.1, np.zeros(10)])
        planes = faces(points, [1., 0., 0.])
        ledger = Ledger(6., np.full((10, len(TIMES)), FREE), TIMES, points[:1] * TIMES[:, None])
        decisions, fits = compare(planes, ledger)
        self.assertTrue(decisions["f"].all())
        self.assertEqual(fits, [])

    def test_static_is_not_a_motion(self):
        fit = fit_gradient(TIMES, np.zeros((len(TIMES), 3)))
        self.assertFalse(fit.accepted)
        self.assertEqual(fit.speed, 0.)
        self.assertEqual(fit.r2, 0.)

    def test_turn_and_time_shuffle(self):
        cases = gradient_cases(0)
        self.assertTrue(cases["bend"]["piecewise"])
        self.assertGreater(cases["bend"]["r2"], cases["bend"]["linear_r2"])
        self.assertTrue(cases["straight"]["accepted"])
        self.assertFalse(cases["shuffled"]["accepted"])

    def test_analytic_motion_and_close_wall(self):
        slow = classify_sweep("slow", 0)
        self.assertGreater(slow["g"]["tp"], slow["f"]["tp"])
        self.assertEqual(slow["g"]["wall"], 0)
        self.assertEqual(classify_sweep("tight", 0)["g"]["tp"], 0)

    def test_common_shift_and_independent_disappearance(self):
        case = drift_case(0, mixed=True)
        self.assertEqual(case["rank"], 6)
        self.assertLess(case["translation_error_mm"], 1.)
        self.assertEqual(case["tp"], case["positives"])
        self.assertEqual(case["protected"], case["static"])
        self.assertEqual(case["fp"], 0)

    def test_sensor_shift_plus_disappearing_surface(self):
        case = drift_scan(0, shifted=True, moving=True, room=True)
        self.assertGreater(case["g"]["fp"], 0)
        self.assertTrue(case["accepted"])
        self.assertEqual(case["i"]["fp"], 0)
        self.assertEqual(case["i"]["tp"], case["positives"])
        self.assertAlmostEqual(case["delta"][3], -0.23, places=2)

    def test_degenerate_wall_and_missing_measurements(self):
        case = drift_case(0, mixed=True, degenerate=True)
        self.assertEqual(case["rank"], 3)
        self.assertFalse(case["accepted"])
        self.assertEqual(case["tp"], 0)
        self.assertFalse(refit(_wall()[:, :3], np.empty((0, 3))).valid.any())

    def test_background_requires_same_leaf(self):
        raw = _wall(4.)
        tree = cKDTree(raw[:, 6:9])
        centers = np.repeat(_wall()[:, :3], 3, axis=0)
        echoes = np.array([[4., 0., 0.], [4., 0.08, 0.], [4.13, 0., 0.]])
        result = witness(tree, raw, centers, np.zeros_like(centers), echoes)
        np.testing.assert_array_equal(result, [True, False, False])

    def test_viewpoint_motion_along_ray(self):
        centers = _wall()[:, :3]
        origins = np.array([[0., 0., 0.], [0.25, 0., 0.], [0.5, 0., 0.]])
        span, count = perspectives(centers, origins, np.ones((1, 3), bool))
        self.assertEqual(span[0], 0.)
        self.assertEqual(count[0], 1)

    def test_probe_requires_farther_surface(self):
        def render(planes, size, origins, rays):
            return np.r_[np.full(12, 4.), 1.0, 2.0, np.nan]

        votes = guard(render, 0.5, _wall(4.), _wall(), np.ones((1, 3), bool), np.zeros((3, 3)))
        self.assertEqual(votes[0], 12)


class ReplayTests(unittest.TestCase):
    def test_reappearing_version_starts_new_interval(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "planes.bin"
            with path.open("wb") as stream:
                for i, x in enumerate([2., 2., 4., 2., 2.]):
                    stream.write(struct.pack("<dI", float(i), 1))
                    stream.write(_wall(x).astype("<f4").tobytes())
            index = FrameIndex(path, 12)
            version = index.read(0).view("V48").ravel()
            self.assertEqual(version_start(index, 4, version, 0)[0], 3.)
            trace = persistence(index, np.array([1, 3]), np.repeat(version, 2))
            np.testing.assert_array_equal(trace["after"], [0., 1.])
            np.testing.assert_array_equal(trace["before"], [1., 0.])

    def test_reject_truncated_update(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "updates.bin"
            path.write_bytes(struct.pack("<dI", 1., 40))
            with self.assertRaises(ValueError):
                FrameIndex(path, 4)

    def test_loss_of_coverage_stays_in_denominator(self):
        truth = np.array([1., 2., 3.])
        result = assess(truth, {"reference": np.array([1., 1., 2.]),
                                "d": np.array([np.nan, 2., 3.])})
        self.assertEqual(result["arms"]["d"]["coverage"], 2/3)
        self.assertEqual(result["arms"]["d"]["recovered"], 2)
        self.assertEqual(result["arms"]["d"]["harmed"], 1)
        self.assertEqual(result["common"], 2)

    def test_cache_equivalence_even_if_order_changes(self):
        planes, scans, _, _, _ = sweep("slow", 1)

        class Fixture:
            def snapshot(self, frame):
                step = 1 if frame == 0 else -1
                current = planes[::step].copy()
                current[0, 11] += frame
                return 6., None, None, current.astype("<f4"), current

            def window(self, start):
                return scans

        a, _ = benchmark(Fixture(), False, 1, 0, 2)
        b, stats = benchmark(Fixture(), True, 2, 0, 2)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(stats["reuse"], len(scans) * (len(planes) - 1))


if __name__ == "__main__":
    unittest.main()
