"""固定轨迹重访预测和同源投影边界。"""
import unittest
from dataclasses import replace

import numpy as np

from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes
from embodied_navigation.localization_mapping.probability_map.records import ObsKey, PatchRef
from embodied_navigation.localization_mapping.probability_map.revisit import (
    DETECTION, PRIOR, Revisit, patch_check,
)


def walls():
    xyz = np.array([[x, y, z] for x in (2., 4.) for y in (.05, .15, .25) for z in (.1, .2, .3)])
    return fit_planes(xyz)


def predict(model, n=1, packet=0):
    return model.predict(packet, np.arange(n), np.array([0., .15, .2]), np.tile([1., 0., 0.], (n, 1)))


class TestForecast(unittest.TestCase):
    def test_background_observed_once_and_repeated_packet(self):
        model = Revisit(walls())
        f = predict(model)
        a = PRIOR*DETECTION
        np.testing.assert_allclose(f.mass, [a, a*(1-a)])
        np.testing.assert_allclose(f.unknown, [(1-a)**2])
        before = model.continuous.copy()
        result = model.observe(f, np.array([4.]))
        self.assertEqual(result.label[0], 0.)
        self.assertGreater(result.association[1], .99)
        self.assertAlmostEqual(result.association.sum() + result.unknown[0], 1.)
        self.assertLess(model.continuous[0], before[0])
        self.assertEqual(model.continuous[1], before[1])
        with self.assertRaises(ValueError):
            model.observe(f, np.array([4.]))
        with self.assertRaises(ValueError):
            predict(model)
        self.assertLess(predict(model, packet=1).score[0, 2], f.score[0, 2])

    def test_packet_weight_and_duplicate_source(self):
        a, b = Revisit(walls()), Revisit(walls())
        a.observe(predict(a), np.array([2.]))
        result = b.observe(predict(b, 100), np.full(100, 2.))
        self.assertEqual(result.groups, 1)
        np.testing.assert_allclose(a.discrete, b.discrete)
        np.testing.assert_allclose(a.continuous, b.continuous)
        with self.assertRaises(ValueError):
            b.predict(1, np.array([4, 4]), np.zeros(3), np.ones((2, 3)))

    def test_occluder_and_unknown_do_not_retire(self):
        model = Revisit(walls())
        before = model.continuous.copy()
        result = model.observe(predict(model, 3), np.array([1., np.nan, 2.2]))
        np.testing.assert_array_equal(result.occluded, [True, False, False])
        self.assertEqual(result.groups, 0)
        self.assertTrue(np.isnan(result.label).all())
        self.assertTrue(np.isnan(result.unknown[1]))
        self.assertGreater(result.unknown[0], .99)
        np.testing.assert_array_equal(model.continuous, before)

    def test_same_geometry_before_range(self):
        a, b = Revisit(walls()), Revisit(walls())
        fa, fb = predict(a), predict(b)
        a.observe(fa, np.array([4.]))
        b.observe(fb, np.array([2.]))
        np.testing.assert_array_equal(fa.score, fb.score)
        self.assertFalse(np.array_equal(predict(a, packet=1).score, predict(b, packet=1).score))

    def test_no_intersections(self):
        model = Revisit(walls())
        f = model.predict(0, np.arange(1), np.zeros(3), np.array([[-1., 0., 0.]]))
        result = model.observe(f, np.array([3.]))
        self.assertEqual(f.score.shape, (0, 3))
        self.assertEqual(result.groups, 0)

    def test_patch_does_not_duplicate_its_depth(self):
        image = np.arange(16.).reshape(4, 4)
        valid = image > 1
        model = Revisit(walls())
        f = predict(model)
        result = model.observe(f, np.array([2.]))
        before = model.continuous.copy()
        key = ObsKey(("fixture", 0), "lidar", 0)
        patch = PatchRef(key.frame, "fixture", "valid", "pinhole", (1., 0., 0.), (key,))
        other = replace(patch, depth_sources=(replace(key, frame=("fixture", 1)),))
        self.assertIsNone(patch_check(image, image, valid, other, result, 0))
        self.assertAlmostEqual(patch_check(image, image*2+5, valid, patch, result, 0), 1.)
        self.assertIsNone(patch_check(image, image, valid, patch, result, 1))
        self.assertIsNone(patch_check(image, np.ones_like(image), valid, patch, result, 0))
        np.testing.assert_array_equal(before, model.continuous)
