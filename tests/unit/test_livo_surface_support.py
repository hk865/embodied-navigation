"""有限墙面、遮挡、跨包证据和足迹冲突的独立例子。"""
from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.footprint import cells, diagnose, predict
from embodied_navigation.localization_mapping.probability_map.geometry import Planes, intersect


class TestSupport(unittest.TestCase):
    def setUp(self):
        self.p = Planes(np.array([[0., 0., 2.], [0., 0., 5.]]), np.tile([0., 0., 1.], (2, 1)),
                        np.tile([1., 0., 0.], (2, 1)), np.tile([0., 1., 0.], (2, 1)),
                        np.array([[.5, .5], [1., 1.]]), np.zeros((2, 3, 3)),
                        np.zeros((2, 3), int), np.zeros(2), np.empty(0, int))

    def inspect(self, left=-.2, right=.1, packets=(1, 1, 2, 2)):
        rays = np.array([[left, 0., 2.], [right, 0., 2.]]*2)
        hits = intersect(self.p, np.zeros(3), rays)
        expected = np.linalg.norm(rays, axis=1) * [1., 2.5, 1., 2.5]
        evidence = diagnose(self.p, hits, rays, expected, np.array(packets))
        return hits, evidence, expected

    def test_only_opening_removed(self):
        hits, evidence, true = self.inspect()
        self.assertEqual(evidence.classify()[0]["separated"], 1)
        depths = predict(self.p, hits, 4, evidence)
        np.testing.assert_allclose(depths["local"], true)
        np.testing.assert_allclose(depths["backed"], true)
        self.assertGreater(depths["whole"][0], true[0])
        self.assertLess(depths["base"][1], true[1])

    def test_missing_backing(self):
        hits, evidence, _ = self.inspect()
        self.assertEqual(len(hits.ray), 8)
        front = replace(hits, **{k: v[::2] for k, v in vars(hits).items()})
        prediction = predict(self.p, front, 4, evidence)
        self.assertTrue(np.isnan(prediction["local"][1]))
        np.testing.assert_allclose(prediction["backed"], prediction["base"])
        with self.assertRaises(ValueError):
            predict(replace(self.p), front, 4, evidence)

    def test_same_overlap_and_weak(self):
        self.assertEqual(self.inspect(-.005, .005)[1].classify()[0]["same"], 1)
        e = self.inspect(-.012, .012)[1]
        self.assertEqual(e.classify()[0]["unresolved"], 1)
        self.assertEqual(e.classify(.5)[0]["separated"], 1)
        one = self.inspect(packets=(1, 1, 1, 1))[1]
        self.assertEqual(one.classify()[0]["insufficient"], 1)

    def test_no_vote(self):
        rays = np.tile([0., 0., 1.], (3, 1))
        hits = intersect(self.p, np.zeros(3), rays)
        e = diagnose(self.p, hits, rays, np.array([np.nan, 1., 2.2]), np.arange(3))
        self.assertEqual(e.counts["blocked"], 1)
        self.assertEqual(e.counts["uncertain"], 2)
        self.assertFalse(e.classify()[1])
        np.testing.assert_array_equal(cells(self.p, np.array([0]), np.array([[.5, .5]]), .1), [[9, 9]])
