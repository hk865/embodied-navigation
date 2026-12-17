"""检查同格分层的保守回退、弱方向和遮挡关系。"""
import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.geometry import fit_planes, intersect
from embodied_navigation.localization_mapping.probability_map.layers import (
    associate, layered_planes, limit_faces, translation_step,
)


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[x, y, z] for z in (1.08, 1.29)
                                for x in (.08, .15, .22) for y in (.08, .15, .22)])
        self.i = np.arange(18) % 3

    def test_hidden_return_is_not_a_first_hit(self):
        p, n = layered_planes(self.points, self.i)
        self.assertEqual((n, len(p)), (1, 2))
        self.assertTrue(np.all(p.assignment >= 0))
        direction = np.array([[0., 0., 1.]])
        hits = intersect(p, np.array([.15, .15, 0]), direction)
        np.testing.assert_allclose(hits.depth, (1.08, 1.29))
        choice, _ = associate(p, hits, direction, np.array([1.29]), "first")
        self.assertFalse(len(choice))
        choice, _ = associate(p, hits, direction, np.array([1.29]), "residual")
        self.assertEqual(choice.tolist(), [1])
        delta, _ = translation_step(p, hits, choice, np.array([[.15, .15, 1.29]]))
        self.assertIsNone(delta)

    def test_insufficient_views_and_coplanar_gap_keep_parent(self):
        p, count = layered_planes(self.points, self.i % 2)
        self.assertEqual((len(p), count), (0, 0))
        pts = self.points.copy()
        pts[9:, 0] += .25
        pts[:, 2] = 1.08
        p, count = layered_planes(pts, self.i)
        self.assertEqual((len(p), count), (1, 0))
        np.testing.assert_array_equal(p.assignment, fit_planes(pts).assignment)

    def test_budget_marks_unassigned(self):
        p, _ = layered_planes(self.points, self.i)
        limited = limit_faces(p, 1)
        np.testing.assert_array_equal(limited.assignment, [0]*9+[-1]*9)
        self.assertEqual(len(limit_faces(p, 0)), 0)
        self.assertIs(limit_faces(p, 2), p)

    def test_sparse_points_are_deferred(self):
        p, _ = layered_planes(self.points[:7], self.i[:7])
        np.testing.assert_array_equal(p.assignment, [-1]*7)
        self.assertEqual(len(p), 0)


class SplitCostTest(unittest.TestCase):
    def test_empty_parent_requires_two_faces_worth_of_hits(self):
        from embodied_navigation.localization_mapping.probability_map.layers import validate_split
        xyz = np.array([[x, y, z] for z in (1.08, 1.29) for x in (.08, .15, .22) for y in (.08, .15, .22)])
        parts, _ = layered_planes(xyz, np.arange(18) % 3)
        for n, want in ((2, 0),(3, 1)):
            rays = (np.array([.15,.15,0]),np.tile([0.,0.,1.], (n,1)), np.full(n,1.08))
            _, used = validate_split(xyz, fit_planes(xyz), parts, [rays])
            self.assertEqual(used, want)
