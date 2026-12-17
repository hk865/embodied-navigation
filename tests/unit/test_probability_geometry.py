"""独立核对概率地图的成面、逐束几何和移动光心下的全层检索。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.probability_map.geometry import (
    Planes, fit_planes, intersect, refit_plane,
)


def wall(depth):
    return np.array([[depth, y, z] for y in (.1, .2, .3) for z in (.1, .2, .3)])


def brute_force(planes, origins, directions):
    """对每个矩形扫描所有束，不走球面候选、不按观测距离截断后方层。"""
    rows = []
    direction = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    for j in range(len(planes)):
        cos = direction @ planes.normal[j]
        i = np.flatnonzero(np.abs(cos) >= .2)
        z = ((planes.center[j] - origins[i]) @ planes.normal[j]) / cos[i]
        p = origins[i] + direction[i] * z[:, None] - planes.center[j]
        u, v = p @ planes.u[j], p @ planes.v[j]
        inside = (np.abs(u) <= planes.half[j, 0]) & (np.abs(v) <= planes.half[j, 1])
        for k in np.flatnonzero(inside & (.5 <= z) & (z <= 12)):
            rows.append((i[k], z[k], j, u[k], v[k]))
    return np.asarray(sorted(rows))


class ProbabilityGeometryTest(unittest.TestCase):
    def test_assignment_scatter_and_layers(self):
        far = wall(2.4)
        near = wall(2.1)
        points = np.vstack([far, near, [[2., .1, .1]]])
        labels = np.repeat([10, 20, -1], [9, 9, 1])
        planes = fit_planes(points, labels=labels)
        self.assertEqual(len(planes), 2)
        np.testing.assert_array_equal(planes.assignment, np.repeat([0, 1, -1], [9, 9, 1]))
        np.testing.assert_array_equal(planes.cells, [[4, 0, 0], [4, 0, 0]])
        np.testing.assert_allclose(planes.scatter[0], np.cov(far.T, bias=True), atol=1e-14)
        np.testing.assert_allclose(planes.half, .1)
        hits = intersect(planes, [0., .1, .3], [[1., 0., 0.]])
        np.testing.assert_array_equal(hits.ray, [0, 0])
        np.testing.assert_array_equal(hits.plane, [1, 0])
        np.testing.assert_allclose(hits.depth, [2.1, 2.4])
        self.assertEqual(len(fit_planes(points)), 0)

    def test_invalid_geometry_and_no_measurements(self):
        line = np.linspace([.1, .1, .1], [.4, .4, .4], 30)
        for points in (line, wall(-1.4)[:7], np.empty((0, 3))):
            empty = fit_planes(points)
            self.assertEqual(empty.scatter.shape, (0, 3, 3))
            np.testing.assert_array_equal(empty.assignment, -1)
            self.assertEqual(intersect(empty, [0., 0., 0.], [[0., 0., 1.]]).uv.shape, (0, 2))
        self.assertEqual(len(intersect(fit_planes(wall(1.)), [1., 0., 0.], np.empty((0, 3)))), 0)
        with self.assertRaises(ValueError):
            fit_planes([[np.nan, 0., 1.]])
        with self.assertRaises(ValueError):
            fit_planes(wall(2), labels=[1, 1])
        with self.assertRaises(ValueError):
            intersect(fit_planes(wall(1.)), [0., 0., 0.], [[0., 0., 0.]])

    def test_refit_ignores_new_cells_and_reproduces_negative_tilt(self):
        points = wall(-2.3)
        points[:, 0] += points[:, 1] * .2
        points[:, 1] -= .15
        self.assertEqual(len(fit_planes(points)), 0)
        planes = refit_plane(points)
        self.assertEqual(len(planes), 1)
        np.testing.assert_array_equal(planes.assignment, 0)
        np.testing.assert_array_equal(planes.cells[0], [-5, 0, 0])
        np.testing.assert_allclose(np.cross(planes.u, planes.v), planes.normal, atol=1e-12)
        hits = intersect(planes, np.zeros(3), points)
        np.testing.assert_array_equal(hits.ray, np.arange(len(points)))
        np.testing.assert_allclose(hits.depth, np.linalg.norm(points, axis=1))
        reversed_order = refit_plane(points[::-1])
        np.testing.assert_allclose(planes.normal, reversed_order.normal, atol=1e-12)

    def test_range_incidence_and_equal_depth_ties(self):
        points = np.tile(wall(.5), (2, 1))
        planes = fit_planes(points, labels=np.repeat([0, 1], 9))
        directions = [[2., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [1., 0., .25]]
        hits = intersect(planes, [0., .2, .2], directions, max_range=.5)
        np.testing.assert_array_equal(hits.ray, [0, 0])
        np.testing.assert_array_equal(hits.plane, [0, 1])
        self.assertEqual(len(intersect(planes, [.49, .2, .1], [[.1, 0., 1.]], min_range=0.)), 0)
        self.assertEqual(len(intersect(planes, [.49, .2, .1], [[.1, 0., 1.]], min_range=0., min_cos=0.)), 2)

    def test_direction_tree_vs_all_pairs(self):
        rng = np.random.default_rng(905)
        count = 523
        xyz = rng.uniform(-6., 6., (count, 3))
        n, u, v = Rotation.random(count, random_state=rng).as_matrix().transpose(1, 0, 2)
        half = rng.uniform(.04, .65, (count, 2))
        planes = Planes(xyz, n, u, v, half, np.zeros((count, 3, 3)),
                        np.floor(xyz/.5).astype(int), np.zeros(count), np.empty(0, int))
        origins = rng.uniform(-.2, .2, (2080, 3))
        directions = rng.normal(size=origins.shape)
        # 构造一个容易被单光心近似丢失的指向小面元的离群视点。
        origins[0] = [1.1, .8, 0.]
        directions[0] = xyz[0] - origins[0]
        hits = intersect(planes, origins, directions)
        actual = np.column_stack((hits.ray, hits.depth, hits.plane, hits.uv))
        expected = brute_force(planes, origins, directions)
        self.assertGreater(len(expected), 100)
        np.testing.assert_array_equal(actual[:, [0, 2]], expected[:, [0, 2]])
        np.testing.assert_allclose(actual, expected, rtol=1.e-11, atol=1.e-11)
