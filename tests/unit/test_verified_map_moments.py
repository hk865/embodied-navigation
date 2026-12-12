"""局部充分统计量、跨桶成员身份与三维范围反查验收。"""

from dataclasses import FrozenInstanceError
from typing import NamedTuple
import unittest

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw, transform_points
from embodied_navigation.localization_mapping.verified_map.moments import (
    accumulate_moments, fit_oriented_plane, transform_moments,
)
from embodied_navigation.localization_mapping.verified_map.spatial_index import (
    DependencyIndex, SpatialIndex, bounds_of_points, cell_bounds, cell_of, project_contribution,
)
from embodied_navigation.localization_mapping.verified_map.types import AnchorContribution, EvidenceRef


def support(points, weights, normal=None):
    return AnchorContribution(
        "panel-A", "frame-A", (-1, 0, 2), "wall", accumulate_moments(points, weights),
        len(points), normal, bounds_of_points(points), "block-A",
        EvidenceRef("event-A", "frame-A", "capture-A", "frame-A", 1, 1, "lidar", "extrinsic-A"),
    )


def block(points, weights):
    return tuple((str(i), tuple(xyz), weight) for i, (xyz, weight) in enumerate(zip(points, weights)))


class MomentSuite(unittest.TestCase):
    def test_weighted_float64_order_and_congruence(self):
        single = accumulate_moments(np.array([[2., 3., 5.]], np.float32), [7.])
        self.assertEqual(single, (28., 42., 70., 63., 105., 175., 14., 21., 35., 7.))
        rng = np.random.default_rng(611)
        for _ in range(128):
            points = rng.normal(size=(37, 3)).astype(np.float32)
            weights = rng.uniform(0, 3, len(points)).astype(np.float32)
            weights[3] = 0.0
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            rotation[:, 0] *= np.linalg.det(rotation)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = rotation, rng.normal(size=3)
            direct = accumulate_moments(transform_points(T, points.astype(np.float64)), weights)
            projected = transform_moments(accumulate_moments(points, weights), T)
            np.testing.assert_allclose(projected, direct, rtol=1e-10, atol=1e-9)
        with self.assertRaises(ValueError):
            accumulate_moments([[0, 0, 0]], [-1.])

    def test_same_moments_split_differently(self):
        T = pose_from_xyz_yaw((.035, 0., 0.))
        source_moments, counts, reads = [], [], []
        for coords in [(0, 3, 5, 6), (1, 2, 4, 7)]:
            points = np.zeros((4, 3))
            points[:, 0] = np.array(coords) / 100.
            weights = [1.] * 4
            contribution = support(points, weights)
            source_moments.append(contribution.moment10)

            def load(digest):
                reads.append(digest)
                return block(points, weights)

            buckets = project_contribution(contribution, T, (0, 0, 0), .10, load)
            counts.append([part.point_count for part in buckets])
            if len(buckets) > 1:
                self.assertEqual(buckets[1].sample_ids, ("3",))
            else:
                self.assertIsNone(buckets[0].sample_ids)
                self.assertEqual(reads, [])
        np.testing.assert_allclose(*source_moments, rtol=1e-12, atol=1e-15)
        self.assertEqual(counts, [[4], [3, 1]])
        self.assertEqual(reads, ["block-A"])

    def test_rotating_boundaries_match_pointwise_members_and_local_statistics(self):
        rng = np.random.default_rng(182)
        origin = (0.015, -.031, .075)
        for _ in range(100):
            points = rng.uniform(-.13, .19, (24, 3))
            weights = rng.uniform(.2, 3.5, len(points))
            contribution = support(points, weights)
            T = pose_from_xyz_yaw(rng.uniform(-.9, .9, size=3), rng.uniform(-3., 3.))
            world = transform_points(T, points)
            groups = {}
            for i, xyz in enumerate(world):
                groups.setdefault(cell_of(xyz, origin, .15), []).append(i)
            members = block(points, weights)
            buckets = project_contribution(contribution, T, origin, .15, lambda _: members)
            self.assertEqual(set(groups), {part.cell for part in buckets})
            for part in buckets:
                ids = groups[part.cell]
                self.assertEqual(part.sample_ids, tuple(map(str, ids)))
                self.assertEqual(part.point_count, len(ids))
                self.assertEqual(part.bounds_K, bounds_of_points(points[ids]))
                self.assertEqual(part.bounds_W, bounds_of_points(world[ids]))
                np.testing.assert_allclose(part.moment10, accumulate_moments(world[ids], weights[ids]),
                                           rtol=1e-10, atol=1e-9)
                np.testing.assert_allclose(part.local_moment10, accumulate_moments(points[ids], weights[ids]),
                                           rtol=1e-10, atol=1e-9)

    def test_half_open_negative_boundary_and_absent_members(self):
        self.assertEqual(cell_of((-.1, -.10000001, 0), (0, 0, 0), .1), (-1, -2, 0))
        points = ((-.01, 0, 0), (.01, 0, 0))
        with self.assertRaisesRegex(ValueError, "成员块"):
            project_contribution(support(points, [1, 1]), np.eye(4), (0, 0, 0), .10, lambda _: ())

    def test_two_sides_of_wall_and_degenerate_geometry(self):
        wall = [(1., y, z) for y in (-.05, .0, .05) for z in (-.05, .0, .05)]
        moment = accumulate_moments(wall)
        for side in [-1, 1]:
            plane = fit_oriented_plane(moment, (side, 0., 0.))
            np.testing.assert_allclose(plane.normal, (side, 0., 0.), atol=1e-10)
            self.assertAlmostEqual(np.dot(plane.normal, plane.center) + plane.offset, 0., places=12)
            self.assertGreater(plane.eigenvalues[1], .001)
        self.assertIsNone(fit_oriented_plane(moment, None))
        self.assertIsNone(fit_oriented_plane(moment, (0., 1., 0.)))
        self.assertIsNone(fit_oriented_plane(accumulate_moments(wall[:3]), (1., 0., 0.)))
        corner = [*wall, *((1.+y, 0., z) for _, y, z in wall)]
        self.assertIsNone(fit_oriented_plane(accumulate_moments(corner), (1., 1., 0.)))


class Generation(NamedTuple):
    entity_id: str
    tau_first_ns: int
    tau_last_ns: int


class SpatialLookupSuite(unittest.TestCase):
    def test_index_matches_brute_force_after_caller_mutates_input(self):
        rng = np.random.default_rng(9)
        lows = rng.uniform(-12., 12., (750, 3))
        highs = lows + rng.uniform(0., 1., (750, 3))
        boxes = np.stack((lows, highs), axis=1)
        index = SpatialIndex(enumerate(boxes))
        boxes[:] = 100.
        for _ in range(120):
            a = rng.uniform(-12., 12., 3)
            b = a + rng.uniform(.3, 8., 3)
            expected = tuple(np.flatnonzero(np.all((lows <= b) & (a <= highs), axis=1)))
            self.assertEqual(index.within((a, b)), expected)
        self.assertEqual(len(index), 750)
        self.assertEqual(index[:2], (0, 1))
        self.assertEqual(tuple(index), tuple(range(750)))
        self.assertEqual(index.entries()[0][1][0], tuple(lows[0]))
        with self.assertRaises(FrozenInstanceError):
            index._order = ()

    def test_layers_generations_and_unmoved_ray_invalidation(self):
        lower = cell_bounds((0, 0, 0), (0, 0, 0), .15)
        upper = cell_bounds((0, 0, 20), (0, 0, 0), .15)
        first, second = Generation("chair", 3, 100), Generation("chair", 120, 140)
        objects = SpatialIndex(((first, lower), (second, upper)))
        self.assertEqual(objects.within(lower), (first,))
        self.assertEqual(objects.within(upper), (second,))
        self.assertEqual(objects.history("chair"), (first, second))
        self.assertEqual(objects.history("chair", 100), (first,))
        self.assertEqual(objects.history("chair", 110), ())
        self.assertEqual(objects.history("chair", 120), (second,))
        old, new = (0, 0, 0), (2, 0, 0)
        deps = DependencyIndex([("A", "wall"), ("B", "box"), ("C", "unmoved")],
                               [(old, "ray-old"), (new, "unmoved"), (new, "unmoved")])
        self.assertEqual(deps.for_anchor("A"), {"wall"})
        self.assertEqual(deps.rays_for([old, new]), {"ray-old", "unmoved"})
