"""检查留出扫描与关键帧的时间隔离、有限面元及坐标系。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.heldout_geometry import (
    eligible_scan,
    finite_planes,
    reconstruct,
)
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe


class HeldoutGeometryTests(unittest.TestCase):
    def test_strictly_separate_full_scan(self):
        self.assertTrue(eligible_scan(400_000_000, np.array([100_000_000, 810_000_000])))
        self.assertFalse(eligible_scan(400_000_000, np.array([100_000_001])))
        self.assertFalse(eligible_scan(400_000_000, np.array([809_999_999])))
        self.assertFalse(eligible_scan(400_000_000, np.array([400_000_000])))

    def test_known_residual_does_not_extend_beyond_patch(self):
        x, y = np.mgrid[-0.1:0.11:0.05, -0.1:0.11:0.05]
        points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        distance, residual = finite_planes(points, np.array([[0, 0, 0.023], [1, 0, 0]]))
        self.assertAlmostEqual(distance[0], 0.023)
        self.assertAlmostEqual(abs(residual[0]), 0.023)
        self.assertTrue(np.isnan(residual[1]))

    def test_line_is_not_a_plane(self):
        points = np.column_stack((np.linspace(-0.1, 0.1, 18), np.zeros((18, 2))))
        _, residual = finite_planes(points, np.array([[0, 0, 0.01]]))
        self.assertTrue(np.isnan(residual[0]))

    def test_imu_origin_not_rotated_twice(self):
        lidar = np.eye(4)
        lidar[2, 3] = 0.11
        key = Keyframe((0, 1), 12, np.eye(4), lidar, np.array([[1.0, 0.0, 0.0]]))
        base = np.eye(4)
        base[:2, :2] = [[0, -1], [1, 0]]
        base[0, 3] = 0.8
        cloud = reconstruct([key], base[None, :, :], np.array([0.02, 0.0, 0.0]))
        np.testing.assert_allclose(cloud, [[0.8, 1.02, 0.11]])
