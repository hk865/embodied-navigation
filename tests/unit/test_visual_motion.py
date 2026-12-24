"""可见域、长短时证据约束。"""

import unittest

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.localization_mapping.midterm_map.visual_projection import visible_returns
from embodied_navigation.localization_mapping.midterm_map.visual_motion import FlowConfig, _consistent


class VisualEvidenceTest(unittest.TestCase):
    def test_nearest_valid_and_in_front(self):
        """同一像素的无效近点不能遮挡有效点，背向和视野外保持未知。"""
        camera = PinholeCamera(20, 20, 10, 10)
        xyz = np.array([[0, 0, 1], [0, 0, 3], [0, 0, 2], [0, 0, -1], [1, 0, 1], [0, 1, 3.]])
        valid = np.array([False, True, True, True, True, True])
        mask = visible_returns(xyz, valid, camera, np.eye(4), (20, 20))
        np.testing.assert_array_equal(mask, [False, False, True, False, False, True])
        self.assertFalse(visible_returns(xyz, ~np.ones_like(valid), camera, np.eye(4), (20, 20)).any())

    def test_speed_uses_actual_gap_and_direction(self):
        short = np.array([[0.55, 0], [1, 0], [1, 0], [1, 0]])
        long = np.array([[2, 0], [-2, 0], [1, 0], [2, 0]])
        for dt, first in ((0.1, True), (0.116666667, False)):
            actual = _consistent(short, long, dt, 0.3, FlowConfig())
            np.testing.assert_array_equal(actual, [first, False, False, True])
