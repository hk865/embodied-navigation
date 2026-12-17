"""核查走廊评分的前向和时窗定义、视觉更新和回滚记录。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.probability_map.corridor_motion import forward
from embodied_navigation.localization_mapping.probability_map.visual_audit import retained


class MotionTests(unittest.TestCase):
    def test_camera_axis_half_open_window(self):
        t = np.arange(0, 1201) / 10.
        tr = np.column_stack([t, -t, np.zeros((len(t), 5)), np.ones(len(t))])
        calib = dict(extrinsic_R=np.eye(3), extrinsic_T=np.zeros(3),
                     Rcl=np.roll(np.eye(3), -1, axis=0), Pcl=np.zeros(3))
        pairs = np.array([[49.9, 50.1], [50., 50.2], [76., 76.2], [99., 99.2], [117., 117.2]])
        held = dict(t=pairs, pnp_good=np.ones(5, bool), pnp_speed=np.array([1., 1., .4, 1., 1.]),
                    gyro_good=np.array([True, False, True, True, True]), speed=np.ones(5))
        row = forward(tr, calib, held)
        self.assertEqual(row["valid"], 3)
        self.assertEqual(row["conflict_indices"], [1, 3])
        self.assertEqual(row["both"], 1)
        self.assertAlmostEqual(row["front_m"], -67.)
        with self.assertRaises(ValueError):
            forward(tr[t != 76.], calib, held)

    def test_rollback_respects_levels_and_frames(self):
        steps = [(3, 2, 0, 20, 1, 0), (3, 1, 0, 7, 1, 0), (3, 1, -1, 0, 0, 1),
                 (4, 0, 0, 6, 1, 0), (4, 0, -1, 0, 0, 1), (5, 3, 0, 5, 1, 0)]
        self.assertEqual(retained(steps), ({3, 5}, 25))
        with self.assertRaises(ValueError):
            retained([(1, 1, 0, 0, 0, 0)])
