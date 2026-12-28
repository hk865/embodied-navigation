"""无引擎环境验证在线关节混合、位移相位和动作边界。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.kinematics import blend, spin, transform_array
from embodied_navigation.simulation.street.living.motion import Drive, choose_clip, key_frame


class LivingMotionTest(unittest.TestCase):
    def test_no_quaternion_flip_between_opposite_encodings(self):
        q = Rotation.from_euler("z", [0.1, -2., 3.]).as_quat()
        np.testing.assert_allclose(blend(q, -q, .5), q, atol=1e-7)

    def test_joint_spin_matches_world_left_product(self):
        source = Rotation.from_euler("xy", [[.4, .9], [-.8, 1.2]])
        angle = np.array([-.5, 1.3])
        result = Rotation.from_quat(spin(source.as_quat(), angle))
        expected = Rotation.from_euler("z", angle) * source
        np.testing.assert_allclose(result.as_matrix(), expected.as_matrix(), atol=1e-7)

    def test_physx_uses_xyzw_and_column_translation(self):
        m = np.eye(4)[None, None]
        m[0, 0, :3, 3] = [2, 3, 1]
        m[0, 0, :3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
        np.testing.assert_allclose(transform_array(m).ravel(), [2, 3, 1, 0, 0, 2**-.5, 2**-.5], atol=1e-6)

    def test_gait_tracks_distance_and_frozen_feet(self):
        for time in (0., 2., 9.):
            d = Drive((0, 0, 0), 0, distance=.5, elapsed=time)
            self.assertEqual(key_frame("walk", d, 10, 80, 2, 0), 30)
        self.assertEqual(choose_clip(d), "idle")
        self.assertEqual(choose_clip(Drive((0, 0, 0), 0, turn_rate=-1.)), "turn_right")
        self.assertEqual(choose_clip(Drive((0, 0, 0), 0, speed=1.6)), "brisk")

    def test_injury_has_variable_dwell_without_reversing_impact(self):
        def sample(seconds, duration):
            d = Drive((0, 0, 0), 0, action="fall", elapsed=seconds, duration=duration)
            return key_frame("fall", d, 0, 190, 0, 0)
        self.assertAlmostEqual(sample(1., 18.), sample(1., 25.))
        self.assertTrue(44 < sample(17., 25.) < 72)
        self.assertGreater(sample(17., 18.), 150)
        self.assertEqual(sample(35., 25.), 190)

    def test_tying_shoes_retains_the_real_rise_and_descent(self):
        d = Drive((0, 0, 0), 0, action="bend", elapsed=2., duration=5.)
        self.assertTrue(26 < key_frame("bend", d, 0, 64, 0, 0) < 35)
