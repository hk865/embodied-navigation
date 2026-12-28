"""无引擎环境验证在线关节混合、位移相位和动作边界。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.anatomy import support_pair
from embodied_navigation.simulation.street.living.bottle import PersonalBottle
from embodied_navigation.simulation.street.living.handset import HandsetGrip
from embodied_navigation.simulation.street.living.kinematics import blend, spin, transform_array
from embodied_navigation.simulation.street.living.laces import elbow_point
from embodied_navigation.simulation.street.living.motion import Drive, choose_clip, key_frame, transfer_phase
from living_fixtures import read, world


class LivingMotionTest(unittest.TestCase):
    def test_support_vertex_is_not_selected_by_horizontal_speed(self):
        vertices = np.array([[.1, 0., 0.], [0., 0., .05]])
        tr = np.array([[0., 0., 0., 0., 0., 0., 1.], [0., 0., 0., 0., 0., 1., 0.]])
        displacement, above = support_pair(vertices, tr, np.zeros(2))
        self.assertAlmostEqual(displacement[0], .2)
        self.assertEqual(above[0], 0.)

    def test_laces_limit_reach_without_stretching_or_reversing_the_elbow(self):
        start = np.zeros((3, 3))
        elbow = np.tile([.3, 0., 0.], (3, 1))
        finger = elbow + [0., .25, 0.]
        pole = np.tile([.0, 1., .0], (3, 1))
        goal = np.array([[.4, 0., 0.], [.8, .1, 0.], [-.01, 0., 0.]])
        mid, end = elbow_point(start, elbow, finger, goal, pole)
        np.testing.assert_allclose(np.linalg.norm(mid, axis=1), .3)
        np.testing.assert_allclose(np.linalg.norm(end - mid, axis=1), .25)
        np.testing.assert_allclose(end[0], goal[0])
        self.assertTrue(np.all(mid[:, 1] > 0.))
        self.assertLess(np.linalg.norm(end[1]), .55)
        self.assertGreater(np.linalg.norm(end[2]), .05)
        for duration in (4., 5., 6.):
            down = Drive((0, 0, 0), 0., elapsed=duration/2, duration=duration)
            self.assertTrue(26 < key_frame("laces", down, 0, 145, 0, 0.) < 116)

    def test_device_offset_uses_actor_order_and_model_size(self):
        hands = HandsetGrip.__new__(HandsetGrip)
        hands.wrist = 1
        hands.offset = np.array([[.04, .08, .03], [.04, .095, .02]])
        poses = np.tile(np.eye(4), (3, 2, 1, 1))
        poses[2, 1, :3, :3] = Rotation.from_rotvec([0., 0., np.pi/2]).as_matrix()
        poses[2, 1, :3, 3] = [1., 2., 3.]
        a, b = hands.targets(poses, [2, 0], [1, 0])
        np.testing.assert_allclose(a[:3], [.905, 2.04, 3.02], atol=1e-6)
        np.testing.assert_allclose(b[:3], hands.offset[0])

    def test_outfit_is_seeded_and_does_not_change_the_actor_count_prefix(self):
        def descriptions(n, seed):
            descriptions = read("living_motion")["models"]
            return [p.appearance(descriptions) for p in world(n=n, seed=seed).people]

        row = descriptions(24, 41)
        self.assertEqual(row[:18], descriptions(18, 41))
        self.assertNotEqual([x["fabric"] for x in row], [x["fabric"] for x in descriptions(24, 15)])
        self.assertGreaterEqual(len({x["description"] for x in row}), 20)
        self.assertIn("墨镜", row[10]["description"])
        self.assertIn("黑色背心", row[12]["description"])

    def test_bottle_falls_remains_on_ground_until_owner_returns(self):
        bottle = PersonalBottle(.25, np.array([.35, .1, .2]), lambda p: .34)
        raised = np.array([1., 1., 1.3])
        origin = bottle.target(raised, None, 0.)
        d = Drive((1., 1., .34), np.pi/2, action="retrieve", duration=2.5)
        self.assertEqual(bottle.target(raised, d, .1), origin)
        self.assertAlmostEqual(bottle.target(raised, d, .3)[2], origin[2] - 9.81 * .02)
        rest = bottle.target(raised, None, .8)
        np.testing.assert_allclose(rest[:3], [.9, 1.35, .465])
        self.assertEqual(bottle.target(raised, None, 10.), rest)
        grip = Drive(d.position, d.yaw, action=d.action, elapsed=1.35, duration=2.5)
        self.assertEqual(key_frame("retrieve", grip, 0, 75, 0, 0), 41)
        self.assertEqual(bottle.target(raised, grip, 11.), rest)
        self.assertFalse(bottle.held)
        bottle.target(np.array([.9, 1.35, .54]), grip, 12.)
        self.assertTrue(bottle.held)
        self.assertEqual(bottle.target(raised, None, 14.), origin)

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

    def test_changing_speed_keeps_the_same_foot_forward(self):
        before, after = (5, 80, 2.67), (98, 75, 2.7)
        d = Drive((0, 0, 0), 0., distance=57.3, speed=1.41)
        phase = (27/80 - d.distance / before[2]) % 1.
        new = transfer_phase("walk", "brisk", d.distance, phase, before, after)
        self.assertAlmostEqual(key_frame("walk", d, *before, phase), 32.)
        self.assertAlmostEqual(key_frame("brisk", d, *after, new), 136.)
        old = "walk"
        for speed in [1.35, 1.27] * 8:
            old = choose_clip(Drive(d.position, 0., speed=speed), old)
            self.assertEqual(old, "walk")
        self.assertEqual(choose_clip(d, old), "brisk")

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
