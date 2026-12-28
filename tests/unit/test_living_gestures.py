"""近身手势只避开本人感知到的邻人，保持挥手高度与手指握姿。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.close_steps import contract, observation
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive
from embodied_navigation.simulation.street.living.perception import Percept


class GestureTests(unittest.TestCase):
    def setUp(self):
        names = ["Hip", "NeckTwist01", "Head"]
        parents = [-1, 0, 1]
        t = [(0., 0., .84), (0., 0., .54), (0., 0., .18)]
        for side, sign in (("L_", 1.), ("R_", -1.)):
            i = len(names)
            names.extend(side + part for part in ("Upperarm", "Forearm", "Hand", "Mid1", "Thigh", "Calf", "Foot"))
            parents.extend((0, i, i+1, i+2, 0, i+4, i+5))
            t.extend(((0., sign * .2, .48), (.21, 0., -.16), (.24, 0., .22), (.05, .01, .03),
                      (0., sign * .1, 0.), (0., 0., -.36), (0., 0., -.38)))
        self.rig = Rig({"joints": np.asarray(names), "parents": np.asarray(parents)})
        self.t = np.array([t])
        self.q = np.zeros((1, len(names), 4))
        self.q[..., 3] = 1.
        self.left, self.right = [names.index(side + "_Hand") for side in "LR"]
        self.zero = np.zeros((1, 4, 2))

    def sample(self, mode="wave", xy=(.68, .2), visible=True, state=None):
        drive = Drive((0., 0., 0.), 0., action=mode, device=mode == "lean", overlay="portrait" if mode == "lean" else "")
        other = Drive((*xy, 0.), 0.)
        seen = Percept(neighbors=[1]) if visible else Percept(channel="sound")
        snapshot = observation([drive, other], [seen, Percept()], np.zeros((2, 2)))
        q = self.q.copy()
        world = self.rig.world(self.t, q)
        contract(self.rig, self.t, q, world, [drive], snapshot, .01,
                 self.zero.copy() if state is None else state, .025, np.zeros((1, 2, 1, 3)))
        return world[0]

    def test_high_hand_on_near_side_only_keeps_fingers_height_and_orientation(self):
        before = self.sample(visible=False)
        for mode in ("wave", "signal", "lean"):
            for y, near, far in ((.2, self.left, self.right), (-.2, self.right, self.left)):
                after = self.sample(mode, (.68, y))
                self.assertLess(after[near, 0, 3], before[near, 0, 3] - .01)
                self.assertAlmostEqual(after[near, 2, 3], before[near, 2, 3])
                np.testing.assert_allclose(after[near, :3, :3], before[near, :3, :3], atol=1.e-8)
                np.testing.assert_allclose(after[near+1] - after[near], before[near+1] - before[near], atol=1.e-8)
                np.testing.assert_array_equal(after[far], before[far])
                np.testing.assert_array_equal(after[:3], before[:3])

    def test_unseen_outside_reach_and_lowered_hands_are_not_retracted(self):
        before = self.rig.world(self.t, self.q)[0]
        for xy, visible in [((.68, .2), False), ((1.1, .2), True), ((-.7, .2), True)]:
            np.testing.assert_array_equal(self.sample(xy=xy, visible=visible), before)
        self.t[0, self.left, 2] = -.26
        np.testing.assert_array_equal(self.sample(), self.rig.world(self.t, self.q)[0])

    def test_held_parcel_and_reflex_are_unchanged(self):
        original = self.rig.world(self.t, self.q)[0]
        for mode in ("carry", "grip", "place", "lift", "left", "fall", "laces", "kneel"):
            np.testing.assert_array_equal(self.sample(mode), original)

    def test_lost_contact_has_monotone_speed_limited_release(self):
        state = self.zero.copy()
        samples = [self.sample(visible=tick < 7, state=state)[self.left, 0, 3] for tick in range(17)]
        self.assertLess(samples[6], samples[0] - .08)
        self.assertTrue((np.diff(samples[6:]) >= -1.e-9).all())
        self.assertLessEqual(np.max(np.abs(np.diff(samples))), .025 * 1.2 + 1.e-8)
        np.testing.assert_array_equal(state, self.zero)

    def test_nearly_straight_elbow_tapers_and_a_bent_elbow_can_protect_the_forearm(self):
        elbow = self.left - 1
        self.t[0, elbow] = (.23, 0., -.005)
        self.t[0, self.left] = (.23, 0., .005)
        before = self.sample(visible=False)
        after = self.sample()
        self.assertLess(np.linalg.norm(after[self.left] - before[self.left]), .005)
        self.t[0, elbow] = (.29, 0., -.18)
        self.t[0, self.left] = (.09, -.37, .26)
        before = self.sample(visible=False)
        self.assertGreater(np.linalg.norm(before[self.left, :2, 3] - [.63, .2]), .36)
        after = self.sample(xy=(.63, .2))
        self.assertLess(after[self.left, 0, 3], before[self.left, 0, 3] - .01)
