"""验证连续换挡不抛弃混合姿态，持续转身时首尾不闭合的动捕也能接上。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph


class GaitLinkTests(unittest.TestCase):
    def setUp(self):
        # 三段步态用不同的抬脚高度和踝角，各片段内部保留里程驱动的渐变。
        bank = MotionBank.__new__(MotionBank)
        bank.models = ["walker"]
        names = ["Hip", "Hip/L_Foot", "Hip/L_Foot/L_Mid1", "Hip/R_Mid1", "Hip/NeckTwist01",
                 "Hip/NeckTwist01/Head"]
        bank.rig = Rig(dict(joints=np.array(names), parents=np.array([-1, 0, 1, 0, 0, 4])))
        bank.ranges = {}
        bank.t = np.zeros((1, 6*102, 6, 3), np.float32)
        bank.t[..., 2, 0] = .24
        bank.q = np.zeros((1, 6*102, 6, 4), np.float32)
        bank.q[..., 3] = 1.
        for i, tag in enumerate(("slow", "walk", "brisk", "turn_left", "turn_right", "idle")):
            bank.ranges["walker", tag] = (i*102, 100, 2.)
            sl = slice(i*102, i*102+101)
            a = np.linspace(.2*i, .2*i+.4, 101)
            bank.t[0, sl, 1, 2] = a/2
            bank.q[0, sl, 1] = Rotation.from_euler("y", a).as_quat()
        self.graph = MotionGraph(bank, ["walker"], [.0])

    def sample(self, seconds, action, elapsed, distance=0.):
        step = Drive((0., 0., 0.), 0., speed=1., distance=distance, action=action, elapsed=elapsed)
        return self.graph.evaluate(seconds, [step]).palms[0, 0]

    def test_third_gait_keeps_partial_swing_and_keeps_moving(self):
        self.sample(0., "slow", 0., .6)
        self.sample(.10, "walk", .10, .71)
        old = self.sample(.195, "walk", .195, .805)
        new = self.sample(.20, "brisk", .2, .81)
        self.assertLess(np.linalg.norm(new-old), .005)
        self.assertGreater(np.linalg.norm(new-old), .0001)
        later = self.sample(.46, "brisk", .46, 1.07)
        self.assertGreater(np.linalg.norm(later-old), .03)

    def test_turn_wrap_preserves_foot_until_new_cycle_blends_in(self):
        for side in ("turn_left", "turn_right"):
            with self.subTest(side=side):
                self.sample(0., side, 99.90/30.)
                old = self.sample(.3, side, 99.95/30.)
                beginning = self.sample(.305, side, 100.10/30.)
                np.testing.assert_allclose(beginning, old, atol=1.e-6)
                later = self.sample(.57, side, 108./30.)
                self.assertGreater(np.linalg.norm(later-old), .05)

    def test_uninterrupted_gait_keeps_the_distance_clock(self):
        self.sample(0., "walk", 0., .5)
        before = self.sample(.1, "walk", .1, 1.)
        after = self.sample(.2, "walk", .2, 1.2)
        self.assertGreater(np.linalg.norm(after-before), .01)
