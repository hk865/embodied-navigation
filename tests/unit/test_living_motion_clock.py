"""同一动画片段由不同日程先后调用时，只有动作时钟确实回跳才重新混合。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph


class MixedClockTests(unittest.TestCase):
    def graph(self, tags, residents=1):
        """用线性抬手的局部动作表测量接力前后手掌的实际世界位姿。"""
        bank = MotionBank.__new__(MotionBank)
        bank.models = ["pedestrian"]
        bank.rig = Rig({
            "joints": np.array(["Hip", "Hip/NeckTwist01", "Hip/NeckTwist01/Head",
                                "Hip/L_Mid1", "Hip/R_Mid1"]),
            "parents": np.array([-1, 0, 1, 0, 0]),
        })
        bank.ranges = {("pedestrian", tag): (0, 120, 2.) for tag in tags}
        bank.t = np.zeros((1, 122, 5, 3), np.float32)
        bank.t[0, :, 4, 2] = np.arange(122) / 120.
        bank.q = np.zeros((1, 122, 5, 4), np.float32)
        bank.q[..., 3] = 1.
        return MotionGraph(bank, bank.models * residents, [0.] * residents)

    def test_same_clip_restart_blends_only_the_restarted_person(self):
        for tag in ("wave", "watch", "idle", "look", "lean"):
            with self.subTest(tag=tag):
                graph = self.graph([tag], 2)
                earlier = Drive((0., 0., 0.), 0., action=tag, elapsed=3.6)
                fresh = replace(earlier, elapsed=.005)
                before = graph.evaluate(3.6, [earlier, earlier])
                after = graph.evaluate(3.605, [fresh, replace(earlier, elapsed=3.605)])
                np.testing.assert_allclose(before.palms[0], after.palms[0], atol=1.e-6)
                self.assertGreater(after.palms[1, 1, 2], before.palms[1, 1, 2])
                middle = graph.evaluate(3.715, [replace(fresh, elapsed=.115), earlier])
                self.assertTrue(.2 < middle.palms[0, 1, 2] < .7)
                done = graph.evaluate(3.83, [replace(fresh, elapsed=.23), earlier])
                self.assertAlmostEqual(done.palms[0, 1, 2], .23 / 4., places=5)

    def test_walking_and_running_follow_distance_even_when_schedule_restarts(self):
        for tag, speed in (("slow", .7), ("walk", 1.), ("brisk", 1.6), ("run", 2.1), ("carry", .8)):
            with self.subTest(tag=tag):
                graph = self.graph([tag])
                earlier = Drive((0., 0., 0.), 0., action=tag, speed=speed, elapsed=3., distance=1.98)
                graph.evaluate(3., [earlier])
                new = graph.evaluate(3.1, [replace(earlier, elapsed=.1, distance=2.04)])
                self.assertAlmostEqual(new.palms[0, 1, 2], .02, places=5)

    def test_reverse_place_and_frozen_action_do_not_restart(self):
        graph = self.graph(["grip"])
        old = Drive((0., 0., 0.), 0., action="place", elapsed=.2, duration=2.)
        first = graph.evaluate(.2, [old])
        same = graph.evaluate(.3, [old])
        np.testing.assert_array_equal(first.palms, same.palms)
        next_frame = graph.evaluate(.4, [replace(old, elapsed=.3)])
        self.assertAlmostEqual(next_frame.palms[0, 1, 2], .85, places=5)

    def test_looping_source_uses_forward_local_clock(self):
        graph = self.graph(["wave"])
        waving = Drive((0., 0., 0.), 0., action="wave", elapsed=3.99)
        graph.evaluate(3.99, [waving])
        frame = graph.evaluate(4.01, [replace(waving, elapsed=4.01)])
        self.assertAlmostEqual(frame.palms[0, 1, 2], .0025, places=5)

    def test_help_changes_only_the_remaining_prone_interval(self):
        graph = self.graph(["fall", "idle"], 2)
        # 两人同一时刻倒地，第一人在第 4.2 秒受到检查。
        standing = Drive((0., 0., 0.), 0., action="idle")
        initial = replace(standing, action="fall", elapsed=4.2, duration=24.)
        dutiful = replace(initial, duration=12.2)
        last = graph.evaluate(4.2, [initial, initial])
        first = graph.evaluate(4.205, [replace(dutiful, elapsed=4.205), replace(initial, elapsed=4.205)])
        shift = first.palms[:, 1, 2] - last.palms[:, 1, 2]
        self.assertGreater(shift[0], shift[1])
        self.assertGreater(shift[1], 0.)
        self.assertLess(shift[0], .001)
        # 测试片长 120 帧，最后 48 帧仍以每秒 30 帧播放。
        rise = graph.evaluate(10.6, [replace(dutiful, elapsed=10.6), replace(initial, elapsed=10.6)])
        self.assertAlmostEqual(rise.palms[0, 1, 2], .6, places=5)
        self.assertLess(rise.palms[1, 1, 2], .6)
        done = graph.evaluate(12.2, [replace(dutiful, elapsed=12.2), replace(initial, elapsed=12.2)])
        self.assertAlmostEqual(done.palms[0, 1, 2], 1., places=5)
        graph.evaluate(12.5, [standing, standing])
        reset = graph.evaluate(12.8, [replace(initial, elapsed=.2)]*2)
        again = graph.evaluate(13.1, [replace(initial, elapsed=.5)]*2)
        self.assertGreater(reset.palms[0, 1, 2], again.palms[0, 1, 2])
        self.assertAlmostEqual(again.palms[0, 1, 2], .125, places=5)
