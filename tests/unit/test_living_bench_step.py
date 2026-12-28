"""从真实动作图接口复核长椅微步、刚性抓握、受惊切换和非零楼层地面。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living import runtime
from embodied_navigation.simulation.street.living.citizens import Intent
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph
from living_fixtures import world


def foot_graph(toes=False):
    """合成两个不同鞋底的角色，膝初始弯曲，左鞋跟低于支撑面三厘米。"""
    parts = ["Hip", "NeckTwist01", "Head", "L_Mid1", "R_Mid1"]
    parents = [-1, 0, 1, 0, 0]
    offsets = [(0., 0., .89), (0., 0., .44), (0., 0., .24), (.31, .11, .1), (.31, -.11, .1)]
    for side, sign in (("L_", 1), ("R_", -1)):
        n = len(parts)
        parts.extend(side + k for k in ("Thigh", "Calf", "Foot"))
        parents.extend((0, n, n+1))
        offsets.extend(((0., .11 * sign, 0.), (.18, 0., -.405), (-.17, 0., -.425)))
    if toes:
        for side, parent in (("L_", 7), ("R_", 10)):
            parts.extend(side + k for k in ("ToeBase", "ToeBaseShareBone"))
            parents.extend((parent, parent))
            offsets.extend(((.10, 0., -.04), (.10, 0., -.04)))
    rig = Rig({"joints": np.array(parts), "parents": np.array(parents)})
    bank = MotionBank.__new__(MotionBank)
    bank.rig = rig
    bank.models = ["shoes", "boots"]
    bank.t = np.tile(np.asarray(offsets, np.float32), (2, 244, 1, 1))
    bank.q = np.zeros((2, 244, len(parts), 4), np.float32)
    bank.q[..., 3] = 1.
    if toes:
        bank.q[:, :, (11, 13), 1] = np.sin(.22)
        bank.q[:, :, (11, 13), 3] = np.cos(.22)
    bank.ranges = {(model, tag): (0, 243, 2.) for model in bank.models
                   for tag in ("chair", "idle", "slow", "grip", "left", "turn_left")}
    bank.geometry = {}
    for model, depth in zip(bank.models, (.09, .07)):
        sole = np.array([[-.08, -.04, -depth], [-.08, .04, -depth], [.16, 0., -depth]])
        bank.geometry[model] = {side + "_Foot": (sole, None) for side in "LR"}
    return MotionGraph(bank, bank.models, [0., 0.])


class BenchStepTests(unittest.TestCase):
    def setUp(self):
        self.drives = [Drive((0., y, z), .28, speed=.55, action="move", bench_step=True)
                       for y, z in ((0., 0.), (1., 1.8))]

    def test_only_bench_intent_sets_the_flag_and_substeps_use_the_destination(self):
        scene = world()
        i = next(p.index for p in scene.people if p.assignment == "commute")
        point = scene.people[i].xy
        for label, delta, expected in (("approach_bag", 2., False), ("approach_bag", .7, True),
                                       ("approach_seat", .6, True), ("going", .6, False)):
            scene.intents[i] = Intent(label, point + [delta, 0.], .5)
            self.assertEqual(scene.drives()[i].bench_step, expected)
        a = self.drives[0]
        b = replace(a, bench_step=False)
        self.assertTrue(runtime._drive(b, a, .2, .08).bench_step)
        self.assertFalse(runtime._drive(a, b, .2, .08).bench_step)

    def test_ground_and_bone_lengths_without_moving_hands_or_hip(self):
        graph = foot_graph()
        raw = foot_graph().evaluate(.0, [replace(d, bench_step=False) for d in self.drives])
        frame = graph.evaluate(.0, self.drives)
        np.testing.assert_array_equal(raw.palms, frame.palms)
        np.testing.assert_array_equal(raw.matrices[:, :5], frame.matrices[:, :5])
        for i, d in enumerate(self.drives):
            for foot in (7, 10):
                body = frame.matrices[i, foot]
                np.testing.assert_allclose(body[:3, :3], raw.matrices[i, foot, :3, :3], atol=1.e-6)
                vertices = graph.bank.geometry[graph.models[i]][graph.rig.names[foot]][0]
                low = (vertices @ body[2, :3]).min() + body[2, 3]
                self.assertAlmostEqual(low, d.position[2] + .001, places=6)
        xyz = frame.matrices[:, :, :3, 3]
        segment = xyz[:, 1:] - xyz[:, graph.rig.parents[1:]]
        np.testing.assert_allclose(np.linalg.norm(segment, axis=-1), np.linalg.norm(raw.t[:, 1:], axis=-1), atol=1.e-6)

    def test_short_support_motion_reduces_slide_and_does_not_move_a_settled_resident(self):
        graph = foot_graph()
        a, b = self.drives
        b = replace(b, action="chair", elapsed=4., duration=10.)
        old = graph.evaluate(.0, [a, b])
        new = graph.evaluate(.025, [replace(a, position=(.012, 0., 0.)), b])
        delta = new.matrices[0, [7, 10], :2, 3] - old.matrices[0, [7, 10], :2, 3]
        self.assertLess(float(np.linalg.norm(delta, axis=1).max()), .002)
        np.testing.assert_array_equal(new.q[1], old.q[1])
        self.assertNotIn(1, graph.foot_support)

    def test_interruption_keeps_the_last_foot_pose_then_releases_without_new_targets(self):
        for action in ("left", "grip"):
            graph = foot_graph()
            graph.evaluate(.0, self.drives)
            prior = graph.evaluate(.025, [replace(d, position=(.02, *d.position[1:])) for d in self.drives])
            changed = [replace(d, position=(.02, *d.position[1:]), action=action, bench_step=False, duration=1.)
                       for d in self.drives]
            current = graph.evaluate(.030, changed)
            np.testing.assert_allclose(prior.matrices, current.matrices, atol=1.e-7)
            self.assertEqual(graph.foot_support, {})
            released = graph.evaluate(.30, [replace(d, elapsed=.27) for d in changed])
            np.testing.assert_allclose(released.matrices, foot_graph().evaluate(.30, changed).matrices, atol=1.e-7)

    def test_switch_during_a_short_step_does_not_lift_the_whole_boot_at_once(self):
        graph = foot_graph()
        a = graph.evaluate(.100, [replace(d, bench_step=False) for d in self.drives])
        seated = [replace(d, speed=0., action="chair", duration=7.) for d in self.drives]
        b = graph.evaluate(.105, seated)
        np.testing.assert_allclose(a.matrices, b.matrices, atol=1.e-7)
        for j in range(1, 22):
            before = b
            dt = .005
            b = graph.evaluate(.105 + j*dt, [replace(d, yaw=d.yaw + j*2.37*dt, elapsed=j*dt) for d in seated])
            cosine = np.abs(np.sum(before.q[:, 5:] * b.q[:, 5:], axis=-1))
            self.assertGreater(float(cosine.min()), np.cos(4.51*dt))
        self.assertGreater(b.matrices[0, 7, 2, 3] - a.matrices[0, 7, 2, 3], .02)

    def test_interrupted_seat_clock_does_not_creep_and_normal_walking_releases(self):
        graph = foot_graph()
        seated = [replace(d, speed=0., action="chair", duration=5., elapsed=.3) for d in self.drives]
        graph.evaluate(.0, seated)
        held = [replace(d, position=(-.03, *d.position[1:]), elapsed=.325) for d in seated]
        fixed = graph.evaluate(.025, held)
        for time in (.05, .075, .1):
            np.testing.assert_allclose(graph.evaluate(time, held).matrices, fixed.matrices, atol=1.e-7)
        for j in range(1, 60):
            moving = [replace(d, position=(.015*j, *d.position[1:]), yaw=.28 - .05*j,
                              distance=.015*j, elapsed=.025*j, bench_step=False) for d in self.drives]
            prior = graph.evaluate(.1 + .025*j, moving)
            if j == 10:
                self.assertIn(0, graph.foot_support)
            if j >= 38:
                self.assertEqual(graph.foot_support, {})
        np.testing.assert_allclose(prior.matrices, foot_graph().evaluate(1.575, moving).matrices, atol=1.e-7)

    def test_toes_use_their_own_neutral_rotation_only_when_lifted(self):
        graph = foot_graph(toes=True)
        plain = [replace(d, bench_step=False) for d in self.drives]
        a = foot_graph(toes=True).evaluate(.0, plain)
        b = graph.evaluate(.0, self.drives)
        np.testing.assert_array_equal(a.q[:, (12, 14)], b.q[:, (12, 14)])
        self.assertTrue(np.all(b.q[:, 11, 1] > 0.))
        self.assertLess(b.q[0, 11, 1], b.q[1, 11, 1])
        self.assertLess(b.q[1, 11, 1], a.q[1, 11, 1])
        c = graph.evaluate(.005, [replace(d, action="grip", duration=2.6) for d in plain])
        np.testing.assert_allclose(b.matrices, c.matrices, atol=1.e-7)
        self.assertFalse(graph.foot_support)
