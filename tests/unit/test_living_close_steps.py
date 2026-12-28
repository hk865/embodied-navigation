"""用合成定长骨架复核近身收步、握姿、视线隔离与退场。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.close_steps import observation
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.laces import elbow_point
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph
from embodied_navigation.simulation.street.living.perception import Percept


def fixture():
    """同一人的双侧肢体都向前伸出，两个模型的鞋底顶点数不同。"""
    names = ["Hip", "NeckTwist01", "Head"]
    parents = [-1, 0, 1]
    shifts = [(0., 0., .86), (0., 0., .47), (0., 0., .24)]
    for side, sign in (("L_", 1.), ("R_", -1.)):
        start = len(names)
        names.extend(side + n for n in ("Thigh", "Calf", "Foot", "Upperarm", "Forearm", "Hand", "Mid1"))
        parents.extend((0, start, start + 1, 0, start + 3, start + 4, start + 5))
        shifts.extend(((0., .11 * sign, 0.), (.23, 0., -.36), (.06, 0., -.40),
                       (0., .14 * sign, .45), (.14, .04, -.29), (.26, -.04, -.13), (.09, 0., 0.)))
    bank = MotionBank.__new__(MotionBank)
    bank.rig = Rig({"joints": np.asarray(names), "parents": np.asarray(parents)})
    bank.models = ["short", "tall"]
    bank.geometry = {m: {s + "_Foot": (np.array([[0., 0., -.10]] * (2+i)), None) for s in "LR"}
                     for i, m in enumerate(bank.models)}
    bank.ranges = {(model, tag): (0, 50, 2.) for model in bank.models
                   for tag in ("idle", "carry", "grip", "lift", "left", "fall", "laces", "kneel", "wave", "signal")}
    bank.t = np.tile(np.asarray(shifts, np.float32), (2, 52, 1, 1))
    bank.q = np.zeros((2, 52, len(names), 4), np.float32)
    bank.q[..., 3] = 1.
    return MotionGraph(bank, bank.models, [0., 0.])


class CloseStepTests(unittest.TestCase):
    def setUp(self):
        self.graph = fixture()
        self.drives = [Drive((x, 0., 0.), 0., action="idle") for x in (0., .68)]
        self.seen = [Percept(neighbors=[1]), Percept()]
        self.velocities = np.zeros((2, 2))
        self.initial = self.graph.evaluate(0., self.drives)

    def sample(self, tick):
        self.graph.personal = observation(self.drives, self.seen, self.velocities)
        return self.graph.evaluate(.005 * tick, self.drives)

    def test_hearing_and_unseen_bodies_do_not_enter_the_snapshot(self):
        self.assertIsNone(observation([None, None], [Percept(channel="sound"), Percept()], [None, None]))
        self.seen = [Percept(), Percept()]
        np.testing.assert_array_equal(self.sample(1).q, self.initial.q)
        self.seen[0].neighbors = [1]
        self.drives[1] = replace(self.drives[1], position=(1.8, 0., 0.))
        self.assertIsNone(observation(self.drives, self.seen, self.velocities))

    def test_one_way_capture_copies_only_confirmed_neighbors_and_interpolates_causally(self):
        self.velocities[1, 0] = -.6
        own, xy, motion = observation(self.drives, self.seen, self.velocities)
        self.velocities[1, 0] = 3.
        np.testing.assert_array_equal(own, [0])
        np.testing.assert_array_equal(xy, [[.68, 0.]])
        np.testing.assert_array_equal(motion, [[-.6, 0.]])
        pose = self.sample(1)
        np.testing.assert_array_equal(pose.q[1], self.initial.q[1])
        np.testing.assert_array_equal(pose.gaze, self.initial.gaze)
        self.assertLess(pose.palms[0, 0, 0], self.initial.palms[0, 0, 0])

    def test_world_space_wrist_and_foot_poses_retain_rotation_height_and_length(self):
        rig = self.graph.rig
        before = self.initial.matrices[0]
        for tick in range(1, 10):
            pose = self.sample(tick)
        after = pose.matrices[0]
        np.testing.assert_array_equal(after[rig.hip], before[rig.hip])
        def lengths(w):
            return np.linalg.norm(w[1:, :3, 3] - w[rig.parents[1:], :3, 3], axis=1)

        np.testing.assert_allclose(lengths(after), lengths(before), atol=1.e-6)
        for side in "LR":
            for segment in ("Hand", "Foot"):
                j = rig.names.index(side + "_" + segment)
                np.testing.assert_allclose(after[j, :3, :3], before[j, :3, :3], atol=1.e-6)
                self.assertAlmostEqual(after[j, 2, 3], before[j, 2, 3], places=6)
                self.assertLess(after[j, 0, 3], before[j, 0, 3] - .01)
                part = rig.part_ids.index(j)
                np.testing.assert_allclose(pose.hulls[0, part, :3], after[j, :3, 3], atol=1.e-6)
            hip, knee, foot = (rig.names.index(side + "_" + n) for n in ("Thigh", "Calf", "Foot"))
            normals = [np.cross(w[knee, :3, 3] - w[hip, :3, 3], w[foot, :3, 3] - w[knee, :3, 3])
                       for w in (before, after)]
            self.assertGreater(normals[0] @ normals[1], 0.)

    def test_grip_protected_actions_and_emergencies_do_not_activate(self):
        for tag in ("grip", "lift", "left", "fall", "laces", "kneel", "wave", "signal"):
            with self.subTest(tag=tag):
                self.drives[0] = replace(self.drives[0], action=tag, duration=3.)
                self.sample(1)
                self.assertFalse(self.graph.limb_offset.any())
        self.drives[0] = replace(self.drives[0], action="carry", speed=1.)
        pose = self.sample(2)
        np.testing.assert_array_equal(pose.palms, self.initial.palms)
        self.assertTrue(self.graph.limb_offset[0, 1::2].any())

    def test_lost_contact_relaxes_continuously_and_no_longer_tracks_the_body(self):
        for tick in range(1, 6):
            self.sample(tick)
        before = self.graph.limb_offset.copy()
        self.seen = [Percept(), Percept()]
        self.drives[1] = replace(self.drives[1], position=(-.60, 0., 0.))
        self.sample(6)
        after = self.graph.limb_offset
        self.assertGreater(np.linalg.norm(after), 0.)
        self.assertLess(np.linalg.norm(after), np.linalg.norm(before))
        self.assertLessEqual(np.linalg.norm(after - before, axis=2).max(), 1.3 * .005)
        for tick in range(7, 91):
            self.sample(tick)
        self.assertFalse(after.any())

    def test_old_arm_solver_retains_its_default_reach_reserve(self):
        p, k, f = (np.array([v]) for v in ((0., 0., 0.), (.35, .03, 0.), (.7, 0., 0.)))
        goal = np.array([[.9, 0., 0.]])
        _, end = elbow_point(p, k, f, goal, np.array([[0., 1., 0.]]))
        self.assertAlmostEqual(np.linalg.norm(end - p), 2 * np.linalg.norm(k - p) - .002)

    def test_straight_elbow_and_velocity_transition_are_finite(self):
        graph = fixture()
        elbow = graph.rig.names.index("L_Forearm")
        hand = graph.rig.names.index("L_Hand")
        graph.bank.t[0, :, elbow] = [.20, 0., 0.]
        graph.bank.t[0, :, hand] = [.21, 0., 0.]
        graph.personal = observation(self.drives, self.seen, self.velocities)
        with np.errstate(invalid="raise", divide="raise"):
            pose = graph.evaluate(.025, self.drives)
        self.assertTrue(np.isfinite(pose.hulls).all())
        np.testing.assert_allclose(pose.q[0, [elbow, hand]], self.initial.q[0, [elbow, hand]])

    def test_ordinary_planted_step_is_slower_than_free_swing_for_both_models(self):
        self.drives[1] = replace(self.drives[1], position=(.94, 0., 0.), yaw=np.pi)
        self.seen[1] = Percept(neighbors=[0])
        swinging = fixture()
        swinging.bank.t[:, :, 0, 2] += .05
        swinging.personal = observation(self.drives, self.seen, self.velocities)
        swinging.evaluate(.025, self.drives)
        self.sample(5)
        fixed = np.linalg.norm(self.graph.limb_offset[:, 1::2], axis=2)
        free = np.linalg.norm(swinging.limb_offset[:, 1::2], axis=2)
        self.assertTrue((fixed > 0.).all())
        self.assertTrue((fixed < free).all())
        self.assertTrue((fixed <= .005).all())
