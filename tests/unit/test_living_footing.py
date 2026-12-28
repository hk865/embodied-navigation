"""受惊脚步只使用本人通视快照，限定退避动作不改根、视线与握持。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Intent
from embodied_navigation.simulation.street.living.footing import plan_foot
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph
from embodied_navigation.simulation.street.living.perception import Percept, Robot
from embodied_navigation.simulation.street.living.reaction import reflex
from embodied_navigation.simulation.street.living.retreat import confined_space
from embodied_navigation.simulation.street.living.steering import Network, observed_clearances
from living_fixtures import dog, world


def posture():
    """两条定长屈膝关节链，右脚略在髋后。手和头固定在另一高度。"""
    joints = ["Root", "Hip", "Pelvis", "L_Thigh", "L_Calf", "L_Foot", "R_Thigh", "R_Calf", "R_Foot",
              "NeckTwist01", "Head", "L_Hand", "L_Mid1", "R_Hand", "R_Mid1"]
    parents = [-1, 0, 1, 2, 3, 4, 2, 6, 7, 1, 9, 1, 11, 1, 13]
    bank = MotionBank.__new__(MotionBank)
    bank.rig = Rig(dict(joints=np.array(joints), parents=np.array(parents)))
    bank.models = ["resident"]
    bank.ranges = {("resident", "left"): (0, 2, 1.)}
    cloud = .02 * np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., .5], [0., -1., .5]])
    bank.geometry = {"resident": {name: (cloud, None) for name in bank.rig.parts}}
    bank.t = np.zeros((1, 3, len(joints), 3))
    bank.t[:, :, 1, 2] = .9
    bank.t[:, :, 3:6] = [[0., .1, 0.], [.18, .14, -.4], [-.18, .21, -.42]]
    bank.t[:, :, 6:9] = [[0., 0., 0.], [.18, -.14, -.4], [-.18, -.21, -.42]]
    bank.q = np.zeros((1, 3, len(joints), 4))
    bank.q[..., 3] = 1.
    return bank


class FootingTests(unittest.TestCase):
    def setUp(self):
        self.bank = posture()
        self.prior = Drive((0., .8, 0.), 0.)
        self.dodge = replace(self.prior, action="left", duration=.86)
        self.intent = Intent("flinch_left", goal=np.array([0., .8]), pace=1.75)
        self.dog = Robot(np.array([0., 0., .34]), np.array([0., .8, 0.]), np.pi/2)
        self.seen = Percept(dog=self.dog, channel="pressure", startled=True)

    def plan(self, observed, overlay=""):
        return plan_foot(self.bank, "resident", self.prior, np.zeros(2), replace(self.dodge, overlay=overlay),
                         self.intent, observed, .1, .22, .45)

    def test_contact_cue_sound_and_disappearing_dog_do_not_reveal_a_goal(self):
        for observed in (Percept(bearing=.1, leg_obstacle=self.dog.xyz[:2], startled=True),
                         replace(self.seen, dog=None), replace(self.seen, channel=""),
                         replace(self.seen, startled=False),
                         replace(self.seen, dog=replace(self.dog, velocity=-self.dog.velocity)),
                         replace(self.seen, dog=replace(self.dog, velocity=np.zeros(3)))):
            self.assertIsNone(self.plan(observed))
        self.assertIsNone(self.plan(self.seen, "lift"))

    def test_walking_into_stationary_dog_needs_a_real_ttc(self):
        still = replace(self.dog, velocity=np.zeros(3))
        obs = replace(self.seen, dog=still, channel="central", ttc=.7)
        near = plan_foot(self.bank, "resident", self.prior, np.array([0., -1.]), self.dodge,
                         self.intent, obs, .1, .22, .45)
        self.assertEqual(near.joints, (6, 7, 8))
        self.assertIsNone(self.plan(obs))
        self.assertIsNone(plan_foot(self.bank, "resident", self.prior, np.array([0., -1.]), self.dodge,
                                    self.intent, replace(obs, ttc=np.inf), .1, .22, .45))

    def test_safe_distant_configuration_keeps_unmodified_motion(self):
        far = replace(self.dog, xyz=np.array([0., -3., .34]))
        self.assertIsNone(self.plan(replace(self.seen, dog=far)))

    def test_support_does_not_track_robot_or_distort_bones(self):
        plan = self.plan(self.seen)
        self.assertEqual(plan.joints, (6, 7, 8))
        self.dog.xyz[1], self.dog.velocity[1] = 50., -3.
        rig = self.bank.rig
        t = self.bank.t[0, 0]
        q = self.bank.q[0, 0].copy()
        initial = rig.world(t, q)
        plan.apply(rig, t, q, replace(self.dodge, elapsed=.225), .22)
        np.testing.assert_array_equal(q, self.bank.q[0, 0])
        step = replace(self.dodge, position=(0., .68, 0.), elapsed=.4)
        plan.apply(rig, t, q, step, .22)
        moved = rig.world(t, q)
        np.testing.assert_allclose(moved[8, :3, 3] - initial[8, :3, 3], [0., .12, 0.], atol=1.e-7)
        np.testing.assert_allclose(moved[8, :3, :3], initial[8, :3, :3], atol=1.e-7)
        np.testing.assert_array_equal(moved[:6], initial[:6])
        np.testing.assert_array_equal(moved[9:], initial[9:])
        lengths = lambda w: np.linalg.norm(np.diff(w[6:9, :3, 3], axis=0), axis=1)
        np.testing.assert_allclose(lengths(initial), lengths(moved), atol=1.e-7)
        q = self.bank.q[0, 0].copy()
        plan.apply(rig, t, q, replace(step, elapsed=.86), .22)
        np.testing.assert_array_equal(q, self.bank.q[0, 0])


class RetreatTests(unittest.TestCase):
    def setUp(self):
        self.scene = world()
        self.person = self.scene.people[17]
        self.person.xy = np.zeros(2)
        self.person.yaw = -3.10
        self.person.velocity = np.array([-1.09, -.04])
        self.person.start("going", 0.)

    def test_narrow_gap_rejects_forward_charge_on_stationary_dog(self):
        person = self.person
        # 车头和路灯挤出一条沿纵轴受限、仅能斜向退步的通道。
        self.scene.net = Network(self.scene.layout, [
            [[-.39, .32, 0.], [4.65, 3.18, 2.]], [[-.04, -.81, 0.], [.26, -.51, 2.]],
        ])
        seen = Percept(dog=Robot(np.array([-1.25, -.64, .69]), np.zeros(3), 1.79),
                       channel="central", dog_distance=1.4, ttc=1.01, startled=True)
        choice = self.scene._choose(person, seen)
        self.assertEqual(choice.label, "flinch_back")
        self.assertGreater(choice.goal[0], .90)
        self.assertGreater(np.linalg.norm(choice.goal-seen.dog.xyz[:2]), 2.3)
        v = self.scene._policy(person, choice, seen)
        self.assertLess(np.linalg.norm(v), np.linalg.norm(person.velocity))
        self.assertLessEqual(np.linalg.norm(v-person.velocity), .46 + 1.e-8)
        self.assertEqual(sum(e["kind"] == "social_startle_penalty" for e in self.scene.log), 1)

    def test_neighbors_only_affect_the_step_when_sensed(self):
        scene, person = self.scene, self.person
        seen = Percept(dog=dog([1.1, 0.]), channel="central", dog_distance=1.1, ttc=.4, startled=True)
        person.velocity[:] = 0.
        first = scene._choose(person, seen)
        neighbor = scene.people[3]
        neighbor.xy = first.goal.copy()
        neighbor.velocity[:] = 0.
        self.assertFalse(list(observed_clearances(scene.people, seen)))
        person.startled_clear, person.startled_until = True, -1.
        hidden = scene._choose(person, seen)
        np.testing.assert_array_equal(hidden.goal, first.goal)
        person.startled_clear, person.startled_until = True, -1.
        alternate = scene._choose(person, replace(seen, neighbors=[neighbor.index]))
        self.assertGreater(np.linalg.norm(alternate.goal - neighbor.xy), .64)

    def test_no_exit_keeps_startle_and_does_not_force_a_step(self):
        barriers = [
            [[-.5, .4, 0.], [.5, .5, 1.8]], [[-.5, -.5, 0.], [.5, -.4, 1.8]],
            [[-.5, -.5, 0.], [-.4, .5, 1.8]], [[.4, -.5, 0.], [.5, .5, 1.8]],
        ]
        net = Network(self.scene.layout, barriers)
        seen = Percept(dog=dog([.6, 0.]), channel="pressure", ttc=.6, startled=True)
        intent = reflex(self.person, seen, 0., net, self.scene.announce)
        self.assertEqual(intent.label, "flinch_brace")
        self.assertIsNone(intent.goal)
        self.assertEqual(self.scene.log[-1]["kind"], "social_startle_penalty")


class GuardedRetreatTests(unittest.TestCase):
    def setUp(self):
        self.bank = posture()
        self.bank.rig.arms = {"L": [11, 12], "R": [13, 14]}
        self.bank.t = np.repeat(self.bank.t[:, :1], 14, axis=1)
        self.bank.q = np.repeat(self.bank.q[:, :1], 14, axis=1)
        self.bank.ranges.update({("resident", "idle"): (0, 2, 0.), ("resident", "slow"): (3, 4, 1.),
                                 ("resident", "lift"): (8, 2, 0.), ("resident", "back"): (11, 2, 0.)})
        # 四个慢步相位，前后各四分之一步时大腿旋转方向相反。抱物片段双臂抬起。
        half = np.array([0., .16, 0., -.16, 0.])
        self.bank.q[0, 3:8, 3, 1] = np.sin(half)
        self.bank.q[0, 3:8, 3, 3] = np.cos(half)
        self.bank.q[0, 8:11, 11, :] = [np.sin(.25), 0., 0., np.cos(.25)]
        self.prior = Drive((0., 0., .34), 0., action="idle")
        self.after = replace(self.prior, action="back", duration=.86)
        self.intent = Intent("flinch_back", goal=np.array([-1., 0.]), pace=1.75)
        self.seen = Percept(dog=dog([1.1, 0.]), channel="central", ttc=.6, startled=True)

    def graph(self, *, seen=None, overlay="", confined=True):
        graph = MotionGraph(self.bank, ["resident"]*2, [.0, .0])
        graph.evaluate(0., [self.prior]*2)
        graph.plan_foot(1, self.prior, np.zeros(2), replace(self.after, overlay=overlay),
                        self.intent, seen or self.seen, .1, .45, confined=confined)
        return graph

    def test_only_exposed_empty_handed_actor_in_local_gap(self):
        self.assertFalse(self.graph(confined=False).retreats)
        self.assertFalse(self.graph(overlay="lift").retreats)
        self.assertFalse(self.graph(seen=replace(self.seen, dog=None, leg_obstacle=np.zeros(2))).retreats)
        self.assertFalse(self.graph(seen=replace(self.seen, channel="")).retreats)
        self.assertFalse(self.graph(seen=replace(self.seen, startled=False)).retreats)
        graph = self.graph()
        self.assertEqual(list(graph.retreats), [1])
        self.assertAlmostEqual(graph.retreat_reach(1), sum(np.linalg.norm(v) for v in self.bank.t[0, 0, 4:6]))

    def test_signed_travel_controls_phase_and_both_shoes_remain_above_floor(self):
        graph = self.graph()
        graph.evaluate(.005, [self.after]*2)
        for stamp, x in ((.3, -.25), (.5, -.25), (.8, .25)):
            sample = replace(self.after, position=(x, 0., .34), elapsed=stamp)
            frame = graph.evaluate(stamp, [sample]*2)
            self.assertAlmostEqual(frame.q[0, 3, 1], 0.)
            self.assertGreater(x*frame.q[1, 3, 1], 0.)
            self.assertGreater(frame.q[1, 11, 0], 0.)
            self.assertEqual(frame.q[0, 11, 0], 0.)
            np.testing.assert_array_equal(frame.t[:, 0, :2], [[x, 0.], [x, 0.]])
            low = []
            for name in ("L_Foot", "R_Foot"):
                transform = frame.matrices[1, self.bank.rig.names.index(name)]
                vertices = self.bank.geometry["resident"][name][0]
                low.append(np.min(vertices @ transform[2, :3]) + transform[2, 3])
            self.assertAlmostEqual(min(low), .34)
        graph.evaluate(1., [self.prior]*2)
        self.assertFalse(graph.retreats)

    def test_gripping_interrupts_retreat_without_overwriting_other_actor(self):
        graph = self.graph()
        graph.evaluate(.005, [self.after]*2)
        graph.evaluate(.28, [self.after, replace(self.after, overlay="lift")])
        self.assertFalse(graph.retreats)
        final = graph.evaluate(.6, [self.after, replace(self.after, overlay="lift")])
        np.testing.assert_array_equal(final.q[0, 11], self.bank.q[0, 11, 11])
        np.testing.assert_allclose(final.q[1, 11], self.bank.q[0, 8, 11])

    def test_reach_distinguishes_visible_neighbor_surface_and_street_corner(self):
        graph = self.graph()
        reach = graph.retreat_reach(1)
        scene = world()
        net = Network(scene.layout, [])
        at = np.zeros(2)
        self.assertFalse(confined_space(net, at, reach, []))
        self.assertTrue(confined_space(net, at, reach, [[reach + net.radius*.5, 0.]]))
        self.assertFalse(confined_space(net, at, reach, [[reach + 2*net.radius, 0.]]))
        lamp = Network(scene.layout, [[[.6, -.1, .0], [.9, .1, 2.]]])
        self.assertTrue(confined_space(lamp, at, reach, []))
