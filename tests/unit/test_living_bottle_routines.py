"""用显式掌心采样、遮挡与行走里程检查拾物回执和持续日常活动。"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.simulation.street.living import determinism, runtime
from embodied_navigation.simulation.street.living.motion import RETRIEVE_S
from embodied_navigation.simulation.street.living.perception import Percept, Visual
from embodied_navigation.simulation.street.living.reaction import witness
from living_fixtures import dog, read, world


class TouchFeedback(unittest.TestCase):
    def setUp(self):
        self.scene = world(n=24)
        self.p = self.scene.people[21]
        self.reach = np.array([.35, .1, .2])
        self.scene.bind_bottle(self.p, .25, SimpleNamespace(bottle_reach={self.p.model: self.reach}))
        self.palms = np.zeros((24, 2, 3))
        self.palms[self.p.index, 0] = np.r_[self.p.xy, 1.35]
        self.scene.bottle_targets(self.palms)
        self.assertTrue(self.p.bottle_held)
        self.assertEqual(self.decide(0.).label, "pick_self")
        self.target(.005)
        self.assertFalse(self.p.bottle_held)
        self.rest = self.target(1.)
        self.stance = self.p.xy.copy()

    def decide(self, now, seen=None):
        self.scene.time = now
        result = self.scene._choose(self.p, seen if seen is not None else Percept())
        self.scene.intents[self.p.index] = result
        return result

    def target(self, now):
        row, = self.scene.bottle_targets(self.palms, self.scene.drives(now), now)
        return np.array(row[:3])

    def grip(self, now, delta):
        self.palms[self.p.index, 0] = [self.rest[0] + delta, self.rest[1], self.rest[2] - .125 + self.reach[2]]
        return self.target(now)

    def danger(self):
        robot = dog(self.p.xy + [.8, 0.], (-.6, 0.))
        return Percept(dog=robot, channel="pressure", dog_distance=.8, startled=True, ttc=.3)

    def test_a_failed_grasp_does_not_end_by_clock_or_create_a_second_drop(self):
        np.testing.assert_array_equal(self.grip(RETRIEVE_S, .036), self.rest)
        self.assertFalse(self.p.bottle_held)
        self.assertEqual(self.decide(2.5).label, "align_bottle")
        np.testing.assert_array_equal(self.target(2.51), self.rest)
        self.assertEqual(self.decide(2.6).label, "pick_self")
        np.testing.assert_array_equal(self.target(2.605), self.rest)
        origin = self.p.label_since
        self.assertAlmostEqual(origin, 2.6)
        self.grip(origin + RETRIEVE_S, .03)
        self.assertTrue(self.p.bottle_held)
        self.assertEqual(self.decide(5.2).label, "going")
        self.assertEqual(self.p.reservation, "corner")
        self.assertEqual(sum(r["kind"] == "pick_self" for r in self.scene.log), 1)

    def test_a_late_interrupt_cannot_abandon_an_unrecovered_bottle(self):
        self.grip(1.45, .09)
        self.assertEqual(self.decide(1.5, self.danger()).layer, "reflex")
        self.p.xy = self.stance + [.8, 0.]
        self.palms[self.p.index, 0, 2] = 1.35
        np.testing.assert_array_equal(self.target(2.), self.rest)
        resume = self.decide(3.3)
        self.assertEqual(resume.label, "approach_bottle")
        np.testing.assert_array_equal(resume.goal, self.stance)
        self.assertFalse(self.p.bottle_held)
        self.p.xy = self.stance.copy()
        self.p.yaw += 1.2
        self.assertEqual(self.decide(3.4).label, "align_bottle")
        self.p.yaw = self.p.bottle_yaw
        self.assertEqual(self.decide(3.5).label, "pick_self")
        self.grip(3.5 + RETRIEVE_S, .01)
        self.assertTrue(self.p.bottle_held)

    def test_substep_contact_between_two_decisions_is_not_lost(self):
        self.grip(1.3, 0.)
        self.assertFalse(self.p.bottle_held)
        self.grip(1.325, .045)
        self.grip(1.35, .02)
        self.assertTrue(self.p.bottle_held)
        self.palms[self.p.index, 0, 2] = 1.35
        self.assertGreater(self.target(1.4)[2], self.rest[2] + .08)
        self.assertEqual(self.decide(1.4, self.danger()).layer, "reflex")
        self.assertNotEqual(self.p.phase_name, "pick_self")
        self.assertTrue(self.p.bottle_held)

    def test_replay_uses_the_contact_substep_without_an_archived_bottle_track(self):
        # 合成掌心只在第 1.35 秒触地。只按曝光或决策末帧计算都会错过该次握持。
        ticks = np.arange(18, 322)
        samples = np.zeros((len(ticks), 11))
        samples[:, 0] = ticks / 200.
        samples[:, 4] = 1.
        source = SimpleNamespace(ticks=ticks, samples=samples, config=self.scene.cfg, motion=read("living_motion"))
        self.p.label_since = .095
        before = self.scene.drives(self.p.label_since)
        hand_at_contact = [*self.rest[:2], self.rest[2] - .125 + self.reach[2]]
        contact_steps = []

        def evaluate(t, drives):
            palms = self.palms.copy()
            if abs(drives[self.p.index].elapsed - RETRIEVE_S) < 1.e-8:
                palms[self.p.index, 0] = hand_at_contact
                contact_steps.append(t)
            return SimpleNamespace(t=np.zeros(3), q=np.ones(4), palms=palms)

        graph = SimpleNamespace(evaluate=evaluate, bank=SimpleNamespace(models=[]))
        engine = SimpleNamespace(_robot=runtime._robot, _drive=runtime._drive,
                                 decide_drives=lambda scene, graph, now, *_: scene.drives(now + scene.dt))
        stage = self.scene, graph, before, evaluate(.095, before), None
        with patch.object(determinism, "load_stage", return_value=stage):
            determinism._run(engine, source)
        np.testing.assert_allclose(contact_steps, [.095 + RETRIEVE_S])
        self.assertTrue(self.p.bottle_held)

    def test_only_owner_receives_touch_feedback(self):
        p = self.scene.people[15]
        self.assertTrue(p.carries_bottle)
        self.assertIsNone(p.bottle_held)
        self.assertFalse(self.p.bottle_held)
        self.assertFalse(hasattr(self.p, "bottle_xyz"))

    def test_hidden_displacement_does_not_guide_owner_to_unknown_location(self):
        self.decide(1.45, self.danger())
        self.p.xy = self.stance + [1., 0.]
        self.scene.bottles[self.p.index].landing += [1.4, 0., 0.]
        self.target(2.)
        np.testing.assert_array_equal(self.decide(3.4).goal, self.stance)


class DistributedRoutine(unittest.TestCase):
    def test_shop_photo_requires_arrival_at_an_anchor_and_faces_the_display(self):
        for name in ("boulevard", "ward"):
            scene = world(layout=name)
            p = scene.people[14]
            first = scene._choose(p, Percept())
            self.assertEqual(first.label, "going")
            point = scene.net.points[p.home]
            p.xy = first.goal.copy()
            scene.time = 7.
            photo = scene._choose(p, Percept())
            self.assertEqual(photo.label, "photo")
            self.assertEqual(photo.face, point.yaw)
            self.assertEqual(photo.overlay, "portrait")
            scene.time = p.due + .1
            self.assertNotEqual(scene._choose(p, Percept()).label, "photo")

    def test_clear_sidewalk_and_walked_distance_are_both_needed(self):
        scene = world()
        p = scene.people[0]
        p.xy = np.array([4., -12.5])
        scene.schedule.reserve(p, "south_west")
        p.start("going", 0.)
        scene.time = 80.
        self.assertEqual(scene._choose(p, Percept()).label, "going")
        p.covered = 60.
        p.xy = np.array([4., -4.35])
        self.assertEqual(scene._choose(p, Percept()).label, "going")
        p.xy = np.array([4., -12.5])
        self.assertEqual(scene._choose(p, Percept()).label, "shoe")
        self.assertTrue(4. <= p.due - scene.time <= 6.)
        scene.time = p.due + .1
        self.assertEqual(scene._choose(p, Percept()).label, "going")
        scene.time = 180.
        self.assertEqual(scene._choose(p, Percept()).label, "going")
        p.covered += 18.
        self.assertEqual(scene._choose(p, Percept()).label, "watch_time")
        self.assertEqual(sum(r["kind"] == "shoe" for r in scene.log), 1)

    def test_first_shoe_action_is_off_the_motor_lane(self):
        scene = world()
        p = scene.people[13]
        self.assertTrue(scene.net.bank(p.xy, -scene.net.radius))
        self.assertEqual(scene._choose(p, Percept()).label, "shoe")

    def test_memory_of_a_lift_cannot_verify_an_occluded_object(self):
        scene = world()
        p = scene.people[7]
        target = Visual("taking_bag", -2, np.r_[p.xy + [3., 0.], .85], onset=1.)
        visible = Percept(visible=[target])
        self.assertEqual(witness(p, visible, 1., scene.net, scene.announce).label, "approach_check")
        p.xy = p.xy + [2., 0.]
        self.assertEqual(witness(p, Percept(), 2., scene.net, scene.announce).label, "look_for_object")
        self.assertNotIn("inspect_object", [r["kind"] for r in scene.log])
        self.assertEqual(witness(p, visible, 2.2, scene.net, scene.announce).label, "kneel_check")
        self.assertEqual(scene.log[-1]["kind"], "inspect_object")

    def test_reaching_the_old_box_position_does_not_create_a_gather_stimulus(self):
        scene = world()
        p = scene.people[7]
        p.xy = np.array([0., 0.])
        scene.time = .2
        seen = Percept(visible=[Visual("box_down", -3, np.array([2., 0., .25]))])
        self.assertEqual(scene._choose(p, seen).label, "approach_check")
        p.xy = np.array([.9, 0.])
        scene.time = 1.2
        self.assertEqual(scene._choose(p, Percept()).label, "look_for_object")
        self.assertNotIn("inspect_object", [r["kind"] for r in scene.log])
        hips = np.array([np.r_[person.xy, 1.] for person in scene.people])
        scene.activities.broadcast(1.3, hips + [0., 0., .65], hips)
        self.assertNotIn("gather", [cue.kind for cue in scene.bus.images])

    def test_inaccessible_last_sighting_does_not_turn_into_a_call(self):
        scene = world()
        p = scene.people[7]
        p.xy = np.array([0., 0.])
        seen = Percept(visible=[Visual("box_down", -3, np.array([2., 0., .25]))])
        self.assertEqual(scene._choose(p, seen).label, "approach_check")
        scene.time = 1.2
        with patch.object(scene.net, "free", return_value=False):
            self.assertEqual(scene._choose(p, Percept()).label, "look_for_object")

    def test_routine_book_is_independent_of_an_unseen_carrier(self):
        def passage(moving):
            scene = world(2, seed=41027)
            p = scene.people[0]
            for k in range(int(190. / scene.dt)):
                t = scene.time = k * scene.dt
                x = -6.4 + min(21., .5*t) if moving else -6.4
                scene.activities.advance(dog([x, -4.35]))
                unseen = Percept()
                intent = scene._choose(p, unseen)
                velocity = scene._policy(p, intent, unseen)
                scene._integrate(p, intent, velocity, unseen)
            self.assertFalse(any(r["kind"] in {"person_fall", "third_party_pickup", "box_drop"} for r in scene.log))
            return [(r["kind"], r["sim_time_s"]) for r in scene.log if r["index"] == p.index]

        static = passage(False)
        self.assertEqual(static, passage(True))
        self.assertTrue(any(k == "shoe" and t > 30. for k, t in static))
        self.assertTrue(any(k == "watch_time" and t > 95. for k, t in static))
        self.assertEqual(sum(k == "shoe" for k, t in static), 1)
