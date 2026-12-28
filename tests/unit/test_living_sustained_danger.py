"""同一次惊扰只扣一次。持续危险不能被冷却、怒视或原日程覆盖。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import Percept
from embodied_navigation.simulation.street.living.reaction import reflex
from living_fixtures import dog, world


class LivingSustainedDanger(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.p = self.w.people[0]
        self.p.xy = np.array([9.6, .8])
        self.p.yaw = 0.
        self.p.start("watch_time", 0., 4.)
        self.seen = Percept(dog=dog(self.p.xy - [.84, 0.], [.95, 0.]), channel="peripheral",
                            dog_distance=.84, ttc=.23, startled=True)

    def choose(self, t, seen):
        self.w.time = t
        return self.w._choose(self.p, seen)

    def penalties(self):
        return len([e for e in self.w.log if e["kind"] == "social_startle_penalty"])

    def test_active_danger_after_first_step_still_preempts_routine(self):
        for t in (0., .4, .9, 1.6, 1.8, 2.5):
            intent = self.choose(t, self.seen)
            self.assertEqual(intent.layer, "reflex")
            self.assertNotEqual(intent.label, "glare")
            self.assertIsNotNone(intent.goal)
            self.assertGreater(float(np.linalg.norm(intent.goal - self.p.xy)), .1)
        self.assertEqual(self.penalties(), 1)

    def test_unseen_object_cannot_extend_escape_and_a_new_encounter_counts(self):
        self.choose(0., self.seen)
        self.assertEqual(self.choose(.9, Percept()).label, "glare")
        self.assertEqual(self.choose(1.9, Percept()).label, "watch_time")
        self.choose(3., Percept())
        self.assertEqual(self.penalties(), 1)
        self.assertEqual(self.choose(3.1, self.seen).layer, "reflex")
        self.assertEqual(self.penalties(), 2)

    def test_second_step_same_side_uses_a_fresh_walking_pose(self):
        original = self.choose(0., self.seen)
        self.assertIn(original.pose, ("left", "right", "back"))
        again = self.choose(.9, self.seen)
        self.assertEqual(again.pose, "move")
        self.assertEqual(again.layer, "reflex")
        self.assertEqual(self.penalties(), 1)

    def test_continuing_danger_cannot_use_unseen_steering(self):
        self.choose(0., self.seen)
        self.assertEqual(self.choose(.9, Percept(bearing=1.)).label, "glare")
        self.assertEqual(self.penalties(), 1)

    def test_seated_or_gripping_keeps_feet_planted(self):
        xy = self.p.xy.copy()
        for t in (0., 1., 2.):
            result = reflex(self.p, self.seen, t, self.w.net, self.w.announce, planted=True)
            self.assertIsNone(result)
            np.testing.assert_array_equal(self.p.xy, xy)
        self.assertEqual(self.penalties(), 1)
