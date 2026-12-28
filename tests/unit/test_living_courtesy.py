"""礼让承诺不能周期摆动，也不能抹掉下一次确实需要避让的交会。"""

import math
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Citizen, NpcArchetype, Personality
from embodied_navigation.simulation.street.living.perception import Percept, Robot
from embodied_navigation.simulation.street.living.reaction import encounter, reflex


class CourtesyCommitment(unittest.TestCase):
    def setUp(self):
        self.reset_encounter()

    def reset_encounter(self):
        self.records = []
        self.person = Citizen(0, NpcArchetype.GROUP, Personality(.5, .55, .4, .1, .68, .7),
                              "model", "chat", "friends", "corner", np.random.default_rng(5),
                              np.array([0., 0.]), 0., 1., .25, [], .1)
        self.net = SimpleNamespace(free=lambda goal: True, connects=lambda a, b: np.ones(len(b), bool))

    def observe(self, xy=(-2., 0.), v=(0., 0.), ttc=math.inf, channel="central"):
        dog = Robot(np.array([*xy, .35]), np.array([*v, 0.]), 0.)
        return Percept(dog=dog, dog_distance=math.dist(xy, self.person.xy), ttc=ttc, channel=channel)

    def announce(self, kind, actor, cause, **extra):
        self.records.append((kind, cause))

    def step(self, now, seen):
        return encounter(self.person, seen, now, self.net, self.announce)

    def continuous(self):
        # 狭路上被同向队友挡住，自己没有挪到候选落脚点。目标仍然持续可见。
        for i in range(50):
            self.step(i / 10, self.observe())

    def test_same_encounter_does_not_restart_on_a_timer(self):
        self.continuous()
        self.assertEqual(self.records, [("yield", "central")])
        self.assertIsNone(self.step(5., self.observe(v=(-.6, 0.))))
        self.assertEqual(len(self.records), 1)

    def test_reentering_after_visible_separation_is_a_new_encounter(self):
        self.continuous()
        self.assertIsNone(self.step(5., self.observe(xy=(-4., 0.))))
        self.assertEqual(self.step(5.1, self.observe()).label, "yield")
        self.assertEqual(len(self.records), 2)

    def test_unseen_pose_does_not_extend_passage_memory(self):
        self.continuous()
        self.assertIsNone(self.step(5., Percept(leg_obstacle=np.array([.5, 0.]))))
        self.assertIsNone(self.step(7.9, Percept(bearing=.2)))
        self.assertEqual(self.step(8., self.observe()).label, "yield")
        self.assertEqual(len(self.records), 2)

    def test_fresh_intrusion_into_personal_space_can_preempt(self):
        self.continuous()
        # 预测轨迹只进个人空间，仍擦过机械碰撞圆，碰撞时间为无穷也不能忽略。
        seen = self.observe(xy=(-1.5, 1.), v=(.6, 0.))
        self.assertEqual(self.step(5., seen).label, "yield")
        self.assertEqual(len(self.records), 2)

    def test_new_pressure_or_short_ttc_is_not_ignored(self):
        for channel, ttc in (("pressure", math.inf), ("peripheral", 1.5)):
            with self.subTest(channel=channel):
                self.reset_encounter()
                self.continuous()
                seen = self.observe(v=(.7, 0.), ttc=ttc, channel=channel)
                self.assertEqual(self.step(5., seen).label, "yield")
                self.assertEqual(self.records[-1], ("yield", channel))
                self.assertEqual(len(self.records), 2)

    def test_short_ttc_breaks_the_existing_cooldown(self):
        for i in range(21):
            self.step(i / 10, self.observe())
        self.assertEqual(self.records, [("yield", "central")])
        self.assertEqual(self.step(2.1, self.observe(v=(.9, 0.), ttc=1.5)).label, "yield")
        self.assertEqual(len(self.records), 2)

    def test_existing_yield_never_disables_emergency_reflex(self):
        self.step(0., self.observe())
        seen = self.observe(xy=(-.82, 0.), v=(.65, 0.), ttc=.31, channel="pressure")
        seen.startled = True
        for t in (.1, .2):
            intent = reflex(self.person, seen, t, self.net, self.announce)
            self.assertEqual(intent.layer, "reflex")
        self.assertEqual(self.records, [("yield", "central"), ("social_startle_penalty", "pressure")])

    def test_constrained_group_member_checks_the_original_side_before_crossing(self):
        for side in (-1., 1.):
            with self.subTest(side=side):
                self.reset_encounter()
                self.person.xy[1] = side * .35
                self.net.free = lambda goal: goal[1] * side <= 1.
                view = self.observe()
                intent = self.step(0., view)
                self.assertEqual(intent.label, "yield")
                self.assertGreater(intent.goal[1] * side, 0.)
                self.assertTrue(self.net.free(intent.goal))
                self.assertGreater(math.dist(self.person.xy, intent.goal), .18)

    def test_only_safe_escape_on_other_side_remains_available(self):
        self.person.xy[1] = .35
        self.net.free = lambda goal: goal[1] < 0.
        view = self.observe(ttc=1.5)
        intent = self.step(0., view)
        self.assertEqual(intent.label, "yield")
        self.assertLess(intent.goal[1], 0.)
