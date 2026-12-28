"""结伴会合的感知、期限、过街和抢占边界。"""

from dataclasses import replace
import math
from unittest import TestCase

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Intent
from embodied_navigation.simulation.street.living.perception import Percept, Visual
from living_fixtures import dog, world


class ReunionTests(TestCase):
    def setUp(self):
        self.district = world()
        self.schedule = self.district.schedule
        self.front, self.peer = self.district.people[16:18]
        for p, x in zip((self.front, self.peer), (5., 4.)):
            p.xy = np.array([x, -11.5])
            self.assertTrue(self.schedule.reserve(p, "corner"))
            p.start("going", 0.)
        self.near = Percept(neighbors=[self.peer.index])

    def observe(self):
        self.schedule.next(self.front, 0., self.near)
        self.front.xy[0] += .1
        self.schedule.next(self.front, .1, self.near)
        self.front.xy[0] = 6.9

    def test_remembers_only_local_observations_and_keeps_appointment(self):
        self.observe()
        # 在旧位置原地修改数组，防止后续意外通过引用取得隐藏坐标。
        self.peer.xy[:] = [17., -9.]
        gaze = self.schedule.next(self.front, 1.8, Percept())
        self.assertEqual((gaze.label, gaze.pose), ("regroup", "look"))
        self.assertAlmostEqual(abs(gaze.face), math.pi)
        self.assertIsNone(gaze.goal)
        self.assertEqual(self.front.phase_name, "going")
        self.assertEqual(self.front.reservation, "corner")
        self.assertEqual(self.schedule.next(self.front, 1.9, self.near).label, "going")

    def test_unobserved_member_and_single_observation_do_not_trigger(self):
        self.front.xy[0] = 7.
        for now, seen in [(0., Percept()), (1., Percept()), (2., self.near), (3., Percept())]:
            self.assertEqual(self.schedule.next(self.front, now, seen).label, "going")

    def test_memory_expires_and_same_sighting_cannot_restart_wait(self):
        self.observe()
        for now in (1.8, 2., 2.8):
            self.assertEqual(self.schedule.next(self.front, now, Percept()).label, "regroup")
        for now in (3.1, 4.3, 5.):
            self.assertEqual(self.schedule.next(self.front, now, Percept()).label, "going")
        self.assertFalse(self.schedule.companions[self.front.index].last)

    def test_walkers_keeping_pace_and_near_destination_do_not_stop(self):
        self.schedule.next(self.front, 0., self.near)
        self.peer.xy[0] += .1
        self.front.xy[0] += .1
        self.schedule.next(self.front, .1, self.near)
        self.front.xy[0] = 6.9
        step = self.schedule.next(self.front, 1.9, Percept())
        self.assertEqual(step.label, "going")
        self.front.xy = step.goal - [1., 0.]
        self.assertEqual(self.schedule.next(self.front, 2., Percept()).label, "going")

    def test_curb_queue_near_dog_and_obstacles_prevent_stopping(self):
        self.observe()
        for seen in (Percept(ttc=2.), Percept(dog_distance=2.), Percept(leg_obstacle=self.front.xy + [.9, 0.])):
            self.assertEqual(self.schedule.next(self.front, 1.8, seen).label, "going")
        self.front.xy[1] = self.district.net.bottom - .1
        self.assertEqual(self.schedule.next(self.front, 1.9, Percept()).label, "going")
        self.front.xy[1] = -11.5
        self.assertTrue(self.schedule.reserve(self.front, "market"))
        self.assertIn(self.front.reservation, self.district.net.opposite)
        self.assertEqual(self.schedule.next(self.front, 2., Percept()).label, "going")

    def test_visible_incident_and_reflex_override_search(self):
        self.observe()
        p = self.front
        p.traits = replace(p.traits, altruism=.9)
        self.district.time = 1.8
        down = Visual("person_down", 0, np.r_[p.xy + [3., 0.], .2])
        self.assertEqual(self.district._choose(p, Percept(visible=[down])).label, "approach_aid")
        self.district.time = 1.9
        incoming = dog(p.xy + [1., 0.], (-1., 0.))
        startle = self.district._choose(p, Percept(dog=incoming, dog_distance=1., startled=True))
        self.assertEqual(startle.layer, "reflex")
        self.assertEqual(p.reservation, "corner")

    def test_only_actual_attempts_to_advance_count_as_blocked(self):
        p = self.front
        goal = self.schedule.next(p, 0., Percept()).goal
        self.district._waypoint(p, goal)
        self.district.time = 3.
        self.district._waypoint(p, goal)
        pause = Intent("rubberneck", pose="watch", layer="social")
        for tick in range(31, 52):
            self.district.time = tick / 10
            self.district._policy(p, pause, Percept())
        self.district.time = 5.2
        self.district._waypoint(p, goal)
        self.assertAlmostEqual(p.blocked, 3.1)
        self.district.time = 8.2
        self.district._waypoint(p, goal)
        self.assertGreater(p.blocked, 6.)
        self.schedule.next(p, self.district.time, Percept())
        self.assertNotEqual(p.reservation, "corner")

    def test_stalled_friend_gets_one_retry_without_changing_reservations(self):
        p = self.front
        self.peer.xy[0] = p.xy[0] - 2.
        self.schedule.next(p, 0., self.near)
        self.schedule.next(p, .1, self.near)
        p.blocked = 6.1
        p.target = np.array([10., -11.5])
        slots = list(self.schedule.slots["corner"])
        step = self.schedule.next(p, .2, self.near)
        self.assertEqual(step.label, "going")
        self.assertIsNone(p.target)
        self.assertEqual(self.schedule.slots["corner"], slots)
        self.district.time = .2
        self.district._waypoint(p, step.goal)
        self.assertEqual(p.blocked, 0.)
        self.district.time = 6.4
        self.district._waypoint(p, step.goal)
        self.assertGreater(p.blocked, 6.)
        self.schedule.next(p, 6.5, self.near)
        self.assertNotEqual(p.reservation, "corner")

    def test_expired_contact_cannot_postpone_rebooking(self):
        p = self.front
        self.peer.xy[0] = p.xy[0] - 2.
        self.schedule.next(p, 0., self.near)
        self.schedule.next(p, .1, self.near)
        p.blocked = 6.1
        self.schedule.next(p, 6.2, Percept())
        self.assertNotEqual(p.reservation, "corner")

    def test_fast_companion_already_ahead_cannot_renew_an_obstructed_route(self):
        p = self.front
        self.peer.xy[0] = p.xy[0] + 2.
        self.schedule.next(p, 0., self.near)
        self.peer.xy[0] += .1
        self.schedule.next(p, .1, self.near)
        p.blocked = 6.1
        self.schedule.next(p, .2, Percept())
        self.assertNotEqual(p.reservation, "corner")
