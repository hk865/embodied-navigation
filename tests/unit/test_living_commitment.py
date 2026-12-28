"""受限目击记忆和多队同时到场的独立反例，场景与视觉线索全部在内存构造。"""

from collections import Counter
import math
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Citizen, NpcArchetype, Personality
from embodied_navigation.simulation.street.living.perception import Percept, Visual
from embodied_navigation.simulation.street.living.reaction import witness
from embodied_navigation.simulation.street.living.schedule import Schedule
from embodied_navigation.simulation.street.living.steering import ScenarioPoint


def participant(index, group=""):
    traits = Personality(.5, .5, .85, .8, .55, .7)
    role = NpcArchetype.GROUP if group else NpcArchetype.GUARD
    return Citizen(index, role, traits, "model", "ambient", group, "corner", np.random.default_rng(index),
                   np.zeros(2), 0., 1., .8, [], .25)


class IncidentCommitment(unittest.TestCase):
    def setUp(self):
        self.guard = participant(0)
        self.net = SimpleNamespace(free=lambda _: True)
        self.log = []
        self.patient = Visual("person_down", 1, np.array([.96, -.37, .25]))
        self.box = Visual("box_down", -2, np.array([.98, .37, .25]))

    def record(self, kind, actor, cause, subject):
        self.log.append((kind, subject))

    def see(self, now, *stimuli):
        person = self.guard
        intent = witness(person, Percept(visible=list(stimuli)), now, self.net, self.record)
        label = intent.label if intent else ""
        if label != person.label:
            person.label, person.label_since = label, now
        return label

    def test_interleaved_box_does_not_restart_aid_or_steal_the_call(self):
        labels = []
        for i in range(60):
            targets = (self.box, self.patient) if i % 10 < 5 else (self.box,)
            labels.append(self.see(i / 10, *targets))
        self.assertEqual(Counter(labels), {"kneel_check": 36, "beckon": 24})
        self.assertEqual(self.log, [("witness_aid", 1), ("assistance", 1)])
        self.assertEqual(self.see(8.6, self.box), "kneel_check")
        self.assertEqual(self.log[-1], ("inspect_object", -2))

    def test_two_patients_do_not_swap_continuously_or_duplicate_receipts(self):
        other = Visual("person_down", 2, np.array([.98, .37, .25]))
        for i in range(60):
            self.see(i / 10, self.patient if i % 2 == 0 else other)
        self.assertEqual(self.guard.label, "beckon")
        self.assertEqual([i for k, i in self.log if k == "assistance"], [1, 2])
        self.assertEqual(self.guard.victim, 2)
        self.assertEqual(self.see(6., self.patient, other), "beckon")
        self.assertEqual(self.guard.victim, 2)
        # 第二名伤者已离开视野。重回第一名身边要重新下蹲，但不会续期或重复记一次到场。
        self.assertEqual(self.see(9.1, self.patient), "kneel_check")
        self.assertAlmostEqual(self.guard.label_since, 9.1)
        self.assertEqual(self.guard.respond_until, 26.)
        self.assertEqual(self.see(26., self.patient), "")
        self.assertEqual(Counter(self.log)[("assistance", 1)], 1)

    def test_remembered_patient_does_not_mask_a_new_one(self):
        other = Visual("person_down", 2, np.array([.98, .37, .25]))
        fresh = Visual("person_down", 3, np.array([-.90, .6, .25]))
        self.see(0., self.patient)
        self.see(.1, other)
        self.see(.2, self.patient, fresh)
        self.assertEqual(self.log[-1], ("assistance", 3))

    def test_fresh_incident_and_new_medical_target_still_preempt(self):
        self.assertEqual(self.see(0., self.box), "kneel_check")
        self.assertEqual(self.see(.2, self.patient), "kneel_check")
        self.assertEqual(self.log[-1], ("assistance", 1))
        repeat = Visual("person_down", 1, self.patient.xyz, onset=40.)
        self.assertEqual(self.see(40., repeat), "kneel_check")
        self.assertEqual(Counter(self.log)[("assistance", 1)], 2)

    def test_alternation_before_arrival_cannot_extend_budget_or_claim_aid(self):
        self.guard.xy[0] = -3.
        for i in range(265):
            self.see(i / 10, self.patient if i % 2 == 0 else self.box)
        self.assertEqual(self.log, [("witness_aid", 1), ("witness_check", -2)])
        self.assertEqual(self.guard.label, "")


class MeetingCommitment(unittest.TestCase):
    def setUp(self):
        self.q = ScenarioPoint("corner", "chat", np.zeros(2), 0., 6)
        self.net = SimpleNamespace(opposite={}, points={self.q.name: self.q}, bank=lambda *args: 0,
                                   free=lambda _: True, connects=lambda a, b: np.ones(len(b), dtype=bool))
        self.people = [participant(i, g) for i, g in enumerate(("a", "a", "b", "b", "b", ""))]
        self.schedule = Schedule(self.net, self.people, None)

    def book(self, i):
        p = self.people[i]
        self.assertTrue(self.schedule.reserve(p, self.q.name))
        return self.schedule._goal(p, self.q)

    def test_two_pairs_share_a_four_place_stop_without_overlap(self):
        self.q = ScenarioPoint("corner", "chat", np.zeros(2), 0., 4)
        self.net.points["corner"] = self.q
        self.people = self.people[:4]
        self.schedule = Schedule(self.net, self.people, None)
        goals = np.array([self.book(i) for i in range(4)])
        np.testing.assert_allclose(goals[:2, 1], [-.435, .435])
        np.testing.assert_allclose(np.diff(np.sort(goals[:, 1])), .87)
        self.assertEqual(len(self.schedule.slots["corner"]), 4)

    def test_two_parties_keep_distinct_contiguous_slots_with_interleaved_arrivals(self):
        goals = {i: self.book(i) for i in (1, 3, 5, 0, 4, 2)}
        minimum = min(math.dist(a, b) for i, a in goals.items() for j, b in goals.items() if i < j)
        self.assertGreaterEqual(minimum, .87 - 1.e-8)
        for a, b in ((0, 1), (2, 3), (3, 4)):
            self.assertAlmostEqual(math.dist(goals[a], goals[b]), .87)
        for i, goal in goals.items():
            np.testing.assert_allclose(self.schedule._goal(self.people[i], self.q), goal)
        for i in (0, 1):
            self.schedule.release(self.people[i])
        np.testing.assert_allclose(self.schedule._goal(self.people[2], self.q), goals[2])
        np.testing.assert_allclose(self.book(1), goals[1])

    def test_obstructed_party_must_not_fall_back_to_an_occupied_center(self):
        self.net.free = lambda x: abs(x[1]) < .95
        self.book(0)
        self.book(1)
        self.assertIsNone(self.book(2))
        self.schedule.release(self.people[0])
        self.assertIsNone(self.schedule._goal(self.people[2], self.q))
        self.schedule.release(self.people[1])
        np.testing.assert_allclose(self.schedule._goal(self.people[2], self.q), [0., -.87])

    def test_projected_meeting_area_respects_side_and_continuous_free_space(self):
        self.net.opposite = {"north": "south", "south": "north"}
        self.net.bank = lambda x, margin=0.: int(np.sign(x[1])) if abs(x[1]) >= 2. else 0
        self.net.walkway_point = lambda key, side, rank, size: np.array([rank * .87, 3. * side])
        self.net.connects = lambda a, b: (a[0] - 1.75) * (b[:, 0] - 1.75) > 0
        for p in self.people:
            p.xy[1] = 3.
        self.schedule = Schedule(self.net, self.people, None)
        goals = np.array([self.book(i) for i in range(5)])
        np.testing.assert_allclose(goals[:, 1], 3.)
        np.testing.assert_allclose(np.diff(np.sort(goals[:, 0])), .87)
        self.assertLess(goals[4, 0], goals[0, 0])
