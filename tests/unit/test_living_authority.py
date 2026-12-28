"""检查人群私有感知的因果、排队退让及拿取物证。"""

import math
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Intent
from embodied_navigation.simulation.street.living.perception import Percept, Sense, StimulusBus, Visibility, Visual
from living_fixtures import dog, world


class LivingQueueExit(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.queue = self.w.net.points["queue_end"]
        self.q = self.w.schedule
        self.head, self.next_in_line = self.w.people[0], self.w.people[2]
        for p in (self.head, self.next_in_line):
            p.xy = self.queue.xy - [0., .35]
            self.assertTrue(self.q.reserve(p, self.queue.name))
            p.start("in_line", 0., 2.1)
            p.target = self.q._goal(p, self.queue)

    def test_stuck_front_releases_slot(self):
        first = self.head
        before = first.xy.copy()
        first.blocked = 6.1
        self.q.next(first, 7., Percept())
        self.assertNotEqual(first.reservation, self.queue.name)
        self.assertEqual(self.q.slots[self.queue.name], [self.next_in_line.index])
        np.testing.assert_array_equal(first.xy, before)
        for person in self.w.people:
            if person.assignment in ("owner", "return_bag"):
                self.assertIn(person.index, self.q.slots[person.home])

    def test_promotion_resets_before_stall_check(self):
        p = self.next_in_line
        p.blocked = 9.
        p.xy = p.target.copy()
        self.q.release(self.head)
        intent = self.q.next(p, 9., Percept())
        self.assertEqual(intent.label, "queue_advance")
        np.testing.assert_allclose(intent.goal, self.queue.xy)
        self.w.time = 9.
        self.w._policy(p, intent, Percept())
        self.assertEqual(p.blocked, 0.)
        self.assertEqual(self.q.slots[self.queue.name], [p.index])

    def test_routine_wait_does_not_accrue_stall(self):
        p = self.next_in_line
        p.xy = p.target.copy()
        for j in range(80):
            self.w.time = j * self.w.dt
            intent = self.q.next(p, self.w.time, Percept())
            self.assertEqual(intent.label, "queue_wait")
            self.w._policy(p, intent, Percept())
        self.assertAlmostEqual(p.last_progress, 8.)


class LivingLocalEvidence(unittest.TestCase):
    def test_low_wall_blocks_rear_neighbor_but_not_front_sight(self):
        w = world()
        people = w.people[:2]
        hips = np.array([[0., 0., .9], [-1.05, 0., .9]])
        for p, xyz in zip(people, hips):
            p.xy = xyz[:2]
        body = np.zeros((2, 1, 3))
        vis = Visibility([[[-.56, -.2, 0.], [-.49, .2, 1.1]]], body, body)
        transforms = np.tile(np.eye(4), (2, 1, 1, 1))
        transforms[:, 0, :3, 3] = hips
        vis.update(transforms)
        for trace in (None, vis.trace):
            for direction in (1., -1.):
                gaze = np.tile([direction, 0., 0.], (2, 1))
                seen = Sense(w.cfg, 2).sample(0., people, hips + [0., 0., .7], gaze, hips, dog([9., 9.]),
                                              StimulusBus(), vis.clear, vis.adjacent, trace=trace)
                self.assertEqual(seen[0].neighbors, [] if direction > 0. else [1])

    def test_steering_uses_observed_pose_before_any_choice(self):
        w = world()
        hips = np.array([[*p.xy, 1.] for p in w.people])
        heads = hips + [0., 0., .55]
        axes = np.tile([1., 0., 0.], (len(hips), 1))
        source, viewer = w.people[3:5]
        axes[viewer.index] = (hips[source.index] - hips[viewer.index]) / math.dist(source.xy, viewer.xy)
        source.label = "going"
        before = source.xy.copy()

        def choose(person, seen):
            if person is source:
                person.xy += [.03, .02]
                return Intent("seated", pose="chair")
            return Intent("waiting", pose="idle")

        w._choose = choose
        w.decide(.1, dog([36., 15.]), heads, axes, hips, lambda *_: True, lambda *_: True)
        sense = w.observed[viewer.index]
        self.assertIn(source.index, sense.neighbors)
        peer = sense.local_people(w.people)[source.index]
        np.testing.assert_array_equal(peer.xy, before)
        self.assertNotEqual(peer.label, "seated")
        self.assertFalse(peer.anchored)
        self.assertFalse(hasattr(peer, "traits"))
        self.assertEqual(set(sense.local_people(w.people)), set(sense.neighbors))

    def test_close_bystander_requires_initial_visual_recognition(self):
        w = world()
        a, b = w.people[3:5]
        hips = np.array([[*p.xy, 1.] for p in w.people])
        hips[a.index], hips[b.index] = [0., 0., 1.], [-1., 0., 1.]

        def read(t, sight, clear=True):
            axes = np.tile([-1. if sight else 1., 0., 0.], (len(hips), 1))
            return w.senses.sample(t, w.people, hips + [0., 0., .6], axes, hips, dog([50., 50.]),
                                   w.bus, lambda *_: clear, lambda *_: True)[a.index]

        self.assertIn(b.index, read(0., False).neighbors)
        self.assertNotIn(b.index, read(.1, False).companions)
        self.assertIn(b.index, read(.2, True).companions)
        self.assertIn(b.index, read(1.7, False).companions)
        self.assertNotIn(b.index, read(1.8, False, False).companions)
        self.assertNotIn(b.index, read(3.3, False).companions)


class LivingGripEvidence(unittest.TestCase):
    def setUp(self):
        self.w = world()
        self.actor = self.w.people[10]
        self.item = self.w.items[self.actor.home]
        self.owner = self.w.people[self.item.owner]
        self.bag = Visual("bag", -2, self.item.xyz)
        self.close = Visual("attendant", self.owner.index, np.r_[self.owner.xy, 1.])
        self.far = Visual("attendant", self.owner.index, np.array([-9., -1., 1.]))

    def act(self, now, *items):
        return self.w.activities.next(self.actor, now, Percept(visible=list(items)))

    def approach(self):
        self.act(0., self.bag, self.close)
        for now in (3., 6., 9.):
            self.act(now, self.bag, self.far)
        self.assertEqual(self.actor.phase_name, "toward_bag")

    def test_departure_tracks_only_witnessed_identity(self):
        self.item.owner = 0
        self.approach()
        self.assertEqual(self.w.log[-1]["subject"], self.owner.index)
        old = self.act(9.1).goal.copy()
        self.item.xyz = self.item.xyz + [2., -2., 0.]
        np.testing.assert_array_equal(self.act(9.2).goal, old)

    def test_ambiguous_crowd_cannot_establish_ownership(self):
        other = Visual("attendant", 1, self.close.xyz)
        self.act(0., self.bag, self.close, other)
        for t in (3., 6., 9.):
            self.act(t, self.bag, self.far)
        self.assertFalse(self.actor.saw_owner)
        self.assertTrue(math.isinf(self.actor.first_unattended))

    def test_original_grip_succeeds_only_if_physical_object_remains(self):
        self.approach()
        self.actor.xy = self.act(9.2, self.bag, self.far).goal.copy()
        self.act(9.5, self.bag, self.far)
        self.assertEqual(self.actor.phase_name, "pickup")
        self.item.xyz = self.item.xyz + [2., -2., 0.]
        self.assertEqual(self.act(10.).label, "pickup")
        self.assertEqual(self.act(10.9).label, "abort_pickup")
        self.assertIsNone(self.item.holder)
        self.assertNotIn("third_party_pickup", [e["kind"] for e in self.w.log])

    def test_last_seen_bag_really_in_reach_can_still_be_picked_up(self):
        self.approach()
        self.actor.xy = self.act(9.2, self.bag, self.far).goal.copy()
        self.act(9.5, self.bag, self.far)
        self.assertEqual(self.act(10.9).label, "pickup")
        self.assertEqual(self.item.holder, self.actor.index)
        self.assertEqual(self.w.log[-1]["kind"], "third_party_pickup")
