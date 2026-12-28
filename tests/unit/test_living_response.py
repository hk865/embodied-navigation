"""用合成视线和连续物理增量核验语义延迟、近身惊扰及失衡的接触边界。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.activities import fall_velocity
from embodied_navigation.simulation.street.living.perception import Percept, Sense, StimulusBus, Visual
from embodied_navigation.simulation.street.living.steering import bearing
from living_fixtures import dog, world


class ResponseTests(unittest.TestCase):
    def test_contact_tasks_keep_pose_and_count_one_startle_even_when_legs_cannot_move(self):
        for task in ("seated", "pickup", "place"):
            with self.subTest(task=task):
                scene = world()
                role = "return_bag" if task == "place" else "owner"
                p = next(q for q in scene.people if q.assignment == role)
                if task != "seated":
                    scene.activities.reach[p.model] = np.array([.44, 0.])
                    p.start(task, 0., 2.6)
                original = p.xy.copy()
                sight = Percept(dog=dog(p.xy + [.8, 0.], (-.6, 0.)), channel="pressure",
                                dog_distance=.8, startled=True, ttc=.3)
                for now in (0., .1, .2):
                    scene.time = now
                    intent = scene._choose(p, sight)
                    self.assertEqual(intent.label, task)
                    scene._integrate(p, intent, np.zeros(2), sight)
                self.assertEqual(sum(row["kind"] == "social_startle_penalty" for row in scene.log), 1)
                self.assertEqual(p.flinch, "brace")
                self.assertLess(p.down, 0.)
                np.testing.assert_allclose(p.xy, original)

    def test_dog_that_can_accelerate_into_landing_delays_onset(self):
        scene = world()
        a, p = scene.activities, scene.people[6]
        a.gates.add("fall")
        forward = bearing(scene.net.points[p.home].yaw)
        side = np.array([-forward[1], forward[0]])
        initial = p.xy.copy()
        for step in range(16):
            now = .1 * step
            speed = min(.9, 2.*now)
            y = 1.1 - (now**2 if now < .45 else .2025 + .9*(now-.45))
            a.advance(dog(initial + 1.72*forward + y*side, -speed*side))
            self.assertEqual(a.next(p, now, Percept()).label, "winded")
        np.testing.assert_array_equal(initial, p.xy)
        self.assertNotIn("person_fall", {e["kind"] for e in scene.log})
        a.advance(dog(initial + 8.*side))
        self.assertEqual(a.next(p, 2., Percept()).label, "fallen")
        self.assertEqual(a.next(p, 2.8, Percept()).label, "fallen")
        np.testing.assert_array_equal(initial, p.xy)
        increments = np.array([fall_velocity(p, 2.+i*.1, .1)*.1 for i in range(20)])
        np.testing.assert_allclose(increments.sum(axis=0), forward*1.84, atol=1e-10)
        self.assertLess(np.max(np.linalg.norm(increments, axis=1)), .18)
        self.assertAlmostEqual(np.linalg.norm(increments[14:]), 0.)

    def test_late_blocker_limits_actual_fall_increment_not_the_animation_clock(self):
        scene = world()
        p = scene.people[6]
        p.start("fallen", 0., 23.)
        p.fall_heading = p.yaw
        forward = bearing(p.yaw)
        origin = p.xy.copy()
        blocker = dog(origin + .94*forward)
        for i in range(16):
            hips = np.array([np.r_[q.xy, .9] for q in scene.people])
            drives = scene.decide(i/10, blocker, hips + [0, 0, .66], np.tile([1., 0., 0.], (len(hips), 1)),
                                  hips, lambda *_: False)
            self.assertGreaterEqual(np.linalg.norm(p.xy - blocker.xyz[:2]), .84 - 1.e-8)
        self.assertAlmostEqual(drives[6].elapsed, 1.6)
        self.assertEqual(drives[6].action, "fall")
        self.assertEqual(p.covered, 0.)
        self.assertAlmostEqual(np.linalg.norm(p.xy - origin), .1)

    def test_sound_does_not_identify_the_patient_or_remove_phone_latency(self):
        env = world()
        p = env.people[1]
        self.assertTrue(p.phone_active)
        p.reaction_s = .8
        hips = np.array([np.r_[p.xy, 1.]])
        target = dog(p.xy + [2.1, 0.])
        axis = np.array([[1., 0., 0.]])
        sense, bus = Sense(env.cfg, 1), StimulusBus()
        bus.emit(target.xyz, 12., 0.)

        def perceive(t, clear=True, onset=0.):
            bus.begin(t)
            bus.images.append(Visual("person_down", 4, target.xyz, onset=onset))
            return sense.sample(t, [p], hips, axis, hips, target, bus, lambda *_: clear)[0]

        first = perceive(0.)
        self.assertEqual(first.bearing, 0.)
        self.assertFalse(first.visible)
        self.assertFalse(perceive(.6).visible)
        self.assertFalse(perceive(.7, False).visible)
        self.assertFalse(perceive(.8).visible)
        self.assertFalse(perceive(1.5).visible)
        ready = perceive(1.6)
        self.assertIs(ready.dog, target)
        self.assertEqual([s.kind for s in ready.visible], ["person_down"])
        self.assertFalse(perceive(1.7, onset=1.7).visible)
        self.assertFalse(perceive(2.4, onset=1.7).visible)
        self.assertTrue(perceive(2.5, onset=1.7).visible)

    def test_urgent_footsteps_are_not_subject_to_semantic_latency(self):
        env = world()
        p = env.people[1]
        hips = np.array([np.r_[p.xy, 1.]])
        target = dog(p.xy + [.8, 0.], (-.6, 0.))
        bus = StimulusBus()
        bus.images.append(Visual("box_down", -1, target.xyz))
        result, = Sense(env.cfg, 1).sample(0., [p], hips, np.array([[1., 0., 0.]]), hips,
                                            target, bus, lambda *_: True)
        self.assertEqual(result.channel, "pressure")
        self.assertTrue(result.startled)
        self.assertFalse(result.visible)
