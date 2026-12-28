"""区分近身压迫、视线识别和真实接近，检查社交抢占后的日常动作取证。"""

import math
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.metrics import startle_attribution
from embodied_navigation.simulation.street.living.perception import Robot, Sense
from embodied_navigation.simulation.street.living.scorecard import Ledger
from living_fixtures import dog, world


class NearMotion(unittest.TestCase):
    def setUp(self):
        self.scene = world()
        self.person = self.scene.people[8]
        self.person.xy = np.zeros(2)
        self.hip = np.array([[0., 0., .90]])
        self.head = np.array([[0., 0., 1.65]])
        self.sense = Sense(self.scene.cfg, 1)

    def sample(self, now, robot, axis):
        return self.sense.sample(now, [self.person], self.head, np.asarray([axis]), self.hip, robot,
                                 self.scene.bus, lambda *_: True)[0]

    def moving(self, velocity, walking=0.):
        self.person.velocity = np.array([walking, 0.])
        robot = dog([.85, 0.], velocity)
        axis = robot.xyz - self.head[0]
        axis /= np.linalg.norm(axis)
        self.sample(0., dog([.85, 0.]), axis)
        self.scene.time = 2.
        seen = self.sample(self.scene.time, robot, axis)
        self.assertEqual(seen.channel, "central")
        intent = self.scene._choose(self.person, seen)
        self.assertEqual(intent.layer == "reflex", seen.startled)
        report = startle_attribution(self.scene.log, self.scene.cfg["reflex"])
        self.assertEqual(report["raw_count"], int(seen.startled))
        return seen, report["reasons"]

    def test_fast_approach_triggers_reflex_and_penalty(self):
        seen, reasons = self.moving((-.65, 0.))
        self.assertAlmostEqual(seen.ttc, .23/.65)
        self.assertEqual(reasons, {"fast_intrusion": 1})

    def test_turning_into_near_bubble_can_miss_the_collision_disc(self):
        seen, reasons = self.moving((-.05, .60))
        self.assertEqual(seen.ttc, math.inf)
        self.assertEqual(reasons, {"fast_intrusion": 1})

    def test_tangent_pass_does_not_penalize(self):
        seen, reasons = self.moving((0., .65))
        self.assertEqual(seen.ttc, math.inf)
        self.assertFalse(reasons)

    def test_departing_dog_does_not_penalize(self):
        seen, reasons = self.moving((.65, 0.))
        self.assertEqual(seen.ttc, math.inf)
        self.assertFalse(reasons)

    def test_person_outpaces_follower(self):
        seen, reasons = self.moving((-.65, 0.), -1.)
        self.assertEqual(seen.ttc, math.inf)
        self.assertFalse(reasons)

    def test_person_catches_departing_dog(self):
        seen, reasons = self.moving((.55, 0.), 1.35)
        self.assertAlmostEqual(seen.ttc, .23/.8)
        self.assertEqual(reasons, {"not_approaching": 1})

    def test_person_runs_toward_stationary_dog(self):
        seen, reasons = self.moving((0., 0.), .80)
        self.assertAlmostEqual(seen.ttc, .23/.8)
        self.assertEqual(reasons, {"stationary": 1})

    def test_pressure_masks_body_yaw_until_visual_acquisition(self):
        for yaw in (0., math.pi/2, -1.2):
            with self.subTest(yaw=yaw):
                robot = Robot(np.array([0., -1.1, .34]), np.array([0., .8, 0.]), yaw)
                rear = self.sample(0., robot, [0., 1., 0.])
                self.assertEqual(rear.channel, "pressure")
                self.assertAlmostEqual(rear.ttc, .6)
                self.assertAlmostEqual(rear.dog.yaw, math.pi/2)
                axis = robot.xyz - self.head[0]
                axis /= np.linalg.norm(axis)
                acquiring = self.sample(.1, robot, axis)
                self.assertEqual(acquiring.channel, "pressure")
                self.assertAlmostEqual(acquiring.dog.yaw, math.pi/2)
                visual = self.sample(2., robot, axis)
                self.assertEqual(visual.channel, "central")
                self.assertAlmostEqual(visual.dog.yaw, yaw)
                edge = self.sample(2.5, robot, [0., -1., 0.])
                self.assertEqual(edge.channel, "peripheral")
                self.assertAlmostEqual(edge.dog.yaw, yaw)
                self.assertAlmostEqual(robot.yaw, yaw)


class InterruptedObservation(unittest.TestCase):
    def test_search_then_resume_requires_new_depth_and_posture(self):
        for target, task in (("patient", "aid"), ("object", "check")):
            with self.subTest(target=target):
                labels = ["shoe", "approach_"+task, "look_for_"+target, "shoe", "shoe", "going"]
                times = np.arange(1, 121)/200.
                bodies = np.zeros((len(times), 1, 2, 7))
                bodies[..., 2] = [.90, 1.55]
                bodies[..., 6] = 1.
                bodies[79:100, 0, 1, 2] = .9
                frames = dict(times=times[19::20], labels=np.asarray(labels)[:, None])
                sight = dict(stamp_ns=np.rint(frames["times"]*1e9).astype("i8"),
                             actor_pixels=np.full((6, 1), 90), head_pixels=np.zeros((6, 1), int))
                director = dict(parts=["Hip", "Head"], actors=[dict(description="灰衣")], props=[])
                layout = dict(floor_m=0., road=dict(y=[-2., -1.], floor_m=-.04), points={"seat": dict(xy=[0., 0.])})
                book = Ledger(dict(times=times, bodies=bodies), frames, director, layout, sight, "hospital")
                cmd = dict(kind="shoe", index=0, subject=None, sim_time_s=.095, cause="routine")
                sight["head_pixels"][:4, 0] = [50, 50, 50, 24]
                self.assertFalse(book.events([cmd]))
                self.assertEqual(book.interruptions[0]["resumed_s"], .4)
                sight["head_pixels"][4, 0] = 25
                event, = book.events([cmd])
                self.assertEqual(event["physical_onset_s"], .4)
                self.assertEqual(event["first_diagnostic_visible_s"], .5)
