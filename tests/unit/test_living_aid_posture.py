"""跌倒发声和受助恢复必须由实际姿态触发。"""

import math
import unittest

import numpy as np

from living_fixtures import world


class PhysicalResponse(unittest.TestCase):
    def setUp(self):
        self.scene = world()
        self.a = self.scene.activities
        self.patient, self.helper = self.scene.people[6:8]
        self.site = self.scene.net.points[self.patient.home]
        self.patient.start("fallen", 1., 26.)
        self.patient.hold_origin = self.patient.xy.copy()
        self.patient.fall_heading = self.site.yaw
        self.hips = np.array([np.r_[p.xy, .9 + self.scene.net.height(p.xy)] for p in self.scene.people])
        self.heads = self.hips + [0, 0, .72]
        self.base = self.scene.net.height(self.patient.xy)
        self.heads[6, 2] = self.base + .48

    def broadcast(self, now):
        self.scene.time = now
        self.scene.bus.begin(now)
        self.a.broadcast(now, self.heads, self.hips)
        self.a._fall(self.patient, now, self.site)
        return [s.kind for s in self.scene.bus.images]

    def test_only_prone_person_gives_single_impact(self):
        self.assertNotIn("person_down", self.broadcast(2.3))
        self.assertFalse(self.scene.bus.sounds)
        self.hips[6, 2] = self.base + .24
        self.assertIn("person_down", self.broadcast(2.4))
        self.assertIn("person_down", self.broadcast(2.6))
        self.assertEqual(len(self.scene.bus.sounds), 1)
        self.assertEqual([e["sim_time_s"] for e in self.scene.log if e["kind"] == "impact"], [2.4])
        self.assertIn("person_down", self.broadcast(3.9))
        self.assertFalse(self.scene.bus.sounds)

    def prepare_helper(self):
        self.hips[6, 2] = self.base + .24
        self.helper.witness = "aid"
        self.helper.label = "kneel_check"
        self.helper.helped = True
        self.helper.witness_key = ("person_down", 6, self.patient.phase_since)
        self.scene.time = 2.5
        self.scene.announce("assistance", self.helper, "sight", 6)
        self.hips[7, :2] = self.heads[6, :2] + [1., 0.]
        self.heads[7, :2] = self.hips[7, :2]
        self.heads[7, 2] = self.scene.net.height(self.hips[7]) + .96

    def test_posture_and_nearness_shorten_the_wait_once(self):
        self.prepare_helper()
        self.broadcast(2.6)
        self.broadcast(3.1)
        self.assertEqual(self.patient.assisted_at, 2.5)
        self.assertEqual(self.patient.checked_at, 2.6)
        self.assertAlmostEqual(self.patient.due, 10.6)
        self.broadcast(10.7)
        self.assertEqual(self.scene.log[-1]["cause"], "assisted")

    def test_retreat_or_different_patient_or_far_gesture_is_insufficient(self):
        self.prepare_helper()
        self.helper.label = "flinch_left"
        self.broadcast(2.6)
        self.helper.label = "kneel_check"
        self.helper.witness_key = ("person_down", 6, -4.)
        self.broadcast(2.7)
        self.helper.witness_key = ("person_down", 8, 1.)
        self.broadcast(2.8)
        self.helper.witness_key = ("person_down", 6, 1.)
        self.hips[7, 0] += 1.
        self.broadcast(2.9)
        self.hips[7, 0] -= 1.
        self.heads[7, 2] += .6
        self.broadcast(3.)
        self.assertTrue(math.isinf(self.patient.checked_at))
        self.assertEqual(self.patient.due, 27.)
        self.broadcast(27.1)
        self.assertEqual(self.scene.log[-1]["cause"], "rest")
