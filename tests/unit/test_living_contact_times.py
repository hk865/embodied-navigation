"""总量、路径和回调均相等时，逐对时钟仍须与原生接触头一致。"""

from copy import deepcopy
from unittest import TestCase

from embodied_navigation.simulation.street.living.metrics import reconcile_contacts, safety_criteria
from embodied_navigation.simulation.street.native_review import SUPPORT


class ContactTimes(TestCase):
    def setUp(self):
        foot = "/World/Go2/Geometry/base/FR_hip/FR_thigh/FR_calf/sphere"
        leg = foot.rsplit("/", 1)[0]

        def pair(other, first, last, count):
            return dict(colliders=[foot, other], actors=[leg, other], header_count=count,
                        contact_point_count=count, max_point_impulse_norm=0., first_physics_s=first, last_physics_s=last)

        ground = pair(SUPPORT[-1], .010, .025, 3)
        person = pair("/LiveBodies/A05_Head", .010, .010, 1)
        prefix = dict(callback_count=2, end_s=.015, pair_evictions=0, robot_contact_headers=2,
                      robot_contact_points=2, pairs=[pair(SUPPORT[-1], .010, .010, 1), deepcopy(person)])
        self.summary = dict(robot_contact_headers=4, robot_contact_points=4, pairs=[ground, person],
                            pair_evictions=0, recording_prefix=prefix, callback_counts=[2, 3, 4])
        self.journal = [dict(sim_time_s=t, paths=ground["colliders"][::-1], actors=ground["actors"][::-1],
                             contacts=1, max_impulse=0.) for t in (.020, .025)]
        self.tail = [dict(time_s=t, contact_callback_count=i+3) for i, t in enumerate((.020, .025))]

    def verdict(self):
        return reconcile_contacts(self.journal, self.summary, .020, .025,
                                  callback_rows=self.tail, executed_steps=2, require_span=True)

    def test_totals_cannot_discharge_a_recorded_collision_in_the_prefix(self):
        self.assertTrue(all(safety_criteria(self.verdict(), 0).values()))
        self.summary["pairs"][1].update(first_physics_s=.020, last_physics_s=.020)
        report = self.verdict()
        self.assertEqual(report["unexplained_difference"], 0)
        self.assertFalse(report["paired_prefix_verified"])
        self.assertEqual(report["collision_verdict"], "unverified")
        self.assertFalse(all(safety_criteria(report, 0).values()))

    def test_last_tick_and_clock_quantization(self):
        self.summary["pairs"][0]["last_physics_s"] += 1.e-12
        self.assertTrue(self.verdict()["consistent"])
        self.summary["pairs"][0]["last_physics_s"] = .020
        self.assertFalse(self.verdict()["consistent"])

    def test_old_summary_has_no_invented_verification(self):
        del self.summary["recording_prefix"]
        self.assertIsNone(self.verdict()["paired_prefix_verified"])
