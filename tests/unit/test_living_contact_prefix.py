"""核验同一个足球在启动和采集两侧持续触地时的逐配对计数。"""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from embodied_navigation.simulation.dynanav.capture.scene import ContactMonitor
from embodied_navigation.simulation.street.living.metrics import reconcile_contacts
from embodied_navigation.simulation.street.native_review import SUPPORT


class StartupContacts(unittest.TestCase):
    def setUp(self):
        self.monitor = ContactMonitor()
        self.monitor.callback_count = 3
        self.actor = "/World/Go2/Geometry/base/FR_hip/FR_thigh/FR_calf"
        self.foot = self.actor + "/sphere"
        self.report(.005, SUPPORT[-1], 1)
        self.report(.01, SUPPORT[-1], 2)
        self.report(.01, "/LiveBodies/A05_Head", 2)
        self.monitor.mark_recording_start(.015)
        self.recorded = self.report(.02, SUPPORT[-1], 2)
        self.summary = self.monitor.contact_pair_summary
        self.summary["callback_counts"] = [3, 4, 4]

    def report(self, t, path, count):
        paths, actors = [self.foot, path], [self.actor, path]
        header = SimpleNamespace(num_contact_data=count, contact_data_offset=0)
        data = [SimpleNamespace(impulse=(0., 0., 0.))]*count
        self.monitor._summarize_pair(paths, actors, header, data, t)
        return dict(paths=paths[::-1], actors=actors[::-1], sim_time_s=t, contacts=count, max_impulse=0.)

    def result(self, summary=None):
        return reconcile_contacts([self.recorded], summary or self.summary, .02, .025,
                                  callback_rows=[dict(time_s=.02, contact_callback_count=4),
                                                 dict(time_s=.025, contact_callback_count=4)],
                                  executed_steps=2, require_span=True)

    def test_foot_carries_over_without_hiding_early_contact(self):
        item = self.result()
        self.assertTrue(item["consistent"])
        self.assertTrue(item["paired_prefix_verified"])
        self.assertEqual(item["startup_headers"], 3)
        self.assertEqual(item["pairs_wholly_before_headers"], 1)
        self.assertEqual(item["unexplained_difference"], 0)
        self.assertEqual(item["out_of_window_non_ground"]["/LiveBodies/A05_Head"]["headers"], 1)
        self.assertEqual(item["non_ground_headers"], 0)
        self.assertEqual(self.summary["recording_prefix"]["pairs"][0]["header_count"], 2)

    def test_preserve_unknown_on_old_cross_boundary_run(self):
        del self.summary["recording_prefix"]
        item = self.result()
        self.assertIsNone(item["paired_prefix_verified"])
        self.assertFalse(item["consistent"])
        self.assertEqual(item["unexplained_difference"], 2)

    def test_wrong_epoch_count_pair_or_points_cannot_hide_losses(self):
        for key, value in (("end_s", .02), ("callback_count", 2), ("pair_evictions", 1),
                           ("robot_contact_points", 8), ("robot_contact_headers", 2)):
            with self.subTest(key=key):
                source = deepcopy(self.summary)
                source["recording_prefix"][key] = value
                self.assertFalse(self.result(source)["consistent"])
        self.recorded["contacts"] = 1
        self.assertFalse(self.result()["consistent"])
        self.recorded["contacts"] = 2
        self.recorded["paths"][-1] = self.foot.replace("FR", "RR")
        self.assertFalse(self.result()["consistent"])

    def test_same_object_on_both_sides_stays_a_sampled_collision(self):
        first = self.recorded
        self.recorded = self.report(.025, "/LiveBodies/A05_Head", 1)
        lost = self.result()
        self.assertFalse(lost["consistent"])
        self.assertEqual(lost["collision_count"], 1)
        self.summary["callback_counts"][-1] = 5
        intact = reconcile_contacts([first, self.recorded], self.summary, .02, .025,
                                    callback_rows=[dict(time_s=.02, contact_callback_count=4),
                                                   dict(time_s=.025, contact_callback_count=5)],
                                    executed_steps=2, require_span=True)
        self.assertTrue(intact["consistent"])
        self.assertEqual(intact["collision_count"], 1)
        self.assertEqual(intact["non_ground_headers"], 1)
        self.assertFalse(intact["collision_free"])
