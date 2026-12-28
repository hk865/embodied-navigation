"""路权与事故绕行声明不能借用远期曝光，持续绕行仍可在动作中被观察。"""

import unittest

from test_living_score import command, ledger, samples


class SignalWindow(unittest.TestCase):
    def test_unrelated_motion_cannot_extend_an_intent(self):
        for kind, label in (("assert_right_of_way", "crossing"), ("witness_bypass", "going")):
            with self.subTest(kind=kind):
                review = ledger(samples())
                review.frames["labels"][:, 0] = label
                review.sight["actor_pixels"][5:7, 0] = [24, 25]
                row, = review.events([command(kind)])
                self.assertEqual(row["physical_onset_s"], .505)
                self.assertEqual(row["end_s"], .605)
                self.assertTrue(row["end_exclusive"])
                self.assertIsNone(row["first_target_visible_s"])
                self.assertIsNone(row["first_diagnostic_visible_s"])

    def test_two_claims_do_not_share_one_late_image(self):
        review = ledger(samples())
        review.frames["labels"][:, 0] = "crossing"
        review.sight["actor_pixels"][12, 0] = 79
        first = command("assert_right_of_way")
        a, b = review.events([first, dict(first, sim_time_s=1.295)])
        self.assertIsNone(a["first_unoccluded_visible_s"])
        self.assertEqual(b["first_unoccluded_visible_s"], 1.3)
        self.assertEqual(b["support_pixels"], 79)

    def test_real_detour_retains_its_own_exposure(self):
        review = ledger(samples())
        review.frames["labels"][5:15, 0] = "detour"
        review.sight["actor_pixels"][12, 0] = 25
        row, = review.events([command("witness_bypass")])
        self.assertEqual(row["first_unoccluded_visible_s"], 1.3)
        self.assertEqual(row["end_s"], 1.6)
        self.assertTrue(row["end_exclusive"])

    def test_exact_pulse_boundary_and_truncated_window(self):
        review = ledger(samples())
        review.sight["actor_pixels"][4:6, 0] = [24, 25]
        row, = review.events([dict(command("assert_right_of_way"), sim_time_s=.495)])
        self.assertEqual(row["end_s"], .6)
        self.assertIsNone(row["first_target_visible_s"])
        review.sight["actor_pixels"][-1, 0] = 25
        end, = review.events([dict(command("assert_right_of_way"), sim_time_s=3.995)])
        self.assertEqual(end["first_target_visible_s"], 4.)
        self.assertFalse(end["end_exclusive"])
