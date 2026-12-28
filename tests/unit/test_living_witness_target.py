"""观众入镜不等于人和所看道具共同入镜，负编号必须追到对应实体。"""

import unittest

from test_living_score import command, ledger, samples


class WitnessTarget(unittest.TestCase):
    def test_observed_box_needs_the_same_exposure(self):
        for kind in ("inspect_object", "witness_check", "witness_spectate", "witness_bypass"):
            with self.subTest(kind=kind):
                review = ledger(samples())
                review.sight["actor_pixels"][5:7, 0] = [42, 0]
                review.sight["prop_pixels"][5:7, 1] = [24, 100]
                review.sight["prop_pixels"][5, 0] = 130
                item, = review.events([command(kind, 0, -3)])
                self.assertIsNone(item["first_unoccluded_visible_s"])
                self.assertEqual(item["target_region"], "actor_and_prop")
                self.assertEqual(item["prop_index"], 1)
                self.assertEqual(item["prop_name"], "crate")
                self.assertIn("props[:,1]", item["prop_trajectory_ref"])
                self.assertEqual(item["trajectory_ref"], item["actor_trajectory_ref"])
                self.assertEqual(item["anchor"], "hip_joint")
                self.assertEqual(item["movability"], "dynamic_agent")
                self.assertEqual(item["xyz_m"], [0., 0., .9])

    def test_bag_and_witness_both_at_threshold(self):
        review = ledger(samples())
        review.sight["actor_pixels"][5, 1] = 25
        review.sight["prop_pixels"][5, 0] = 25
        item, = review.events([command("witness_check", 1, -2)])
        self.assertEqual(item["prop_index"], 0)
        self.assertEqual(item["support_pixels"], 25)
        self.assertEqual(item["first_diagnostic_visible_s"], .6)

    def test_person_and_robot_are_not_encoded_as_objects(self):
        for subject in (0, -1, None):
            with self.subTest(subject=subject):
                review = ledger(samples())
                review.sight["actor_pixels"][5, 1] = 25
                item, = review.events([command("witness_spectate", 1, subject)])
                self.assertIsNone(item["prop_index"])
                self.assertEqual(item["target_region"], "actor")
                self.assertEqual(item["first_target_visible_s"], .6)

    def test_unknown_or_accessory_id_cannot_bind_to_a_box(self):
        review = ledger(samples())
        review.props[1]["kind"] = "phone"
        for subject in (-3, -4):
            with self.subTest(subject=subject), self.assertRaises(ValueError):
                review.events([command("witness_check", 0, subject)])
