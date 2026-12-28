"""日常人次仍按原卷统计。跨帧借道具、跨人借手机或用站直后身体补证均须失败。"""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from embodied_navigation.simulation.street.living.qa import category, grade, sheet
from embodied_navigation.simulation.street.living.questionnaire import UNATTRIBUTED, prompts
from embodied_navigation.simulation.street.living.routine_evidence import routine_evidence


class RoutineEvidence(TestCase):
    def setUp(self):
        times = np.arange(1, 5) / 10
        self.frames = dict(times=times.copy(), bodies=np.zeros((4, 1, 2, 7)), labels=np.full((4, 1), "photo", "U24"))
        self.layout = dict(road=dict(y=[1., 2.], floor_m=0.), floor_m=.15)
        self.director = dict(parts=["Hip", "Head"], props=[dict(kind="phone", owner=1), dict(kind="phone", owner=0)])
        self.sight = dict(times=times, stamp_ns=np.array([99_999_999, 200_000_000, 300_000_000, 399_999_999]),
                          actor_pixels=np.full((4, 1), 50), head_pixels=np.full((4, 1), 25),
                          prop_pixels=np.full((4, 2), 25))
        self.event = dict(event_id="test", index=0, physical_onset_s=.1, end_s=.4, end_exclusive=True,
                          visible_source_stamp_ns=99_999_999, first_unoccluded_visible_s=.1,
                          first_visible_s=.1, first_target_visible_s=.1, first_diagnostic_visible_s=.1,
                          departure_s=None, prop_index=None, subject=None, description="演员", nearest_point="座位",
                          xyz_m=[0., 0., .5], outcome="离开", outcome_s=.2, outcome_first_visible_s=None)
        self.events = [self.event]

    def build(self, kind="photo", **updates):
        self.event.update(kind=kind, ground_truth_category=category(kind), **updates)
        self.questions = sheet(self.events, [], self.sight, [], {}, self.director)

    def check(self):
        return routine_evidence(self.questions, self.events, self.sight, self.director, self.frames, self.layout)

    def test_joint_minimum_retains_raw_exposure_and_original_score(self):
        self.build()
        original = deepcopy(self.questions)
        self.sight["prop_pixels"][:, 1] = [25, 24, 23, 99]
        result = self.check()
        row = result["events"][0]
        self.assertEqual(row["joint"], dict(peak_pixels=25, peak_stamp_ns=99_999_999,
                                            frames=1, first_stamp_ns=99_999_999))
        self.assertEqual(row["exposures"], 3)
        self.assertEqual(row["first_joint"], dict(stamp_ns=99_999_999, physical_step_ns=100_000_000,
                                                  non_head_pixels=25, head_pixels=25, prop_pixels=25))
        self.assertEqual(row["prop_index"], 1)
        self.assertEqual(row["prop"]["peak_pixels"], 25)
        self.assertEqual(result["totals"]["joint_supported"], 1)
        self.assertEqual(original, self.questions)
        book = dict(original, routine_evidence=result)
        self.assertEqual(prompts(book), prompts())
        self.assertEqual(grade(book, {"q003": 1}), grade(original, {"q003": 1}))

    def test_separate_peaks_do_not_combine_and_head_is_not_counted_twice(self):
        self.build()
        self.sight["actor_pixels"][:, 0] = [50, 49, 81, 999]
        self.sight["head_pixels"][:, 0] = [25, 25, 12, 60]
        self.sight["prop_pixels"][:, 1] = [2, 64, 26, 1000]
        result = self.check()
        r = result["events"][0]
        self.assertEqual(r["body_and_head"]["frames"], 1)
        self.assertEqual(r["non_head"]["peak_pixels"], 69)
        self.assertEqual(r["prop"]["peak_pixels"], 64)
        self.assertEqual(r["joint"]["peak_pixels"], 24)
        self.assertIsNone(r["joint"]["first_stamp_ns"])
        self.assertIsNone(r["first_joint"])
        self.assertEqual(result["totals"]["insufficient"], 1)

    def test_missing_or_ambiguous_device_does_not_borrow_a_bystanders_phone(self):
        self.build()
        for owner in (1, 0):
            for p in self.director["props"]:
                p["owner"] = owner
            result = self.check()
            self.assertEqual(result["totals"]["missing_prop"], 1)
            self.assertEqual(result["totals"]["insufficient"], 0)
            self.assertIsNone(result["events"][0]["joint"])

    def test_lowered_head_above_curb_and_real_bottle_in_same_frame(self):
        self.director["props"][1]["kind"] = "bottle"
        self.frames["labels"][:, 0] = ["pick_self", "pick_self", "chat", "pick_self"]
        self.frames["bodies"][:, 0, 1, 2] = [1.3, 1.3, .8, .8]
        self.frames["bodies"][1, 0, 0, 1] = 1.5
        self.build("pick_self", prop_index=1, departure_s=.2)
        self.sight["prop_pixels"][:, 1] = [25, 200, 250, 300]
        row = self.check()["events"][0]
        self.assertEqual(row["exposures"], 1)
        self.assertEqual(row["prop"]["peak_pixels"], 25)
        self.event["prop_index"] = None
        self.assertIsNone(self.check()["events"][0]["joint"])
        self.event["prop_index"] = 0
        with self.assertRaisesRegex(ValueError, "物主"):
            self.check()

    def test_unknown_owner_and_departure_are_not_reinterpreted(self):
        self.director["props"][0]["kind"] = "bag"
        self.build("third_party_pickup", prop_index=0, subject=1, departure_s=.2)
        self.sight["prop_pixels"][:, 0] = [5, 40, 90, 120]
        row = self.check()["events"][0]
        self.assertEqual(row["label"], UNATTRIBUTED)
        self.assertEqual(row["prop"]["peak_pixels"], 5)
        self.assertEqual(row["joint"]["frames"], 0)
        self.build("third_party_pickup", departure_s=.1)
        self.assertEqual(self.check()["totals"]["events"], 0)

    def test_absent_exposure_and_transition_do_not_complete_photo(self):
        self.build()
        self.sight["stamp_ns"][1] = -1
        self.sight["prop_pixels"][0, 1] = 0
        self.frames["labels"][2, 0] = "chat"
        self.assertEqual(self.check()["events"][0]["joint"]["frames"], 0)
        self.event["end_exclusive"] = False
        self.assertEqual(self.check()["events"][0]["joint"]["first_stamp_ns"], 399_999_999)

    def test_misaligned_pose_exposure_or_question_rejected(self):
        self.build()
        self.frames["times"][1] += .005
        with self.assertRaisesRegex(ValueError, "逐帧"):
            self.check()
        self.frames["times"] = self.sight["times"]
        self.sight["stamp_ns"][0] += 1
        with self.assertRaisesRegex(ValueError, "原始诊断"):
            self.check()
        self.sight["stamp_ns"][0] -= 1
        self.sight["stamp_ns"] = self.sight["stamp_ns"].astype(float)
        with self.assertRaisesRegex(ValueError, "整数消息头"):
            self.check()
        self.questions["questions"][10]["evidence_refs"] = ["other"]
        with self.assertRaisesRegex(ValueError, "事件编号"):
            self.check()
