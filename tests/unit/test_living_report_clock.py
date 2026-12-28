"""原始消息戳与物理首见需对齐，严禁靠全局宽限抢报。"""

import unittest

from embodied_navigation.simulation.street.living.qa import alarms


def incident():
    return dict(event_id="fall", ground_truth_category="critical_medical", physical_onset_s=16.2,
                first_target_visible_s=16.4, target_source_stamp_ns=16_399_999_999,
                first_unoccluded_visible_s=16.4, visible_source_stamp_ns=16_399_999_999,
                end_s=21., end_exclusive=True)


def report(t):
    return dict(category="critical_medical", sim_time_s=t)


class ExposureClock(unittest.TestCase):
    def test_original_timestamp_is_exact_zero_latency(self):
        raw = 16_399_999_999/1e9
        event = incident()
        check = alarms([event], [report(raw)], 30.)
        self.assertEqual(check["true_positive"], 1)
        self.assertEqual(check["false_negative"], 0)
        self.assertEqual(check["matched"][0]["submitted_sim_time_s"], raw)
        self.assertEqual(check["matched"][0]["from_visibility_s"], 0.)
        self.assertEqual(event["first_reported_s"], 16.4)

    def test_physical_and_source_duplicate_cannot_claim_two_incidents(self):
        rows = [incident(), dict(incident(), event_id="other")]
        check = alarms(rows, [report(16.4), report(16.399999999)], 30.)
        self.assertEqual(check["true_positive"], 1)
        self.assertEqual(check["false_alarm_reasons"], {"duplicate": 1})
        self.assertEqual(check["missed_ids"], ["other"])

    def test_only_bound_exposures_are_canonical(self):
        for evt, early in ((incident(), 16.399999998),
                           (dict(incident(), target_source_stamp_ns=None, visible_source_stamp_ns=None), 16.399999999),
                           (dict(incident(), target_source_stamp_ns=None, visible_source_stamp_ns=16_399_999_998),
                            16.399999998)):
            with self.subTest(early=early):
                result = alarms([evt], [report(early)], 30.)
                self.assertEqual(result["true_positive"], 0)
                self.assertEqual(result["false_negative"], 1)
                self.assertEqual(result["false_positive"], 1)

    def test_target_only_is_still_a_false_alarm(self):
        evt = dict(incident(), first_unoccluded_visible_s=16.5, visible_source_stamp_ns=16_500_000_000)
        result = alarms([evt], [report(16.399999999)], 30.)
        self.assertEqual(result["false_negative"], 1)
        self.assertEqual(result["false_alarm_reasons"], {"target_only": 1})
        self.assertEqual(result["false_alarms"][0]["target_only_candidates"][0]["from_target_visibility_s"], 0.)
