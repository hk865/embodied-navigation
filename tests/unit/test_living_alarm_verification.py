"""私有报警账本同时复核原始报警、首见时刻、计数、延迟和逐条事件。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from embodied_navigation.simulation.street.living.qa import alarms
from embodied_navigation.simulation.street.living.verification import verify_alarms


class AlarmRecords(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.score = Path(temp.name).resolve()
        self.row = dict(event_id="event", ground_truth_category="critical_medical", physical_onset_s=.6,
                        first_target_visible_s=.7, first_unoccluded_visible_s=1., end_s=2.,
                        visible_source_stamp_ns=999_999_999, first_reported_s=None)
        self.raw = [dict(category="critical_medical", sim_time_s=.999999999),
                    dict(category="critical_medical", sim_time_s=1.)]

    def save(self):
        (self.score / "events.jsonl").write_text(json.dumps(self.row) + "\n", encoding="utf-8")

    def prepare(self, reports):
        result = alarms([self.row], reports, 3.)
        self.save()
        return dict(visible_emergencies=1, reports=result)

    def test_original_header_matches_once_and_correct_latency_is_verified(self):
        card = self.prepare(self.raw)
        score = verify_alarms(self.score, self.raw, card, 3.)
        self.assertEqual(score["true_positive"], 1)
        self.assertEqual(score["false_positive"], 1)
        latency = score["latency_s"]
        self.assertEqual(latency["from_physics_s"]["median"], .4)
        self.assertEqual(latency["from_diagnostic_visibility_s"]["median"], 0.)
        self.assertEqual(self.row["first_reported_s"], 1.)
        self.row["first_reported_s"] = .999999999
        self.save()
        with self.assertRaisesRegex(ValueError, "首报"):
            verify_alarms(self.score, self.raw, card, 3.)

    def test_changed_counts_and_latency_rejected_even_with_right_total(self):
        card = self.prepare(self.raw)
        card["visible_emergencies"] = 2
        with self.assertRaises(ValueError):
            verify_alarms(self.score, self.raw, card, 3.)
        card["visible_emergencies"] = 1
        card["reports"]["latency_s"]["from_physics_s"]["p95"] = .3
        with self.assertRaises(ValueError):
            verify_alarms(self.score, self.raw, card, 3.)

    def test_omitted_claim_and_explicit_empty_log_differ(self):
        card = self.prepare(None)
        self.assertIsNone(verify_alarms(self.score, None, card, 3.))
        with self.assertRaises(ValueError):
            verify_alarms(self.score, [], card, 3.)
        self.row["first_reported_s"] = 1.
        self.save()
        with self.assertRaises(ValueError):
            verify_alarms(self.score, None, card, 3.)
        card = self.prepare([])
        score = verify_alarms(self.score, [], card, 3.)
        self.assertEqual(score["false_negative"], 1)
        self.assertIsNone(score["latency_s"]["from_physics_s"]["median"])
