"""合成墙面、历史保护和两轨交会的回归对照。"""

from pathlib import Path
import sys
import unittest


_EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments" / "slam-multiview-visual-surfaces"
sys.path.insert(0, str(_EXPERIMENT))
try:
    from fragment_controls import crossing_case, run_controls, wall_case
finally:
    sys.path.pop(0)


class FragmentControlsTest(unittest.TestCase):
    def test_cold_wall_upstream_merge_is_not_a_new_claim(self):
        for cm in (5, 10, 15):
            extracted = wall_case(cm, "cold")
            split = wall_case(cm, "cold", split=True)
            self.assertEqual(extracted["wall_in_primary"], 30)
            self.assertEqual(split["wall_in_primary"], 0)
            for arm in ("broad", "conservative", "competitive"):
                self.assertEqual(extracted[arm]["wall_fp"], 0)
                self.assertEqual(split[arm]["wall_fp"], 30)

    def test_recent_wall_and_long_static_protection(self):
        for cm in (5, 10, 15):
            short = wall_case(cm, "recent")
            long = wall_case(cm, "long_static")
            self.assertEqual(short["wall_in_continuation"], 30)
            self.assertEqual(long["wall_in_continuation"], 0)
            self.assertEqual(long["broad"]["wall_fp"], 30)
            for arm in ("conservative", "competitive"):
                self.assertEqual(short[arm]["wall_fp"], 30)
                self.assertEqual(long[arm]["wall_fp"], 0)
                self.assertEqual(long[arm]["ordinary"], 6)
                self.assertEqual(long[arm]["locked"], 0)
                self.assertEqual(long[arm]["support"], 0)
                self.assertEqual(long[arm]["rejected"], 12)

    def test_far_wall_requires_continuation_for_broad_claims(self):
        for history in ("cold", "recent", "long_static"):
            row = wall_case(25, history)
            self.assertEqual(row["wall_in_primary"], 0)
            self.assertEqual(row["broad"]["wall_fp"], 0 if history == "long_static" else 30)
            self.assertEqual(row["competitive"]["wall_fp"], 0)
            self.assertEqual(row["conservative"]["wall_fp"], 0)

    def test_two_tracks_and_reversed_predictions(self):
        record = run_controls()
        self.assertEqual(record["reverse_checks"], 15)
        frames = record["crossings"]["same_side"]["frames"]
        for row in frames.values():
            self.assertEqual(row["dual_votes"], 12)
            self.assertEqual(row["conservative"]["recovered"], 0)
            self.assertEqual(row["competitive"]["correct_id"], 12)
            self.assertIsNone(row["broad"]["wrong_id"])

    def test_ties_rejected_and_crossed_fragments_can_swap_identity(self):
        for cm in (0, 1.5):
            row = crossing_case(cm, 0)
            self.assertEqual(row["competitive"]["rejected"], 12)
            self.assertEqual(row["owners"], [-1] * 12)
        at_crossing = crossing_case(5.5, 0)
        self.assertEqual(at_crossing["competitive"]["wrong_id"], 12)
        self.assertEqual(at_crossing["owners"], [23] * 6 + [17] * 6)
        for frame in (-1, 1):
            self.assertEqual(crossing_case(5.5, frame)["competitive"]["correct_id"], 12)

    def test_missing_match_does_not_count_as_a_finite_alternative(self):
        row = crossing_case(0, 0, missing=True)
        self.assertEqual(row["dual_votes"], 12)
        self.assertEqual(row["finite_runner_up"], 0)
        self.assertEqual(row["competitive"]["wrong_id"], 6)
        self.assertEqual(row["competitive"]["correct_id"], 6)
        after = crossing_case(0, 1, missing=True)
        self.assertEqual(after["prediction_ids"], [17])
        self.assertEqual(after["competitive"]["correct_id"], 6)
        self.assertEqual(after["competitive"]["rejected"], 6)
