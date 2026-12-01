"""Causal delivery, absence semantics, and ranking objective contract."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.scene_delta import (
    InstanceRerankerHead,
    RerankCandidateFeatures,
    SceneDeltaGapError,
    SceneDeltaStream,
    evaluate_same_room_instance_rerank,
)


def emit(stream, time_ns, **changes):
    fields = dict(delta_kind="target_candidate", reason="retrieval_hit", entity_id="cup",
                  label="cup", observation_id="view", pose_revision=1, timestamp_ns=time_ns,
                  learned_ns=time_ns, confidence=0.5)
    fields.update(changes)
    return stream.emit(**fields)


class SceneDeltaDeliveryTests(unittest.TestCase):
    def test_strict_and_low_latency_independent_delivery(self):
        stream = SceneDeltaStream()
        late = emit(stream, 90)
        early = emit(stream, 10)
        fast = stream.subscribe()
        strict = stream.subscribe(strict_contiguous=True)
        self.assertEqual(fast.poll(as_of_ns=50), [early])
        self.assertEqual(fast.poll(as_of_ns=50), [])
        self.assertEqual(strict.poll(as_of_ns=50), [])
        self.assertEqual(fast.cursor, 0)
        self.assertEqual(strict.poll(as_of_ns=100), [late, early])
        self.assertEqual(fast.poll(as_of_ns=100), [late])
        self.assertEqual(fast.cursor, strict.cursor)

    def test_retention_gap_reports_required_resync(self):
        stream = SceneDeltaStream(max_events=2)
        sub = stream.subscribe()
        emit(stream, 100)
        early = emit(stream, 10)
        self.assertEqual(sub.poll(as_of_ns=10), [early])
        third = emit(stream, 11)
        with self.assertRaises(SceneDeltaGapError) as failure:
            sub.poll(as_of_ns=100)
        self.assertEqual(failure.exception.missing_seq, 1)
        self.assertEqual(failure.exception.first_retained_seq, 2)
        self.assertEqual(sub.cursor, 0)
        with self.assertRaises(SceneDeltaGapError):
            stream.poll_since()
        replay = stream.subscribe(since_seq=failure.exception.resync_cursor)
        self.assertEqual(replay.poll(as_of_ns=100), [early, third])

    def test_strict_skips_nonmatching_and_expired_future_revision(self):
        stream = SceneDeltaStream()
        place = emit(stream, 100, delta_kind="place_discovered", reason="new_region")
        emit(stream, 5, valid_until_ns=10, required_revision=3)
        hit = emit(stream, 10, required_revision=2)
        sub = stream.subscribe(delta_kinds=["target_candidate"], strict_contiguous=True)
        self.assertEqual(sub.poll(as_of_ns=20, pose_revision=1), [])
        self.assertEqual(sub.cursor, 2)
        self.assertEqual(sub.poll(as_of_ns=20, pose_revision=2), [hit])
        self.assertEqual(stream.poll_since(pose_revision=1), [place])
        self.assertEqual(hit.to_dict()["required_revision"], 2)
        self.assertEqual(hit.pose_revision, 1)
        self.assertFalse(replace(hit, pose_revision=4).is_valid_at(as_of_ns=20, pose_revision=3))

    def test_stale_reason_and_absence_evidence_at_constructor(self):
        stream = SceneDeltaStream()
        valid = emit(stream, 10)
        for reason in ("not_visible", "retrieval_hit", "observed_empty_at_old_pose"):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                replace(valid, delta_kind="target_stale", reason=reason)
        stale = emit(stream, 11, delta_kind="target_stale", reason="observed_empty_at_old_pose",
                     in_fov=True, occluded=False, within_range=True)
        for change in [dict(in_fov=False), dict(occluded=True), dict(within_range=False),
                       dict(occluded=None)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(stale, **change)
        self.assertIs(stale.to_dict()["occluded"], False)


class RerankerObjectiveTests(unittest.TestCase):
    def test_final_objective_at_extreme_negative_margin(self):
        head = InstanceRerankerHead(weights=[-1000.] + [0.] * 6)
        candidates = [RerankCandidateFeatures("a", 1.), RerankCandidateFeatures("b")]
        fit = head.fit_pairwise_logistic([(candidates, 0)], lr=0.5, l2_reg=0.01, epochs=1)
        self.assertAlmostEqual(head.weights[0], -994.5)
        expected_penalty = .005 * head.weights[0] ** 2
        self.assertAlmostEqual(fit["regularization"], expected_penalty)
        self.assertAlmostEqual(fit["loss"], -head.weights[0] + expected_penalty)

    def test_zero_signal_and_no_pairs_preserve_weights(self):
        head = InstanceRerankerHead()
        initial = head.weights.copy()
        a, b = RerankCandidateFeatures("a"), RerankCandidateFeatures("b")
        empty = head.fit_pairwise_logistic([([], 2), ([a], 0)])
        fit = head.fit_pairwise_logistic([([a, b], 1)])
        self.assertEqual(empty["status"], "no_pairs")
        self.assertEqual(fit["status"], "no_ranking_signal")
        self.assertEqual(fit["effective_groups"], 0)
        self.assertEqual(fit["zero_diff_ratio"], 1.)
        np.testing.assert_array_equal(head.weights, initial)

    def test_pairwise_constant_columns_preserve_prior_weight(self):
        head = InstanceRerankerHead()
        previous = head.weights.copy()
        rows = [RerankCandidateFeatures("match", 1.0, label_match=0.5),
                RerankCandidateFeatures("other", 0.0, label_match=0.5)]
        result = head.fit_pairwise_logistic([(rows, 0)], l2_reg=0.1)
        self.assertIn("label_match", result["constant_features"])
        self.assertNotIn("appearance_cosine", result["constant_features"])
        np.testing.assert_array_equal(head.weights[1:], previous[1:])

    def test_query_equal_weight_and_nonfinite_input(self):
        a, b = RerankCandidateFeatures("a", 1.), RerankCandidateFeatures("b")
        heads = [InstanceRerankerHead(), InstanceRerankerHead()]
        for head, negatives in zip(heads, [[b], [b] * 10]):
            head.fit_pairwise_logistic([([a] + negatives, 0), ([a, b], 1)])
        np.testing.assert_allclose(heads[0].weights, heads[1].weights)
        with self.assertRaises(ValueError):
            InstanceRerankerHead(bias=np.nan)
        with self.assertRaises(ValueError):
            heads[0].fit_pairwise_logistic([([replace(a, label_match=np.inf), b], 0)])
        with self.assertRaises(ValueError):
            heads[0].fit_pairwise_logistic([([a, b], 0)], lr=np.nan)

    def test_schema_precision_and_eval_denominator_tiebreak(self):
        head = InstanceRerankerHead(weights=[1.e-8] + [0.] * 6, bias=1.e-9)
        cases = [RerankCandidateFeatures("z", 1.), RerankCandidateFeatures("a")]
        with tempfile.TemporaryDirectory() as folder:
            path = head.save_weights(Path(folder) / "model.json")
            loaded = head.load_weights(path)
            np.testing.assert_array_equal(head.score_features(cases), loaded.score_features(cases))
            self.assertEqual(head.rerank(cases), loaded.rerank(cases))
            model = json.loads(path.read_text())
            for key, value in [("schema", "unknown"), ("feature_names", model["feature_names"][::-1]),
                               ("preprocessing", "wrong")]:
                path.write_text(json.dumps(dict(model, **{key: value})))
                with self.assertRaises(ValueError):
                    head.load_weights(path)
        tie = [RerankCandidateFeatures("z"), RerankCandidateFeatures("a")]
        metrics = evaluate_same_room_instance_rerank([(tie, 1), ([], 0), (tie, 2)], head)
        self.assertEqual(metrics["total"], 1)
        self.assertEqual(metrics["invalid_cases"], 2)
        self.assertEqual(metrics["baseline_top1"], 1.)
        self.assertEqual(metrics["rerank_top1"], 1.)
