"""检查同帧球面证据的覆盖、时序、隔离和新旧候选提取契约。"""

import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map import spherical_occupancy
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowMidtermTracker,
    ShadowTrackConfig,
    extract_continuation_candidates,
    extract_shadow_candidates,
    prepare_shadow_candidates,
)


class SphericalCandidateEvidenceTest(unittest.TestCase):
    """用同一组投影方向先观测远墙，再使近处物体出现。"""

    def setUp(self):
        """准备候选证据接口的测试数据。"""
        y, z = np.meshgrid(np.arange(9) * 0.006, np.arange(-6, 7) * 0.021)
        self.rays = np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))

    def engine(self, diagnostics=False):
        """按指定诊断设置创建同一套占据引擎。"""
        store = MidtermSpatialMap(0.5)
        store.register_submap("s0")
        cfg = SphericalOccupancyConfig(
            profile=sensor_profile_preset("os1_32"), record_diagnostics=diagnostics,
        )
        return SphericalOccupancyEngine(store, cfg)

    def frame(self, i, distance=12.0):
        """构造给定时间索引和量程的测试帧。"""
        pose = np.eye(4)
        pose[0, 3] = 0.25
        points = self.rays * distance if distance is not None else np.empty((0, 3))
        return RawRayFrame(i, i * 300_000_000, "s0", pose, np.eye(4), points, np.zeros(3))

    def test_plain_processing_keeps_evidence_optional(self):
        engine = self.engine()
        with patch.object(spherical_occupancy, "SphericalCandidateEvidence") as build:
            engine.process_frame(self.frame(0))
        build.assert_not_called()
        self.assertIsNone(engine.last_forward_diag)

    def test_weak_candidates_without_diagnostics_or_strong_seeds(self):
        engine = self.engine()
        for i in (0, 1):
            _, cold = engine.process_frame_with_evidence(self.frame(i))
            self.assertEqual(cold.history_len, i)
            self.assertTrue(cold.unknown_mask.all())
            self.assertFalse(cold.valid_votes.any())
            self.assertEqual(extract_shadow_candidates(cold.points_submap, cold), [])

        frame = self.frame(2, 5.0)
        decision, evidence = engine.process_frame_with_evidence(frame)
        self.assertEqual((evidence.frame_id, evidence.stamp_ns, evidence.submap_id), (2, 600_000_000, "s0"))
        self.assertEqual(evidence.history_len, 2)
        np.testing.assert_allclose(evidence.points_submap, frame.points_lidar + [0.25, 0, 0])
        self.assertIsNone(engine.last_forward_diag)
        self.assertFalse(evidence.seed_mask.any())
        self.assertFalse(decision.dynamic_mask.any())
        candidates = extract_shadow_candidates(evidence.points_submap, evidence)
        self.assertGreater(len(candidates), 0)
        for cand in candidates:
            self.assertGreaterEqual(cand.weak_free_count, 6)
            self.assertFalse(evidence.true_ground[cand.point_indices].any())
            np.testing.assert_array_equal(cand.points, evidence.points_submap[cand.point_indices])
            self.assertTrue((evidence.free_votes[cand.point_indices] == 2).all())

    def test_diagnostics_do_not_change_evidence_or_segmentation(self):
        plain, observed, recorded = self.engine(), self.engine(), self.engine(True)
        for i, distance in enumerate((12, 12, 12, 5)):
            frame = self.frame(i, distance)
            ref = plain.process_frame(frame)
            result, ev = observed.process_frame_with_evidence(frame)
            logged, other = recorded.process_frame_with_evidence(frame)
            np.testing.assert_array_equal(ref.dynamic_mask, result.dynamic_mask)
            np.testing.assert_array_equal(ref.dynamic_mask, logged.dynamic_mask)
            for key, value in vars(ev).items():
                np.testing.assert_array_equal(value, getattr(other, key))
                if isinstance(value, np.ndarray):
                    self.assertFalse(value.flags.writeable)
            if i == 2:
                # 回放起点为零，第一帧的真实命中不可当成缺测。
                self.assertTrue(ev.barrier_mask.any())
                np.testing.assert_allclose(ev.oldest_hit_age_s[ev.barrier_mask], 0.6)

        self.assertTrue(ev.seed_mask.any())
        self.assertIsNone(observed.last_forward_diag)
        diag = recorded.last_forward_diag
        self.assertFalse(diag["seed_mask"].flags.writeable)
        self.assertFalse(diag["cluster_id"].flags.writeable)
        for mode in ("2a", "2b"):
            known = extract_shadow_candidates(ev.points_submap, diag, mode=mode)
            formal = extract_shadow_candidates(ev.points_submap, ev, mode=mode)
            self.assertGreater(len(formal), 0)
            self.assertEqual(len(formal), len(known))
            for a, b in zip(formal, known):
                np.testing.assert_array_equal(a.point_indices, b.point_indices)
        result.support_mask[:] = False
        self.assertTrue(ev.support_mask.any())
        recorded.config.record_diagnostics = False
        recorded.process_frame(self.frame(4))
        self.assertIsNone(recorded.last_forward_diag)

    def test_empty_or_invalid_scan_cannot_reuse_prior_candidates(self):
        engine = self.engine(True)
        for i in range(3):
            engine.process_frame(self.frame(i))
        _, prior = engine.process_frame_with_evidence(self.frame(3, 5.0))
        self.assertTrue(prior.seed_mask.any())
        for i, distance in enumerate((None, 0.0), 4):
            result, ev = engine.process_frame_with_evidence(self.frame(i, distance))
            self.assertEqual(ev.frame_id, i)
            self.assertEqual(ev.points_submap.shape, (len(result.dynamic_mask), 3))
            self.assertFalse(ev.in_range.any())
            self.assertFalse(ev.free_votes.any())
            self.assertFalse(ev.seed_mask.any())
            self.assertEqual(extract_shadow_candidates(ev.points_submap, ev), [])
            self.assertNotIn("cluster_id", engine.last_forward_diag)
        self.assertTrue(prior.seed_mask.any())

    def test_preparation_predicts_once_and_keeps_current_clusters_separate(self):
        engine = self.engine()
        for i in (0, 1):
            engine.process_frame(self.frame(i))
        _, warm = engine.process_frame_with_evidence(self.frame(2, 5.0))
        _, cold = self.engine().process_frame_with_evidence(self.frame(0, 5.0))
        predictions = [(1, np.array([5.25, 0.1, 0.0]), np.zeros(3), np.ones(3))]
        tracker = ShadowMidtermTracker(ShadowTrackConfig(enable_moving_continuation=True))
        for evidence in (cold, warm):
            with patch.object(tracker, "moving_predictions", return_value=predictions) as predict:
                regular, continuation = prepare_shadow_candidates(evidence, tracker, mode="2b")
            predict.assert_called_once_with(evidence.stamp_ns)
            self.assertEqual(tracker.active_count, 0)
            if evidence is cold:
                self.assertFalse(regular)
                self.assertTrue(continuation)
                self.assertTrue(all(c.continuation_only for c in continuation))
            else:
                self.assertTrue(regular)
                self.assertTrue(all(not c.continuation_only for c in regular))
                used = {i for c in regular for i in c.point_indices}
                self.assertTrue(used.isdisjoint(i for c in continuation for i in c.point_indices))
        tracker = ShadowMidtermTracker()
        with patch.object(tracker, "moving_predictions") as predict:
            regular, continuation = prepare_shadow_candidates(warm, tracker)
        predict.assert_not_called()
        self.assertTrue(regular)
        self.assertEqual(continuation, [])

    def test_continuation_excludes_ground_and_near_blind_zone(self):
        predicted = [(1, np.array([5.25, 0.1, 0.0]), np.zeros(3), np.ones(3))]
        _, ev = self.engine().process_frame_with_evidence(self.frame(0, 5.0))
        self.assertTrue(ev.true_ground.any())
        continuation = extract_continuation_candidates(ev.points_submap, ev, predicted, [])
        self.assertGreater(len(continuation), 0)
        for cand in continuation:
            self.assertTrue(cand.continuation_only)
            self.assertFalse(ev.true_ground[cand.point_indices].any())
        _, close = self.engine().process_frame_with_evidence(self.frame(0, 0.2))
        self.assertTrue(close.cur_valid.any())
        self.assertFalse(close.in_range.any())
        predicted = [(1, np.zeros(3), np.zeros(3), np.ones(3))]
        self.assertEqual(extract_continuation_candidates(close.points_submap, close, predicted, []), [])
