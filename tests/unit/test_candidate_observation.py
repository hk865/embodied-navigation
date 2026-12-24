"""验证曝光配对、遮挡、关联前的查询点序和轨迹更新顺序。"""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.localization_mapping.midterm_map import (
    RawRayFrame, candidate_observation, observe_candidate_frame,
)
from embodied_navigation.localization_mapping.midterm_map.visual_motion import MotionEvidence, VisualMotionProbe


class CandidateObservationTest(unittest.TestCase):
    def setUp(self):
        """建立候选提取与时序证据测试的共用数据。"""
        points = np.array([[0., 0., 1.], [0., 0., 2.], [.1, 0., 1.], [.2, 0., 1.]])
        self.frame = RawRayFrame(
            3, 120, "map", np.eye(4), np.eye(4), points, np.zeros_like(points),
            point_time_offsets_ns=np.arange(-4, 0), image_stamp_ns=110,
            exposure_stamp_ns=120, ray_source="deskewed",
        )
        self.args = dict(gray=np.zeros((40, 40), np.uint8), image_stamp_ns=110,
                         T_cam_odom=np.eye(4), valid=np.ones(4, dtype=bool))
        self.probe = VisualMotionProbe(PinholeCamera(50., 50., 20., 20.))
        self.engine = Mock()
        self.engine.process_frame_with_evidence.return_value = (None, SimpleNamespace(points_submap=points))
        self.tracker = Mock()

    def run_frame(self, frame):
        """把一帧实测点按既定顺序交给候选提取流程。"""
        return observe_candidate_frame(frame, self.engine, self.tracker, self.probe, **self.args)

    def test_unassigned_continuation_can_be_checked_before_update(self):
        # 第一个点不属于候选，但遮挡后方的常规候选。末点是未分到轨迹号的续跟候选。
        early = SimpleNamespace(point_indices=[1, 2])
        extra = SimpleNamespace(point_indices=[3])

        def flow(stamp, gray, pose, xyz, *, query_mask):
            self.tracker.update.assert_not_called()
            self.assertEqual(stamp, 120)
            np.testing.assert_array_equal(query_mask, [False, True, True])
            return MotionEvidence(query_mask, query_mask, query_mask, np.array([np.nan, 1., 2.]))

        self.tracker.update.return_value = SimpleNamespace(candidate_track_ids=np.full(4, -1))
        with patch.object(candidate_observation, "prepare_shadow_candidates", return_value=([early], [extra])), \
                patch.object(self.probe, "observe", side_effect=flow):
            result = self.run_frame(self.frame)
        self.engine.process_frame_with_evidence.assert_called_once_with(self.frame)
        self.tracker.update.assert_called_once()
        self.assertEqual(self.tracker.update.call_args.args, ([early, extra], 120, 4))
        np.testing.assert_array_equal(result.early, [False, True, True, False])
        np.testing.assert_array_equal(result.continuation, [False, False, False, True])
        np.testing.assert_array_equal(result.visible, [True, False, True, True])
        np.testing.assert_array_equal(result.visual.checked, [False, False, True, True])
        np.testing.assert_array_equal(result.visual.residual_px, [np.nan, np.nan, 1., 2.])
        self.assertFalse(result.visual.checked.flags.writeable)

    def test_invalid_pair_does_not_advance_lidar(self):
        for frame in (replace(self.frame, image_stamp_ns=120), replace(self.frame, ray_source="sensor"),
                      replace(self.frame, exposure_stamp_ns=None), replace(self.frame, ray_source="snapshot_centroids")):
            with self.assertRaises(ValueError):
                self.run_frame(frame)
        self.args["valid"] = np.ones(3, bool)
        with self.assertRaises(ValueError):
            self.run_frame(self.frame)
        self.engine.process_frame_with_evidence.assert_not_called()
        self.tracker.update.assert_not_called()
