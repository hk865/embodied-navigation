"""用同一段多目标相机序列比较整帧与按实例查询，保留逐点和遮挡口径。"""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.localization_mapping.midterm_map import (
    RawRayFrame, ShadowClusterCandidate, ShadowMidtermTracker, candidate_observation,
    instance_flow_mask, observe_candidate_frame,
)
from embodied_navigation.localization_mapping.midterm_map.visual_motion import VisualMotionProbe


def _groups(evidence, tracker):
    clusters = []
    for indices in np.split(np.arange(48), 2):
        points = evidence.points_submap[indices]
        clusters.append(ShadowClusterCandidate(points, points.mean(0), np.ptp(points, axis=0),
                                              indices, np.ones(24, bool), 24, 24, 24, 1.))
    return clusters, []


def _scene(step):
    # 两片纹理以相反方向运动，中央分界保持在两个物体的图块窗口之外。
    texture = np.random.default_rng(17).integers(0, 256, (128, 192), dtype=np.uint8)
    image = np.column_stack([np.roll(texture[:, :96], step, axis=1),
                             np.roll(texture[:, 96:], -step, axis=1)])
    x, y = np.meshgrid(np.arange(6) * 3, np.arange(4) * 3)
    pixels = np.column_stack([np.r_[x.ravel() + 38 + step, x.ravel() + 132 - step],
                              np.tile(y.ravel() + 55, 2)])
    xyz = np.column_stack([(pixels - [96, 64]) / 50., np.full(48, 2.)])
    # 第一个实例的第一个回波被不属任何候选的近点挡住。
    return image, np.vstack([xyz, xyz[0] / 2.])


def _run(request):
    engine = Mock()
    tracker = ShadowMidtermTracker()
    probe = VisualMotionProbe(PinholeCamera(100., 100., 96., 64.))
    with patch.object(candidate_observation, "prepare_shadow_candidates", side_effect=_groups):
        for step in range(4):
            gray, xyz = _scene(step)
            stamp = (step + 1) * 100_000_000
            frame = RawRayFrame(step, stamp, "walk", np.eye(4), np.eye(4), xyz, np.zeros_like(xyz),
                                np.arange(-49, 0), image_stamp_ns=stamp, exposure_stamp_ns=stamp,
                                ray_source="deskewed")
            engine.process_frame_with_evidence.return_value = (None, SimpleNamespace(points_submap=xyz))
            result = observe_candidate_frame(
                frame, engine, tracker, probe, image_stamp_ns=stamp, gray=gray, T_cam_odom=np.eye(4),
                valid=np.ones(len(xyz), bool), track_ids=request if step == 3 else (),
            )
    return engine.process_frame_with_evidence.call_count, result


class InstanceFlowTests(unittest.TestCase):
    """先按完整观测建立深度，再给实例分配光流预算。"""

    def test_real_flow_and_tracking_with_occlusion(self):
        """空请求帧仍提供历史。仅查询第二个实例时不能混入另一个实例或近障。"""
        count, full = _run(None)
        self.assertEqual(count, 4)
        ids = full.tracking.candidate_track_ids
        self.assertEqual(set(ids), {-1, 1, 2})
        self.assertFalse(full.visible[0])
        self.assertTrue(full.visible[-1])
        self.assertFalse(full.visual.checked[0])
        self.assertFalse(full.visual.checked[-1])
        self.assertTrue(full.visual.motion[ids == 1].any())
        self.assertTrue(full.visual.motion[ids == 2].any())
        for request in ({2}, {1, 2}, set(), {999}):
            with self.subTest(request=request):
                calls, cropped = _run(request)
                self.assertEqual(calls, 4)
                selected = np.isin(ids, tuple(request))
                np.testing.assert_array_equal(cropped.visible, full.visible)
                np.testing.assert_array_equal(cropped.tracking.candidate_track_ids, ids)
                np.testing.assert_array_equal(cropped.tracking.confirmed_delete_mask,
                                              full.tracking.confirmed_delete_mask)
                np.testing.assert_array_equal(cropped.visual.checked, full.visual.checked & selected)
                np.testing.assert_array_equal(cropped.visual.motion, full.visual.motion & selected)
                self.assertTrue(np.isnan(cropped.visual.residual_px[~selected]).all())

    def test_non_positive_ids_and_wrong_row_order(self):
        """无主点、零值占位和不可见点均不能通过实例筛选。"""
        seen = np.array([True, True, False, True])
        ids = np.array([-1, 0, 2, 3], np.int32)
        mask = instance_flow_mask(ids, seen, [-1, 0, 2, 3, 3])
        np.testing.assert_array_equal(mask, [False, False, False, True])
        self.assertFalse(mask.flags.writeable)
        with self.assertRaises(ValueError):
            instance_flow_mask(ids[:-1], seen, [2])
        with self.assertRaises(ValueError):
            instance_flow_mask(ids.astype(float), seen, [3])
