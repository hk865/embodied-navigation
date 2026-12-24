"""需要 OpenCV 的离线验收，用同一几何区分相机运动与材质慢移。"""

import unittest

import cv2
import numpy as np

from embodied_navigation.localization_mapping.midterm_map.visual_motion import VisualMotionProbe
from controlled_scene import iter_scene
from support import local_support


class ProbeTest(unittest.TestCase):
    """用可控相机运动与纹理位移检验视觉运动探针。"""
    def setUp(self):
        """准备各用例共用的几何、视角和纹理。"""
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(4)

    def test_static_translation_rotation_and_occlusion(self):
        """核对静态场景在平移、旋转和遮挡下的运动判断。"""
        for kind in ("static", "rotation", "occlusion"):
            with self.subTest(kind=kind):
                checked = raw = 0
                for i, f in enumerate(iter_scene(kind)):
                    if i == 0:
                        probe = VisualMotionProbe(f.camera)
                    value = probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)
                    self.assertFalse(value.motion.any())
                    checked += int(value.checked.sum())
                    raw += int(value.raw_motion.sum())
                self.assertGreater(checked, 8000)
                self.assertGreater(raw, 8000)

    def test_slow_and_unobservable(self):
        """区分可见的慢移与缺少观测支持的情况。"""
        for kind in ("slow", "blank"):
            with self.subTest(kind=kind):
                detected = 0
                for i, f in enumerate(iter_scene(kind)):
                    if i == 0:
                        probe = VisualMotionProbe(f.camera)
                    for a in (f.gray, f.T_cam_odom, f.points_odom):
                        a.setflags(write=False)
                    value = probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)
                    if i < 3 or kind == "blank":
                        self.assertFalse(value.checked.any())
                    self.assertFalse(np.any(value.motion & ~value.checked))
                    self.assertTrue(np.isnan(value.residual_px[~value.checked]).all())
                    detected += int(value.motion.sum())
                if kind == "slow":
                    self.assertGreater(detected, 9000)
                    self.assertAlmostEqual(float(np.nanmedian(value.residual_px)), 2.304, delta=0.15)
                else:
                    self.assertEqual(detected, 0)

    def test_gap_and_duplicate(self):
        """验证缺帧和重复帧的处理。"""
        frames = list(iter_scene("slow"))
        probe = VisualMotionProbe(frames[0].camera)
        for f in frames[:4] + frames[-1:]:
            value = probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)
        self.assertFalse(value.checked.any())
        with self.assertRaises(ValueError):
            probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)

    def test_local_support_does_not_propagate(self):
        """核对局部运动支持不会无条件传播。"""
        xyz = np.array([[0, 0, 3.0], [0.01, 0, 3], [0.19, 0, 3], [0.205, 0, 3], [0, 0, 5]])
        seeds = np.array([True, True, False, False, False])
        near = local_support(xyz, seeds, 0.20, 2)
        np.testing.assert_array_equal(near, [False, False, True, False, False])
        self.assertFalse(local_support(xyz, seeds, 0.20, 3).any())

    def test_sparse_queries_warm_history_without_flow(self):
        """空候选帧只缓存完整深度。后续查询必须和全量跟踪同一点得到相同结果。"""
        from unittest.mock import patch

        for i, f in enumerate(iter_scene("slow")):
            if i == 0:
                full = VisualMotionProbe(f.camera)
                sparse = VisualMotionProbe(f.camera)
            args = f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom
            expected = full.observe(*args)
            query = np.zeros(len(f.moving), bool)
            if i < 3:
                with patch.object(sparse, "_track", side_effect=AssertionError):
                    obs = sparse.observe(*args, query_mask=query)
                self.assertFalse(obs.checked.any())
                continue
            query[::7] = True
            obs = sparse.observe(*args, query_mask=query)
            np.testing.assert_array_equal(obs.motion, expected.motion & query)
            np.testing.assert_array_equal(obs.checked, expected.checked & query)
            self.assertTrue(obs.checked.any())
            self.assertTrue(np.isnan(obs.residual_px[~query]).all())

    def test_fragment_unknown_and_identity(self):
        """缺帧或无纹理不提供运动票，其他轨迹的历史点不能替代同号主体。"""
        from scipy.spatial import cKDTree

        from fragment_motion import query_motion

        f = next(iter_scene("blank"))
        xyz = np.array([[0.0, 0.0, 3.0]])
        view = dict(pose=np.eye(4), image=np.zeros_like(f.gray), depth=np.full(f.gray.shape, 3.0))
        now = dict(**view, stamp=300_000_000)
        history = [dict(**view, stamp=t, subjects={2: cKDTree(xyz)}) for t in (0, 200_000_000)]
        for previous, tid, hit in ((history, 2, True), (history, 1, False), (history[1:], 2, False)):
            result = query_motion(now, previous, xyz, np.array([0]), np.zeros(3), tid, f.camera)
            self.assertFalse(any(a.any() for a in result[:4]))
            self.assertEqual(bool(result[-1][0]), hit)
