"""需要 OpenCV 的离线验收，用同一几何区分相机运动与材质慢移。"""

import unittest

import cv2
import numpy as np

from embodied_navigation.localization_mapping.midterm_map.visual_motion import VisualMotionProbe
from controlled_scene import iter_scene
from support import local_support


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        cv2.setNumThreads(4)

    def test_static_translation_rotation_and_occlusion(self):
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
        frames = list(iter_scene("slow"))
        probe = VisualMotionProbe(frames[0].camera)
        for f in frames[:4] + frames[-1:]:
            value = probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)
        self.assertFalse(value.checked.any())
        with self.assertRaises(ValueError):
            probe.observe(f.stamp_ns, f.gray, f.T_cam_odom, f.points_odom)

    def test_local_support_does_not_propagate(self):
        xyz = np.array([[0, 0, 3.0], [0.01, 0, 3], [0.19, 0, 3], [0.205, 0, 3], [0, 0, 5]])
        seeds = np.array([True, True, False, False, False])
        near = local_support(xyz, seeds, 0.20, 2)
        np.testing.assert_array_equal(near, [False, False, True, False, False])
        self.assertFalse(local_support(xyz, seeds, 0.20, 3).any())
