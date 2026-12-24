"""依赖 OpenCV 的 RGB-D 两帧运动集成测试。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from estimate_visual_velocity import CAM, R_BC, T_BC, estimate_motion, select_pixels


class VisualGeometryIntegration(unittest.TestCase):
    """以相机投影构造独立的含离群点运动序列。"""

    def test_ransac_motion(self):
        """在转动杆臂与四分之一错配下恢复后一帧的平移速度。"""
        rng = np.random.default_rng(42)
        xyz = rng.uniform([-1, -0.8, 3], [1, 0.8, 5], size=(100, 3))
        rotation = Rotation.from_rotvec([0.02, -0.04, 0.05]).as_matrix()
        speed = np.array([0.85, 0.1, -0.2])
        body = (xyz @ R_BC.T + T_BC) @ rotation.T - 0.1 * speed
        uv = CAM.project((body - T_BC) @ R_BC)
        uv[:25] = rng.uniform([0, 0], [640, 480], size=(25, 2))
        v, sigma, count, error = estimate_motion(xyz, uv, 0.1)
        np.testing.assert_allclose(v, speed, atol=1e-3)
        self.assertGreaterEqual(count, 70)
        self.assertLess(error, 0.01)
        self.assertLess(sigma, 0.6)
        self.assertIsNone(estimate_motion(xyz[:11], uv[:11], 0.1))

    def test_corner_against_edge(self):
        """单边缘只能通过对比度门，白墙与无效深度不得进入双向光流。"""
        gray = np.zeros((480, 640), dtype=np.uint8)
        depth = np.full_like(gray, 2000, dtype=np.uint16)
        self.assertEqual(len(select_pixels(gray, depth)[0]), 0)
        gray[:, 320:] = 255
        contrast, corner = select_pixels(gray, depth)
        self.assertGreater(len(contrast), 0)
        self.assertEqual(len(corner), 0)
        gray[240:] = 0
        self.assertGreater(len(select_pixels(gray, depth)[1]), 0)
        self.assertEqual(len(select_pixels(gray, depth * 0)[1]), 0)


if __name__ == "__main__":
    unittest.main()
