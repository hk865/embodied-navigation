"""检验视觉补救的坐标系、时间尺度与首交筛选。"""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.localization_mapping.continuous_surface.constraints import FrozenSurface
from embodied_navigation.localization_mapping.midterm_map.visual_velocity import RgbdVelocity, corner_quality
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust


class VisualVelocityTests(unittest.TestCase):
    """用独立的已知旋转和标定构造短时位移，不依赖真实图像。"""

    def setUp(self):
        """设置不与机体共轴的相机和非零杆臂。"""
        self.camera = PinholeCamera(520., 525., 320., 240.)
        self.rotation = Rotation.from_rotvec([.2, -.4, .6]).as_matrix()
        self.offset = np.array([.07, -.04, -.4])
        self.model = RgbdVelocity(self.camera, self.rotation, self.offset)

    def test_high_contrast_edge_is_not_corner(self):
        """高对比单边缘、倾斜边缘和白墙都必须拒收。"""
        self.assertFalse(corner_quality(500, 0, 0))
        self.assertFalse(corner_quality(200, 200, 200))
        self.assertFalse(corner_quality(1, 0, 1))
        self.assertTrue(corner_quality(180, 0, 30))

    def test_velocity_with_lever(self):
        """机体纯转动时应抵消相机杆臂，平移方向须在后帧机体系。"""
        rotation = Rotation.from_rotvec([0.08, -0.05, 0.02]).as_matrix()
        for speed in (np.zeros(3), np.array([0.6, 0.2, -0.1])):
            dt = 0.1
            body_shift = rotation @ self.offset - self.offset - dt * speed
            r = self.rotation.T @ rotation @ self.rotation
            t = self.rotation.T @ body_shift
            np.testing.assert_allclose(self.model.body_velocity(r, t, dt), speed, atol=1e-5)

    def test_uncertainty_loses_rank(self):
        """视觉雅可比秩亏时拒绝高置信速度，短基线应放大速度方差。"""
        derivative = np.zeros((3, 9))
        self.assertTrue(np.isinf(self.model.velocity_sigma(np.zeros((20, 6)), derivative, 1.0, 0.1)))
        j = np.eye(6) * 500
        sigma = self.model.velocity_sigma(j, derivative, 1.0, 0.1)
        self.assertGreater(sigma, 0.08)
        self.assertGreater(self.model.velocity_sigma(j, derivative, 1.0, 0.05), sigma)

    def test_mirror_and_glass_excluded_before_sampling(self):
        """若只有十一个实体内点，多余的镜面与透玻璃对应点不能补齐抽样下限。"""
        xyz = np.random.default_rng(42).uniform([-.8, -.8, 2], [.8, .8, 3], size=(50, 3))
        uv = self.camera.project(xyz)
        pose = np.eye(4)
        pose[0, 3] = 1.
        surface = FrozenSurface.__new__(FrozenSurface)
        surface.trust = np.array([SurfaceTrust.SOLID, SurfaceTrust.SPECULAR_MIRROR,
                                  SurfaceTrust.TRANSMISSIVE_GLASS])
        surface.tile = np.arange(3)
        calls = []

        def trace(start, rays):
            """模拟三组首交面，后层深度长于实测玻璃深度。"""
            calls.append(len(rays))
            np.testing.assert_allclose(start, np.broadcast_to(pose[:3, 3], xyz.shape))
            np.testing.assert_allclose(rays, xyz)
            return np.repeat([1., 1., .5], [11, 19, 20]), np.repeat([0, 1, 2], [11, 19, 20]), None

        surface.bvh = SimpleNamespace(trace=trace)
        with self.assertRaises(ValueError):
            self.model.estimate_motion(xyz, uv, .1, surface=surface)
        self.assertIsNone(self.model.estimate_motion(xyz, uv, .1, surface=surface, T_map_camera=pose))
        self.assertEqual(calls, [50])
        for invalid in [0., -.1, .25]:
            self.assertIsNone(self.model.estimate_motion(xyz, uv, invalid))


if __name__ == "__main__":
    unittest.main()
