"""切向慢移样本的真值、固定射线和自运动约定，仅核验输入生成器。"""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from embodied_navigation.common.geometry import transform_points


_PATH = Path(__file__).resolve().parents[2] / "experiments" / "slam-multiview-visual-surfaces" / "controlled_scene.py"
_SPEC = importlib.util.spec_from_file_location("visual_controlled_scene", _PATH)
scene = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(scene)


def _project(frame, points):
    return frame.camera.project(transform_points(frame.T_cam_odom, points))


def _appearance_error(first, later, displacement):
    """用给定的三维材质真值定位像素，比较同一块纹理的灰度，不反求运动。"""
    uv = _project(first, first.points_odom)
    target = _project(later, first.points_odom + displacement)
    valid = np.all((target >= 0) & (target <= np.array(later.gray.shape[::-1]) - 1), axis=1)
    values = map_coordinates(later.gray.astype(float), target[valid, ::-1].T, order=1)
    source = np.rint(uv[valid]).astype(int)
    return float(np.mean(np.abs(values - first.gray[source[:, 1], source[:, 0]])))


class ControlledSceneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """准备固定几何、运动与可见域的共用场景。"""
        cls.samples = {
            name: list(scene.iter_scene(name))
            for name in ("static", "slow", "blank", "rotation", "occlusion")
        }

    def test_angular_sampling_and_common_clock(self):
        """所有输入逐帧回投到同一组射线，点序不随运动或遮挡变化。"""
        grid = np.mgrid[8:240:8, 8:320:8]
        uv = grid[::-1].reshape(2, -1).T
        for name, frames in self.samples.items():
            with self.subTest(name=name):
                self.assertEqual(len(frames), 12)
                np.testing.assert_array_equal(np.diff([f.stamp_ns for f in frames]), 100_000_000)
                for frame in frames:
                    self.assertEqual(frame.gray.shape, (240, 320))
                    self.assertEqual(frame.gray.dtype, np.uint8)
                    self.assertEqual(frame.moving.dtype, np.bool_)
                    self.assertEqual(frame.moving.shape, (len(uv),))
                    np.testing.assert_array_equal(frame.moving, name in {"slow", "blank"})
                    np.testing.assert_allclose(_project(frame, frame.points_odom), uv, atol=1e-10, rtol=0)

    def test_identical_geometry_and_motion_in_texture_only(self):
        """静止墙和滑移墙无可用的几何差异，纹理应在一秒内沿板平移十厘米。"""
        static, slow, blank = (self.samples[k] for k in ("static", "slow", "blank"))
        np.testing.assert_array_equal(static[0].gray, slow[0].gray)
        for a, b, c in zip(static, slow, blank):
            for other in (b, c):
                self.assertEqual(a.stamp_ns, other.stamp_ns)
                np.testing.assert_array_equal(a.T_cam_odom, other.T_cam_odom)
                np.testing.assert_array_equal(a.points_odom, other.points_odom)
            np.testing.assert_array_equal(c.gray, 128)
            np.testing.assert_array_equal(a.points_odom[:, 2], 5.0)
        np.testing.assert_array_equal(static[5].gray[:, :-12], static[0].gray[:, 12:])
        self.assertLess(_appearance_error(slow[0], slow[10], [0.08, 0.06, 0]), 5.0)
        self.assertGreater(_appearance_error(slow[0], slow[10], [0, 0, 0]), 25.0)

    def test_pure_rotation_preserves_world_radiance(self):
        frames = self.samples["rotation"]
        for frame in frames:
            np.testing.assert_allclose(frame.T_cam_odom[:3, 3], 0)
            np.testing.assert_allclose(frame.points_odom[:, 2], 5.0)
        self.assertFalse(np.allclose(frames[-1].T_cam_odom[:3, :3], np.eye(3)))
        self.assertLess(_appearance_error(frames[0], frames[-1], [0, 0, 0]), 5.0)

    def test_static_foreground_hides_then_reveals_wall(self):
        frames = self.samples["occlusion"]
        center = np.argmin(np.linalg.norm(frames[0].points_odom[:, :2], axis=1))
        self.assertEqual([f.points_odom[center, 2] for f in frames], [5] * 4 + [3] * 4 + [5] * 4)
        for frame, wall in zip(frames, self.samples["static"]):
            u, v = np.rint(_project(frame, frame.points_odom)).astype(int).T
            behind = frame.points_odom[:, 2] == 5.0
            delta = frame.gray[v, u] != wall.gray[v, u]
            self.assertFalse(np.any(delta[behind]))
            self.assertTrue(np.any(delta[~behind]))

    def test_seed_is_local_and_repeatable(self):
        other = list(scene.iter_scene("slow"))
        for a, b in zip(self.samples["slow"], other):
            np.testing.assert_array_equal(a.gray, b.gray)
