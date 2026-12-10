"""验证公共几何的四元数顺序、插值窗口、刚体逆和光学坐标约定。"""

import math
import unittest

import numpy as np

from embodied_navigation.common.geometry import (
    PinholeCamera, PoseBuffer, SE3, SLERP, SO3, point_to_segment_dist_2d,
    pose_from_xyz_yaw, pose_transform,
)
from embodied_navigation.simulation.dynanav.operator_map import PosePairer, transform_from_position_quaternion


class SharedGeometryTests(unittest.TestCase):
    def test_frames_and_quaternion_order(self):
        transform = pose_from_xyz_yaw((1, 2, 3), math.pi / 2)
        quat_xyzw = np.array([0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
        np.testing.assert_allclose(transform_from_position_quaternion((1, 2, 3), quat_xyzw), transform, atol=1e-14)
        np.testing.assert_allclose(pose_transform((1, 2, 3), quat_xyzw[[3, 0, 1, 2]]), transform, atol=1e-14)
        pose = SE3(transform)
        np.testing.assert_allclose(SE3.exp(pose.log()).matrix, transform, atol=1e-14)
        np.testing.assert_allclose(pose.apply([[1, 0, 0]]), [[1, 3, 3]], atol=1e-14)
        np.testing.assert_allclose(pose.inverse().compose(pose).matrix, np.eye(4), atol=1e-14)
        rotation = SO3(transform[:3, :3])
        np.testing.assert_allclose(SO3.exp(rotation.log()).matrix, rotation.matrix, atol=1e-14)
        np.testing.assert_allclose(rotation.compose(rotation.inverse()).matrix, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(SLERP(quat_xyzw, -quat_xyzw, 0.5), quat_xyzw, atol=1e-14)

    def test_pose_buffer_and_pixel_round_trip(self):
        self.assertIs(PosePairer, PoseBuffer)
        buf = PoseBuffer(samples=[(0.1, pose_from_xyz_yaw((1, 0, 0), math.pi / 2)), (0, np.eye(4))])
        initial = buf.last_pairing
        between = buf.preview(0.05)
        self.assertIs(buf.last_pairing, initial)
        self.assertTrue(between.interpolated)
        np.testing.assert_allclose(between.pose, pose_from_xyz_yaw((0.5, 0, 0), math.pi / 4), atol=1e-14)
        self.assertIsNone(buf.pair_pose(2))
        camera = PinholeCamera(400, 300, 20, 10)
        pixels = np.array([[20, 10], [220, 160]])
        xyz = camera.backproject(*pixels.T, [2, 4])
        np.testing.assert_allclose(xyz, [[0, 0, 2], [2, 2, 4]])
        np.testing.assert_allclose(camera.project(xyz), pixels)
        self.assertEqual(point_to_segment_dist_2d(3, 4, 0, 0, 0, 0), 5)
        self.assertEqual(point_to_segment_dist_2d(0.5, 2, 0, 0, 1, 0), 2)
