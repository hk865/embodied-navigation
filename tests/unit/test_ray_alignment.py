"""核验逐束射线配对、安装杆臂、时钟和原始点序。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.midterm_map.ray_alignment import deskew_sensor_frame
from embodied_navigation.localization_mapping.midterm_map.types import RawRayFrame
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory


class RayAlignmentTests(unittest.TestCase):
    def setUp(self):
        """准备逐束时钟、发射原点与轨迹对齐样本。"""
        self.poses = [
            (1.0, np.eye(4)),
            (1.1, pose_from_xyz_yaw([1, 0, 0], np.pi / 2)),
            (1.2, pose_from_xyz_yaw([2, 2, 0], np.pi)),
        ]
        self.trajectory = Se3Trajectory(self.poses)
        self.raw = RawRayFrame(
            frame_id=8, stamp_ns=1_200_000_000, submap_id="test",
            T_odom_body=self.poses[-1][1],
            T_body_lidar=pose_from_xyz_yaw([1, 0, 0], -np.pi / 2),
            points_lidar=np.array([[2, 1, 0], [0, 3, 0], [np.nan, np.nan, np.nan]]),
            ray_origins_lidar=np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]]),
            point_time_offsets_ns=np.array([-200_000_000, -100_000_000, 0]),
            image_ref="image", image_stamp_ns=1_195_000_000, exposure_stamp_ns=1_200_000_000,
            source_indices=np.array([0, 2, 5]), source_count=7, ray_source="sensor",
        )

    def test_both_ends_follow_same_transform_and_keep_source(self):
        frame = deskew_sensor_frame(self.raw, self.trajectory)
        self.assertEqual(frame.ray_source, "deskewed")
        self.assertEqual(self.raw.ray_source, "sensor")
        self.assertEqual(frame.image_stamp_ns, 1_195_000_000)
        self.assertEqual(frame.exposure_stamp_ns, frame.stamp_ns)
        self.assertEqual(frame.source_count, 7)
        np.testing.assert_array_equal(frame.source_indices, [0, 2, 5])
        np.testing.assert_array_equal(frame.point_time_offsets_ns, self.raw.point_time_offsets_ns)
        reference = frame.T_odom_body @ frame.T_body_lidar
        for i, (_, pose) in enumerate(self.poses):
            relative = np.linalg.solve(reference, pose @ frame.T_body_lidar)
            for name in ("ray_origins_lidar", "points_lidar"):
                expected = relative @ np.r_[getattr(self.raw, name)[i], 1.0]
                np.testing.assert_allclose(getattr(frame, name)[i], expected[:3], atol=1e-6)

    def test_no_second_deskew_or_snapshot_reconstruction(self):
        aligned = deskew_sensor_frame(self.raw, self.trajectory)
        with self.assertRaisesRegex(ValueError, "原始传感器"):
            deskew_sensor_frame(aligned, self.trajectory)
        snapshot = RawRayFrame(
            frame_id=9, stamp_ns=self.raw.stamp_ns, submap_id="test",
            T_odom_body=self.raw.T_odom_body, T_body_lidar=self.raw.T_body_lidar,
            points_lidar=self.raw.points_lidar, ray_origins_lidar=np.zeros(3),
            ray_source="snapshot_centroids",
        )
        with self.assertRaisesRegex(ValueError, "原始传感器"):
            deskew_sensor_frame(snapshot, self.trajectory)

    def test_reject_missing_time_future_beam_and_missing_pose_coverage(self):
        for offsets in (None, [-200_000_000, -100_000_000, 1], [-200_000_001, -100_000_000, 0]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                deskew_sensor_frame(replace(self.raw, point_time_offsets_ns=offsets), self.trajectory)
        self.assertEqual(self.trajectory.max_boundary_pad_s, 0.02)

    def test_no_interpolation_from_unreleased_pose(self):
        truncated = Se3Trajectory(self.poses[:2] + [(1.21, np.eye(4))])
        with self.assertRaises(ValueError):
            deskew_sensor_frame(self.raw, truncated)
