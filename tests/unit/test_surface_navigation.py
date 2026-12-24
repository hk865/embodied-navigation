"""覆盖表面拒接时的连续回退、恢复和高频发布回调。"""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.continuous_surface.continuity import (
    SurfaceSupport, TrackingPair, blend_anchor,
)
from embodied_navigation.simulation.dynanav.pct_scan_worker import compute_backend_correction


class SurfaceFallbackTests(unittest.TestCase):
    """复现无历史面、锚点积压和重新获得支撑，不依赖仿真或真值。"""

    def test_rejection_count_and_support_age_are_independent(self):
        support = SurfaceSupport()
        self.assertEqual(support.observe(0, False), 0.)
        self.assertIsNone(support.last_accepted)
        self.assertEqual(support.observe(100_000_000, True), 1.)
        # 高频拒绝先触发次数门，尚未超过时间门。
        for i in range(1, 6):
            self.assertEqual(support.observe(100_000_000 + i * 50_000_000, False), 1.)
        self.assertLess(support.observe(400_000_000, False), 1.)
        self.assertEqual(support.last_accepted, 100_000_000)
        # 稀疏拒绝先触发时间门，长暂停后单帧也不能全部撤掉。
        support = SurfaceSupport()
        support.observe(0, True)
        self.assertEqual(support.observe(500_000_000, False), 1.)
        self.assertAlmostEqual(support.observe(5_000_000_000, False), .972)
        self.assertEqual(support.rejections, 2)

    def test_first_support_after_unmapped_start_enters_gradually(self):
        for stamps in ([i*50_000_000 for i in range(7)], [0, 2_000_000_000]):
            with self.subTest(stamps=stamps):
                support = SurfaceSupport()
                for stamp in stamps:
                    self.assertEqual(support.observe(stamp, False), 0.)
                self.assertAlmostEqual(support.observe(stamps[-1]+100_000_000, True), .028)
                self.assertEqual(support.rejections, 0)

    def test_long_corridor_returns_to_native_increments_in_the_initial_frame(self):
        initial = pose_from_xyz_yaw([7., -3., .7], .27)
        bias = pose_from_xyz_yaw([.018, -.011, .003], -.003)
        for length in (219, 351):
            with self.subTest(length=length):
                pair = TrackingPair(initial)
                anchors, weights, native = [], [], []
                for i in range(length + 1):
                    raw = pose_from_xyz_yaw([.05*i, .2*np.sin(.1*i), .01], .002*i)
                    native.append(raw.copy())
                    mapped = bias @ initial @ raw
                    out, weight = pair.correct(i*100_000_000, 0, raw, mapped, i == 0)
                    np.testing.assert_array_equal(raw, native[-1])
                    anchors.append(out)
                    weights.append(weight)
                np.testing.assert_array_equal(weights[:6], np.ones(6))
                self.assertTrue(np.all(np.diff(weights[5:16]) < 0))
                np.testing.assert_array_equal(weights[15:], np.zeros(length-14))
                np.testing.assert_allclose(anchors[15:], initial @ np.stack(native[15:]), atol=1.e-12)
                np.testing.assert_allclose(np.linalg.inv(anchors[-2]) @ anchors[-1],
                                           np.linalg.inv(native[-2]) @ native[-1], atol=1.e-12)
                np.testing.assert_allclose(anchors[0], bias @ initial @ native[0], atol=1.e-12)

    def test_reacquisition_does_not_snap_or_increase_weight_on_a_rejection(self):
        support = SurfaceSupport()
        for i in range(16):
            support.observe(i*100_000_000, i == 0)
        first = support.observe(1_600_000_000, True)
        self.assertAlmostEqual(first, .028)
        self.assertEqual(support.rejections, 0)
        self.assertEqual(support.observe(1_700_000_000, False), first)
        recovery = [support.observe(i*100_000_000, True) for i in range(18, 27)]
        self.assertTrue(np.all(np.diff([first, *recovery]) > 0))
        self.assertEqual(recovery[-1], 1.)
        self.assertEqual(support.last_accepted, 2_600_000_000)

    def test_rotation_crosses_pi_on_short_arc_at_the_body_origin(self):
        a = pose_from_xyz_yaw([100., 80., 1.], np.pi-.02)
        b = pose_from_xyz_yaw([100.02, 80., 1.], -np.pi+.02)
        expected = pose_from_xyz_yaw([100.01, 80., 1.], np.pi)
        np.testing.assert_allclose(blend_anchor(a, b, .5), expected, atol=1.e-12)

    def test_imu_prediction_uses_active_weight_without_learning_fictitious_velocity(self):
        pair = TrackingPair(np.eye(4))
        sample = np.array([0., 0., 0., 0., 0., 9.81])
        offset = pose_from_xyz_yaw([.02, 0., 0.])
        high_rate = []
        for tick in range(441):
            stamp = tick*5_000_000
            if tick % 20 == 0:
                pair.correct(stamp, stamp, np.eye(4), offset, tick == 0)
            status, poses = pair.predict(stamp, sample, stamp)
            if tick < 20:
                self.assertEqual(status, "cold")
                continue
            self.assertEqual(status, "ready")
            inertial, tracking = poses
            np.testing.assert_array_equal(inertial, np.eye(4))
            np.testing.assert_allclose(pair.surface.velocity, 0., atol=1.e-12)
            self.assertEqual(pair.native.active, pair.surface.active)
            high_rate.append(tracking[0, 3])
        self.assertAlmostEqual(high_rate[0], .02)
        self.assertLess(max(np.diff(high_rate)), 1.e-12)
        self.assertLess(max(np.abs(np.diff(high_rate))), .0004)
        self.assertLess(abs(high_rate[-1]), 1.e-8)
        # 已收到下一帧的恢复决策，但其测量时刻仍在未来。
        pair.correct(2_300_000_000, stamp, np.eye(4), offset, True)
        _, (_, pending) = pair.predict(stamp+5_000_000, sample, stamp+5_000_000)
        self.assertLess(abs(pending[0, 3]), 1.e-8)
        self.assertEqual(pair.surface.active, 22)

    def test_listener_keeps_planning_camera_and_imu_in_the_same_map(self):
        """首帧给出已知校正，随后只送实测格式的里程计和惯性消息，检验完整回调。"""
        with patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]):
            from scan_worker_acceptance_fixtures import Node, Odometry, header, point, ros_modules

        modules = ros_modules(None)
        modules["geometry_msgs.msg"].TransformStamped = object
        modules["sensor_msgs.msg"].Image = modules["sensor_msgs.msg"].Imu = object
        modules.update({
            "rclpy.callback_groups": SimpleNamespace(MutuallyExclusiveCallbackGroup=object),
            "rclpy.executors": SimpleNamespace(MultiThreadedExecutor=object),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=object),
            "tf2_ros": SimpleNamespace(TransformBroadcaster=object),
            "dynanav_sensor_msgs.msg": SimpleNamespace(CompleteLidarScan=object),
        })
        with patch.dict(sys.modules, modules):
            from embodied_navigation.localization_mapping.backend.node import pose_matrix
            from embodied_navigation.localization_mapping.continuous_surface import publisher
            from embodied_navigation.localization_mapping.continuous_surface.estimator import CausalFeedback, Decision

            initial = pose_from_xyz_yaw([2., -1., .1], .37)
            correction = pose_from_xyz_yaw([.016, -.009, 0.], .003) @ initial
            config = SimpleNamespace(DegeneracyGuardConfig=lambda: None)
            model = CausalFeedback(None, config, initial=initial)
            mount = dict(camera_optical_R_from_IMU=np.eye(3), camera_optical_translation_from_IMU=[-.3, 0., 0.],
                         lidar_translation_in_IMU=[0., 0., 0.], camera_intrinsics=[500., 500., 256., 256.])
            node = Node("surface_test")
            listener = publisher.Listener(publisher.LiveSurface(model, mount, 2304), node, clock=lambda: now)
            exposure = []
            update = model.update

            def one_valid_surface(observation):
                exposure.append(observation.T_body_camera)
                if len(exposure) == 1:
                    model.correction = correction.copy()
                    return correction @ observation.native, Decision("accepted", applied=True)
                return update(observation)

            with patch.object(model, "update", one_valid_surface):
                for step in range(481):
                    now = 1_000_000_000 + step*5_000_000
                    if step % 20 == 0:
                        raw = Odometry()
                        raw.header = header(now*1.e-9)
                        raw.pose.pose.position.x = step*.002
                        node.receive("post_vio_odometry", raw)
                        if step == 20:
                            node.receive("post_vio_odometry", raw)
                    sample = SimpleNamespace(header=header(now*1.e-9), angular_velocity=point(),
                                             linear_acceleration=point(z=9.81))
                    node.receive("imu", sample)
                    if step == 20:
                        node.receive("imu", sample)

            self.assertEqual((listener.counts["old_post"], listener.counts["old_imu"]), (1, 1))
            self.assertEqual([r["rejected_streak"] for r in listener.rows], list(range(25)))
            self.assertEqual(listener.rows[-1]["support_age_ns"], 2_400_000_000)
            self.assertEqual(listener.rows[-1]["surface_weight"], 0.)
            np.testing.assert_allclose(listener.camera, np.stack(listener.poses) @ exposure, atol=1.e-12)
            np.testing.assert_allclose(model.correction, correction, atol=1.e-12)
            anchors = node.publisher("anchor").messages
            self.assertEqual(len(anchors), 25)
            native = pose_matrix(raw.pose.pose)
            transform = compute_backend_correction(pose_matrix(anchors[-1].pose.pose), native)
            np.testing.assert_allclose(transform, initial, atol=1.e-12)
            for name, expected in (("inertial", native), ("tracking", initial @ native)):
                messages = node.publisher(name).messages
                self.assertEqual(len(messages), 461)
                self.assertEqual(publisher.message_stamp_ns(messages[-1]), now)
                np.testing.assert_allclose(pose_matrix(messages[-1].pose.pose), expected, atol=1.e-8)

    def test_stale_native_anchor_still_stops_both_publishers(self):
        sample = np.array([0., 0., 0., 0., 0., 9.81])
        for wall_lag in (0, 501_000_000):
            pair = TrackingPair(np.eye(4))
            for tick in range(72):
                stamp = tick*5_000_000
                if tick in (0, 20):
                    pair.correct(stamp, stamp, np.eye(4), np.eye(4), False)
                status, poses = pair.predict(stamp, sample, stamp+wall_lag)
                if tick == 70 and not wall_lag:
                    self.assertEqual(status, "ready")
            self.assertEqual(status, "expired")
            self.assertIsNone(poses)
