"""验证连续面观测、传播、留出复核及帧边界的因果约束。"""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.localization_mapping.continuous_surface.constraints import ORDER
from embodied_navigation.localization_mapping.continuous_surface.continuity import MotionContinuity
from embodied_navigation.localization_mapping.continuous_surface.estimator import CausalFeedback, verify
from embodied_navigation.localization_mapping.continuous_surface.geometry import plane_rows
from embodied_navigation.localization_mapping.continuous_surface.inertial import InertialFollower
from embodied_navigation.localization_mapping.continuous_surface.observations import (
    PHASE, Observation, causal_knots, recent_ticks, sample_scan,
)
from embodied_navigation.localization_mapping.continuous_surface.stream import (
    OUSTER_DTYPE, pose_input, raw_packet, rgb_pixels,
)


def _scan():
    times = np.arange(1, 5, dtype=np.int64)*100_000_000
    knots = np.tile(np.eye(4), (4, 1, 1))
    knots[:, 0, 3] = (times+PHASE)*1.e-9
    current = np.eye(4)
    current[0, 3] = .4
    packet = dict(frame_start=300_000_000+PHASE, start=300_000_000, ring=np.arange(64) % 32,
                  xyz=np.tile([1.3, 1., 0.], (64, 1)), t=np.arange(64)*1_500_000)
    return packet, times, knots, current, np.array([.3, 0., 0.]), 7, 36


class PacketTest(unittest.TestCase):
    def test_raw_echo_values_and_wire_order(self):
        data = np.zeros(4, dtype=OUSTER_DTYPE)
        data["ring"] = [1, 1, 2, 0]
        data["intensity"] = [.01, .02, .05, .11]
        data["t"] = [4, 2, 3, 8]
        cloud = SimpleNamespace(point_step=data.itemsize, is_bigendian=False, data=data.tobytes())
        msg = SimpleNamespace(cloud=cloud, source_start_ns=1, source_end_ns=8, coordinate_frame_start_ns=2)
        parsed = raw_packet(msg)
        for key in ("ring", "t", "intensity"):
            np.testing.assert_array_equal(parsed[key], data[key])
        cloud.is_bigendian = True
        with self.assertRaises(ValueError):
            raw_packet(msg)

    def test_camera_and_quaternion_order(self):
        rgb = SimpleNamespace(width=2, height=1, encoding="rgb8", step=6, data=bytes(range(6)))
        np.testing.assert_array_equal(rgb_pixels(rgb)[0, 1], [3, 4, 5])
        rgb.step += 1
        with self.assertRaises(ValueError):
            rgb_pixels(rgb)
        pose = SimpleNamespace(position=SimpleNamespace(x=1., y=2., z=3.),
                               orientation=SimpleNamespace(x=0., y=0., z=1., w=1.))
        wrapped = SimpleNamespace(pose=SimpleNamespace(pose=pose))
        with self.assertRaises(ValueError):
            pose_input(wrapped)
        pose.orientation.z = pose.orientation.w = np.sqrt(.5)
        matrix = pose_input(wrapped)
        np.testing.assert_allclose(matrix @ [1., 0., 0., 1.], [1., 3., 3., 1.], atol=1.e-12)

    def test_missing_scan_waits_for_complete_history(self):
        np.testing.assert_array_equal(recent_ticks([99_999_999, 200_000_001]), [100_000_000, 200_000_000])
        self.assertIsNone(recent_ticks([100_000_000, 300_000_000]))
        with self.assertRaises(ValueError):
            recent_ticks([102_000_000, 202_000_000])

    def test_no_imu_lookahead_or_gap_fill(self):
        _, times, body, *_ = _scan()
        body[:, 0, 3] = times*1.e-9
        stamps = np.arange(times[0], times[-1]+2*PHASE+1, 5_000_000)
        clock = np.c_[stamps, stamps, np.arange(len(stamps))]
        imu = np.tile([0., 0., 0., 0., 0., 9.81], (len(clock), 1))
        end = int(np.searchsorted(stamps, times[-1]+PHASE))
        self.assertIsNone(causal_knots(times, body, clock, imu, end-1)[0])
        keys, last = causal_knots(times, body, clock, imu, end)
        self.assertEqual(last, end)
        np.testing.assert_allclose(keys[:, 0, 3], (times+PHASE)*1.e-9, atol=1.e-10)
        imu[end+1:] = 100.
        np.testing.assert_array_equal(causal_knots(times, body, clock, imu, end)[0], keys)
        self.assertIsNone(causal_knots(times, body, np.delete(clock, 20, 0), np.delete(imu, 20, 0), end)[0])

    def test_unique_beams_and_motion_consistency(self):
        args = _scan()
        packet = args[0]
        train, check = sample_scan(*args)
        self.assertEqual(len(train.x), 36)
        self.assertEqual(len(check.x), 12)
        self.assertFalse(set(packet["ring"][train.source_indices]) & set(packet["ring"][check.source_indices]))
        for subset in (train, check):
            dt = packet["t"][subset.source_indices]*1.e-9-.1
            np.testing.assert_allclose(subset.origins[:, 0], .3+dt, atol=1.e-8)
            np.testing.assert_allclose(subset.relative_time, dt/.1, atol=1.e-8)
            moved = subset.warp(np.array([.04, 0., .1, .03, .2, .1]))
            np.testing.assert_allclose(moved.x-moved.origins, subset.distances[:, None]*moved.dirs, atol=1.e-12)
            np.testing.assert_array_equal(moved.source_indices, subset.source_indices)

    def test_rejects_repeated_deskew_or_bad_phase(self):
        args = _scan()
        args[0]["ray_source"] = "deskewed"
        with self.assertRaisesRegex(ValueError, "二次去畸变"):
            sample_scan(*args)
        del args[0]["ray_source"]
        args[0]["frame_start"] += 1
        with self.assertRaisesRegex(ValueError, "相位"):
            sample_scan(*args)


class PredictionTest(unittest.TestCase):
    def test_motion_continuity_advances_body_before_blending(self):
        from scipy.spatial.transform import Rotation
        track = MotionContinuity()
        naive = MotionContinuity(transport=False)
        omega = np.array([.16, -.72, .2])
        speed = np.array([.25, -.1, .04])
        initial = Rotation.from_euler("x", 1.).as_matrix()
        for i in range(60):
            current = np.eye(4)
            current[:3, :3] = initial @ Rotation.from_rotvec(omega*(i*.005)).as_matrix()
            current[:3, 3] = speed*(i*.005)
            before = current.copy()
            value = track.step(i*5_000_000, omega, current, speed)
            delayed = naive.step(i*5_000_000, omega, current, speed)
            np.testing.assert_array_equal(current, before)
            np.testing.assert_allclose(value, current, atol=1.e-13)
        self.assertGreater(np.linalg.norm(delayed[:3, 3]-value[:3, 3]), .01)
        self.assertGreater(np.linalg.norm(delayed[:3, :3]-value[:3, :3]), .01)

    def test_motion_continuity_recovers_after_gap_without_rewriting_history(self):
        track, zero = MotionContinuity(.05), np.zeros(3)
        past = track.step(0, zero, np.eye(4), zero)
        revised = np.eye(4)
        revised[0, 3] = .2
        revised[:3, :3] = se3_exp(np.array([0., 0., 0., 0., 0., .6]))[:3, :3]
        np.testing.assert_array_equal(track.step(10_000_000, zero, revised, None), np.eye(4))
        for i in range(1, 6):
            pose = track.step(10_000_000+i*5_000_000, zero, revised, zero)
            gain = 1.-np.exp(-.1*i)
            self.assertAlmostEqual(pose[0, 3], .2*gain)
            self.assertAlmostEqual(np.arctan2(pose[1, 0], pose[0, 0]), .6*gain)
        np.testing.assert_array_equal(past, np.eye(4))

    @staticmethod
    def accelerated():
        """生成具有解析位移的恒加速轨迹和对应惯性测量。"""
        steps = np.arange(140)
        stamp = steps*5_000_000
        samples = np.tile([0., 0., 0., 1., 0., 9.81], (len(steps), 1))
        pose = np.tile(np.eye(4), (len(stamp), 1, 1))
        pose[:, 0, 3] = steps*.005*.7+.5*steps*(steps+1)*.005**2
        return stamp, samples, pose

    def test_streaming_recovers_velocity_and_revises_only_future(self):
        t, samples, expected = self.accelerated()
        follower = InertialFollower()
        received = []
        for j, sample in enumerate(samples):
            if j >= 15 and j % 20 == 15:
                follower.correct(t[j-15], expected[j-15])
            pose = follower.step(int(t[j]), sample)
            if j < 15:
                self.assertIsNone(pose)
            else:
                received.append(pose.copy())
        np.testing.assert_array_equal(received[:20], np.repeat([np.eye(4)], 20, axis=0))
        np.testing.assert_allclose(received[20:], expected[35:], atol=1.e-13)
        self.assertEqual(len(follower.history), 5)

    def test_streaming_gap_needs_fresh_anchors(self):
        t, samples, expected = self.accelerated()
        follower = InertialFollower()
        follower.correct(t[0], expected[0])
        follower.correct(t[20], expected[20])
        for j in range(40):
            follower.step(t[j], samples[j])
        self.assertIsNotNone(follower.velocity)
        held = follower.step(t[41], samples[41])
        np.testing.assert_allclose(held, expected[39], atol=1.e-13)
        self.assertIsNone(follower.velocity)
        for j in range(42, 79):
            if j in (50, 70):
                follower.correct(t[j], expected[j])
            follower.step(t[j], samples[j])
        np.testing.assert_allclose(follower.pose, expected[78], atol=1.e-13)


class FeedbackTest(unittest.TestCase):
    def test_sweep_slope_jacobian_respects_signed_beam_time(self):
        rays, _ = sample_scan(*_scan())
        normal = np.broadcast_to([.4, -.8, .2], rays.x.shape)
        j = plane_rows(rays.x, normal)[:, ORDER]*rays.relative_time[:, None]
        for i, v in enumerate(np.eye(6)*1.e-6):
            delta = rays.warp(v).x-rays.warp(-v).x
            expected = np.einsum("ij,ij->i", normal, delta)/2.e-6
            np.testing.assert_allclose(expected, j[:, i], atol=1.e-8)

    def test_independent_check_refuses_disappearing_beams(self):
        beams = SimpleNamespace(distances=np.ones(100))
        before = np.full(100, .2), np.ones(100, bool)
        missing = np.zeros(100), np.arange(100) < 90
        self.assertEqual(verify(before, missing, beams, 20, 10), "support")
        bad = np.full(100, .3), np.ones(100, bool)
        self.assertEqual(verify(before, bad, beams, 20, 0), "worse")

    def test_rollback_no_reuse_and_no_future(self):
        initial = np.eye(4)
        initial[1, 3] = .2
        config = SimpleNamespace(DegeneracyGuardConfig=lambda: None)
        model = CausalFeedback(None, config, initial=initial)
        obs = Observation(100, np.eye(4), np.eye(4), None, None, None, "gap", -1, 10)
        pose, decision = model.update(obs)
        self.assertEqual(decision.state, "gap")
        self.assertFalse(decision.applied)
        np.testing.assert_array_equal(pose, initial)
        with self.assertRaises(ValueError):
            model.update(obs)
        with self.assertRaises(ValueError):
            model.update(replace(obs, stamp_ns=101, max_event=11))
