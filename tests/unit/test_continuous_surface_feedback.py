"""独立数值检查传感器截止时间、旋转在前的雅可比以及去重后的局部联合消元。"""

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.localization_mapping.backend.visual import descriptor_indices
from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points

_ROOT = Path(__file__).resolve().parents[2]/"experiments"
sys.path[:0] = [str(_ROOT/k) for k in ("continuous-surface-feedback", "isaac-robot-reconstruction",
                                       "isaac-surface-reconstruction")]
try:
    from arrival_stream import (PHASE, Observation, causal_knots, packet_before,
                                recent_ticks, sample_scan)
    from descriptor_recovery import bounded_component, optimize
    from feedback import ARMS, CausalFeedback, present_step, verify, partition_check, prefer_window
    from map_localization import plane_rows
    from score_bridge import processing_ms, verify_prefix
    from native_receipt import verify_pair
    from replay_clock import ReplayClock, timings
    from inertial_prediction import predict, available_ticks
    from online_prediction import InertialFollower
    from pose_continuity import MotionContinuity
    from score_stream import step_change
    from clock_pairing import align_events, sample_times, freshness
    from observable_map import MapActivation, Matches, ORDER, linearize, split_guard
    from photometric_factors import reprojection_rows
    from plane_window import Node, edge_terms, joint_blocks, recent, solve
    from read_recording import OUSTER_DTYPE, raw_packet, pose_input, rgb_pixels
    from visual_recovery import robust_increment
finally:
    del sys.path[:3]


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

    def test_future_and_same_stamp_late_packets_are_not_used(self):
        events = np.array([[200, 10, 2], [300, 30, 6]])
        self.assertIsNone(packet_before(events, 300, 5))
        np.testing.assert_array_equal(packet_before(events, 301, 6), events[1])
        self.assertIsNone(packet_before(events, 298, 9))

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

    def test_holdout_rings_are_not_used_to_choose(self):
        fit, check = sample_scan(*_scan())
        vote, verify_rays = partition_check(check)
        self.assertTrue(len(vote.x) and len(verify_rays.x))
        self.assertFalse(set(vote.ring) & set(verify_rays.ring))
        self.assertFalse(set(check.ring) & set(fit.ring))
        self.assertCountEqual(np.r_[vote.source_indices, verify_rays.source_indices], check.source_indices)

    def test_rejects_repeated_deskew_or_bad_phase(self):
        args = _scan()
        args[0]["ray_source"] = "deskewed"
        with self.assertRaisesRegex(ValueError, "二次去畸变"):
            sample_scan(*args)
        del args[0]["ray_source"]
        args[0]["frame_start"] += 1
        with self.assertRaisesRegex(ValueError, "相位"):
            sample_scan(*args)


@dataclass
class _Guard:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    weak_basis_Uw: np.ndarray
    observable_basis_Vf: np.ndarray
    is_degenerate: bool = True
    scale_l0_m: float = 2.


def _m(seed):
    rand = np.random.default_rng(seed)
    return Matches(rand.normal(size=(60, 6)), rand.normal(size=60)*.005, np.full(60, .01**2),
                   np.arange(60) % 6, -np.ones(60), np.full(60, .003), rand.uniform(-1., 0., 60))


class PredictionTest(unittest.TestCase):
    def test_step_change_compares_motion_and_keeps_reacquisition(self):
        truth = np.tile(np.eye(4), (4, 1, 1))
        truth[:, 0, 3] = np.arange(4)*.002
        published = truth.copy()
        published[2:, 0, 3] += .006
        published[2:, :3, :3] = se3_exp(np.array([0., 0., 0., 0., .1, 0.]))[:3, :3]
        stats = step_change(published, truth, np.array([False, True, False]))
        self.assertEqual(stats["above_five_mm"], 1)
        self.assertAlmostEqual(stats["mm"]["updated_p95"], 6.)
        self.assertAlmostEqual(stats["mm"]["other_p95"], 0.)
        self.assertAlmostEqual(stats["deg"]["updated_p95"], np.degrees(.1))
        self.assertAlmostEqual(stats["deg"]["other_p95"], 0.)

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

    def test_clocks_preserve_burst_order(self):
        stream = dict(imu=np.array([[0, 11, 0], [5_000_000, 44, 4]]),
                      laser=np.array([[0, 12, 1]]), camera=np.array([[0, 12, 3]]))
        time = np.array([[0, 0, 11], [1, 11, 12], [1, 12, 19], [33, 33, 40]])
        np.testing.assert_array_equal(align_events(stream, time, "recorded"), [0, 3])
        with self.assertRaises(AssertionError):
            align_events(stream, time, "imu")
        time[:, 0] = [0, 0, 0, 5_000_000]
        np.testing.assert_array_equal(align_events(stream, time, "imu"), [0, 3])

    def test_measurement_age_includes_trigger_delay(self):
        stream = dict(imu=np.array([[0, 0, 0], [5_000_000, 4, 1]]),
                      laser=np.array([[0, 90, 2]]), camera=np.array([[0, 153_000_000, 3]]))
        time = np.array([[0, 0, 1], [4, 4, 5], [90, 90, 91], [153, 153, 166]])
        time[3] *= 1_000_000
        stats = freshness(stream, time, np.array([[0, 4]]), "recorded")
        self.assertEqual(stats["from_inertial_ms"][1], 166.)
        self.assertEqual(stats["older_than_period"], 1)
        self.assertEqual(stats["before_trigger_ms"][1], 153.)

    def test_missing_tick_remains_unmatched(self):
        ticks = np.array([0, 5_000_029, 15_000_128])
        np.testing.assert_array_equal(sample_times(ticks, np.arange(5)*5_000_000), [0, 1, -1, 2, -1])

    def test_delayed_measurements_do_not_travel_back(self):
        stamp = np.arange(6)*5_000_000
        release = np.arange(6)*100
        chosen = available_ticks(stamp, release, stamp[[0, 1, 5]], [150, 400, 400])
        np.testing.assert_array_equal(chosen, [-1, -1, 0, 0, 1, 2])
        with self.assertRaises(ValueError):
            available_ticks(stamp, release, stamp[:2], [200, 100])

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

    def test_batch_and_stream_do_not_consume_future_imu(self):
        t, samples, poses = self.accelerated()
        at = np.arange(0, 121, 20)
        clock = t[at]+15_000_000
        anchors = poses[at]
        speed = np.zeros((len(anchors), 3))
        ref = predict(t, samples, t, t[at], clock, anchors, anchors, speed)
        np.testing.assert_allclose(ref["fit"][20:], poses[23:, :3, 3], atol=1.e-13)
        samples[100:, :3] = .25
        anchors[5:, 0, 3] = 10.
        alt = predict(t, samples, t, t[at], clock, anchors, anchors, speed)
        for k in ("fit", "joint", "mapped", "spin", "row"):
            np.testing.assert_array_equal(ref[k][:97], alt[k][:97])
        self.assertFalse(np.allclose(ref["fit"][-1], alt["fit"][-1]))


class FrameBoundaryTest(unittest.TestCase):
    def test_event_backlog_counts_late_delivery_without_time_reset(self):
        planned = np.array([[0, 0, 1], [10, 10, 130], [20, 130, 132], [110, 132, 142]])*1_000_000
        stats = timings(planned, [2, 4])
        self.assertEqual(stats["unfinished_next"], 1)
        self.assertEqual(stats["over_period"], 1)
        self.assertEqual(stats["latency_ms"][-1], 120.)
        self.assertEqual(stats["last_ms"], 32.)
        self.assertEqual(stats["wait_ms"][-1], 22.)

    def test_schedule_tracks_absolute_deadline(self):
        from unittest.mock import patch
        clock = ReplayClock(2.)
        with patch("replay_clock.time.perf_counter_ns", side_effect=[30, 40, 300]), \
                patch("replay_clock.time.sleep") as sleeper:
            self.assertEqual(clock.release(100), 30)
            self.assertEqual(clock.release(180), 70)
            self.assertEqual(clock.release(200), 80)
            sleeper.assert_called_once_with(30.e-9)

    def test_processing_time_contains_read_exactly_once(self):
        raw = np.zeros((2, 44))
        raw[:, 2] = [30., 32.]
        trace = dict(runtime_ms=np.array([10., 7.]), read_ms=np.array([3., 3.]))
        np.testing.assert_array_equal(processing_ms(raw, trace), [40., 39.])

    def test_comparison_requires_cpu_input_and_calibration(self):
        base = dict(cpu=[0, 1], stream="same", calibration="same")
        verify_pair(base.copy(), base)
        for key, change in (("cpu", [12, 13]), ("stream", "other"), ("calibration", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_pair({**base, key: change}, base)

    def test_fixed_and_independent_acceptance(self):
        pose = np.eye(4)
        for policy in ("fixed", "each", "persistent"):
            self.assertFalse(MapActivation(policy).approved(pose, pose, False))
        self.assertFalse(MapActivation("fixed").approved(pose, pose, True))
        self.assertTrue(MapActivation("each").approved(pose, pose, True))

    def test_reprojection_requires_consecutive_consistency_at_robot(self):
        gate = MapActivation("persistent")
        native = np.eye(4)
        native[0, 3] = 12.
        rotation = se3_exp(np.array([0., 0., 0., 0., 0., .005]))
        fixed = native @ rotation @ inverse_transform(native)
        self.assertGreater(np.linalg.norm(fixed[:3, 3]), .05)
        for _ in range(4):
            self.assertFalse(gate.approved(native, fixed, True))
        self.assertFalse(gate.approved(native, rotation, True))
        self.assertFalse(gate.approved(native, rotation, False))
        self.assertEqual([gate.approved(native, rotation, True) for _ in range(3)], [False, False, True])
        gate.active = rotation
        self.assertFalse(gate.approved(native, rotation, True))

    def test_same_frame_effect_fails_prefix_audit(self):
        base = np.zeros((4, 44))
        measured = base.copy()
        measured[2, 28] = 1.
        at = np.array([False, False, True, False])
        with self.assertRaises(AssertionError):
            verify_prefix(measured, base, at)
        with self.assertRaises(AssertionError):
            verify_prefix(measured, base, np.zeros(4, bool))
        receipt = verify_prefix(measured, base, np.roll(at, -1))
        self.assertEqual(receipt["first_effect"], 2)
        self.assertEqual(receipt["identical_prefix"], 2)


class CorrespondenceTest(unittest.TestCase):
    def test_mutual_ratio_indices_and_insufficient_support(self):
        raw = np.array([[0.], [15.], [.2], [10.]], dtype=np.float32)
        target = np.array([[15.], [0.], [5.]], dtype=np.float32)
        src, dest = descriptor_indices(raw, target, False, .78)
        np.testing.assert_array_equal(src, [0, 1])
        np.testing.assert_array_equal(dest, [1, 0])
        self.assertEqual(len(descriptor_indices(raw, target[:1], False, .78)[0]), 0)

    def test_turn_clamp_cannot_replace_observable_component(self):
        known = np.array([.01, 0., 0., 0., 0., .02, .1, -.08, 0., 0., 0., 0.])
        step = bounded_component(known, np.array([0., .12, 0., 0., .25, 0.]))
        np.testing.assert_array_equal(step[[0, 5]], known[[0, 5]])
        np.testing.assert_array_equal(step[6:], known[6:])
        self.assertGreater(step[4], .01)
        self.assertLess(np.linalg.norm(step[:3]), .02)
        self.assertLess(np.linalg.norm(step[3:6]), .06)

    def test_history_must_predict_current_pixels(self):
        rng = np.random.default_rng(340)
        camera = PinholeCamera(320., 320., 256., 256.)
        world = rng.uniform([-1., -.8, 2.], [1., .8, 5.], (96, 3))
        prior = se3_exp(np.array([.05, .02, 0., 0., .02, 0.]))
        extrinsic = se3_exp(np.array([.1, .02, 0., 0., .1, 0.]))
        pixel = camera.project(transform_points(inverse_transform(extrinsic), world))
        historical = camera.project(transform_points(inverse_transform(prior @ extrinsic), world))
        history = [(10, prior @ extrinsic, historical, world)]
        obs = Observation(20, np.eye(4), extrinsic, None, None, None, "test", 10, 10)
        state = _Guard(np.zeros(6), np.eye(6), np.eye(6)[:, [2, 3, 4]], np.eye(6)[:, [0, 1, 5]])
        shift = np.array([.03, -.023, 0., 0., 0., .009])
        p = se3_exp(shift)

        def assess(measured):
            return optimize(camera, obs, p, np.zeros(6), state, measured, world, True, history)

        step, good = assess(pixel)
        self.assertGreater(good, 120)
        np.testing.assert_allclose(step[ORDER], -shift, atol=.0004)
        bad, count = assess(pixel+np.array([14., -9.]))
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(bad, np.zeros(6))


class FeedbackTest(unittest.TestCase):
    def test_extrinsic_right_jacobian_matches_central_difference(self):
        x = np.array([[.2, .6, 2.8], [-.5, .32, 3.4]])
        extrinsic = se3_exp(np.array([.13, -.05, .06, .5, .22, -.38]))
        world = transform_points(extrinsic, x)
        actual = reprojection_rows(x, extrinsic, 351.)

        def propagate(v):
            q = transform_points(inverse_transform(se3_exp(v[ORDER]) @ extrinsic), world)
            return q[:, :2]/q[:, 2:]*351.

        for i, v in enumerate(np.eye(6)*1.e-6):
            expected = (propagate(v)-propagate(-v))/2.e-6
            np.testing.assert_allclose(actual[:, :, i], expected, atol=2.e-7)

    def test_sweep_slope_jacobian_respects_signed_beam_time(self):
        rays, _ = sample_scan(*_scan())
        normal = np.broadcast_to([.4, -.8, .2], rays.x.shape)
        j = plane_rows(rays.x, normal)[:, ORDER]*rays.relative_time[:, None]
        for i, v in enumerate(np.eye(6)*1.e-6):
            delta = rays.warp(v).x-rays.warp(-v).x
            expected = np.einsum("ij,ij->i", normal, delta)/2.e-6
            np.testing.assert_allclose(expected, j[:, i], atol=1.e-8)

    def test_start_of_one_sweep_matches_previous_end(self):
        terms = [linearize(_m(i), np.ones(60, bool), None, True) for i in (1, 2)]
        nodes = [Node("rev", i*100_000_000, np.eye(4), np.eye(4), x) for i, x in enumerate(terms)]
        self.assertEqual(len(recent(nodes[:1], nodes[1], adjacent=True)), 2)
        step = np.zeros(24)
        step[12:18] = [.01, .03, .0, -.02, .04, .05]
        step[18:24] = step[12:18]
        ordinary, _ = edge_terms(nodes)
        stitched, _ = edge_terms(nodes, True)
        self.assertGreater(step @ ordinary @ step, 1.)
        np.testing.assert_allclose(stitched @ step, 0., atol=1.e-10)
        nodes[1] = replace(nodes[1], stamp_ns=200_000_000)
        np.testing.assert_array_equal(edge_terms(nodes, True)[0], edge_terms(nodes)[0])

    def test_shared_prior_once_and_schur_agrees_with_dense(self):
        for motion in (False, True):
            terms = [linearize(_m(i), np.ones(60, bool), None, motion) for i in (1, 2, 3)]
            nodes = [Node("rev", (i+1)*100_000_000, np.eye(4), np.eye(4), t) for i, t in enumerate(terms)]
            h, g, cross, diagonal, bias, shared = joint_blocks(nodes)
            np.testing.assert_allclose(diagonal, 1/.003**2+3*10/.01**2)
            self.assertEqual(shared, 6)
            dense = np.block([[h, cross], [cross.T, np.diag(diagonal)]])
            actual, _, rms = solve(nodes)
            state = -np.linalg.solve(dense, np.r_[g, bias])
            np.testing.assert_allclose(actual, state[len(h)-len(actual):len(h)], atol=1.e-12)
            self.assertAlmostEqual(rms, np.mean(state[len(h):]**2)**.5)

    def test_revision_and_observation_cannot_cross(self):
        a = Node("prior", 100, np.eye(4), np.eye(4), None)
        with self.assertRaisesRegex(ValueError, "不同地图"):
            joint_blocks([a, replace(a, revision="next", stamp_ns=300)])
        with self.assertRaisesRegex(ValueError, "二次"):
            joint_blocks([a, a])

    def test_window_discards_old_and_near_duplicates(self):
        nodes = [Node("one", 100_000_000*i, np.eye(4), np.eye(4), None) for i in range(18)]
        hist = recent(nodes[:-1], nodes[-1])
        self.assertEqual([z.stamp_ns for z in hist], [500_000_000, 900_000_000, 1_300_000_000, 1_700_000_000])

    def test_weak_directions_separate_alarm_from_projection(self):
        w = np.eye(6)
        alarm, guard = split_guard(_Guard(np.array([0., 1., 4., 90., 180., 400.]), w, w[:, :2], w[:, 2:]))
        self.assertEqual(alarm.weak_basis_Uw.shape[1], 3)
        self.assertEqual(guard.weak_basis_Uw.shape[1], 1)
        c = linearize(_m(1), np.ones(60, bool), guard, True)
        np.testing.assert_array_equal(c.cross[[0, 6]], 0.)
        self.assertEqual(c.g[0], 0.)
        self.assertEqual(c.g[6], 0.)
        step = np.ones(12)
        no_visual = present_step(step, guard, None)
        np.testing.assert_array_equal(no_visual[[0, 6]], 0.)
        observed = present_step(step, guard, np.eye(6)*1.e9)
        self.assertGreater(observed[0], .99)
        self.assertEqual(observed[6], 0.)

    def test_robust_motion_estimation_rejects_outliers(self):
        rng = np.random.default_rng(25)
        data = rng.standard_normal((40, 2, 2))*200.
        truth = np.array([.015, -.024])
        r = -data @ truth
        r[::6] += 52.
        np.testing.assert_allclose(robust_increment(data, r, 19), truth, atol=5.e-5)

    def test_window_selection_requires_new_evidence(self):
        model = SimpleNamespace(check=lambda pose, rays, mode: (np.full(len(rays.x), abs(pose[0, 3]-.01)),
                                                              np.ones(len(rays.x), bool)))
        rays, _ = sample_scan(*_scan())
        args = model, np.eye(4), rays, "all", np.zeros(12)
        step = np.zeros(12)
        self.assertFalse(prefer_window(*args, step))
        step[3] = .01
        self.assertTrue(prefer_window(*args, step))
        step[3] = -.01
        self.assertFalse(prefer_window(*args, step))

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
        model = CausalFeedback(None, config, ARMS["sweep"], initial=initial)
        obs = Observation(100, np.eye(4), np.eye(4), None, None, None, "gap", -1, 10)
        pose, decision = model.update(obs)
        self.assertEqual(decision.state, "gap")
        self.assertFalse(decision.applied)
        np.testing.assert_array_equal(pose, initial)
        with self.assertRaises(ValueError):
            model.update(obs)
        with self.assertRaises(ValueError):
            model.update(replace(obs, stamp_ns=101, max_event=11))
