"""覆盖因果坐标换算、暂停条件、实际控制读数和独立地图评分。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory
from embodied_navigation.simulation.dynanav.pct_scan_worker import (
    BACKEND_POSE_SOURCE, VIO, check_alignment_topic, compute_backend_correction, past_alignment,
)

_EXPERIMENTS = Path(__file__).resolve().parents[2]/"experiments"
_SURFACE_MODULES = (
    "surface-navigation", "continuous-surface-feedback", "isaac-robot-reconstruction", "isaac-surface-reconstruction")
sys.path[:0] = [str(_EXPERIMENTS/name) for name in _SURFACE_MODULES]
try:
    from control_effects import axes_mm, braking, reference_counts, motion_effects
    from decision_clock import idle
    from paired_views import level_target
    from cross_score import common_pose
    from score_drive import control_stats, describe_actions, heading_errors, intervals, measured_positions, segment_times
    from pose_continuity import SurfaceSupport, blend_anchor
    from tracking_clock import TrackingPair, recent_anchor
    from verify_drive import planner_alignment, relative_age
finally:
    del sys.path[:len(_SURFACE_MODULES)]


class AttributionTests(unittest.TestCase):
    def test_along_track_and_brake_are_independent(self):
        poses = np.stack([pose_from_xyz_yaw([0, y, 0]) for y in (0, .5, .7, .8)])
        reported = poses[:, :3, 3]+[.03, -.04, .02]
        output = axes_mm(reported, poses, np.array([False, True, False, True]))
        for key, value in zip(("along", "lateral", "vertical", "xy"), (40., 30., 20., 50.)):
            self.assertAlmostEqual(output[key]["rms"], value)
        nav = dict(segments=[dict(seq=1, begin=1., end=3., xy_mm=200.), dict(seq=2)])
        goals = [dict(event="waypoint_reached", goal_xyz_m=[0, 1, 0], seq=1)]
        stats = braking(nav, goals, np.arange(4), np.array(["idle", "brake", "brake", "idle"]), poses, reported)
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]["actual_mm"], 500.)
        self.assertEqual(stats[0]["end_mm"], 200.)

    def test_consumed_local_trajectory_count(self):
        p = dict(scan_process_id=7, trajectory_id=2, trajectory_start_time=[1, 0])
        a = dict(seq=4, provenance=p)
        b = dict(seq=4, provenance=dict(p, trajectory_start_time=[1, 10]))
        c = dict(seq=7, provenance=p)
        self.assertEqual(reference_counts([a, a, b, c]), {4: 2, 7: 1})

    def test_hold_uses_actual_anchor_instead_of_nearest_pose(self):
        poses = np.stack([pose_from_xyz_yaw([x, 0, 0]) for x in (.14, .23, .31)])
        streams = dict(post=poses, anchor=poses, inertial=poses, tracking=poses)
        clocks = np.array([[100, 0, 0], [110, 0, 0], [120, 1, 1]])
        moving = np.array([False, True, True])
        times = np.array([100, 110, 120])
        score = motion_effects(clocks, streams, times, moving, poses)
        self.assertAlmostEqual(score["post"]["mean"], 85.)
        self.assertEqual(score["tracking"]["rms"], 0.)
        with self.assertRaises(AssertionError):
            motion_effects(clocks, streams, times-1, moving, poses)


class ProfileTests(unittest.TestCase):
    def test_optional_profile_freezes_only_selected_control_wiring(self):
        """只执行启动器配置阶段，校验未传参数和四种控制源各自的冻结结果。"""
        command = """
set -e
PROJECT_DATA_ROOT=$1
CALLER_PWD=$PWD
shift
source scripts/dynanav/exploration_config.sh "$@"
# 将启动器的预检日志与下方待比对的逐项参数分流。
freeze_exploration_config >&2
CAPTURE_POSE_SOURCE=livo_post_vio
CAPTURE_ODOM_TOPIC=/dynanav/rtx_livo/post_vio_odometry
PLANNER_POSE_ARGS=()
[[ -z "$SURFACE_PROFILE" ]] || select_surface_pose
printf '%s\\n' "$CAPTURE_POSE_SOURCE" "$CAPTURE_ODOM_TOPIC" "${PLANNER_POSE_ARGS[@]}"
printf '%s\\n' "${EXTRA_CAPTURE_ARGS[@]}" "${OBSERVER_PREFIX[@]}"
"""
        raw = "/dynanav/rtx_livo/post_vio_odometry"
        for control in (None, "native", "anchor", "tracking", "inertial"):
            with self.subTest(control=control), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run = root / "test run"
                run.mkdir()
                args = ["bash", "-c", command, "config", tmp, str(run), "--until-stopped"]
                if control:
                    profile = root / "surface input.json"
                    profile.write_text(json.dumps(dict(control=control)))
                    args.extend(["--surface-profile", str(profile)])
                result = subprocess.run(args, cwd=_EXPERIMENTS.parent, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                expected = ["livo_post_vio", raw]
                if control not in (None, "native"):
                    odom = "/dynanav/surface/" + control
                    align = raw if control == "inertial" else "/dynanav/surface/anchor"
                    expected = [BACKEND_POSE_SOURCE, odom, "--pose-source", BACKEND_POSE_SOURCE,
                                "--vio-topic", odom, "--raw-vio-topic", raw, "--alignment-topic", align]
                expected.append("--until-stopped")
                overlay = run / "configuration" / "experiment.json"
                if control:
                    expected.extend(["--experiment", str(overlay), "env", "FASTLIVO_REPLAY_RELIABLE=1"])
                    self.assertIs(json.loads(overlay.read_text())["reliable_source_writers"], True)
                else:
                    self.assertFalse(overlay.exists())
                    self.assertFalse((run / "configuration" / "surface.json").exists())
                self.assertEqual(result.stdout.splitlines(), expected)

    def test_console_propagates_launch_and_parking_failures(self):
        entry = _EXPERIMENTS/"surface-navigation"/"console.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root/"experiments"/"surface-navigation"
            sop = root/".agents"/"skills"/"dynanav-explore"/"scripts"
            trial.mkdir(parents=True)
            sop.mkdir(parents=True)
            (sop/"dynanav_sop.py").write_text("import sys\nraise SystemExit(13 if 'unverified' in sys.argv[4] else 1)")
            (trial/"decision_clock.py").write_text("raise SystemExit(2)")
            for name, code, expected in (("failed", 7, 7), ("unparked", 0, 1), ("unverified", 0, 13)):
                (trial/"drive.sh").write_text(f'mkdir -p "$1/$2"\nexit {code}\n')
                result = subprocess.run(["bash", str(entry), str(root/"work"), name, "80", "native",
                                         "-", "-", "-", "-", "-", "1"], cwd=root, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_frozen_transport_and_conflicting_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/"configuration").mkdir()
            profile = run/"input.json"
            writer = _EXPERIMENTS/"surface-navigation"/"sensor_writer.xml"
            profile.write_text(json.dumps(dict(control="tracking", sensor_writer=str(writer))))
            helper = _EXPERIMENTS/"surface-navigation"/"launcher.sh"
            command = """
set -e
RUN=$1
SURFACE_PROFILE=$2
TRUTH_POSE=$3
BACKEND_POSE=$4
CAPTURE_PREFIX=(timeout 10)
source "$5"
prepare_surface
printf '%s\\n' "$SURFACE_CONTROL" "${CAPTURE_PREFIX[@]}"
"""
            def attempt(truth, backend):
                return subprocess.run(["bash", "-c", command, "check", str(run), str(profile),
                                       truth, backend, str(helper)], capture_output=True, text=True)

            for a, b in (("true", "false"), ("false", "true")):
                self.assertEqual(attempt(a, b).returncode, 2)
            overlay = run/"configuration"/"experiment.json"
            overlay.write_text(json.dumps(dict(reference_depth_frames=7)))
            valid = attempt("false", "false")
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(overlay.read_text()),
                             dict(reference_depth_frames=7, reliable_source_writers=True))
            self.assertNotIn("reliable_source_writers", json.loads(profile.read_text()))
            target = run/"configuration"/writer.name
            self.assertEqual(target.read_bytes(), writer.read_bytes())
            self.assertEqual(valid.stdout.splitlines(), ["tracking", "timeout", "10", "env",
                                                          "FASTRTPS_DEFAULT_PROFILES_FILE="+str(target)])
            profile.write_text(json.dumps(dict(control="unknown")))
            self.assertEqual(attempt("false", "false").returncode, 2)
            profile.write_text(json.dumps(dict(control="tracking")))
            overlay.write_text(json.dumps(dict(reliable_source_writers=False)))
            self.assertNotEqual(attempt("false", "false").returncode, 0)
            self.assertEqual(json.loads(overlay.read_text()), dict(reliable_source_writers=False))


class AnchorTests(unittest.TestCase):
    def test_cloud_uses_latest_available_past_anchor(self):
        raw = pose_from_xyz_yaw([2., 3., 4.], .52)
        target = pose_from_xyz_yaw([-3., 1., .3], -.7)
        change = compute_backend_correction(target, raw)
        history = {200:np.eye(4), 400:raw, 300:change}
        self.assertIsNone(past_alignment(history, 199))
        np.testing.assert_allclose(past_alignment(history, 299) @ raw, raw)
        for stamp in (300, 399):
            np.testing.assert_allclose(past_alignment(history, stamp) @ raw, target, atol=1.e-10)

    def test_only_measured_backend_alignment(self):
        check_alignment_topic("livo_post_vio", None)
        check_alignment_topic(BACKEND_POSE_SOURCE, VIO)
        for source, topic in (("simulation_truth", VIO), (BACKEND_POSE_SOURCE, "relative"),
                              (BACKEND_POSE_SOURCE, "/dynanav/truth/control_odometry")):
            with self.assertRaises(ValueError):
                check_alignment_topic(source, topic)

    def test_cold_or_expired_anchor_does_not_refresh(self):
        self.assertTrue(recent_anchor(-5000, 0))
        self.assertTrue(recent_anchor(250_000_000, 500_000_000))
        for sim, wall in ((-5_000_000, 0), (250_000_001, 1), (0, -1), (50_000_000, 500_000_001)):
            self.assertFalse(recent_anchor(sim, wall))

    def test_flat_goal_does_not_extrapolate_tilt(self):
        change = pose_from_xyz_yaw([-.02, .014, -.263])
        change[:3, :3] = Rotation.from_euler("xy", [.0124, .0089]).as_matrix()
        goal = level_target([.48, 8.47], -.039, change)
        expected = np.linalg.inv(change) @ np.r_[goal, 1.]
        np.testing.assert_allclose(expected[:2], [.48, 8.47])
        self.assertAlmostEqual(goal[2], -.039)
        self.assertLess((change @ [.48, 8.47, -.032, 1.])[2], -.18)
        np.testing.assert_allclose(level_target([2., 7.], -.2, np.eye(4)), [2., 7., -.2])

    def test_pause_after_settled_idle_only(self):
        sample = dict(status="idle", pose=dict(fresh=True), command=dict(last_request=[0., 0., 0.]),
                      waypoints=dict(active_seq=None, queued=0))
        self.assertTrue(idle(sample))
        for update in (dict(status="tracking"), dict(waypoints=dict(active_seq=6, queued=0)),
                       dict(waypoints=dict(active_seq=None, queued=2)), dict(pose=dict(fresh=False)),
                       dict(command=dict(last_request=[.01, 0., 0.]))):
            self.assertFalse(idle(dict(sample, **update)))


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
        roots = [str(_EXPERIMENTS / name) for name in _SURFACE_MODULES]
        with patch.dict(sys.modules, modules), patch.object(sys, "path", roots + sys.path):
            import live_feed
            from feedback import ARMS, CausalFeedback, Decision

            initial = pose_from_xyz_yaw([2., -1., .1], .37)
            correction = pose_from_xyz_yaw([.016, -.009, 0.], .003) @ initial
            config = SimpleNamespace(DegeneracyGuardConfig=lambda: None)
            model = CausalFeedback(None, config, ARMS["sweep"], initial=initial)
            mount = dict(camera_optical_R_from_IMU=np.eye(3), camera_optical_translation_from_IMU=[-.3, 0., 0.],
                         lidar_translation_in_IMU=[0., 0., 0.], camera_intrinsics=[500., 500., 256., 256.])
            node = Node("surface_test")
            listener = live_feed.Listener(live_feed.LiveSurface(model, mount, 2304), node)
            exposure = []
            update = model.update

            def one_valid_surface(observation):
                exposure.append(observation.T_body_camera)
                if len(exposure) == 1:
                    model.correction = correction.copy()
                    return correction @ observation.native, Decision("accepted", applied=True)
                return update(observation)

            with patch.object(model, "update", one_valid_surface), patch.object(live_feed, "monotonic_ns", lambda: now):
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
            native = live_feed.pose_matrix(raw.pose.pose)
            transform = compute_backend_correction(live_feed.pose_matrix(anchors[-1].pose.pose), native)
            np.testing.assert_allclose(transform, initial, atol=1.e-12)
            for name, expected in (("inertial", native), ("tracking", initial @ native)):
                messages = node.publisher(name).messages
                self.assertEqual(len(messages), 461)
                self.assertEqual(live_feed.message_stamp_ns(messages[-1]), now)
                np.testing.assert_allclose(live_feed.pose_matrix(messages[-1].pose.pose), expected, atol=1.e-8)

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


class MeasurementTests(unittest.TestCase):
    def test_arrival_lag_compares_only_already_seen_imu(self):
        imu = np.array([[2, 10], [900000004, 20], [2100000000, 40]])
        clocks = np.array([[2, 1], [4, 10], [4, 30]])
        result = relative_age(imu, clocks)
        self.assertEqual(result["over_800ms"], 1)
        self.assertEqual(result["early"], 1)
        self.assertEqual(result["before_start"], 1)
        self.assertAlmostEqual(result["relative_ms"]["peak"], 900.)

    def test_actual_planner_alignment_is_causal(self):
        with tempfile.TemporaryDirectory() as f:
            root = Path(f)
            box = root/"capture"/"interactive"
            box.mkdir(parents=True)
            (root/"survey").mkdir()
            (box/"planner_worker_parameters.json").write_text(
                json.dumps(dict(vio_topic="/measured/control", alignment_topic="/measured/anchor")))
            pose = pose_from_xyz_yaw([.1, -.2, .4], yaw_rad=.01)
            np.savez(root/"survey"/"stream.npz", stamp_ns=[5], post=[np.eye(4)], anchor=[pose])
            (box/"planner_alignment.jsonl").write_text(json.dumps(
                dict(stamp_ns=5, transform=pose.tolist(), source="raw", target="world", child="imu")))
            log = box/"planner_scan_alignment.jsonl"
            log.write_text(json.dumps(dict(stamp_ns=7, anchor_ns=5)))
            self.assertEqual(planner_alignment(root, root, "tracking")["pairs"], 1)
            for stamp, origin in ((3, 5), (7, 6)):
                log.write_text(json.dumps(dict(stamp_ns=stamp, anchor_ns=origin)))
                with self.assertRaises(ValueError):
                    planner_alignment(root, root, "tracking")


class ScoringTests(unittest.TestCase):
    def test_control_time_and_measurement_time_are_different(self):
        truth = TruthTrajectory(np.array([0., 1.]), np.array([[0., 0., 0.], [1., 0., 0.]]),
                                Rotation.identity(2))
        times = np.array([.2, .3, .4])
        poses = truth.interpolate(times)
        stream = dict(stamp_ns=np.rint(times*1.e9).astype(np.int64), poses=poses)
        q = [dict(current_sim_s=s+.15, odom_stamp_s=s, aligned_position_xyz_m=[s, 0., 0.],
                  reason="pct_scan_cruise", phase="cruise", aligned_yaw_rad=0.) for s in times]
        result = control_stats(q, stream, truth, np.eye(4), np.eye(4))
        self.assertAlmostEqual(result["moving_mm"]["rms"], 150.)
        self.assertAlmostEqual(result["stamp_time_mm"]["rms"], 0.)
        peer = dict(stream, poses=truth.interpolate(times+.02))
        matched = control_stats(q, stream, truth, np.eye(4), np.eye(4), peer)
        self.assertAlmostEqual(matched["peer"]["moving_mm"]["rms"], 130.)
        self.assertEqual(matched["peer"]["fraction_lower_moving"], 1.)
        q[0]["aligned_yaw_rad"] = .1
        with self.assertRaises(AssertionError):
            control_stats(q, stream, truth, np.eye(4), np.eye(4))

    def test_heading_and_clear_intervals(self):
        poses = np.array([pose_from_xyz_yaw([0., 0., 0.], v) for v in (np.pi-.01, .25-np.pi)])
        self.assertAlmostEqual(heading_errors(poses[:1], poses[1:])[0], np.degrees(.26))
        rows = [dict(phase="yaw" if i < 6 else "idle", current_sim_s=i*.1, reason="test", stage=0,
                     target_yaw_rad=0., aligned_yaw_rad=0., rotation_space=dict(status=status))
                for i, status in enumerate(["clear", "clear", "unknown", "clear", "clear", "clear", "clear"])]
        actions = segment_times(rows)
        events = [dict(event="yaw_accepted", seq=5, completion=dict(yaw_completion_tolerance_rad=.1)),
                  dict(event="yaw_failed", seq=5, yaw_error_rad=0.)]
        describe_actions(actions, events, rows)
        self.assertAlmostEqual(actions[0]["close_clear_s"], .3)
        self.assertAlmostEqual(actions[0]["clear_fraction"], 5/6)
        with self.assertRaises(ValueError):
            describe_actions(actions, events[:1], rows)

    def test_cancelled_segment_is_never_reached(self):
        rows = [dict(phase=k, current_sim_s=s, stage=0, reason="test", command=[0., 0., 0.])
                for k, s in (("planning", .1), ("brake", .2), ("terminal", .4))]
        events = [dict(event="action_cancelled", seq=11, action="goto", reason="operator_stop")]
        steps = segment_times(rows)
        describe_actions(steps, events, rows)
        self.assertEqual(steps[0]["result"], "action_cancelled")
        self.assertAlmostEqual(sum(steps[0]["seconds"].values()), .3)
        self.assertEqual(steps[0]["failure"], "operator_stop")

    def test_reject_nearest_or_wrong_topic(self):
        poses = np.tile(np.eye(4), (2, 1, 1))
        with self.assertRaises(ValueError):
            measured_positions(np.array([15, 25]), poses, [24], [[0., 0., 0.]])
        with self.assertRaises(AssertionError):
            measured_positions(np.array([15, 25]), poses, [25], [[.001, 0., 0.]])

    def test_stationary_decision_time_is_separate(self):
        rows = [dict(phase=k, current_sim_s=s, stage=0, reason="test")
                for k, s in zip(("idle", "planning", "cruise", "brake", "idle", "yaw", "idle"),
                                (0., 4., 5., 6., 7., 30., 40.))]
        self.assertEqual([v["elapsed_s"] for v in segment_times(rows)], [3., 10.])

    def test_weak_support_is_not_a_single_continuous_interval(self):
        trace = np.array([(100, "support"), (200, "worse"), (300, "support"), (400, "support")],
                         dtype=[("stamp", "i8"), ("state", "U10")])
        self.assertEqual([v["count"] for v in intervals(trace, "support")], [1, 2])

    def test_first_pose_conversion_does_not_use_later_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/"model"
            query = Path(tmp)/"query"
            s = pose_from_xyz_yaw([.3, -2., .1], .47)
            t = pose_from_xyz_yaw([1.3, 2., -.1], 1.2)
            for path, pose in ((source, s), (query, t)):
                (path/"scoring").mkdir(parents=True)
                np.savez(path/"scoring"/"truth.npz", anchor=pose)
            np.testing.assert_allclose(common_pose(query, source) @ s, t, atol=1.e-12)
