"""CPU protocol, source freshness and continuous native-SCAN following checks."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embodied_navigation.simulation.dynanav.pct_scan_waypoints import (
    ContinuousScanFollower, PctScanWaypointTracker, atomic_json,
)


class ContinuousScanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.box = Path(self.tmp.name)
        self.identity = dict(run_id="run", seq=1, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio")
        self.follower = ContinuousScanFollower(self.box, self.identity, [4., 0., 0.],
            speed=1., motion_end=100.)

    def path(self, points=None, **changes):
        row = dict(version=1, **self.identity, revision=0, status="tracking",
            source_stamp_s=10., points_xyz_m=points if points is not None else [[i * .1, 0., 0.] for i in range(41)],
            provenance=dict(global_planner="native_PCT_Astar", local_planner="native_SCAN"))
        row.update(changes)
        atomic_json(self.box / "planner_path.json", row)

    def test_dense_path_samples_never_trigger_intermediate_stops(self):
        self.path()
        for i in range(36):
            command = self.follower.tick(10. + i * .1, [i * .1, 0., 0.], 0., .3, 0.)
            self.assertGreater(command[0], 0.)
            self.assertEqual(self.follower.phase, "cruise")
        self.assertFalse(self.follower.arrived)
        self.assertFalse(any(e["event"] == "entered_corner_capture" for e in self.follower.events))

    def test_local_path_tail_is_not_goal_and_does_not_extrapolate(self):
        self.path([[0., 0., 0.], [.5, 0., 0.]])
        self.assertGreater(self.follower.tick(10., [.1, 0., 0.], 0., .2, 0.)[0], 0.)
        self.assertEqual(self.follower.tick(10.1, [.5, 0., 0.], 0., .2, 0.), [0., 0., 0.])
        self.assertFalse(self.follower.arrived)
        self.path([[.4, 0., 0.], [1.5, 0., 0.]], revision=1)
        self.assertGreater(self.follower.tick(10.2, [.5, 0., 0.], 0., .2, 0.)[0], 0.)

    def test_request_accepted_before_map_path_exists(self):
        self.assertEqual(self.follower.tick(10., [0., 0., 0.], 0., 0., 0.), [0., 0., 0.])
        self.assertEqual(self.follower.phase, "planning")
        self.assertIsNone(self.follower.failure)
        request = json.loads((self.box / "planner_request.json").read_text())
        self.assertEqual(request["goal_xyz_m"], [4., 0., 0.])

    def test_wrong_sequence_frame_or_non_native_path_never_drives(self):
        for changes in (dict(seq=2), dict(frame_id="truth"), dict(provenance={"local_planner":"mock"}),
                        dict(points_xyz_m=[[0., 0., 0.], [float("inf"), 0., 0.]])):
            # Nonfinite test cannot use strict atomic writer, simulates malformed producer bytes.
            if "points_xyz_m" in changes:
                (self.box / "planner_path.json").write_text(json.dumps(dict(version=1, **self.identity,
                    revision=0, status="tracking", provenance={"local_planner":"native_SCAN"}, **changes)))
            else:
                self.path(**changes)
            self.assertEqual(self.follower.tick(10., [0., 0., 0.], 0., 0., 0.), [0., 0., 0.])

    def test_final_goal_requires_height_and_measured_stop_dwell(self):
        self.path()
        self.follower.tick(10., [3.9, 0., .5], 0., 0., 0.)
        self.assertFalse(self.follower.arrived)
        for t in (10.1, 10.4):
            self.follower.tick(t, [3.9, 0., 0.], 0., 0., 0.)
            self.assertFalse(self.follower.arrived)
        self.follower.tick(10.7, [3.9, 0., 0.], 0., 0., 0.)
        self.assertTrue(self.follower.arrived)

    def test_spline_replacement_keeps_one_goal_and_forward_motion(self):
        self.path()
        first = self.follower.tick(10., [1., 0., 0.], 0., .2, 0.)
        self.path([[.9, 0., 0.], [2., .1, 0.], [4., 0., 0.]], revision=1)
        second = self.follower.tick(10.1, [1.02, 0., 0.], 0., .2, 0.)
        self.assertGreater(first[0], 0.)
        self.assertGreater(second[0], 0.)
        self.assertEqual(self.follower.revision, 1)
        self.assertLessEqual(abs(second[2]), .15)

    def test_native_emergency_hold_invalidates_previously_executable_path(self):
        self.path()
        self.assertGreater(self.follower.tick(10., [.1, 0., 0.], 0., .2, 0.)[0], 0.)
        self.path(status="hold", reason="native_scan_emergency_stop", revision=1)
        self.assertEqual(self.follower.tick(10.1, [.12, 0., 0.], 0., .2, 0.), [0., 0., 0.])
        self.assertIsNone(self.follower.points)
        self.path(revision=2)
        self.assertGreater(self.follower.tick(10.2, [.12, 0., 0.], 0., .2, 0.)[0], 0.)

    def test_planner_failure_closes_without_a_straight_line_fallback(self):
        self.path(status="failed", reason="pct_no_route")
        self.assertEqual(self.follower.tick(10., [0., 0., 0.], 0., 0., 0.), [0., 0., 0.])
        self.assertEqual(self.follower.failure, "planner_pct_no_route")


class PctScanMailboxTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.box = Path(self.tmp.name) / "run" / "mailbox"
        self.profile = dict(slam_pose_source="livo_post_vio", speed_mps=1., motion_end_s=200.,
            interactive_mailbox=str(self.box))
        self.adapter = PctScanWaypointTracker(self.profile)

    def request(self, seq=1, action="goto", **extra):
        payload = dict(version=1, run_id="run", seq=seq, action=action,
            pose_source="livo_post_vio", goal_xyz_m=[4., 0., 0.])
        payload.update(extra)
        self.adapter._handle_request(payload)

    def tick(self, stamp=10., **changes):
        args = dict(current_sim_s=stamp, odom_stamp_s=stamp, position=[0., 0., 0.],
            quat_wxyz=[1., 0., 0., 0.], estimated_velocity=None, measured_yaw_rate=0.,
            ready=True, now_wall=stamp, arrival_wall=stamp, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio")
        args.update(changes)
        return self.adapter.tick(**args)

    def path(self):
        request = json.loads((self.box / "planner_request.json").read_text())
        atomic_json(self.box / "planner_path.json", dict(request, revision=1, status="tracking",
            points_xyz_m=[[0., 0., 0.], [4., 0., 0.]], provenance={"local_planner":"native_SCAN"}))

    def test_same_native_receipts_but_planner_execution_source(self):
        self.request()
        self.assertEqual(self.tick()[0], [0., 0., 0.])
        self.path()
        command, receipt = self.tick(10.1)
        self.assertGreater(command[0], 0.)
        self.assertEqual(receipt["controller"], "pct_global_scan_local")
        self.assertFalse(receipt.get("ground_truth_navigation", False))
        observation = json.loads(self.adapter.observation_path.read_text())
        self.assertEqual(observation["command"]["source"], "pct_global_scan_local")

    def test_stale_pose_zeroes_even_with_good_native_path(self):
        self.request(); self.tick(); self.path()
        self.assertGreater(self.tick(10.1)[0][0], 0.)
        command, receipt = self.tick(10.1, current_sim_s=10.4, now_wall=10.4)
        self.assertEqual(command, [0., 0., 0.])
        self.assertEqual(receipt["reason"], "stale_sim_odometry")

    def test_native_hold_revokes_cached_command_even_on_duplicate_pose(self):
        self.request(); self.tick(); self.path()
        self.assertGreater(self.tick(10.1)[0][0], 0.)
        payload = json.loads((self.box / "planner_path.json").read_text())
        atomic_json(self.box / "planner_path.json", dict(payload, revision=2, status="hold"))
        command, receipt = self.tick(10.1, current_sim_s=10.11, now_wall=10.11)
        self.assertEqual(command, [0., 0., 0.])
        self.assertFalse(receipt["distinct_measurement"])

    def test_cancel_and_stop_clear_execution_without_external_velocity(self):
        self.request(); self.tick(); self.path(); self.tick(10.1)
        self.request(2, "cancel")
        self.assertEqual(self.tick(10.2)[0], [0., 0., 0.])
        self.assertIsNone(self.adapter.active_waypoint)
        self.request(3, "stop")
        self.assertEqual(self.tick(10.3)[0], [0., 0., 0.])
        self.assertEqual(self.adapter.terminal_reason, "interactive_stop")

    def test_post_vio_only(self):
        with self.assertRaises(ValueError):
            PctScanWaypointTracker(dict(self.profile, slam_pose_source="lio_estimate"))

    def test_direct_maneuver_executes_without_pct_scan_and_completes(self):
        # No planner_path.json or SCAN clearance reply exists; maneuver must still execute directly.
        self.request(
            1, "maneuver",
            body_forward_mps=-0.35, body_lateral_mps=0.0, yaw_rate_rps=0.15,
            duration_s=1.0, ttl_s=30.0, created_wall_s=10.0,
        )
        cmd, receipt = self.tick(10.0)
        self.assertEqual(cmd, [-0.35, 0.0, 0.15])
        self.assertEqual(receipt["status"], "tracking")
        self.assertEqual(receipt["reason"], "maneuver_recovery")
        self.assertEqual(self.adapter.phase, "maneuver")
        obs = json.loads(self.adapter.observation_path.read_text())
        self.assertEqual(obs["waypoints"]["active_action"], "maneuver")
        self.assertEqual(obs["maneuver_action"]["command"], [-0.35, 0.0, 0.15])

        # Mid-maneuver still commands direct recovery velocity
        cmd_mid, _ = self.tick(10.5)
        self.assertEqual(cmd_mid, [-0.35, 0.0, 0.15])

        # At duration_s elapsed (sim_s = 11.0), stops cleanly and emits maneuver_complete
        cmd_end, receipt_end = self.tick(11.0)
        self.assertEqual(cmd_end, [0.0, 0.0, 0.0])
        self.assertEqual(receipt_end["status"], "idle")
        self.assertEqual(receipt_end["reason"], "maneuver_complete")
        receipts = [json.loads(line) for line in self.adapter.receipts_path.read_text().splitlines()]
        self.assertEqual([r["event"] for r in receipts], ["maneuver_accepted", "maneuver_complete"])
        self.assertAlmostEqual(receipts[-1]["elapsed_sim_s"], 1.0, places=6)

    def test_direct_maneuver_cancel_and_bounds_rejection(self):
        # Out-of-bounds duration is rejected
        self.request(
            1, "maneuver",
            body_forward_mps=-0.35, body_lateral_mps=0.0, yaw_rate_rps=0.0,
            duration_s=5.0, ttl_s=30.0, created_wall_s=10.0,
        )
        cmd_rej, _ = self.tick(10.0)
        self.assertEqual(cmd_rej, [0.0, 0.0, 0.0])
        receipts = [json.loads(line) for line in self.adapter.receipts_path.read_text().splitlines()]
        self.assertEqual(receipts[-1]["event"], "request_rejected")
        self.assertEqual(receipts[-1]["reason"], "invalid_duration_s")

        # Valid maneuver cancelled cleanly before completion
        self.request(
            2, "maneuver",
            body_forward_mps=-0.30, body_lateral_mps=0.0, yaw_rate_rps=-0.10,
            duration_s=1.5, ttl_s=30.0, created_wall_s=10.1,
        )
        self.assertEqual(self.tick(10.1)[0], [-0.30, 0.0, -0.10])
        self.request(3, "cancel")
        cmd_cancel, _ = self.tick(10.2)
        self.assertEqual(cmd_cancel, [0.0, 0.0, 0.0])
        self.assertEqual(self.adapter.phase, "idle")
        receipts = [json.loads(line) for line in self.adapter.receipts_path.read_text().splitlines()]
        self.assertIn("action_cancelled", [r["event"] for r in receipts])
        self.assertEqual(receipts[-1]["event"], "cancel_accepted")

    def test_smooth_cornering_route_control_and_command_bounds_whitelist(self):
        # 通过配置开启平滑弧线转弯后，45° 误差应保持前向速度且允许超出 0.15 rad/s。
        follower = ContinuousScanFollower(
            self.box,
            dict(run_id="run", seq=1, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"),
            [4., 0., 0.],
            speed=.85,
            motion_end=100.,
            route_yaw_rate_rps=.50,
            route_lateral_mps=.12,
            smooth_turn_max_error_rad=math.radians(60.0),
            route_yaw_kp=1.0,
            lookahead_m=.55,
        )
        atomic_json(self.box / "planner_path.json", dict(
            version=1, run_id="run", seq=1, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio", revision=0, status="tracking", source_stamp_s=10.,
            points_xyz_m=[[i * .1, 0., 0.] for i in range(41)],
            provenance=dict(global_planner="native_PCT_Astar", local_planner="native_SCAN"),
        ))
        cmd_45 = follower.tick(10., [0., 0., 0.], -math.radians(45.0), .3, 0.)
        self.assertGreater(cmd_45[0], .1)
        self.assertGreater(abs(cmd_45[2]), .15)
        self.assertLessEqual(abs(cmd_45[2]), .50 + 1e-6)
        self.assertLessEqual(abs(cmd_45[1]), .12 + 1e-6)
        # 75° 大角度误差应原地停前只转向。
        cmd_75 = follower.tick(10.1, [0., 0., 0.], -math.radians(75.0), .1, 0.)
        self.assertEqual(cmd_75[0], 0.)
        self.assertAlmostEqual(cmd_75[2], .50, places=6)

        # 验证 PctScanWaypointTracker 仅更新既有 command_bounds 白名单键。
        configured = PctScanWaypointTracker(dict(
            self.profile,
            route_control=dict(
                route_yaw_rate_rps=.50,
                route_lateral_mps=.12,
                smooth_turn_max_error_deg=60.0,
                route_yaw_kp=1.0,
                lookahead_m=.55,
            ),
        ))
        expected_keys = {"forward_mps", "lateral_mps", "yaw_rate_rps", "maneuver_yaw_rate_rps", "route_yaw_rate_rps"}
        self.assertEqual(set(configured.parameters["command_bounds"].keys()), expected_keys)
        self.assertAlmostEqual(configured.parameters["command_bounds"]["route_yaw_rate_rps"], .50)
        self.assertAlmostEqual(configured.parameters["command_bounds"]["lateral_mps"], .12)

    def test_brief_invalidation_keeps_stall_timer_while_long_outage_resets(self):
        # 短时单帧测量抖动不得清空 stall 锚点，避免顶障卡死永远无法触发。
        follower = ContinuousScanFollower(
            self.box,
            dict(run_id="run", seq=1, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"),
            [4., 0., 0.],
            speed=.85,
            motion_end=100.,
        )
        atomic_json(self.box / "planner_path.json", dict(
            version=1, run_id="run", seq=1, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio", revision=0, status="tracking", source_stamp_s=10.,
            points_xyz_m=[[i * .1, 0., 0.] for i in range(41)],
            provenance=dict(global_planner="native_PCT_Astar", local_planner="native_SCAN"),
        ))
        follower.tick(10.0, [0., 0., 0.], 0., .01, 0.)
        follower.invalidate_measurement()
        follower.tick(10.02, [0., 0., 0.], 0., .01, 0.)
        follower.tick(18.05, [0., 0., 0.], 0., .01, 0.)
        self.assertEqual(follower.failure, "route_low_progress_stall")

        # 超过 1.5s 的真实断流中断应重置 stall 锚点，不误报卡滞。
        follower2 = ContinuousScanFollower(
            self.box,
            dict(run_id="run", seq=1, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"),
            [4., 0., 0.],
            speed=.85,
            motion_end=100.,
        )
        follower2.tick(10.0, [0., 0., 0.], 0., .01, 0.)
        follower2.invalidate_measurement()
        follower2.tick(12.0, [0., 0., 0.], 0., .01, 0.)
        self.assertIsNone(follower2.failure)
        follower2.tick(18.5, [0., 0., 0.], 0., .01, 0.)
        self.assertIsNone(follower2.failure)

    def test_p0_speed_limit_internal_only_spline_expiry_and_swept_wall_brake(self):
        # 1) speed_limit_mps 仅在进程内生效，不写入 receipts.jsonl。
        tracker = PctScanWaypointTracker(self.profile)
        request = dict(
            version=1,
            run_id=tracker.run_id,
            seq=1,
            action="goto",
            goal_xyz_m=[3., 0., 0.],
            speed_limit_mps=0.25,
            pose_source=tracker.pose_source,
        )
        tracker._handle_request(request, now_wall=1.0)
        receipts_txt = tracker.receipts_path.read_text(encoding="utf-8")
        self.assertNotIn("speed_limit_mps", receipts_txt)
        created = tracker._create_tracker(
            {"seq": 1, "goal_xyz_m": [3., 0., 0.]},
            np.array([0., 0., 0.]),
            {"frame_id": "camera_init", "child_frame_id": "body"},
        )
        self.assertAlmostEqual(created.speed, 0.25, places=6)

        # 2) 零时间戳 trajectory_start_time 必须拒收；样条时间窗超时超过 1.0s 立即失效。
        follower = ContinuousScanFollower(
            self.box,
            dict(run_id="run", seq=2, frame_id="camera_init", child_frame_id="body", pose_source="livo_post_vio"),
            [4., 0., 0.],
            speed=.70,
            motion_end=100.,
            smooth_turn_max_error_rad=math.radians(35.0),
        )
        atomic_json(self.box / "planner_path.json", dict(
            version=1, run_id="run", seq=2, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio", revision=0, status="tracking", source_stamp_s=10.,
            points_xyz_m=[[i * .1, 0., 0.] for i in range(41)],
            sample_times_s=[i * 0.1 for i in range(41)],
            provenance=dict(global_planner="native_PCT_Astar", local_planner="native_SCAN", trajectory_start_time=[0, 0]),
        ))
        self.assertEqual(follower.tick(10.0, [0., 0., 0.], 0., .01, 0.), [0., 0., 0.])
        self.assertIsNone(follower.points)

        atomic_json(self.box / "planner_path.json", dict(
            version=1, run_id="run", seq=2, frame_id="camera_init", child_frame_id="body",
            pose_source="livo_post_vio", revision=1, status="tracking", source_stamp_s=10.,
            points_xyz_m=[[i * .1, 0., 0.] for i in range(41)],
            sample_times_s=[i * 0.1 for i in range(41)],
            provenance=dict(global_planner="native_PCT_Astar", local_planner="native_SCAN", trajectory_start_time=[10, 0]),
        ))
        # 大偏航 (>=0.25 rad) 且横向偏离 (>=0.15 m) 应压降前向速度。
        cmd_grazing = follower.tick(10.5, [0.5, 0.25, 0.], -0.35, .1, 0.)
        self.assertLess(cmd_grazing[0], 0.45)
        # 超过 sample_times[-1] + 1.0 (=15.0s) 应失效路径并返回零速。
        cmd_expired = follower.tick(15.5, [0.5, 0., 0.], 0., .1, 0.)
        self.assertEqual(cmd_expired, [0., 0., 0.])
        self.assertIsNone(follower.points)


if __name__ == "__main__":
    unittest.main()
