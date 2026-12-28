"""社区传感器与在线邮箱的边界测试，不依赖 ROS 2 或图形卡。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.agent.adapters.street import (
    StreetGo2, StreetMeasurement, StreetView, lio_measurement, local_slice, stop_after_observation, street_measurement,
)
from embodied_navigation.agent.contracts.world import LocomotionActuatorPort, SensorPerceptionPort
from embodied_navigation.simulation.street.native_review import (
    confirmed_observation, contacts_without_floor, patrol_termination, review_native_motion,
)
from embodied_navigation.visualization.street_replay import LIO_CLOUD, LIO_ODOMETRY, RGB, exact_lio_frames


def sensor_header(frame, ns):
    return SimpleNamespace(frame_id=frame, stamp=SimpleNamespace(sec=7, nanosec=ns))


class NativeViewTests(unittest.TestCase):
    def test_interleaving_uses_sensor_stamp_not_bag_arrival_time(self):
        def item(topic, stamp):
            return topic, SimpleNamespace(header=sensor_header("相机", stamp)), stamp * 10

        rows = [item(RGB, 1), item(LIO_ODOMETRY, 1), item(RGB, 2), item(LIO_CLOUD, 1),
                item(LIO_CLOUD, 2), item(LIO_ODOMETRY, 2)]
        self.assertEqual([s for s, _ in exact_lio_frames(rows)], [7000000001, 7000000002])
        for bad in (rows[:-1], rows[1:], rows + rows[-1:], [item("/truth", 1)], rows[:2] + rows[3:]):
            with self.assertRaises(ValueError):
                list(exact_lio_frames(bad))

    def test_native_deskewed_cloud_has_one_inverse_pose_transform(self):
        half = 2 ** -0.5
        pose = SimpleNamespace(position=SimpleNamespace(x=10, y=20, z=1),
                               orientation=SimpleNamespace(x=0, y=0, z=half, w=half))
        odom = SimpleNamespace(header=sensor_header("dynanav_lio_map", 1), child_frame_id="go2_imu",
                               pose=SimpleNamespace(pose=pose))
        color = SimpleNamespace(header=sensor_header("go2_camera_optical", 1), encoding="rgb8",
                                width=1, height=1, step=3, data=bytes([15, 5, 6]))
        names = ("x", "y", "z", "normal_x", "normal_y", "normal_z", "intensity", "curvature")
        fields = [SimpleNamespace(name=n, datatype=7, offset=offset, count=1)
                  for n, offset in zip(names, (0, 4, 8, 16, 20, 24, 32, 36))]
        points = np.zeros((2, 12), dtype="<f4")
        points[:, :3] = [[10, 21, 1], [9, 20, 1]]
        points[1, 9] = 20
        cloud = SimpleNamespace(header=sensor_header("dynanav_lio_map", 1), fields=fields, width=2, height=1,
                                is_bigendian=False, row_step=96, point_step=48, data=points.tobytes())

        def convert():
            return lio_measurement(color, cloud, odom, [0.02, 0, -0.005])

        np.testing.assert_allclose(convert().xyz_m, [[1.02, 0, -0.005], [0.02, 1, -0.005]], atol=1e-9)
        np.testing.assert_allclose(convert().up_body, [0, 0, 1])
        for item, field, value in ((color.header.stamp, "nanosec", 0), (odom.header.stamp, "nanosec", 2),
                                   (odom, "child_frame_id", "ego_truth"), (fields[-1], "name", "ring"),
                                   (fields[1], "offset", 0), (cloud, "data", bytes(96))):
            old = getattr(item, field)
            setattr(item, field, value)
            with self.assertRaises(ValueError):
                convert()
            setattr(item, field, old)


def horizontal_scan():
    x, y = np.meshgrid(np.linspace(-3.5, 3.5, 75), np.linspace(-3.5, 3.5, 75))
    floor = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, -0.55)])
    return np.vstack([floor, [1.02, 2.06, 0.2], [-2.02, -0.62, 0.3], [np.nan, 3, 0]])


class StreetPortTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.mail = root / "interactive"
        self.mail.mkdir()
        self.native = StreetGo2(root)
        self.addCleanup(self.native.close)
        self.pose = dict(position_xyz_m=[0.5, 0.2, 0.01], yaw_rad=0.1, source="livo_post_vio",
                         map_frame="dynanav_lio_map", sensor_frame="go2_imu", stamp_ns=221, fresh=True)
        self.write_observation()

    def write_observation(self):
        value = dict(pose=dict(self.pose, actor_id=32), controller={"truth": [8, 7, 6]},
                     scoring="private", events=["accident"], waypoints={"action_epoch": 3})
        (self.mail / "observation.json").write_text(json.dumps(value))

    def test_live_mailbox_whitelist_and_preempt(self):
        self.assertIsInstance(self.native, SensorPerceptionPort)
        self.assertIsInstance(self.native, LocomotionActuatorPort)
        self.assertEqual(self.native.read_observation(), dict(pose=self.pose, action_epoch=3))
        first = self.native.submit_goto([2, -1, 0])
        second = self.native.submit_goto([1, 0, 0], preempt=True)
        self.assertEqual(first["pose_source"], "livo_post_vio")
        self.assertGreater(second["action_epoch"], first["action_epoch"])
        self.assertTrue(second["preempt"])
        self.assertEqual(self.native.submit_cancel()["action"], "cancel")
        self.assertEqual(self.native.submit_stop()["action"], "stop")
        with self.assertRaises(ValueError):
            self.native.submit_goto([1, 2])
        self.assertFalse(hasattr(self.native, "submit_maneuver"))

    def test_standing_observation_uses_fresh_measurements_and_matching_terminal_receipt(self):
        here = self.mail.parent
        self.assertIsNone(stop_after_observation(here, until_s=9))
        self.pose.update(stamp_ns=9_000_000_000, fresh=False)
        self.write_observation()
        self.assertIsNone(stop_after_observation(here, until_s=9))
        self.pose.update(fresh=True)
        self.write_observation()
        sent = stop_after_observation(here, until_s=9)
        self.assertEqual(sent["observation_ns"], 9_000_000_000)
        self.assertEqual(set(sent), {"run_id", "seq", "action_epoch", "observation_ns"})
        ack = dict(sent, run_continues=False)
        review = dict(stop_receipts=[ack], navigation={"stopped_and_parked_reported": False})
        self.assertFalse(confirmed_observation(sent, review))
        review["navigation"]["stopped_and_parked_reported"] = True
        self.assertTrue(confirmed_observation(sent, review))
        self.assertFalse(confirmed_observation(None, review))
        for key, bad in (("action_epoch", -1), ("seq", -1), ("run_id", "unrelated")):
            self.assertFalse(confirmed_observation(dict(sent, **{key: bad}), review))
        ack["run_continues"] = True
        self.assertFalse(confirmed_observation(sent, review))

    def test_patrol_deadline_never_claims_early_operator_stop_or_budget_as_its_own(self):
        capture = self.mail.parent
        review = dict(stop_receipts=[], navigation=dict(stopped_and_parked_reported=False))
        self.assertFalse(patrol_termination(capture, None, review)["patrol_stop_confirmed"])
        self.pose.update(stamp_ns=215_000_000_000)
        self.write_observation()
        sent = stop_after_observation(capture, until_s=215.)
        ack = dict(sent, run_continues=False)
        review["stop_receipts"].append(ack)
        self.assertFalse(patrol_termination(capture, sent, review)["patrol_stop_confirmed"])
        review["navigation"]["stopped_and_parked_reported"] = True
        due = patrol_termination(capture, sent, review)
        self.assertEqual(due["stop_source"], "measured_deadline")
        self.assertTrue(due["patrol_stop_confirmed"])
        self.assertFalse(patrol_termination(capture, dict(sent, seq=99), review)["patrol_stop_confirmed"])
        last = self.mail / "request.json"
        last.write_text(json.dumps(dict(action="stop", run_id=capture.name, seq=sent["seq"])))
        early = patrol_termination(capture, None, review)
        self.assertEqual(early["stop_source"], "operator")
        self.assertTrue(early["patrol_stop_confirmed"])
        for key, value in (("run_id", "elsewhere"), ("seq", 99), ("action_epoch", 21), ("action", "goto")):
            payload = dict(action="stop", run_id=capture.name, seq=sent["seq"])
            payload[key] = value
            last.write_text(json.dumps(payload))
            self.assertFalse(patrol_termination(capture, None, review)["patrol_stop_confirmed"])

    def test_no_privileged_or_nonfinite_pose(self):
        for key, value in (("source", "simulation_truth"), ("map_frame", "world"),
                           ("sensor_frame", "oracle"), ("yaw_rad", float("nan")),
                           ("position_xyz_m", [3, 5]), ("source", "unregistered_pose")):
            saved = self.pose[key]
            self.pose[key] = value
            self.write_observation()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.native.read_observation()
            self.pose[key] = saved

    def test_corrected_source_requires_explicit_consistent_frame(self):
        corrected = StreetGo2(self.mail.parent, backend_pose=True)
        self.addCleanup(corrected.close)
        with self.assertRaises(ValueError):
            corrected.read_observation()
        self.pose["source"] = "backend_corrected"
        self.write_observation()
        with self.assertRaises(ValueError):
            corrected.read_observation()
        self.pose["map_frame"] = "map"
        self.write_observation()
        with self.assertRaises(ValueError):
            self.native.read_observation()
        self.assertEqual(corrected.read_observation(), dict(pose=self.pose, action_epoch=3))
        self.assertEqual(corrected.submit_goto([1., 2., 3.])["pose_source"], "backend_corrected")

    def test_noise_profile_excludes_sensor_and_topic_changes(self):
        from embodied_navigation.simulation.street.native import freeze_imu

        folder = self.mail.parent
        (folder / "config").mkdir()
        profile = folder / "overrides.json"
        for value in ({"imu_topic": "/labels"}, {"gyr_cov": -1.}, {"gyr_cov": True},
                      {"ba_bg_est_en": 1}, {"imu_en": False}, {"extrinsic_T": [1., 2., 3.]}):
            profile.write_text(json.dumps(value))
            with self.subTest(value=value), self.assertRaises(ValueError):
                freeze_imu(folder, profile)

    def test_relative_turn_uses_native_yaw_and_epoch(self):
        left = self.native.submit_turn("TURN_LEFT", step_rad=0.3)
        right = self.native.submit_turn("TURN_RIGHT", step_rad=0.25, preempt=True)
        self.assertEqual(left["action"], "yaw")
        self.assertEqual(left["delta_yaw_rad"], 0.3)
        self.assertEqual(right["delta_yaw_rad"], -0.25)
        self.assertTrue(right["preempt"])
        self.assertGreater(right["action_epoch"], left["action_epoch"])
        for name, step in [("TURN", 0.1), ("TURN_LEFT", -1), ("TURN_RIGHT", float("nan"))]:
            with self.assertRaises(ValueError):
                self.native.submit_turn(name, step_rad=step)

    def test_budget_without_parking_is_reported_even_when_all_waypoints_reached(self):
        native = self.mail.parent
        capture = native / "capture"
        (capture / "interactive").mkdir(parents=True)
        result = dict(navigation_terminal_request=dict(failure="route_motion_budget", arrived=False),
                      contact_pair_summary=dict(pairs=[], pair_evictions=0), contact_contract_validated=False,
                      contact_observation=dict(body_contact_report_only=True),
                      last_imu_clock_check=dict(physics_s=15), loop_wall_seconds=20)
        (capture / "result.json").write_text(json.dumps(result))
        status = dict(adopted=True, loops=1, keyframes=2, stats=dict(travel_m=1))
        (native / "backend_status.json").write_text(json.dumps(status))
        (capture / "interactive/receipts.jsonl").write_text("\n".join(
            json.dumps(dict(seq=1, event=name)) for name in ("waypoint_accepted", "waypoint_reached")))
        state = dict(native_state64=[0]*4+[1]+[0]*59, actual_command=[0]*3,
                     navigation_pose_source="measured_livo_post_vio")
        (capture / "policy_frames.jsonl").write_text(json.dumps(state))
        (capture / "interactive_waypoint_control.jsonl").write_text("{}")
        report = review_native_motion(native)
        self.assertEqual(report["reached"], [1])
        self.assertEqual(report["navigation"]["terminal_request_failure"], "route_motion_budget")
        self.assertIsNone(report["navigation"]["stopped_and_parked_reported"])
        self.assertIsNone(report["estimated_xy_displacement_m"])
        self.assertFalse(report["stop_ack"])

    def test_front_and_all_directions_without_clearance_assumptions(self):
        rgb = np.full((27, 48, 3), 42, dtype=np.uint8)
        frames = iter([StreetMeasurement(44, rgb, horizontal_scan(), np.array([0, 0, 9.8]))])
        view = StreetView(lambda: next(frames, None))
        self.assertIsInstance(view, SensorPerceptionPort)
        self.assertNotIsInstance(view, LocomotionActuatorPort)
        obs = view.read_observation()
        self.assertEqual(set(obs), {"color_sensor", "local_occupancy", "resolution_m", "stamp_ns", "front_bev_rgb"})
        self.assertEqual(obs["front_bev_rgb"].shape, (384, 768, 3))
        self.assertEqual(obs["local_occupancy"][85, 75], 1)
        self.assertEqual(obs["local_occupancy"][116, 102], 1)
        self.assertEqual(obs["local_occupancy"][2, 3], -1)
        self.assertIn(0, obs["local_occupancy"])
        obs["color_sensor"][:] = 0
        self.assertTrue((rgb == 42).all())
        self.assertIsNone(view.read_observation())

    def test_incomplete_or_unlevelled_scan_has_no_free_space(self):
        for up, xyz in [([0, 0, 0], horizontal_scan()), ([0, 0, 1], np.empty((0, 3)))]:
            self.assertTrue((local_slice(xyz, up) == -1).all())
        with self.assertRaises(ValueError):
            local_slice(np.ones((60, 4)), [0, 0, 1])

    def test_refuse_misaligned_or_semantic_sensor_payload(self):
        def header(frame, ns=1):
            return SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=ns), frame_id=frame)

        rgb = SimpleNamespace(header=header("street_camera_optical"), encoding="rgb8", height=1, width=1,
                              step=3, data=bytes([1, 2, 3]))
        fields = [SimpleNamespace(name=name, offset=i*4, count=1, datatype=7)
                  for i, name in enumerate(("x", "y", "z", "intensity"))]
        cloud = SimpleNamespace(header=header("street_rig"), fields=fields, height=1, width=1,
                                is_bigendian=False, point_step=16, data=bytes(16))
        imu = SimpleNamespace(header=header("street_rig", 2), linear_acceleration=SimpleNamespace(x=0, y=0, z=10))
        with self.assertRaises(ValueError):
            street_measurement(rgb, cloud, imu)
        imu.header = header("street_rig")
        self.assertEqual(street_measurement(rgb, cloud, imu).stamp_ns, 1_000_000_001)
        fields[3].name = "semantic"
        with self.assertRaises(ValueError):
            street_measurement(rgb, cloud, imu)

    def test_actor_contacts_are_not_callback_counts(self):
        def pair(name, t):
            return dict(colliders=[name, "/World/Go2/leg"], first_physics_s=t, last_physics_s=t+1,
                        header_count=12, max_point_impulse_norm=0.5)

        result = contacts_without_floor(dict(pairs=[
            pair("/Root/GroundPlane/CollisionPlane", 1), pair("/Root/door", 5), pair("/Root/door", 4)]))
        self.assertEqual(list(result), ["/Root/door"])
        self.assertEqual(result["/Root/door"]["headers"], 24)
        self.assertEqual(result["/Root/door"]["first_s"], 4)
        self.assertEqual(result["/Root/door"]["last_s"], 6)

    def test_port_rejects_mismatched_envelope_before_epoch_or_motion(self):
        current = dict(run_id=self.mail.parent.name, source_ns=221, frame_id="dynanav_lio_map",
                       child_frame_id="go2_imu", no_gt_pose_used=True, pose_source="livo_post_vio",
                       pose=self.pose, waypoints={"current_epoch": 900})
        for bad in (dict(run_id="another"), dict(no_gt_pose_used=False), dict(no_gt_pose_used=1),
                    dict(frame_id="map"), dict(child_frame_id="other"), dict(source_ns=222),
                    dict(source_ns=221.), dict(odom_stamp_s=.43), dict(pose_source="backend_corrected")):
            with self.subTest(bad=bad):
                (self.mail / "observation.json").write_text(json.dumps(dict(current, **bad)))
                with self.assertRaises(ValueError):
                    self.native.read_observation()
                with self.assertRaises(ValueError):
                    self.native.submit_goto([1, 0, 0])
                with self.assertRaises(ValueError):
                    self.native.submit_turn("TURN_LEFT", step_rad=.2)
        self.assertFalse((self.mail / "request.json").exists())
        self.write_observation()
        self.assertEqual(self.native.read_observation()["action_epoch"], 3)
        self.assertEqual(self.native.submit_goto([1, 0, 0])["action_epoch"], 4)

    def test_time_watermark_rejects_invalid_and_backward_but_allows_repeated_stamp(self):
        self.assertEqual(self.native.read_observation(), self.native.read_observation())
        for stamp in (-1, True, 221., "221", 220, None):
            with self.subTest(stamp=stamp):
                self.pose.update(stamp_ns=stamp)
                self.write_observation()
                with self.assertRaisesRegex(ValueError, "时戳"):
                    self.native.read_observation()
        self.pose.update(stamp_ns=222, stamp_s=223.e-9)
        self.write_observation()
        with self.assertRaisesRegex(ValueError, "时戳"):
            self.native.read_observation()
        self.pose["stamp_s"] = 222.e-9
        self.write_observation()
        self.assertEqual(self.native.read_observation()["pose"]["stamp_ns"], 222)

    def test_empty_pose_keeps_cancel_stop_and_does_not_trigger_observe_until(self):
        self.pose.update(stamp_ns=None, fresh=False, position_xyz_m=None, yaw_rad=None)
        self.write_observation()
        self.assertIsNone(self.native.read_observation())
        self.assertIsNone(stop_after_observation(self.mail.parent, until_s=1.))
        self.assertEqual(self.native.submit_cancel()["action_epoch"], 4)
        self.assertEqual(self.native.submit_stop()["action_epoch"], 5)

    def test_symbolic_observation_never_used_as_pose_or_motion_authority(self):
        path = self.mail / "observation.json"
        target = self.mail.parent / "outside.json"
        path.rename(target)
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "重定向"):
            self.native.read_observation()
        with self.assertRaisesRegex(ValueError, "重定向"):
            self.native.submit_goto([1, 0, 0])
        self.assertFalse((self.mail / "request.json").exists())

    def test_corrected_stop_requires_matching_source_timestamp(self):
        self.pose.update(source="backend_corrected", map_frame="map", stamp_ns=2000000000)
        sample = dict(pose=self.pose, source_ns=1000000000, pose_source="backend_corrected")
        path = self.mail / "observation.json"
        path.write_text(json.dumps(sample))
        with self.assertRaisesRegex(ValueError, "时戳"):
            stop_after_observation(self.mail.parent, until_s=2., backend_pose=True)
        self.assertFalse((self.mail / "request.json").exists())
        path.write_text(json.dumps(dict(sample, source_ns=2000000000)))
        sent = stop_after_observation(self.mail.parent, until_s=2., backend_pose=True)
        self.assertEqual(sent["observation_ns"], 2000000000)
        self.assertEqual(json.loads((self.mail / "request.json").read_text())["action"], "stop")

    def test_versioned_observation_requires_native_envelope_even_when_empty(self):
        path = self.mail / "observation.json"
        row = dict(pose=self.pose, run_id=self.mail.parent.name, protocol_version=1,
                   source_ns=221, no_gt_pose_used=True, pose_source="livo_post_vio")
        for key in ("source_ns", "run_id", "pose_source", "no_gt_pose_used"):
            path.write_text(json.dumps({k: v for k, v in row.items() if k != key}))
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "声明"):
                self.native.read_observation()
        self.pose.update(position_xyz_m=None, yaw_rad=None, stamp_ns=None, fresh=False)
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "时戳"):
            self.native.read_observation()
        row.update(source_ns=None)
        self.pose.update(map_frame=None, sensor_frame=None)
        path.write_text(json.dumps(row))
        self.assertIsNone(self.native.read_observation())
