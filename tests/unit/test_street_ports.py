"""社区传感器与在线邮箱的边界测试，不依赖 ROS 2 或图形卡。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.agent.adapters.street import (
    StreetGo2, StreetMeasurement, StreetView, local_slice, street_measurement,
)
from embodied_navigation.agent.contracts.world import LocomotionActuatorPort, SensorPerceptionPort
from embodied_navigation.simulation.street.native_review import contacts_without_floor, review_native_motion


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
