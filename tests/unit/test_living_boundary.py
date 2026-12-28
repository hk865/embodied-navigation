"""机器人公开输入边界反例。只使用小型协议样本，不启动仿真、ROS 或控制器。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from uuid import uuid4
import json
import struct

import numpy as np

from embodied_navigation.simulation.street.living import boundary


def cloud():
    fields = [SimpleNamespace(name=name, offset=offset, datatype=code, count=1)
              for name, offset, code in boundary.FIELDS]
    return SimpleNamespace(header=SimpleNamespace(frame_id="go2_imu"), fields=fields, point_step=32,
                           height=1, width=2, row_step=64, data=bytearray(64), is_bigendian=False)


class WireTests(TestCase):
    def test_point_channel(self):
        points = cloud()
        points.data[22] = 8
        boundary.inspect_message(boundary.LIDAR, points)
        points.fields.append(SimpleNamespace(name="object_id", offset=23, datatype=2, count=1))
        with self.assertRaises(ValueError):
            boundary.inspect_message(boundary.LIDAR, points)

    def test_stride_padding_and_spare_columns(self):
        for offset in (20, 21, 23, 24, 25, 26, 27):
            with self.subTest(offset=offset):
                points = cloud()
                points.data[32 + offset] = 1
                with self.assertRaisesRegex(ValueError, "填充"):
                    boundary.verify_cloud(points)
        points = cloud()
        points.row_step += 1
        points.data.append(0)
        with self.assertRaises(ValueError):
            boundary.verify_cloud(points)

    def test_complete_scan_certificate_and_nested_payload(self):
        scan = SimpleNamespace(session_id=str(uuid4()), sensor_id=boundary.COMPLETE_SCAN_SENSOR_ID,
                               config_id=boundary.COMPLETE_SCAN_CONFIG_ID, cloud=cloud())
        boundary.inspect_message(boundary.SCAN, scan)
        scan.session_id = "person_fall"
        with self.assertRaises(ValueError):
            boundary.inspect_message(boundary.SCAN, scan)
        scan.session_id = str(uuid4())
        scan.cloud.data[27] = 3
        with self.assertRaisesRegex(ValueError, "填充"):
            boundary.inspect_message(boundary.SCAN, scan)

    def test_frame_id_and_unknown_topic(self):
        with self.assertRaisesRegex(ValueError, "未授权"):
            boundary.inspect_message("/dynanav/truth/base_odometry", None)
        points = cloud()
        points.header.frame_id = "go2_imu/actor_01"
        with self.assertRaisesRegex(ValueError, "参考系"):
            boundary.inspect_message(boundary.LIDAR, points)

    def test_camera_extra_data(self):
        camera = SimpleNamespace(header=SimpleNamespace(frame_id="go2_camera_optical"), encoding="rgb8",
                                 width=2, height=1, data=bytes(8), step=8, is_bigendian=False)
        with self.assertRaisesRegex(ValueError, "通道"):
            boundary.inspect_message(boundary.RGB, camera)
        camera.encoding = "32FC1"
        boundary.inspect_message(boundary.DEPTH, camera)

    def test_imu_orientation_and_covariance(self):
        imu = SimpleNamespace(header=SimpleNamespace(frame_id="go2_imu"),
                              orientation=SimpleNamespace(x=0., y=0., z=0., w=1.),
                              orientation_covariance=[-1.] + [0.] * 8, angular_velocity_covariance=[0.] * 9,
                              linear_acceleration_covariance=[0.] * 9)
        boundary.inspect_message(boundary.IMU, imu)
        imu.orientation.x = .15
        with self.assertRaisesRegex(ValueError, "姿态"):
            boundary.inspect_message(boundary.IMU, imu)
        imu.orientation.x = 0.
        imu.linear_acceleration_covariance[-1] = 12.
        with self.assertRaisesRegex(ValueError, "协方差"):
            boundary.inspect_message(boundary.IMU, imu)

    def test_complete_session_rejects_switch_drop_and_clock_drift(self):
        session = str(uuid4())

        def packet(seq):
            stamp = seq*boundary.COMPLETE_SCAN_PERIOD_NS
            data = cloud()
            data.header.stamp = SimpleNamespace(sec=0, nanosec=stamp)
            end = stamp + boundary.COMPLETE_SCAN_PERIOD_NS
            return SimpleNamespace(contract_version=1, cloud=data, sequence=seq, session_id=session,
                                   native_frame_id=seq+20, scan_complete=True, accumulate_outputs=True,
                                   source_start_ns=stamp, source_end_ns=end, coordinate_frame_end_ns=end,
                                   coordinate_frame_start_ns=stamp+boundary.COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS)

        first = boundary.verify_scan_session(packet(1), None)
        self.assertEqual(boundary.verify_scan_session(packet(2), first)["sequence"], 2)
        with self.assertRaisesRegex(ValueError, "首帧"):
            boundary.verify_scan_session(packet(2), None)
        for key, value in (("session_id", str(uuid4())), ("native_frame_id", 21), ("sequence", 3),
                           ("source_start_ns", 1), ("coordinate_frame_start_ns", 1), ("source_end_ns", 1),
                           ("coordinate_frame_end_ns", 1), ("scan_complete", False), ("accumulate_outputs", False)):
            with self.subTest(key=key):
                sample = packet(2)
                setattr(sample, key, value)
                with self.assertRaises(ValueError):
                    boundary.verify_scan_session(sample, first)


class MailTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.capture = Path(root.name).resolve()
        self.mail = self.capture / "interactive"
        self.mail.mkdir()
        self.director = dict(actors=[dict(role="phone_distracted", model="resident_f93", description="红色夹克")])
        self.forbidden = boundary.keywords(self.director)
        self.origin = dict(pose_source="livo_post_vio", cloud_topic=boundary.LIO_CLOUD,
                           pose_topic=boundary.LIO_ODOMETRY)
        self.map = dict(points_xyz_m=np.zeros((2, 3)), trajectory_body_xyz_m=np.zeros((3, 3)),
                        lio_pose_xyz_xyzw=np.zeros((2, 7)), point_source_stamp_ns=np.arange(2, dtype=np.int64),
                        lio_pose_stamp_ns=np.arange(2, dtype=np.int64), provenance_json=json.dumps(self.origin))
        self.map_path = self.mail / "planner_measured_map.npz"

    def test_nested_keywords_and_role_description(self):
        boundary.check_public(dict(pose_source="livo_post_vio", event="stop_accepted",
                                   no_gt_pose_used=True, ground_truth_included=False), self.forbidden)
        for value in (dict(npc_yaw=1), dict(stimulus_bus=[]), dict(personality={}), dict(ground_truth={}),
                      dict(bbox3d=[]), dict(ground_truth_included=0), dict(no_gt_pose_used=False), "person_fall",
                      "PHOTO_PHONE_DISTRACTED", "resident_F93", "红色夹克", "world_gt", r"x\private\plan.json"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    boundary.check_public(dict(waypoints=[dict(last_result=value)]), self.forbidden)

    def test_public_map_and_pose_time_columns(self):
        np.savez(self.map_path, **self.map)
        boundary._map(self.map_path, self.forbidden)
        for key, value in (("tags", [2]), ("points_xyz_m", np.zeros((2, 4))), ("lio_pose_stamp_ns", [[1, 2]]),
                           ("trajectory_body_xyz_m", [["1", "2", "3"]]),
                           ("provenance_json", json.dumps(dict(self.origin, actor=1))),
                           ("provenance_json", json.dumps(dict(self.origin, cloud_topic="/labels")))):
            with self.subTest(key=key):
                np.savez(self.map_path, **dict(self.map, **{key: value}))
                with self.assertRaises(ValueError):
                    boundary._map(self.map_path, self.forbidden)

    def test_corrected_control_does_not_change_lio_measurement_contract(self):
        corrected = "backend_corrected"
        origin = dict(self.origin, pose_source=corrected)
        np.savez(self.map_path, **dict(self.map, provenance_json=json.dumps(origin)))
        boundary._map(self.map_path, self.forbidden, corrected)
        with self.assertRaises(ValueError):
            boundary._map(self.map_path, self.forbidden)
        origin["pose_topic"] = "/dynanav/backend/corrected_odometry"
        np.savez(self.map_path, **dict(self.map, provenance_json=json.dumps(origin)))
        with self.assertRaises(ValueError):
            boundary._map(self.map_path, self.forbidden, corrected)
        with self.assertRaises(ValueError):
            boundary.check_public({"pose_source": "simulation_truth"}, self.forbidden, "simulation_truth")
        with self.assertRaises(ValueError):
            boundary.inspect_mail(self.capture, {}, self.director, "simulation_truth")

    def test_inconsistent_observation_source(self):
        observation = dict(no_gt_pose_used=True, pose_source="livo_post_vio", pose=dict(source="other"))
        (self.mail / "observation.json").write_text(json.dumps(observation))
        with self.assertRaisesRegex(ValueError, "来源"):
            boundary.inspect_mail(self.capture, {}, self.director)

    def test_unregistered_public_file(self):
        (self.mail / "answers.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "未知"):
            boundary.inspect_mail(self.capture, {}, self.director)

    def test_planner_artifacts_inspected_individually(self):
        data = (("planner_provenance.jsonl", '{"ground_truth_used":true}\n'),
                ("scan_1.log", "frame=1 npc_yaw=2"),
                ("scan_2.log", "resident_f93"),
                ("scan_voxel_1/first_0.json", '{"xyz":{"actor_id":0}}'),
                ("scan_voxel_1/last_rejection.json", '{"metadata":{"role":1}}'))
        for name, contents in data:
            with self.subTest(name=name):
                p = self.mail / name
                p.parent.mkdir(exist_ok=True)
                p.write_text(contents)
                with self.assertRaisesRegex(ValueError, "特权|私有|未授权"):
                    boundary.inspect_mail(self.capture, {}, self.director)
                p.unlink()
        with self.assertRaisesRegex(ValueError, "未知"):
            boundary._scan_evidence(self.map_path, "scan_voxel_1/other.json", self.forbidden)

    def test_private_redirect(self):
        directory = self.capture / "private"
        directory.mkdir()
        (self.capture / "interactive_frames").symlink_to(directory, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "重定向"):
            boundary.inspect_mail(self.capture, {}, self.director)

    def test_frames_reject_hidden_labels(self):
        row = dict(frame=1, source_time_s=.5, stamp_s=.5, path=str(self.mail / "rgb_000001.png"),
                   cadence="time_based", image="rgb_from_this_simulation", image_frame_is_a_timestamp=True,
                   interval_s=.5, pose_included=False, ground_truth_included=False)
        self.assertEqual(set(row), boundary.IMAGE_FIELDS)
        for changes in (dict(hidden=1), dict(stamp_s=.4), dict(pose_included=True), dict(path="elsewhere"), {}):
            with self.subTest(changes=changes):
                (self.mail / "index.jsonl").write_text(json.dumps(dict(row, **changes)) + "\n")
                with self.assertRaises(ValueError):
                    boundary._frames(self.mail, {}, self.forbidden)

    def test_png_text_and_trailer(self):
        path = self.mail / "frame.png"
        signature = b"\x89PNG\r\n\x1a\n"
        path.write_bytes(signature + struct.pack(">I4sI", 0, b"tEXt", 0))
        with self.assertRaisesRegex(ValueError, "元数据"):
            boundary._rgb(path, "")
        path.write_bytes(signature + struct.pack(">I4sI", 0, b"IEND", 0) + b"actor_id")
        with self.assertRaisesRegex(ValueError, "尾部"):
            boundary._rgb(path, "")

    def test_reject_real_private_pose_arrays_ids_and_event_evidence(self):
        for data in (dict(bodies=[[1., 2., 3.]]), dict(joints_t=[]), dict(joints_q=[]), dict(labels=["fall"]),
                     dict(first_target_visible_s=.5), dict(first_diagnostic_visible_s=.8),
                     dict(prop_trajectory_ref="trace"), dict(observer="A006"), dict(tag="/A003_Head")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                boundary.check_public(data, self.forbidden)
        boundary.check_public(dict(ack_nonce="aa0fa123fb", sample_id=1), self.forbidden)

    def test_scan_yaml_uses_the_selected_pose_frame_and_run(self):
        path = self.mail / "scan_parameters_9.yaml"
        for source, frame in (("backend_corrected", "map"), ("livo_post_vio", "dynanav_lio_map")):
            params = {"fsm.reference_epoch": 9, "grid_map.frame_id": frame,
                      "fsm.reference_run_id": self.capture.name,
                      "diagnostics.voxel_trace_path": str(self.mail / "scan_voxel_9")}
            for delta in ({}, {"grid_map.frame_id": "map" if frame != "map" else "dynanav_lio_map"},
                          {"fsm.reference_run_id": "elsewhere"}, {"fsm.reference_epoch": 8}):
                with self.subTest(source=source, delta=delta):
                    path.write_text(json.dumps({"/**": {"ros__parameters": {**params, **delta}}}))
                    if delta:
                        with self.assertRaises(ValueError):
                            boundary._scan_evidence(path, path.name, self.forbidden, source)
                    else:
                        boundary._scan_evidence(path, path.name, self.forbidden, source)

    def test_corrected_map_requires_contemporaneous_lio_and_correct_generation(self):
        source = "backend_corrected"
        origin = dict(self.origin, pose_source=source, map_frame="map", child_frame="go2_imu",
                      run_id=self.capture.name, transform="backend_rigid_correction",
                      pairing="exact_integer_nanoseconds", source_interval_ns=[0, 1])
        data = dict(self.map, provenance_json=json.dumps(origin))
        np.savez(self.map_path, **data)
        boundary._map(self.map_path, self.forbidden, source, capture=self.capture)
        for delta in (dict(map_frame="dynanav_lio_map"), dict(child_frame="other"), dict(run_id="elsewhere"),
                      dict(pairing="latest"), dict(source_interval_ns=[0, 3]), dict(transform="none_already_world")):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                np.savez(self.map_path, **dict(data, provenance_json=json.dumps(dict(origin, **delta))))
                boundary._map(self.map_path, self.forbidden, source, capture=self.capture)
        for bad in (dict(point_source_stamp_ns=np.array([0, 2], dtype=np.int64)),
                    dict(lio_pose_stamp_ns=np.array([1, 0], dtype=np.int64)),
                    dict(lio_pose_stamp_ns=np.array([0, 0], dtype=np.int64)),
                    dict(points_xyz_m=np.full((2, 3), np.nan))):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                np.savez(self.map_path, **dict(data, **bad))
                boundary._map(self.map_path, self.forbidden, source, capture=self.capture)

    def test_worker_uses_raw_lio_for_cloud_and_explicit_backend_for_controls(self):
        for source, (_, topic) in boundary.POSE_SOURCES.items():
            params = dict(pose_source=source, cloud_topic=boundary.LIO_CLOUD,
                          lio_topic=boundary.LIO_ODOMETRY, vio_topic=topic,
                          raw_vio_topic=boundary.POST_VIO if source == "backend_corrected" else None,
                          body_velocity=dict(input_topic=topic, raw_odometry_twist_used=False))
            name = "planner_worker_parameters.json"
            boundary.verify_mail_source(name, params, self.capture, source)
            for bad in (dict(cloud_topic="/other"), dict(lio_topic=topic), dict(vio_topic=boundary.LIO_ODOMETRY),
                        dict(raw_vio_topic="/wrong"), dict(body_velocity=dict(input_topic=topic, raw_odometry_twist_used=True))):
                with self.subTest(source=source, bad=bad), self.assertRaises(ValueError):
                    boundary.verify_mail_source(name, dict(params, **bad), self.capture, source)

    def test_terminal_and_fresh_timestamps_are_distinct(self):
        source = "backend_corrected"
        name = "observation.json"
        pose = dict(source=source, map_frame="map", sensor_frame="go2_imu", stamp_s=.5, stamp_ns=500000000,
                    position_xyz_m=[1., 2., 0.], yaw_rad=.1, fresh=True)
        row = dict(pose_source=source, pose=pose, run_id=self.capture.name, frame_id="map",
                   child_frame_id="go2_imu", no_gt_pose_used=True, source_ns=500000000, odom_stamp_s=.5)
        boundary.verify_mail_source(name, row, self.capture, source)
        for delta in (dict(run_id="elsewhere"), dict(odom_stamp_s=.4), dict(source_ns=500000001),
                      dict(source_ns=500000000.), dict(pose=dict(pose, stamp_ns=None))):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                boundary.verify_mail_source(name, dict(row, **delta), self.capture, source)
        pose.update(position_xyz_m=None, yaw_rad=None, stamp_s=None, stamp_ns=None, fresh=False)
        row.update(source_ns=None, odom_stamp_s=None)
        boundary.verify_mail_source(name, row, self.capture, source)
        pose["fresh"] = True
        with self.assertRaisesRegex(ValueError, "终止帧"):
            boundary.verify_mail_source(name, row, self.capture, source)

    def test_planner_session_reference_and_canonical_path_must_match(self):
        from embodied_navigation.planning.exploration.waypoint_candidates import run_binding

        source = "backend_corrected"
        row = dict(frame_id="map", child_frame_id="go2_imu", pose_source=source, run_id=self.capture.name)
        for name in ("planner_request.json", "planner_provenance.jsonl", "planner_path.json", "planner_yaw_query.json"):
            boundary.verify_mail_source(name, row, self.capture, source)
            for delta in (dict(frame_id="dynanav_lio_map"), dict(pose_source="livo_post_vio"), dict(run_id="other")):
                with self.subTest(name=name, delta=delta), self.assertRaises(ValueError):
                    boundary.verify_mail_source(name, dict(row, **delta), self.capture, source)
        _, binding = run_binding(self.capture)
        route = dict(row, **binding)
        name = "planner_global_route.json"
        boundary.verify_mail_source(name, route, self.capture, source)
        for key in ("canonical_run_dir", "canonical_run_path_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                boundary.verify_mail_source(name, {**route, key: "other"}, self.capture, source)
