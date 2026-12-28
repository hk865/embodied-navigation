"""仅用合成时戳和位姿核查双阶段旁录出处，绝不加载原生 ROS 节点。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street import livo_integrity as integrity
from embodied_navigation.simulation.street.livo_review import drained
from embodied_navigation.simulation.street.rtx_audit import POST_STATUS, POST_VIO, SCAN


class TraceIntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.native = self.root / "native"
        self.replay = self.root / "replay"
        self.ticks = [4_099_999_999, 4_200_000_000]
        self.stages = {}
        log = np.zeros((4, 20))
        for i, name in enumerate(("lio", "post_vio")):
            poses = np.tile(np.eye(4), (2, 1, 1))
            poses[:, 0, 3] = [.1234567, .4+i/20]
            poses[:, :3, :3] = Rotation.from_euler("z", [1.25+i/50, 3.01]).as_matrix()
            self.stages[name] = poses
            log[i::2, 0] = [4., 4.1]
            log[i::2, 1:4] = Rotation.from_matrix(poses[:, :3, :3]).as_euler("xyz") * 57.3
            log[i::2, 4:7] = poses[:, :3, 3]
        self.estimates = (self.ticks, self.stages, [True, False])
        self.sync = ("[DEMO_SYNC] camera=4.099999999 imu_newest=4.2 imu_last_used=4.095 imu_count=20 complete=1\n"
                     "[DEMO_SYNC] camera=4.200000000 imu_newest=4.3 imu_last_used=4.2 imu_count=21 complete=1\n")
        self.settings = dict(core_sha256="甲", runner_sha256="乙", parameter_sha256="丙", camera_config_sha256="丁",
                             lidar_sensor_parameters={"sha256": "戊"}, camera_calibration={"selected_fields": {"a": 2}})
        self.summary = dict(normal_completed=True, failure=None, accepted=10, committed=10, pending=0, rejected_capacity=0)
        contract = dict(rtx_handoff_requested=True, complete_scan_watermark_requested=True, subscribed_lidar_topic=SCAN,
                        post_vio_odometry_enabled=True, post_vio_status_topic=POST_STATUS, navigation_pose_topic=POST_VIO,
                        post_vio_output_contract=dict(pose_source="livo_post_vio", state_stage="post_vio"))
        for folder in (self.native, self.replay):
            observer = folder / "observer"
            debug = observer / "fastlivo_debug"
            debug.mkdir(parents=True)
            (observer / "launch.json").write_text(json.dumps(self.settings))
            (observer / "preflight.json").write_text(json.dumps(contract))
            (observer / "runner.log").write_text(self.sync)
            (debug / "pipeline_v19_summary.json").write_text(json.dumps(self.summary))
            (debug / "imu.txt").write_text("4.095\n4.2\n")
            np.savetxt(debug / "mat_out.txt", log, fmt="%.6g")

    def test_drain_requires_committed_work(self):
        self.assertTrue(drained(self.summary))
        for change in (dict(pending=1), dict(accepted=11), dict(rejected_capacity=1), dict(normal_completed=False),
                       dict(canceled=1), dict(accepted=0, committed=0)):
            self.assertFalse(drained(dict(self.summary, **change)))

    def test_actual_imu_boundary_and_parameters_are_checked_independently_of_queue_front(self):
        observer = self.replay / "observer"
        checks = lambda: integrity.input_evidence(self.native, self.replay)["same_input_comparable"]
        self.assertTrue(checks())
        (observer / "runner.log").write_text(self.sync.replace("imu_newest=4.2", "imu_newest=4.3"))
        self.assertTrue(checks())
        for modified in (self.sync.replace("imu_last_used=4.095", "imu_last_used=4.09"),
                         self.sync.replace("imu_last_used=4.095", ""), self.sync.replace("imu_count=20", "imu_count=19")):
            (observer / "runner.log").write_text(modified)
            self.assertFalse(checks())
        (observer / "runner.log").write_text(self.sync)
        for item in (dict(core_sha256="其他"), dict(lidar_sensor_parameters={"sha256": "其他"}),
                     dict(camera_calibration={"selected_fields": {"a": 3}})):
            (observer / "launch.json").write_text(json.dumps(dict(self.settings, **item)))
            self.assertFalse(checks())
        (observer / "launch.json").write_text(json.dumps(self.settings))
        (observer / "fastlivo_debug/imu.txt").write_text("4.095\n4.195\n")
        self.assertFalse(checks())

    def test_post_and_lio_cross_check_includes_rotations(self):
        observer = self.native / "observer"
        self.assertEqual(integrity.stage_proof(observer, self.estimates)["paired"], 2)
        for name in self.stages:
            for rotation_only in (True, False):
                fake = self.stages[name].copy()
                if rotation_only:
                    fake[0, :3, :3] = Rotation.from_euler("z", 1.29).as_matrix()
                else:
                    fake[0, 0, 3] += .17
                with self.assertRaises(ValueError):
                    integrity.stage_proof(observer, (self.ticks, {**self.stages, name: fake}, [True, False]))
        with self.assertRaises(ValueError):
            integrity.stage_proof(observer, ([self.ticks[0]+1, self.ticks[1]], self.stages, [True, False]))

    def test_legacy_capture_is_distinct_from_missing_required_sidecar(self):
        self.assertIsNone(integrity.online_receipt(self.root, {}))
        for meta in (dict(online_estimates_required=True), dict(online_estimates=dict(exit=0, files={})),
                     dict(online_estimates=dict(exit=1, files={"f": "hash"})),
                     dict(online_estimates=dict(exit=0, files={"f": "hash"}, premature_exit=True))):
            with self.assertRaises(ValueError):
                integrity.online_receipt(self.root, meta)
        (self.root / "private/online").mkdir(parents=True)
        with self.assertRaises(ValueError):
            integrity.online_receipt(self.root, {})

    def test_capture_proof_binds_raw_keyframe_to_sidecar(self):
        (self.native / "capture").mkdir()
        (self.native / "map").mkdir()
        rows = "".join(json.dumps({"published_time": t}) + "\n" for t in [4., 4.099999999, 4.2])
        (self.native / "capture/camera_frames.jsonl").write_text(rows)
        doc = self.native / "map/map.json"
        raw = self.stages["post_vio"][0].copy()

        def write(pose, stamp):
            doc.write_text(json.dumps({"keyframes": [{"stamp_ns": stamp, "T_odom_body": pose.tolist()}]}))

        with patch.object(integrity, "verified_output"), patch.object(integrity, "read_estimates",
                                                                       return_value=self.estimates):
            write(raw, self.ticks[0])
            self.assertEqual(integrity.online_proof(self.root, {})[1]["keyframes"], 1)
            for kind in ("位置", "旋转", "时间"):
                pose = raw.copy()
                if kind == "位置":
                    pose[0, 3] += .17
                elif kind == "旋转":
                    pose[:3, :3] = Rotation.from_euler("z", 1.2501).as_matrix()
                write(pose, self.ticks[0] + int(kind == "时间"))
                with self.assertRaises(ValueError):
                    integrity.online_proof(self.root, {})
