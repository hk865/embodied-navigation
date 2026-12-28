"""用带平移、转向和非零杆臂的刚体运动，检查封包后的成像时间证据。"""

from unittest import TestCase

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.mount_audit import audit_mount


class MountTests(TestCase):
    def setUp(self):
        self.t = np.arange(64, dtype=np.int64) * 5_000_000
        base = np.arange(64)[:, None] * [[.005, 0, 0]]
        turn = Rotation.from_euler("z", np.arange(64), degrees=True)
        self.robot = np.column_stack((base, turn.as_quat()))
        self.rig = dict(camera_translation_in_base=[0., 0., .3],
                        camera_optical_R_from_IMU=[[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]],
                        lidar=dict(lidar_translation_in_base=[0., .1, 0.], lidar_R_in_base=np.eye(3)))
        self.views, self.scans = {}, []
        for i in (20, 40):
            # 独立写出右、上、后各坐标轴在世界系中的行向量。
            view = np.eye(4)
            view[:3, :3] = turn[i].apply([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
            view[3, :3] = base[i] + [0., 0., .3]
            self.views[self.t[i]] = np.linalg.inv(view)
            frames = {}
            for name, index in (("start", i+3), ("end", i+20)):
                frames[name] = dict(timestamp_ns=self.t[index],
                                    position=base[index]+turn[index].apply([0., .1, 0.]),
                                    quaternion_xyzw=turn[index].as_quat())
            self.scans.append(dict(stamp_ns=self.t[i], native_world_pose_scoring_only=frames))

    def audit(self):
        return audit_mount(self.t, self.robot, self.rig, self.views, self.scans)

    def test_rotation_and_translation_with_reported_coordinate_frame_times(self):
        results = self.audit()
        self.assertEqual(set(results), {"camera", "lidar_start", "lidar_end"})
        for r in results.values():
            self.assertEqual(r["position_m"]["n"], 2)
            self.assertLess(r["position_m"]["maximum"], 1.e-12)
            self.assertLess(r["angle_deg"]["maximum"], 1.e-12)

    def test_late_camera_is_measurable_even_if_message_counts_match(self):
        self.views = {stamp - 15_000_000: m for stamp, m in self.views.items()}
        result = self.audit()
        self.assertAlmostEqual(result["camera"]["position_m"]["rmse"], .015)
        self.assertAlmostEqual(result["camera"]["angle_deg"]["rmse"], 3.)
        self.assertLess(result["lidar_end"]["position_m"]["maximum"], 1.e-12)

    def test_rejects_wrong_scan_phase_and_missing_physical_evidence(self):
        onset = self.scans[0]["native_world_pose_scoring_only"]["start"]
        onset["timestamp_ns"] -= 15_000_000
        with self.assertRaisesRegex(ValueError, "相位"):
            self.audit()
        onset["timestamp_ns"] += 15_000_000
        self.t, self.robot = self.t[:60], self.robot[:60]
        with self.assertRaisesRegex(ValueError, "原生物理"):
            self.audit()
        self.t[11] += 1
        with self.assertRaisesRegex(ValueError, "连续"):
            self.audit()
