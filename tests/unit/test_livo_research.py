"""验证独立轨迹和非同源地图评分，保护比较分母与时间跨度。"""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.livo_research.metrics import (
    camera_poses, errors, location, poses,
)
from embodied_navigation.localization_mapping.livo_research.map_query import (
    Laser, snapshots, summarize,
)
from embodied_navigation.localization_mapping.livo_research.trajectory import (
    attitude, control_points, corridor_endpoints, health,
)


def path_with_yaw(t):
    t = np.array(t)
    pose = np.zeros((len(t), 8))
    pose[:, 0] = t
    pose[:, 1:4] = np.column_stack([t, t*t*.1, np.sin(t)])
    pose[:, 4:] = Rotation.from_euler("z", t).as_quat()
    return pose


def camera(path):
    settings = dict(cam_fx=100., cam_fy=120., cam_cx=2., cam_cy=1.)
    front = dict(extrin_calib=dict(
        Rcl=np.eye(3).flatten().tolist(), Pcl=[0, 1, 0],
        extrinsic_R=np.eye(3).flatten().tolist(), extrinsic_T=[1, 0, 0]))
    for name, content in (("camera", settings), ("frontend", front)):
        (path/(name+".yaml")).write_text(json.dumps({"/**": {"ros__parameters": content}}))


class TestJointTrajectory(unittest.TestCase):
    def test_no_interpolation_across_holes_including_attitude(self):
        trace = path_with_yaw([0., .1, .5, .6])
        t = np.array([-.1, 0., .05, .1, .3, .5, .6, .8])
        keep, _, r = poses(trace, t, True)
        self.assertEqual(keep.tolist(), [False, True, True, True, False, True, True, False])
        self.assertTrue(np.isnan(r[~keep]).all())
        np.testing.assert_allclose(r[2], Rotation.from_euler("z", .05).as_matrix(), atol=1e-10)
        keep, _, r = poses(trace, np.array([.3]), True)
        self.assertFalse(keep[0])
        self.assertTrue(np.isnan(r).all())

    def test_duplicate_clock_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid pose"):
            poses(path_with_yaw([0., 0., .1]), np.array([.1]))

    def test_rigid_alignment_preserves_scale_error(self):
        trace = path_with_yaw(np.arange(32)*.1)
        t, x = trace[:, 0], trace[:, 1:4]
        rotated = x @ Rotation.from_euler("x", .3).as_matrix()+2
        self.assertLess(errors(t, x, rotated)["rmse_mm"], 1e-8)
        self.assertGreater(errors(t, x, 1.1*x)["rmse_mm"], 50.)
        self.assertLess(attitude({"a": trace}, trace)["a"]["rms_deg"], 1e-8)

    def test_common_reference_and_repeated_positions(self):
        trace = path_with_yaw(np.arange(32)*.1)
        gt = np.insert(trace, 5, trace[4], axis=0)
        gt[5, 0] += .001
        scores = location({"a": trace, "b": trace[1:]}, gt)
        self.assertEqual(scores["a"]["all"]["n"], 33)
        self.assertEqual(scores["a"]["common"]["n"], 32)
        self.assertEqual(scores["b"]["unique"]["n"], 31)

    def test_endpoint_convention_with_lever_arm(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            camera(folder)
            trace = path_with_yaw(np.linspace(0, 1, 11))
            _, _, c = camera_poses(folder, {"test": trace}, np.array([0., 1.]))
            _, p, r = c["test"]
            np.testing.assert_allclose(p[0], [1., -1., 0.])
            transform = np.eye(4)
            transform[:3, :3] = r[1].T
            transform[:3, 3] = r[1].T @ (p[0]-p[1])
            target = dict(T_Cend_Cstart=transform, published=transform, center_depth_T_Cend_Cstart=transform,
                          views=[{"end_ns": 0}, {"start_ns": 1e9}])
            check = corridor_endpoints(folder, {"a": trace}, target)["a"]["T_Cend_Cstart"]
            self.assertLess(check["position_mm"], 1e-8)
            self.assertLess(check["angle_deg"], 1e-8)

    def test_hilti_lever_and_failure_after_ground_truth_end(self):
        trace = path_with_yaw(np.arange(32)*.1)
        mark = trace[[1, 15, 20]].copy()
        mark[:, 1:4] += Rotation.from_quat(mark[:, 4:]).apply([.059, -.00855, .1964])
        score = control_points({"a": trace}, mark)["a"]
        np.testing.assert_allclose(score["signed_mm"], 0., atol=1e-7)
        self.assertIsNone(health(trace)["first_jump_at_s"])
        trace[-10:, 2] += 8.
        self.assertIsNotNone(health(trace)["first_jump_at_s"])


class TestHistoricalMap(unittest.TestCase):
    def test_input_and_laser_holdout_do_not_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            f = Path(temp)/"test.npz"
            np.savez(f, scan_ns=[0], offsets=[0, 1], dt_ns=[100], xyz=[[0., 0., 2.]], index=[5])
            with self.assertRaisesRegex(ValueError, "overlapping"):
                Laser(f)

    def test_independent_lidar_clock_and_origin(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            camera(folder)
            f = folder/"test.npz"
            m = np.eye(4)
            m[1, 3] = 1
            np.savez(f, scan_ns=np.array([0]), offsets=[0, 2], dt_ns=np.array([0, 100]),
                     xyz=[[0., 0., 2.], [0., 0., 3.]], index=[5, 6], T_MID_Avia=m, tag=np.array([16, 0]))
            heldout = Laser(f)
            heldout.bind(folder, path_with_yaw([0., .1]))
            idx, z, p, r = heldout.targets(0)
            np.testing.assert_array_equal(idx, [0])
            np.testing.assert_array_equal(z, [2.])
            np.testing.assert_array_equal(p, [[1., 1., 0.]])
            np.testing.assert_array_equal(r, [[0., 0., 1.]])

    def test_short_snapshot_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"planes.bin"
            path.write_bytes(struct.pack("<dI", .1, 1)+bytes(47))
            with self.assertRaises(ValueError):
                list(snapshots(path))

    def test_common_denominator_and_missing_rays(self):
        with tempfile.TemporaryDirectory() as temp:
            dirs = {a: Path(temp)/(a+".npz") for a in ("a", "b")}
            def save(name, pred, ids=(0, 1, 2, 3)):
                np.savez(dirs[name], pred=pred, ids=ids, frames=[[0., 2, 1., 8]], truth=np.ones(4),
                         offsets=[0, 4])
            save("a", [1., 1.04, np.nan, 1.5])
            save("b", [1., 1.05, 1., np.nan])
            rows = summarize(dirs)
            self.assertEqual(rows["a"]["common"]["n"], 2)
            self.assertEqual(rows["a"]["native"]["n"], 3)
            self.assertAlmostEqual(rows["a"]["hit"], .5)
            self.assertAlmostEqual(rows["b"]["hit"], .75)
            self.assertAlmostEqual(rows["b"]["common"]["median_mm"], 25.)
            save("b", [1., 1.05, 1., np.nan], ids=[0, 1, 3, 2])
            with self.assertRaisesRegex(ValueError, "different target rays"):
                summarize(dirs)
