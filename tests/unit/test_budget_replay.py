"""核验时间、天线参考点、逐点转换及共同样本口径。"""

import struct
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping import budget_replay as replay
from embodied_navigation.localization_mapping import budget_score as score


class BudgetReplayTest(unittest.TestCase):
    def test_native_point_layout(self):
        header = b"\x00\x01\x00\x00" + struct.pack("<iII4sQI4xI", 5, 81, 4, b"imu\x00", 123, 2, 2)
        pt = struct.pack("<IfffBBB", 124, -2.0, 1.0, 3.0, 9, 16, 2)
        buf = header + pt + b"\x00" + pt
        sec, ns, frame, cloud = replay.livox_points(buf)
        self.assertEqual((sec, ns, frame), (5, 81, "imu"))
        np.testing.assert_array_equal(cloud["xyz"], [[-2, 1, 3], [-2, 1, 3]])
        np.testing.assert_array_equal(cloud["intensity"], [9, 9])
        np.testing.assert_array_equal(cloud["t"], [124, 124])
        np.testing.assert_array_equal(cloud["ring"], [2, 2])
        with self.assertRaises(ValueError):
            replay.livox_points(buf[:-1])

    def test_rtk_status(self):
        result = score.closest_status([10, 20], [50, 7], np.array([1, 10, 15, 16, 21]), 50, 6)
        self.assertEqual(result.tolist(), [False, True, True, False, False])
        with self.assertRaises(ValueError):
            score.closest_status([10, 10], [50, 1], np.array([10]), 50)

    def test_timing_holes_not_filled(self):
        t = np.array([1.0, 1.1, 1.5, 1.6])
        a = np.c_[t, np.zeros((len(t), 6)), np.ones(len(t))]
        ok, _, _ = score.sample(a, np.array([0.95, 1.05, 1.1, 1.2, 1.5, 1.6, 1.7]))
        self.assertEqual(ok.tolist(), [False, True, True, False, True, True, False])
        with self.assertRaises(ValueError):
            score.sample(a[::-1], t)

    def test_relative_altitude_and_east(self):
        pos = score.local_position(np.array([[0.0, 0.0, 130.0], [0.0, 0.001, 130.25]]))
        np.testing.assert_allclose(pos[-1], [111.31949, 0.0, 0.25], atol=1e-4)

    def test_clock_sign_and_rotating_lever_arm(self):
        t = np.arange(100) * 0.1
        p = np.c_[np.sin(t), np.cos(2 * t), t * 0.3]
        r = Rotation.from_euler("z", t * 1.4)
        a = np.c_[t, p, r.as_quat()]
        ref = np.c_[t - 0.2, p + r.apply(score.LEVER)]
        traces = {"a": a, "b": np.delete(a, 25, axis=0)}

        def compare(dt, lever):
            return score.paired(ref, traces, dt, lever, False)["a"]

        right = compare(-0.2, score.LEVER)
        self.assertLess(right["common"]["rmse_m"], 1e-10)
        self.assertEqual(right["common"]["n"], right["all"]["n"] - 1)
        self.assertGreater(compare(0.2, score.LEVER)["common"]["rmse_m"], 0.1)
        self.assertGreater(compare(-0.2, [0.0] * 3)["common"]["rmse_m"], 0.1)

    def test_relative_motion_and_rigid_alignment(self):
        t = np.arange(60) * 0.1
        p = np.c_[np.sin(t), np.cos(2 * t), t * 0.3]
        r = Rotation.from_euler("x", t * 0.3)
        rot = Rotation.from_euler("y", 0.7)
        ref = np.c_[t, rot.apply(p) + 10, (rot * r).as_quat()]
        test = score.metrics(ref, p, r, [0.0] * 3, True)
        for key in ["rmse_m", "orientation_rmse_deg", "relative_1s_m", "relative_1s_deg"]:
            self.assertLess(test[key], 1e-10)
        self.assertEqual(test["relative_pairs"], 50)

    def test_sparse_distances_never_fill_missing_marker(self):
        import tempfile
        from pathlib import Path

        ref = np.array([[0, 0, 0, 0], [1, 1, 0, 0], [2, 1, 2, 0]])
        estimate = np.c_[ref, np.zeros((3, 3)), np.ones(3)]
        estimate[2, 2] += 0.5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "markers.txt"
            np.savetxt(path, ref)
            records = score.sparse_distances(path, {"full": estimate, "cut": estimate[::2]})
        self.assertEqual(records["cut"]["ids"], [0, 2])
        self.assertEqual(list(records["cut"]["distance_delta_m"]), ["0-2"])
        self.assertEqual(records["full"]["distance_delta_m"]["1-2"], 0.5)
        self.assertAlmostEqual(records["cut"]["distance_delta_m"]["0-2"], np.sqrt(7.25) - np.sqrt(5))
