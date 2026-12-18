"""用可手算的小样本固定前端传感器布局和参考核验的边界。"""

from collections import defaultdict
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.localization_mapping.backend.avia_reference import select_avia
from embodied_navigation.localization_mapping.backend.corridor_reference import board_corners, error
from embodied_navigation.localization_mapping.backend.depth_reference import nearest_returns
from embodied_navigation.localization_mapping.backend.replay_reference import _local_enu, _text_clock_ns, control_geometry
from embodied_navigation.perception.hilti_stream import heldout_indices, mounting
from embodied_navigation.perception.livo_recording import ouster_points, summarize
from embodied_navigation.perception.m3dgr_stream import _LIVOX, _SOURCE, ordered_records, timed_points


class TransferTest(unittest.TestCase):
    def test_livox_point_order_and_units(self):
        payload = struct.pack("<QI4xI", 991, 2, 2)
        payload += struct.pack("<IfffBBB", 701, 1., 2., 2., 160, 16, 4)
        payload += struct.pack("<IfffBBB", 200, 0., 0., 1., 99, 0, 0)
        data, base = timed_points(payload, 0)
        self.assertEqual(991, base)
        self.assertEqual(32, data.dtype.itemsize)
        self.assertEqual(22, data.dtype.fields["ring"][1])
        np.testing.assert_array_equal(data["t"], [701, 200])
        np.testing.assert_array_equal(data["intensity"], [160, 99])
        np.testing.assert_array_equal(data["range"], [3000, 1000])
        self.assertEqual(bytes(3), data[0].tobytes()[23:26])
        with self.assertRaisesRegex(ValueError, "point count"):
            timed_points(payload[:-1], 0)

    def test_nonfinite_scan_rejected(self):
        cloud = np.zeros(3, _LIVOX)
        cloud["z"][1] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            ouster_points(cloud, cloud["reflectivity"])

    @staticmethod
    def _record(channel, seq, stamp):
        raw = struct.pack("<4I", seq, 0, stamp, 0)
        return SimpleNamespace(topic=_SOURCE[channel]), 100 + stamp, raw

    def test_reorder_by_header_and_keep_every_third_image(self):
        indices = [(2, 9, 30), (0, 1, 15), (2, 10, 40), (1, 1, 25), (2, 11, 50),
                   (2, 12, 60), (0, 2, 65), (1, 2, 65)]
        audit = {"record_delay_ns": defaultdict(list)}
        result = list(ordered_records([self._record(*r) for r in indices], audit))
        self.assertEqual([(r[0], r[1]) for r in result], [(15, 0), (25, 1), (30, 2), (60, 2), (65, 0), (65, 1)])
        self.assertEqual(audit["source_count"][_SOURCE[2]], 4)

    def test_gap_is_reported(self):
        with self.assertRaisesRegex(ValueError, "gap"):
            list(ordered_records([self._record(0, 3, 0), self._record(0, 5, 1)],
                                 {"record_delay_ns": defaultdict(list)}))

    def test_different_record_and_sensor_stamp_rejected(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            summarize([("imu", struct.pack("<3I", 1, 0, 0), 5)], ("imu",))

    def test_padding_exemption_does_not_hide_image_changes(self):
        data = bytearray(80)
        data[16:43] = b"camera_color_optical_frame\0"
        data[56:61] = b"bgr8\0"
        old = bytearray(data)
        old[63] = 159
        records = [("img", bytes(data), 0)]
        result = summarize(records, ("imu", "lid", "img"), reference=iter([("img", bytes(old), 0)]))
        self.assertEqual(result["padding"], {63: 1})
        old[79] = 42
        with self.assertRaisesRegex(ValueError, "CDR mismatch"):
            summarize(records, ("imu", "lid", "img"), reference=iter([("img", bytes(old), 0)]))

    def test_short_reference_rejected(self):
        with self.assertRaisesRegex(ValueError, "ended"):
            summarize([("imu", bytes(12), 0)], ("imu",), reference=iter([]))


class ReferenceTest(unittest.TestCase):
    def test_hilti_geometry_is_disjoint(self):
        rows = heldout_indices(121)
        self.assertEqual(rows.tolist(), [2, 21, 59, 78, 97, 116])
        self.assertFalse(np.intersect1d(rows, np.arange(0, 121, 5)).size)

    def test_avia_preserves_all_rings_and_invalid_range_exclusion(self):
        raw = np.zeros(60, _LIVOX)
        raw["ring"] = np.arange(60) % 6
        raw["x"] = 1
        raw["x"][::5] = 0
        chosen = select_avia(raw, per_ring=3)
        self.assertTrue(np.all(np.diff(chosen) > 0))
        self.assertTrue(np.all(chosen % 5))
        np.testing.assert_array_equal(np.bincount(raw["ring"][chosen]), [3]*6)
        self.assertEqual(len(select_avia(np.zeros(6, _LIVOX))), 0)

    def test_camera_and_laser_mount_direction(self):
        ci = np.eye(4)
        ci[:3, :3] = Rotation.from_euler("y", 43., degrees=True).as_matrix()
        ci[:3, 3] = [-.12, .03, 0.]
        laser = dict(parent="imu", extrinsics=dict(translation=[.2, 0., .1], quaternion=[0., 0., 1., 0.]))
        out = mounting(dict(T_cam_imu=ci), laser)
        np.testing.assert_allclose(np.array(out["Rcl"]).reshape(3, 3), ci[:3, :3] @ np.diag([-1., -1., 1.]))
        np.testing.assert_allclose(out["Pcl"], ci[:3] @ [.2, 0., .1, 1.])

    def test_same_pixel_retains_nearest_in_view(self):
        camera = PinholeCamera(10., 10., 10., 10.)
        points = np.array([[0., 0., 3.], [0., 0., 1.], [0., 0., -.5], [1., 0., .5], [.2, 0., 1.]])
        ids, uv = nearest_returns(points, camera, (20, 20))
        self.assertEqual(ids.tolist(), [1, 4])
        self.assertEqual(uv.tolist(), [[10, 10], [12, 10]])

    def test_sparse_lever_rotates_and_no_gap_or_tail_fill(self):
        quat = Rotation.from_euler("z", 90., degrees=True).as_quat()
        truth = np.array([[t, 1., 0., 0., *quat] for t in (0., .1, .5, .6)])
        survey = np.array([[t, 1., 2., 0.] for t in (.05, .3, .55, .7)])
        res = control_geometry(truth, survey, np.array([2., 0., 0.]))
        self.assertEqual(res["supported"], [True, False, True, False])
        np.testing.assert_allclose(res["tip_minus_reference_m"], np.zeros((2, 3)), atol=1e-12)

    def test_board_order_and_rotation_error(self):
        board = board_corners(.8).reshape(12, 4, 3)
        np.testing.assert_allclose(board[0].mean(axis=0), [-1., -1.5, 0.])
        np.testing.assert_allclose(board[3].mean(axis=0), [-1., -.5, 0.])
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("z", 90., degrees=True).as_matrix()
        result = error(pose, np.eye(4))
        self.assertAlmostEqual(result["angle_deg"], 90.)
        self.assertAlmostEqual(result["frobenius"], 2.)

    def test_decimal_seconds_are_converted_before_epoch_subtraction(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.tum"
            path.write_text("# time\n1732437229.406543 1\n1732437229.406543001 2\n")
            self.assertEqual(_text_clock_ns(path).tolist(), [1732437229406543000, 1732437229406543001])

    def test_geodetic_relative_altitude(self):
        result = _local_enu(np.array([[20., 120., 700.], [20., 120., 702.]]))
        np.testing.assert_allclose(result, [[0., 0., 0.], [0., 0., 2.]], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
