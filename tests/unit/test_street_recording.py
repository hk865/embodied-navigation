"""验证 CARLA 原始字节到街道传感器的转换，无需仿真器或 ROS 2。"""

from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.recording import (
    _sensor_arrays,
    _synchronized_stamp,
    decode_depth,
)


class StreetRecordingTests(unittest.TestCase):
    def setUp(self):
        stamp = {"timestamp": 7.125, "frame": 142}
        camera = dict(stamp, width=2, height=1, fov=75.0)
        self.rgb = SimpleNamespace(**camera, raw_data=bytes([1, 2, 3, 4, 5, 6, 7, 8]))
        self.depth = SimpleNamespace(**camera, raw_data=bytes([0, 0, 1, 5, 1, 0, 0, 9]))
        self.lidar = SimpleNamespace(
            **stamp, raw_data=np.array([[1, 2, 3, 0.5], [4, -5, 6, 0.2]], dtype="<f4").tobytes()
        )
        self.imu = SimpleNamespace(
            **stamp, accelerometer=SimpleNamespace(x=1.0, y=2.0, z=9.81),
            gyroscope=SimpleNamespace(x=0.1, y=0.2, z=0.3),
        )
        self.batch = (self.rgb, self.depth, self.lidar, self.imu)

    def test_pixel_order_and_depth_bit_significance(self):
        rgb, depth, *_ = _sensor_arrays(*self.batch)
        self.assertEqual(rgb.dtype, np.uint8)
        np.testing.assert_array_equal(rgb, [[[3, 2, 1], [7, 6, 5]]])
        self.assertEqual(depth.dtype, np.dtype("<f4"))
        np.testing.assert_allclose(depth, [[1000 / 16777215, 65536000 / 16777215]])
        self.depth.raw_data = bytes([0, 0, 0, 255, 255, 255, 255, 0])
        np.testing.assert_array_equal(decode_depth(self.depth), [[0.0, 1000.0]])

    def test_polar_and_axial_vectors_have_opposite_reflection_signs(self):
        _, _, points, accel, gyro = _sensor_arrays(*self.batch)
        np.testing.assert_allclose(points, [[1, -2, 3, 0.5], [4, 5, 6, 0.2]])
        self.assertEqual(accel, (1.0, -2.0, 9.81))
        self.assertEqual(gyro, (-0.1, 0.2, -0.3))

    def test_cross_frame_and_sub_nanosecond_skew_are_rejected(self):
        self.assertEqual(_synchronized_stamp(*self.batch), 7_125_000_000)
        self.lidar.frame -= 1
        with self.assertRaisesRegex(ValueError, "sensor_frame_or_timestamp_mismatch"):
            _synchronized_stamp(*self.batch)
        self.lidar.frame += 1
        self.imu.timestamp += 1e-10
        with self.assertRaisesRegex(ValueError, "sensor_frame_or_timestamp_mismatch"):
            _synchronized_stamp(*self.batch)

    def test_cannot_share_intrinsics_across_different_cameras(self):
        self.depth.fov = 90.0
        with self.assertRaisesRegex(ValueError, "rgb_depth_calibration_mismatch"):
            _synchronized_stamp(*self.batch)


class NativeStampTests(unittest.TestCase):
    def test_same_count_different_order_duplicate_or_dropped_tails(self):
        from embodied_navigation.simulation.street.rtx_audit import compare_stamps

        source = [100_000_000, 200_000_000, 300_000_000]
        for bag in (source[:-1], source[1:], source[::-1], source[:2] + source[1:2], []):
            self.assertFalse(compare_stamps(bag, source, 100_000_000)["exact"])
        self.assertFalse(compare_stamps([], [], 100_000_000)["exact"])
        self.assertTrue(compare_stamps(source, source, 100_000_000)["exact"])

    def test_quantized_source_clock_keeps_strict_header_equality(self):
        from embodied_navigation.simulation.street.rtx_audit import compare_stamps

        source = [round(float(np.float32(203 + n / 200)) * 1e9) for n in range(20)]
        stats = compare_stamps(source, source, 5_000_000)
        self.assertTrue(stats["exact"])
        self.assertGreater(stats["max_grid_offset_ns"], 0)
        shifted = [t + 1 for t in source]
        self.assertFalse(compare_stamps(shifted, source, 5_000_000)["exact"])
        self.assertFalse(compare_stamps(source[::2], source[::2], 5_000_000)["exact"])


class NativeRecordingEnvironmentTests(unittest.TestCase):
    def test_support_check_is_bound_to_subordinate_assets(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from embodied_navigation.common.runtime_io import sha256_file
        from embodied_navigation.simulation.street.native import select_stage
        from embodied_navigation.simulation.street.urbanverse import source_files

        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "runs/street-game-simulation/ready"
            assets = folder / "source"
            sub = assets / "SubUSDs"
            (sub / "textures").mkdir(parents=True)
            (sub / "materials").mkdir()
            link = sub / "materials/textures"
            link.symlink_to("../textures", target_is_directory=True)
            scene = folder / "street.usda"
            scene.write_text("场景")
            original = assets / "World0.usd"
            original.write_text("来源")
            mesh = sub / "mesh.usd"
            mesh.write_text("已验证网格")
            meta = dict(status="verified", visual_markers_active=False, scene_sha256=sha256_file(scene),
                        source_sha256=sha256_file(original), source_files=source_files(assets))
            (folder / "manifest.json").write_text(json.dumps(meta))
            self.assertEqual(select_stage(root, folder), ("urbanverse", scene))
            mesh.write_text("被替换的网格")
            with self.assertRaises(ValueError):
                select_stage(root, folder)
            link.unlink()
            with self.assertRaises(FileNotFoundError):
                select_stage(root, folder)

    def test_matching_empty_source_is_not_a_usable_recording(self):
        from types import SimpleNamespace
        from embodied_navigation.simulation.street.rtx_audit import RGB, LIDAR, SCAN, payload_problem

        color = SimpleNamespace(step=3, height=1, data=bytes(3))
        self.assertEqual(payload_problem(RGB, color), "black_rgb")
        color.data = bytes([0, 1, 2])
        self.assertIsNone(payload_problem(RGB, color))
        cloud = SimpleNamespace(width=0, height=1, data=b"", row_step=0)
        self.assertEqual(payload_problem(LIDAR, cloud), "empty_cloud")
        self.assertEqual(payload_problem(SCAN, cloud), "empty_scan")

    def test_recording_environment_is_private_to_receiver(self):
        import os
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from embodied_navigation.simulation.street.native import recorder_environment

        before = dict(os.environ)
        with TemporaryDirectory() as temp:
            env = recorder_environment(87, Path(temp))
            self.assertEqual(before, dict(os.environ))
            self.assertEqual(env["ROS_DOMAIN_ID"], "87")
            self.assertEqual(env["FASTDDS_BUILTIN_TRANSPORTS"], "UDPv4")
            self.assertTrue(Path(env["FASTRTPS_DEFAULT_PROFILES_FILE"]).is_file())
            self.assertIn(str(Path(temp) / "install/ros/lib"), env["LD_LIBRARY_PATH"])
