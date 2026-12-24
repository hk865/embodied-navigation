"""视觉运动基准的时轴、因果前缀、安装外参与原序掩码回归。"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np


EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments/slam-multiview-visual-surfaces"
sys.path.insert(0, str(EXPERIMENT))
try:
    from paired_input import iter_paired, scans
finally:
    sys.path.pop(0)


class PairedInputTests(unittest.TestCase):
    """构造未带人员标签和真值文件的等速运动采集。"""

    def setUp(self):
        """准备相机曝光、逐束观测及位姿配对样本。"""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        self.root = self.source / "input" / "synthetic"
        (self.root / "images").mkdir(parents=True)
        self.traj = self.source / "results" / "synthetic" / "ref" / "aft_mapped_to_init.tum"
        self.traj.parent.mkdir(parents=True)
        self.index = self.root / "images.csv"
        self.cloud = self.root / "cloud.bin"
        self.calib = self.root / "calib.json"
        self.calib.write_text(json.dumps(dict(
            Rcl=[0, -1, 0, 0, 0, -1, 1, 0, 0], Pcl=[0, 0, 0],
            imu_T_lidar=np.eye(4).ravel().tolist(),
        )))
        self.times = np.arange(11, 141) * 100_000_000
        self.images = [f"images/{t}.jpg" for t in self.times]
        for name in self.images:
            (self.root / name).touch()
        self._write_times()
        with self.cloud.open("wb") as stream:
            for i in range(130):
                stream.write(struct.pack("<qI", 1_000_000_000 + 100_000_000 * i, 3))
                for x, offset in [(2.0, 0), (2.0, 50_000_000), (30.01, 99_999_999)]:
                    stream.write(struct.pack("<fffIH", x, 0, 0, offset, 5))

    def _write_times(self):
        with self.index.open("w") as f:
            print("stamp_ns,path", file=f)
            for t, path in zip(self.times, self.images):
                print(t, path, sep=",", file=f)
        self.poses = np.array([[t / 1e9, t / 1e9, 0, 0, 0, 0, 0, 1] for t in self.times[3:-1]])
        np.savetxt(self.traj, self.poses, fmt="%.12f")

    def _pairs(self):
        return iter_paired(self.source, "synthetic")

    def test_coverage_and_causal_motion_compensation(self):
        pairs = list(self._pairs())
        self.assertEqual([p.frame.frame_id for p in pairs], list(range(4, 129)))
        self.assertEqual([p.meta["offset"] for p in pairs], list(range(12, 387, 3)))
        first = pairs[0]
        self.assertEqual(first.meta["release_ns"], 1_600_000_000)
        self.assertEqual(first.frame.stamp_ns, 1_500_000_000)
        self.assertEqual(first.image_path, self.root / "images/1500000000.jpg")
        np.testing.assert_array_equal(first.frame.point_time_offsets_ns, [-100_000_000, -50_000_000, -1])
        np.testing.assert_allclose(first.frame.points_lidar[:, 0], [1.9, 1.95, 30.01])
        np.testing.assert_allclose(first.frame.ray_origins_lidar[:, 0], [-0.1, -0.05, -1e-9], atol=1e-8)
        np.testing.assert_allclose(first.T_cam_odom @ [3.4, 0, 0, 1], [0, 0, 1.9, 1])
        # 改变尚未交付的轨迹后缀，首个时刻的输出不应受影响。
        self.poses[2:, 1] += 1000
        np.savetxt(self.traj, self.poses)
        again = next(self._pairs())
        np.testing.assert_array_equal(first.frame.points_lidar, again.frame.points_lidar)
        np.testing.assert_array_equal(first.T_cam_odom, again.T_cam_odom)

    def test_late_render_and_distance_mask_use_distinct_clocks(self):
        self.times[4] += 16_666_667
        self._write_times()
        a, b, *_ = self._pairs()
        self.assertEqual(a.meta["end_ns"], 1_500_000_000)
        self.assertEqual(a.meta["pose_ns"], 1_516_666_667)
        self.assertEqual(a.frame.stamp_ns, a.meta["image_ns"])
        self.assertEqual(a.frame.image_ref, "images/1500000000.jpg")
        self.assertEqual(a.frame.point_time_offsets_ns[-1], -16_666_668)
        # 超过 30 米的原始回波在当前图像系变近，仍不进入固定评分分母。
        self.assertLess(a.frame.points_lidar[-1, 0], 30.0)
        np.testing.assert_array_equal(a.valid, [True, True, False])
        np.testing.assert_allclose(b.frame.points_lidar[0], [1.9, 0, 0])

    def test_rotating_sensor_uses_beam_origin_and_nonzero_extrinsics(self):
        self.poses[1:, 1] = self.poses[0, 1]
        self.poses[1:, 6:] = np.sqrt(0.5)
        np.savetxt(self.traj, self.poses)
        extrinsic = np.eye(4)
        extrinsic[0, 3] = 1.0
        calib = json.loads(self.calib.read_text())
        calib.update(imu_T_lidar=extrinsic.ravel().tolist(), Pcl=[0, 0.2, 0])
        self.calib.write_text(json.dumps(calib))
        pair = next(self._pairs())
        np.testing.assert_allclose(pair.frame.ray_origins_lidar[0], [-1, -1, 0], atol=1e-6)
        np.testing.assert_allclose(pair.frame.points_lidar[0], [-1, -3, 0], atol=1e-6)
        np.testing.assert_allclose(pair.T_cam_odom @ [4.4, 0, 0, 1], [3, 0.2, -1, 1], atol=1e-6)

    def test_clock_mismatch_bad_trajectory_and_missing_image(self):
        self.times[4] += 16_666_667
        self._write_times()
        self.poses[1, 0] = 1.5
        np.savetxt(self.traj, self.poses)
        with self.assertRaisesRegex(ValueError, "首发时间"):
            next(self._pairs())
        self.poses[[0, 1]] = self.poses[[1, 0]]
        np.savetxt(self.traj, self.poses)
        with self.assertRaisesRegex(ValueError, "首发时间"):
            next(self._pairs())
        self.times[4] += 100_000_000
        self._write_times()
        with self.assertRaisesRegex(ValueError, "图像与扫描错位"):
            next(self._pairs())
        self.times[4] = 1_500_000_000
        self._write_times()
        (self.root / self.images[4]).unlink()
        with self.assertRaises(FileNotFoundError):
            next(self._pairs())

    def test_reject_bad_scan_counts_offsets_and_truncation(self):
        original = self.cloud.read_bytes()
        for index, fmt, value in [(0, "<q", 1), (8, "<I", 0), (24, "<I", 60_000_000),
                                  (28, "<H", 32), (60, "<I", 100_000_000)]:
            with self.subTest(index=index):
                raw = bytearray(original)
                struct.pack_into(fmt, raw, index, value)
                self.cloud.write_bytes(raw)
                with self.assertRaises(ValueError):
                    next(scans(self.root))
        self.cloud.write_bytes(original[:-1])
        with self.assertRaises(EOFError):
            list(scans(self.root))
        self.cloud.write_bytes(original + b"\x00")
        with self.assertRaisesRegex(ValueError, "尾部"):
            list(scans(self.root))
