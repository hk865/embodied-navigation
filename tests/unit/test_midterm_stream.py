"""用合成相机锚点和惯导流验证时序、左校正、版本与连续性统计。"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.localization_mapping.midterm_map import stream_metrics as metrics


def _columns(pose):
    """按原生文件顺序返回位置及末位为标量的四元数。"""
    return [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_quat()]


class TrackingStreamTests(unittest.TestCase):
    """独立用球面插值生成期望值，覆盖恰好 250 毫秒和多一纳秒两种边界。"""

    def setUp(self):
        """构造两个版本，其中一次校正含非平凡的旋转和平移。"""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        start = 1_737_472_022_159_343_484
        self.t = start + np.arange(9, dtype=np.int64) * 100_000_000
        self.events = np.array([(start, 0, 0), (self.t[5], 1, 1)],
                               dtype=[("stamp", "i8"), ("retained", "i8"), ("pose_revision", "i8")])
        self.live = np.repeat(np.eye(4)[None], len(self.t), axis=0)
        self.live[:, :3, 3] = [1, 2, 3]
        self.live[:, :3, :3] = Rotation.from_rotvec([.4, -.2, .3]).as_matrix()
        self.correction = np.repeat(np.eye(4)[None], len(self.t), axis=0)
        self.correction[5:, :3, 3] = [-.3, .1, .5]
        self.correction[5:, :3, :3] = Rotation.from_rotvec([-.1, .3, 0]).as_matrix()
        self.stamps = start + np.array([245_000_000, 250_000_000, 500_000_000, 750_000_001])
        self.rows = []
        self.smooth = []
        velocity, rate = np.array([.1, .4, -.2]), np.array([.5, -.2, .1])
        for i, anchor in enumerate((0, 0, 5, 7)):
            raw = self.live[anchor].copy()
            raw[0, 3] += (.01, .02, 0, .03)[i]
            target = self.correction[anchor] @ raw
            result = target.copy()
            if i in (1, 2):
                dt = (self.stamps[i] - self.stamps[i - 1]) * 1e-9
                keep = np.exp(-dt / .05)
                last = self.smooth[-1]
                result[:3, 3] = keep * (last[:3, 3] + dt * velocity) + (1 - keep) * target[:3, 3]
                predicted = last[:3, :3] @ Rotation.from_rotvec(dt * rate).as_matrix()
                arc = Slerp([0, 1], Rotation.from_matrix([target[:3, :3], predicted]))
                result[:3, :3] = arc(keep).as_matrix()
            self.smooth.append(result)
            self.rows.append([self.stamps[i], self.t[anchor], anchor // 5,
                              *_columns(result), *_columns(target), *_columns(raw), *velocity, *rate])

    def check(self):
        """按空格分隔保留整数时间戳，执行与真实回放相同的核验入口。"""
        lines = [" ".join(map(str, row)) for row in self.rows]
        (self.path / "tracking.txt").write_text("\n".join(lines) + "\n")
        return metrics.check_stream(self.path, self.t, self.live, self.correction, self.events)

    def test_interpolation_restart_and_drop_estimate(self):
        """保留纳秒差与重启边界，发布频率按实际跨度统计。"""
        stamps, smooth, propagated, stats = self.check()
        np.testing.assert_array_equal(stamps, self.stamps)
        np.testing.assert_allclose(smooth, self.smooth, atol=1e-12)
        np.testing.assert_allclose(propagated[2], self.live[5], atol=1e-12)
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["estimated_missing"], 98)
        self.assertEqual(stats["restarts"], 1)
        self.assertAlmostEqual(stats["rate_hz"], 3 / .505000001)
        self.assertEqual(stats["age_ms"]["maximum"], 250)
        self.assertAlmostEqual(stats["max_gap_ms"], 250.000001)
        self.assertGreater(stats["raw_turn_deg"]["p99"], 10)
        json.dumps(stats, allow_nan=False)

    def test_native_stream_has_no_revisions(self):
        """原生臂不建立优化窗，必须全程报告零版本和恒等左校正。"""
        self.events = None
        self.correction[:] = np.eye(4)
        for row in self.rows:
            row[2] = 0
            row[3:] = _columns(self.live[0]) * 3 + [0.] * 6
        self.assertEqual(self.check()[-1]["samples"], 4)
        self.rows[-1][2] = 1
        with self.assertRaises(AssertionError):
            self.check()
        self.rows[-1][2] = 0
        self.correction[1, 0, 3] = .01
        with self.assertRaises(AssertionError):
            self.check()

    def test_bad_stamp_age_or_anchor(self):
        """拒绝时间逆序、超龄、未来或不存在的锚点。"""
        for row, field, bad in ((1, 0, self.stamps[0]), (1, 0, self.stamps[1] + 1),
                                (2, 1, self.t[6]), (3, 1, self.t[7] + 1),
                                (0, 1, self.t[1])):
            with self.subTest(row=row, field=field, bad=bad):
                old = self.rows[row][field]
                self.rows[row][field] = bad
                with self.assertRaises(ValueError):
                    self.check()
                self.rows[row][field] = old

    def test_wrong_revision_or_left_correction(self):
        """即使目标位姿接近，也必须以该锚点已接受的版本进行左乘。"""
        self.rows[2][2] = 0
        with self.assertRaises(AssertionError):
            self.check()
        self.rows[2][2] = 1
        self.events["retained"][1] = 0
        with self.assertRaises(AssertionError):
            self.check()
        self.events["retained"][1] = 1
        self.correction[5, 0, 3] += .01
        with self.assertRaises(AssertionError):
            self.check()

    def test_motion_transport_or_cold_start_tampered(self):
        """篡改末速度、角速度或冷启动位姿均应失败。"""
        for row, col in ((1, 24), (2, 27), (0, 3), (3, 3)):
            with self.subTest(row=row, col=col):
                old = self.rows[row][col]
                self.rows[row][col] += .1
                with self.assertRaises(AssertionError):
                    self.check()
                self.rows[row][col] = old
