"""原生轨迹分阶段评分、参考范围及时间插值测试。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "slam-degeneracy-guard-and-selection"))
try:
    import eval_native_metrics as metrics
    import summarize_native as native
finally:
    sys.path.pop(0)


class NativeTrajectoryMetricsTests(unittest.TestCase):
    """保护真实数据的时间、坐标及真值边界。"""

    def test_exact_seconds_not_metres_and_rigid_fit(self):
        """每秒两米的速度加百分之五尺度误差，刚性拟合不得消除尺度偏差。"""
        t = np.arange(0.0, 8.0, 0.13)
        gt = np.column_stack([2 * t, np.zeros((len(t), 2))])
        shifted = 1.05 * gt @ Rotation.from_euler("z", 0.3).as_matrix() + [1, 2, 3]
        result = metrics.position_scores(t, shifted, t, gt)
        self.assertEqual(result["rpe_frame"], "world_pos_increment")
        self.assertAlmostEqual(result["ate_m"], np.std(0.1 * t))
        self.assertAlmostEqual(result["pos_inc_1s_m"], 0.1)
        self.assertAlmostEqual(result["pos_inc_5s_m"], 0.5)

    def test_no_interpolation_across_failure(self):
        """一段 2 秒的前端缺口应隔断所有跨越缺口的窗口。"""
        gt_t = np.arange(61) / 10
        gt = np.column_stack([gt_t, gt_t**2, np.zeros(len(gt_t))])
        keep = (gt_t <= 2) | (gt_t >= 4)
        result = metrics.position_scores(gt_t[keep], gt[keep], gt_t, gt)
        self.assertEqual(result["pairs_1s"], 22)
        self.assertEqual(result["pairs_5s"], 0)
        self.assertIsNone(result["pos_inc_5s_m"])
        with self.assertRaisesRegex(ValueError, "RTK"):
            metrics.position_scores(gt_t, gt, gt_t[keep], gt[keep])

    def test_endpoint_reference_is_relative_to_first_pose(self):
        """任意初始坐标及末尾静止时，首末相对位移和跟踪时长应保持正确。"""
        t = np.arange(3.0)
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, :3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
        poses[:, :3, 3] = [[2, 3, 4], [2, 4, 4], [2, 4, 4]]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "Corridor02.txt").write_text("1 0 0\n0 1 0\n0 0 1\n1\n0\n0\nbag_time: 2s\n", encoding="utf-8")
            result = metrics.score("Corridor02", t, poses, folder)
            self.assertAlmostEqual(result["aruco_translation_m"], 0.0)
            self.assertAlmostEqual(result["aruco_if_camera_m"], np.linalg.norm(metrics.R_BC[0] - [1, 0, 0]), places=5)
            self.assertEqual(result["aruco_tracking_pct"], 50)
            self.assertIsNone(result["ate_m"])
            self.assertIsNone(result["body_rpe_1s_m"])
            result = metrics.score("degenerate_seq_00", t, poses, folder)
            self.assertEqual(result["end_distance_m"], 1.0)
            self.assertIsNone(result["ate_m"])
            self.assertNotIn("aruco_translation_m", result)

    def test_final_correction_is_left_applied_without_overwriting_online(self):
        """图优化修正左乘原位姿，关键帧间保留原前端运动，区间外只保持最近修正。"""
        t = np.arange(5.0)
        online = np.tile(np.eye(4), (5, 1, 1))
        online[:, 0, 3] = [0, 1, 3, 2, 1]
        before = online.copy()
        graph = online[[1, 3]].copy()
        correction = np.tile(np.eye(4), (2, 1, 1))
        correction[1, :3, :3] = Rotation.from_euler("z", np.pi / 2).as_matrix()
        correction[1, 0, 3] = 2
        record = SimpleNamespace(stamps_s=t[[1, 3]], frontend_poses=graph, final_poses=correction @ graph)
        final = metrics.apply_final_corrections(t, online, record)
        np.testing.assert_allclose(final[[1, 3]], record.final_poses, atol=1e-12)
        np.testing.assert_allclose(final[2, :3, 3], [1 + 3 / np.sqrt(2), 3 / np.sqrt(2), 0])
        np.testing.assert_allclose(final[4], correction[1] @ online[4], atol=1e-12)
        np.testing.assert_array_equal(online, before)

    def test_broken_online_rows_not_silently_removed(self):
        """拒绝前端空行外的非法数据和乱序时间，防止误报完整跟踪。"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "online.txt"
            for row in ("0 1 0 0 0 0 0 1", "1 nan 0 0 0 0 0 1"):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    path.write_text("0 0 0 0 0 0 0 1\n" + row, encoding="utf-8")
                    metrics.load_online(path)

    def test_causal_velocity_receipt_rejects_reuse_and_lookahead(self):
        """前一窗的观测及晚于当前激光时刻的观测都不得支持该帧。"""
        times = np.r_[0., .1, .2, .3, 193.2, 225.9]
        rows = np.zeros(len(times), dtype=[(name, float) for name in
                        "stamp x y z qx qy qz qw visual wheel".split()])
        rows["stamp"] = times
        rows["qw"] = 1
        rows["x"] = times**2
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savetxt(path / "forward.txt", [1, 0, 0])
            for source in ("proprio", "visual"):
                np.savetxt(path / (source + ".txt"), [[.1, .1, 0, 0, 1], [.2, .3, 0, 0, 1], [.31, .5, 0, 0, 1]])
            rows["visual"][1:3] = 1.
            out = native.corridor_window(rows, path)
            self.assertEqual(out["visual"]["before"], 2)
            self.assertAlmostEqual(out["visual"]["rmse"], 0.)
            rows["visual"][3] = 1.
            with self.assertRaisesRegex(ValueError, "过期或未来"):
                native.corridor_window(rows, path)

    def test_normalized_receipt_checks_weight_and_damping(self):
        """核对相对谱分母及跨迭代融合标志，同时保留全量判别结果。"""
        fields = "stamp x y z selected total early degenerate damped ms visual wheel mean_weight lambda_max lambda_min ratio length"
        rows = np.zeros(3, dtype=[(name, float) for name in fields.split()])
        rows["stamp"] = [0., 1., 2.]
        rows["total"] = rows["selected"] = 8
        rows["mean_weight"] = 2
        rows["lambda_max"] = [32, 8, 4]
        rows["lambda_min"] = 1
        rows["ratio"] = [1/32, 1/16, 1/16]
        rows["damped"][1:] = 1.
        rows["wheel"][1:] = 1.
        rows["visual"][:2] = 1.
        out = native.summarize_frames(rows, rows, True)
        self.assertEqual(out["damped_frames"], 2)
        self.assertEqual(out["joint_frames"], 1)
        self.assertNotIn("projected_frames", out)
        rows["ratio"][0] = 1/16
        with self.assertRaisesRegex(ValueError, "归一化"):
            native.summarize_frames(rows, rows, True)

    def test_frame_accounting(self):
        """用全程点数之比，区分无约束、末轮退化与任一轮投影。"""
        rows = np.rec.fromrecords(
            [(1., 0., 0., 0., 64, 128, 1, 0, 0, 1.),
             (2., 1., 0., 0., 256, 256, 0, 1, 1, 2.),
             (3., 2., 0., 0., 0, 0, 0, 1, 0, 3.)],
            names="stamp,x,y,z,selected,total,early,degenerate,projected,ms")
        result = native.summarize_frames(rows, rows, True)
        self.assertAlmostEqual(result["selected_ratio"], 320 / 384)
        self.assertEqual(result["degenerate_frames"], 2)
        self.assertEqual(result["early_frames"], 1)
        self.assertEqual(result["zero_constraints"], 1)
        self.assertEqual(result["projected_frames"], 1)
        self.assertEqual(result["p50_ms"], 2.)
        self.assertAlmostEqual(result["p95_ms"], 2.9)
        with self.assertRaisesRegex(ValueError, "时间轴"):
            native.summarize_frames(rows[1:], rows, True)
        rows.selected[1] = 64
        with self.assertRaisesRegex(ValueError, "退化"):
            native.summarize_frames(rows, rows, True)


if __name__ == "__main__":
    unittest.main()
