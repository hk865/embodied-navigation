"""baseline_benchmark 统一轨迹评测模块单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    aggregate_benchmark_table,
    align_umeyama_se3,
    align_umeyama_sim3,
    apply_transform,
    associate_trajectories,
    compute_ate_metrics,
    compute_revisit_consistency_mm,
    compute_rpe_distance_metrics,
    evaluate_tum_against_gt,
    load_truth_jsonl_as_tum,
    load_tum_trajectory,
    rotation_matrix_to_quat_xyzw,
    save_tum_trajectory,
)


def _rot_z(theta_rad: float) -> np.ndarray:
    c = float(np.cos(theta_rad))
    s = float(np.sin(theta_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class TestBaselineBenchmark(unittest.TestCase):
    """验证对齐、ATE、里程采样 RPE、重访一致性与 TUM/JSONL IO 的正确性。"""

    def test_perfect_trajectory_and_se3_recovery(self) -> None:
        # 构造总长 20 m、在 25s 后重访起点的闭合圆弧轨迹
        n = 301
        t = np.linspace(0.0, 30.0, n)
        ang = np.linspace(0.0, 2.0 * np.pi, n)
        radius = 3.2
        gt_p = np.column_stack([radius * np.cos(ang), radius * np.sin(ang), 0.2 * np.sin(2.0 * ang)])
        gt_q = np.array([rotation_matrix_to_quat_xyzw(_rot_z(a)) for a in ang], dtype=np.float64)

        r_true = _rot_z(0.65)
        t_true = np.array([1.25, -2.4, 0.85], dtype=np.float64)
        # 构造估测坐标系下的轨迹：p_gt = R_true * p_est + t_true => p_est = R_true^T (p_gt - t_true)
        est_p, est_q = apply_transform(gt_p, gt_q, 1.0, r_true.T, -r_true.T @ t_true)

        r_rec, t_rec = align_umeyama_se3(est_p, gt_p)
        np.testing.assert_allclose(r_rec, r_true, atol=1e-9)
        np.testing.assert_allclose(t_rec, t_true, atol=1e-9)

        aligned_p, aligned_q = apply_transform(est_p, est_q, 1.0, r_rec, t_rec)
        ate = compute_ate_metrics(aligned_p, gt_p, aligned_q, gt_q)
        self.assertLess(ate["ate_3d_rmse_mm"], 1e-6)
        self.assertLess(ate["aoe_rmse_deg"], 1e-6)

        rpe = compute_rpe_distance_metrics(est_p, est_q, gt_p, gt_q, distances_m=(1.0, 5.0))
        self.assertGreater(rpe["1m"]["pair_count"], 50)
        self.assertLess(rpe["1m"]["trans_rmse_mm"], 1e-6)
        self.assertLess(rpe["5m"]["trans_rmse_mm"], 1e-6)

        revisit = compute_revisit_consistency_mm(t, aligned_p, gt_p, min_dt_s=20.0, max_gt_dist_m=0.5)
        self.assertGreater(revisit["pair_count"], 0)
        self.assertLess(revisit["rmse_mm"], 1e-6)

    def test_constant_sensor_extrinsic_rotation_decoupled_rpe(self) -> None:
        # 模拟如 M3DGR Mid-360 倾斜倒装（固定旋转 R_B ≈ 150°），验证 AOE 与 RPE 不受常值安装角污染
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 120
            t = np.linspace(0.0, 24.0, n)
            ang = np.linspace(0.0, np.pi * 1.5, n)
            gt_p = np.column_stack([4.0 * np.cos(ang), 4.0 * np.sin(ang), 0.3 * np.sin(ang)])
            gt_q = np.array([rotation_matrix_to_quat_xyzw(_rot_z(a)) for a in ang], dtype=np.float64)

            c, s = np.cos(0.5), np.sin(0.5)
            r_pitch = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
            r_sensor_to_body = _rot_z(2.7) @ r_pitch
            r_gt = np.array([_rot_z(a) for a in ang], dtype=np.float64)
            # R_sensor = R_gt @ R_sensor_to_body^T
            r_est = np.einsum("nij,kj->nik", r_gt, r_sensor_to_body)
            est_q = np.array([rotation_matrix_to_quat_xyzw(rm) for rm in r_est], dtype=np.float64)

            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p, est_q)
            rec = evaluate_tum_against_gt(est_path, gt_path, dataset="D_mount", algo="tilted_sensor")
            self.assertGreater(rec["sensor_to_gt_const_rot_deg"], 120.0)
            self.assertLess(rec["umeyama_se3"]["aoe_rmse_deg"], 1e-3)
            self.assertLess(rec["rpe_se3"]["1m"]["trans_rmse_mm"], 0.01)

    def test_position_only_gt_degenerate_quaternions(self) -> None:
        # 模拟如 M3DGR_Dynamic03 仅位置真值（GT 四元数全单位阵占位），验证 RPE_trans 正常且不误报虚假旋转误差
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 100
            t = np.linspace(0.0, 20.0, n)
            ang = np.linspace(0.0, np.pi, n)
            gt_p = np.column_stack([5.0 * np.cos(ang), 5.0 * np.sin(ang), np.zeros(n)])
            gt_q_const = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1))
            est_q_dyn = np.array([rotation_matrix_to_quat_xyzw(_rot_z(a)) for a in ang], dtype=np.float64)

            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q_const)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p, est_q_dyn)
            rec = evaluate_tum_against_gt(est_path, gt_path, dataset="D_pos_only", algo="algo_dyn")
            self.assertFalse(rec["has_gt_rot"])
            self.assertLess(rec["rpe_se3"]["1m"]["trans_rmse_mm"], 0.01)
            self.assertNotIn("aoe_rmse_deg", rec["umeyama_se3"])

    def test_sim3_scale_and_known_revisit_offset(self) -> None:
        t = np.linspace(0.0, 40.0, 201)
        # 往返路径：去程 0->10m，回程 10m->0
        x = np.concatenate([np.linspace(0.0, 10.0, 101), np.linspace(10.0, 0.0, 100)[1:]])
        # 让 t 长度为 200
        t = t[: len(x)]
        gt_p = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
        gt_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (len(x), 1))

        # 单目尺度缩为 0.5 倍并施加平移与旋转
        scale_true = 2.0
        r_true = _rot_z(-0.4)
        t_true = np.array([-0.5, 0.3, 1.1], dtype=np.float64)
        est_p, _ = apply_transform(gt_p, gt_q, 1.0 / scale_true, r_true.T, -r_true.T @ (t_true / scale_true))
        s_rec, r_rec, t_rec = align_umeyama_sim3(est_p, gt_p)
        self.assertAlmostEqual(s_rec, scale_true, places=6)
        np.testing.assert_allclose(r_rec, r_true, atol=1e-6)
        np.testing.assert_allclose(t_rec, t_true, atol=1e-6)

        # 在回程后半段人为注入 +12 mm X 偏移，检查重访一致性是否精确检出 12 mm
        drifted = gt_p.copy()
        drifted[150:, 0] += 0.012
        rev = compute_revisit_consistency_mm(t, drifted, gt_p, min_dt_s=25.0, max_gt_dist_m=0.5)
        self.assertGreater(rev["pair_count"], 0)
        self.assertAlmostEqual(rev["median_mm"], 12.0, places=3)

    def test_tum_jsonl_roundtrip_and_batch_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.array([10.0, 10.5, 11.0, 11.5, 12.0])
            p = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.5, 0.1, 0.0],
                    [1.0, 0.2, 0.1],
                    [1.5, 0.0, 0.2],
                    [2.0, -0.1, 0.1],
                ],
                dtype=np.float64,
            )
            q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(t), 1))
            gt_path = save_tum_trajectory(root / "gt.tum", t, p, q)
            est_p = p + np.array([0.0, 0.0, 0.005])
            est_path = save_tum_trajectory(root / "est.tum", t + 0.01, est_p, q)

            t_r, p_r, _ = load_tum_trajectory(gt_path)
            self.assertEqual(len(t_r), 5)
            np.testing.assert_allclose(p_r, p, atol=1e-6)

            idx_e, idx_g = associate_trajectories(t + 0.01, t, max_diff_s=0.05)
            self.assertEqual(list(idx_e), [0, 1, 2, 3, 4])
            self.assertEqual(list(idx_g), [0, 1, 2, 3, 4])

            rec = evaluate_tum_against_gt(est_path, gt_path, dataset="D_test", algo="algo_a", eval_sim3=True)
            self.assertEqual(rec["status"], "ok")
            self.assertAlmostEqual(rec["umeyama_se3"]["ate_3d_rmse_mm"], 0.0, places=4)

            jsonl = root / "truth.jsonl"
            jsonl.write_text(
                "\n".join(
                    json.dumps({"time": float(ti), "position": pi.tolist(), "quat_wxyz": [1.0, 0.0, 0.0, 0.0]})
                    for ti, pi in zip(t, p)
                )
                + "\n",
                encoding="utf-8",
            )
            tj, pj, qj = load_truth_jsonl_as_tum(jsonl)
            self.assertEqual(len(tj), 5)
            np.testing.assert_allclose(pj, p)
            np.testing.assert_allclose(qj, q)

            md, rows = aggregate_benchmark_table([rec, {"dataset": "D_test", "algo": "algo_fail", "status": "diverged"}])
            self.assertEqual(len(rows), 2)
            self.assertIn("algo_a", md)
            self.assertIn("diverged", md)


if __name__ == "__main__":
    unittest.main()
