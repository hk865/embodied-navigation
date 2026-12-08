"""SLAM 横评 CLI 的学术口径、无姿态真值防护与绘图一致性测试。"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    accuracy_failure_reasons,
    aggregate_benchmark_table,
    evaluate_tum_against_gt,
    gt_has_valid_orientation,
    save_tum_trajectory,
    trajectory_type_for_algo,
    write_flat_csv,
)

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("eval_slam_baselines", ROOT / "scripts/eval_slam_baselines.py")
assert SPEC is not None and SPEC.loader is not None
eval_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eval_script)


def _yaw_quat(angle_rad: float) -> np.ndarray:
    c, s = np.cos(angle_rad * 0.5), np.sin(angle_rad * 0.5)
    return np.array([0.0, 0.0, s, c])


class TestEvalSlamBaselines(unittest.TestCase):
    def test_gt_orientation_placeholder_and_real_rotation(self) -> None:
        identity = np.tile([0.0, 0.0, 0.0, 1.0], (8, 1))
        self.assertFalse(gt_has_valid_orientation(identity))
        self.assertFalse(gt_has_valid_orientation(np.tile([0.0, 0.0, 0.0, -1.0], (8, 1))))
        moving = np.array([_yaw_quat(a) for a in np.linspace(0.0, 1.0, 8)])
        self.assertTrue(gt_has_valid_orientation(moving))

    def test_plot_alignment_uses_requested_max_diff(self) -> None:
        gt_t = np.arange(4, dtype=float)
        gt_p = np.column_stack([gt_t, np.zeros(4), np.zeros(4)])
        gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (4, 1))
        est_t = gt_t + 0.08
        aligned, _, elapsed = eval_script._align_plot_trajectory(
            est_t, gt_p, gt_q, gt_t, gt_p, max_diff_s=0.1,
        )
        self.assertEqual(len(aligned), 4)
        np.testing.assert_allclose(elapsed, est_t - gt_t[0])
        aligned, _, _ = eval_script._align_plot_trajectory(
            est_t, gt_p, gt_q, gt_t, gt_p, max_diff_s=0.05,
        )
        self.assertEqual(len(aligned), 0)

    def test_batch_threads_same_max_diff_to_scoring_and_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            algo_dir = ds_dir / "fast_lio2"
            algo_dir.mkdir(parents=True)
            (ds_dir / "gt.tum").write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
            (algo_dir / "traj.tum").write_text("0 0 0 0 0 0 0 1\n", encoding="utf-8")
            args = eval_script.build_parser().parse_args([
                "batch", "--batch-dir", str(root), "--max-diff-s", "0.2",
                "--ate-rmse-diverged-m", "15",
            ])
            metric = {"dataset": "dataset", "algo": "fast_lio2", "status": "ok", "umeyama_se3": {"ate_3d_rmse_mm": 1.0}}
            with (
                patch.object(eval_script, "evaluate_tum_against_gt", return_value=metric) as evaluate,
                patch.object(eval_script, "_save_dataset_plot") as plot,
            ):
                self.assertEqual(eval_script._run_batch(args), 0)
            self.assertEqual(evaluate.call_args.kwargs["max_diff_s"], 0.2)
            self.assertEqual(evaluate.call_args.kwargs["ate_rmse_diverged_m"], 15.0)
            self.assertEqual(plot.call_args.kwargs["max_diff_s"], 0.2)
            self.assertEqual(plot.call_args.kwargs["algo_statuses"], {"fast_lio2": "ok"})
            summary = json.loads((root / "summary/benchmark_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["max_diff_s"], 0.2)
            self.assertEqual(summary["ate_rmse_diverged_m"], 15.0)

    def test_position_only_gt_contract_and_na_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.linspace(0.0, 20.0, 101)
            angle = np.linspace(0.0, np.pi, len(t))
            gt_p = np.column_stack([5.0 * np.cos(angle), 5.0 * np.sin(angle), np.zeros(len(t))])
            gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
            est_q = np.array([_yaw_quat(a) for a in angle])
            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p, est_q)
            rec = evaluate_tum_against_gt(est_path, gt_path, dataset="position_only", algo="fast_lio2")
            self.assertFalse(rec["has_gt_rot"])
            self.assertEqual(rec["rpe_frame"], "world_pos_increment")
            for metrics in rec["rpe_se3"].values():
                self.assertEqual(metrics["frame"], "world_pos_increment")
                self.assertIsNone(metrics["rot_rmse_deg"])
            for value in rec["orientation_metrics"].values():
                self.assertIsNone(value)
            # 保留旧契约：无姿态 GT 时嵌套 ATE 指标不伪造 aoe 字段。
            self.assertNotIn("aoe_rmse_deg", rec["umeyama_se3"])
            table, rows = aggregate_benchmark_table([rec])
            self.assertIn("PosInc_1m / PosInc_5m (world, no GT rot)", table)
            self.assertIn("N/A / N/A / N/A / N/A", table)
            self.assertEqual(rows[0]["rpe_frame"], "world_pos_increment")
            csv_path = write_flat_csv(root / "summary.csv", rows)
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertIn("world_pos_increment", csv_text)
            self.assertIn("N/A", csv_text)

    def test_trajectory_types_are_explicit(self) -> None:
        self.assertEqual(trajectory_type_for_algo("glim_global"), "global_final")
        for algo in ("glim_odom", "fast_lio2", "ig_lio", "voxelmap", "kiss_icp", "openvins", "dynanav_backend_online"):
            self.assertEqual(trajectory_type_for_algo(algo), "causal_online")
        self.assertEqual(trajectory_type_for_algo("unlisted_algo"), "unknown")

    def test_diverged_accuracy_keeps_raw_metrics(self) -> None:
        rec = {
            "dataset": "isaac", "algo": "openvins", "status": "ok", "trajectory_type": "causal_online",
            "time_coverage_pct": 97.3, "umeyama_se3": {"ate_3d_rmse_mm": 127190.2},
        }
        self.assertEqual(accuracy_failure_reasons(rec), ["ate_rmse_m>10m"])
        table, rows = aggregate_benchmark_table([rec])
        self.assertEqual(rows[0]["ate_ume_rmse_mm"], 127190.2)
        self.assertIn("127190.2", table)
        self.assertEqual(accuracy_failure_reasons(rec, ate_rmse_diverged_m=200.0), [])
        self.assertEqual(accuracy_failure_reasons({"sim3": {"scale": 0.03}}), ["sim3_scale_outside_[0.1,10]"])

    def test_evaluation_marks_large_scale_error_diverged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.linspace(0.0, 10.0, 101)
            gt_p = np.column_stack([t, np.zeros(len(t)), np.zeros(len(t))])
            gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p * 20.0, gt_q)
            rec = evaluate_tum_against_gt(est_path, gt_path, dataset="isaac", algo="openvins")
            self.assertEqual(rec["status"], "diverged")
            self.assertGreater(rec["umeyama_se3"]["ate_3d_rmse_mm"], 10000.0)
            self.assertIn("ate_rmse_m>10m", rec["accuracy_failure_reasons"])

    def test_signed_z_error_and_clipping_disclosure(self) -> None:
        z_gt = np.array([1.0, 2.0, 3.0])
        z_est = np.array([1.2, 1.8, 4.0])
        np.testing.assert_allclose(eval_script._signed_z_error(z_est, z_gt), [0.2, -0.2, 1.0])
        gt_view = np.column_stack([np.arange(3.0), np.arange(3.0), z_gt])
        xy_lim = ((-2.0, 5.0), (-2.0, 2.0))
        clipped = np.column_stack([np.arange(3.0) + 10.0, np.arange(3.0), z_gt])
        label = eval_script._clipping_label("openvins", clipped, gt_view, xy_lim, z_limit_m=0.5, status="ok")
        self.assertIn("clipped", label)
        self.assertNotIn("diverged", label)
        self.assertIn("peak offset", label)
        label = eval_script._clipping_label("openvins", clipped, gt_view, xy_lim, z_limit_m=0.5, status="diverged")
        self.assertIn("diverged / clipped", label)

    def test_flat_gt_small_z_error_is_not_clipped_or_diverged(self) -> None:
        gt_p = np.column_stack([np.arange(3.0), np.zeros(3), np.full(3, 2.0)])
        est_p = gt_p.copy()
        est_p[:, 2] += 0.01
        label = eval_script._clipping_label(
            "fast_lio2", est_p, gt_p, ((-2.0, 5.0), (-2.0, 2.0)), z_limit_m=0.5, status="ok",
        )
        self.assertNotIn("clipped", label)
        self.assertNotIn("diverged", label)

    def test_diverged_but_not_clipped_keeps_diverged_label(self) -> None:
        gt_p = np.column_stack([np.arange(3.0), np.zeros(3), np.full(3, 2.0)])
        label = eval_script._clipping_label(
            "openvins", gt_p, gt_p, ((-2.0, 5.0), (-2.0, 2.0)), z_limit_m=0.5, status="diverged",
        )
        self.assertIn("diverged", label)
        self.assertNotIn("clipped", label)

    def test_historical_rpe_frame_fallback_and_attitude_na(self) -> None:
        records = [
            {
                "dataset": "old", "algo": "position_algo", "status": "ok", "has_gt_rot": False,
                "umeyama_se3": {"ate_3d_rmse_mm": 1.0, "aoe_rmse_deg": 99.0, "tilt_rmse_deg": 88.0},
                "rpe_se3": {"1m": {"trans_rmse_mm": 2.0, "rot_rmse_deg": 77.0}},
            },
            {
                "dataset": "old", "algo": "fast_lio2", "status": "ok", "has_gt_rot": True,
                "umeyama_se3": {"ate_3d_rmse_mm": 2.0, "aoe_rmse_deg": 1.0, "tilt_rmse_deg": 2.0},
                "rpe_se3": {"1m": {"trans_rmse_mm": 3.0, "rot_rmse_deg": 3.0}},
            },
            {"dataset": "old", "algo": "unlisted_algo", "status": "ok", "umeyama_se3": {"ate_3d_rmse_mm": 3.0}},
        ]
        table, rows = aggregate_benchmark_table(records)
        by_algo = {row["algo"]: row for row in rows}
        self.assertEqual(by_algo["position_algo"]["rpe_frame"], "world_pos_increment")
        self.assertIsNone(by_algo["position_algo"]["aoe_rmse_deg"])
        self.assertIsNone(by_algo["position_algo"]["tilt_rmse_deg"])
        self.assertIsNone(by_algo["position_algo"]["rpe_rot_deg"])
        self.assertEqual(by_algo["fast_lio2"]["rpe_frame"], "se3_body")
        self.assertEqual(by_algo["fast_lio2"]["aoe_rmse_deg"], 1.0)
        self.assertEqual(by_algo["unlisted_algo"]["rpe_frame"], "unknown")
        self.assertEqual(by_algo["unlisted_algo"]["trajectory_type"], "unknown")
        self.assertIn("Unknown Trajectory Type", table)

    def test_non_finite_accuracy_metrics_fail(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(
                    accuracy_failure_reasons({"umeyama_se3": {"ate_3d_rmse_mm": value}}),
                    ["non_finite_ate"],
                )
                self.assertEqual(
                    accuracy_failure_reasons({"sim3": {"scale": value}}),
                    ["non_finite_sim3_scale"],
                )

    def test_non_finite_evaluation_status_is_diverged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.linspace(0.0, 2.0, 11)
            gt_p = np.column_stack([t, np.zeros(len(t)), np.zeros(len(t))])
            gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p, gt_q)
            with patch(
                "embodied_navigation.localization_mapping.backend.baseline_benchmark.compute_ate_metrics",
                return_value={"ate_3d_rmse_mm": float("nan")},
            ):
                rec = evaluate_tum_against_gt(est_path, gt_path, dataset="finite_check", algo="fast_lio2")
            self.assertEqual(rec["status"], "diverged")
            self.assertIn("non_finite_ate", rec["accuracy_failure_reasons"])

    def test_non_finite_sim3_scale_status_is_diverged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = np.linspace(0.0, 2.0, 11)
            gt_p = np.column_stack([t, np.zeros(len(t)), np.zeros(len(t))])
            gt_q = np.tile([0.0, 0.0, 0.0, 1.0], (len(t), 1))
            gt_path = save_tum_trajectory(root / "gt.tum", t, gt_p, gt_q)
            est_path = save_tum_trajectory(root / "est.tum", t, gt_p, gt_q)
            with patch(
                "embodied_navigation.localization_mapping.backend.baseline_benchmark.align_umeyama_sim3",
                return_value=(float("nan"), np.eye(3), np.zeros(3)),
            ):
                rec = evaluate_tum_against_gt(
                    est_path, gt_path, dataset="finite_check", algo="openvins", eval_sim3=True,
                )
            self.assertEqual(rec["status"], "diverged")
            self.assertIn("non_finite_sim3_scale", rec["accuracy_failure_reasons"])

    def test_markdown_groups_trajectory_types_and_ranks_separately(self) -> None:
        records = [
            {"dataset": "d", "algo": "online_b", "status": "ok", "trajectory_type": "causal_online", "umeyama_se3": {"ate_3d_rmse_mm": 20.0}},
            {"dataset": "d", "algo": "final_a", "status": "ok", "trajectory_type": "global_final", "umeyama_se3": {"ate_3d_rmse_mm": 1.0}},
            {"dataset": "d", "algo": "online_a", "status": "ok", "trajectory_type": "causal_online", "umeyama_se3": {"ate_3d_rmse_mm": 10.0}},
            {"dataset": "d", "algo": "mystery", "status": "ok", "umeyama_se3": {"ate_3d_rmse_mm": 2.0}},
        ]
        table, rows = aggregate_benchmark_table(records)
        self.assertLess(table.index("### Causal Online"), table.index("### Global Final"))
        self.assertLess(table.index("### Global Final"), table.index("### Unknown Trajectory Type"))
        self.assertEqual(table.count("| 数据集 | 算法 | 轨迹类型 |"), 3)
        table_lines = [line for line in table.splitlines() if line.startswith("|")]
        self.assertEqual({len(line.split("|")) - 2 for line in table_lines}, {14})
        online_section = table.split("### Causal Online", 1)[1].split("### Global Final", 1)[0]
        self.assertIn("online_a", online_section)
        self.assertNotIn("final_a", online_section)
        self.assertLess(online_section.index("online_a"), online_section.index("online_b"))
        online_a_line = next(line for line in online_section.splitlines() if "online_a" in line)
        online_b_line = next(line for line in online_section.splitlines() if "online_b" in line)
        final_a_line = next(line for line in table.splitlines() if "final_a" in line)
        self.assertIn("**10.0**", online_a_line)
        self.assertNotIn("**20.0**", online_b_line)
        self.assertIn("**1.0**", final_a_line)
        self.assertEqual([row["trajectory_type"] for row in rows], ["causal_online", "causal_online", "global_final", "unknown"])


if __name__ == "__main__":
    unittest.main()
