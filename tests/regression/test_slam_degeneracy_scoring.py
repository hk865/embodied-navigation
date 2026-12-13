"""从单臂和批量命令验证安装外参独立性与评分阶段。"""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend import baseline_benchmark as benchmark
from scripts import eval_slam_baselines as cli


class SlamScoringGateTest(unittest.TestCase):
    def test_strict_rotation_fitter_raises(self):
        with self.assertRaisesRegex(ValueError, "严格评分"):
            benchmark.estimate_constant_sensor_rotation(np.eye(3), np.eye(3))

    def test_strict_single_and_batch_with_sim3(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            dataset = "M3DGR_Dynamic01"
            directory = root / dataset
            algo_dir = directory / "new_arm"
            algo_dir.mkdir(parents=True)
            gt = directory / "gt.tum"
            est = algo_dir / "traj.tum"
            t = np.arange(20) * 0.5
            sensor_q = Rotation.from_euler("z", t).as_quat()
            sensor_p = np.column_stack((t, np.sin(t), np.cos(t)))
            benchmark.save_tum_trajectory(est, t, sensor_p, sensor_q)
            mount = np.eye(4)
            mount[:3, :3] = Rotation.from_euler("x", 1.9).as_matrix()
            mount[:3, 3] = [0.2, -0.3, 0.1]
            truth_q = (Rotation.from_quat(sensor_q) * Rotation.from_matrix(mount[:3, :3])).as_quat()
            truth_p = sensor_p + Rotation.from_quat(sensor_q).apply(mount[:3, 3])
            benchmark.save_tum_trajectory(gt, t+1, truth_p, truth_q)
            calibrated = directory / "calibration.json"
            payload = {"evaluation_recording": dataset, "calibration_recording": "independent_mount_session",
                       "calibration_truth_sha256": hashlib.sha256(b"calibration").hexdigest(),
                       "evaluation_truth_sha256": hashlib.sha256(gt.read_bytes()).hexdigest(),
                       "fit_interval_ns": [0, 1000], "available_ns": 1500,
                       "time_offset_s": 1.0, "T_sensor_body": mount.tolist()}
            calibrated.write_text(json.dumps(payload))
            (algo_dir / "run_meta.json").write_text(json.dumps({"trajectory_type": "global_final", "eval_sim3": True}))
            single = root / "single.json"
            with patch.object(benchmark, "estimate_constant_sensor_rotation", side_effect=AssertionError("发生测试段拟合")):
                self.assertEqual(benchmark.evaluate_tum_against_gt(est, gt, dataset=dataset, algo="new_arm")["status"],
                                 "missing_independent_calibration")
                cli.main(["eval-one", "--est-tum", str(est), "--gt-tum", str(gt), "--dataset", dataset,
                          "--algo", "new_arm", "--trajectory-type", "global_final", "--eval-sim3",
                          "--calibration", str(calibrated), "--output-json", str(single)])
                with patch.object(cli, "_save_dataset_plot"):
                    cli.main(["batch", "--batch-dir", str(root)])
                for report in (single, algo_dir / "eval.json"):
                    rec = json.loads(report.read_text())
                    self.assertEqual(rec["status"], "ok")
                    self.assertEqual(rec["trajectory_type"], "global_final")
                    self.assertEqual(rec["scoring_protocol"], "strict")
                    self.assertLess(rec["umeyama_se3"]["aoe_rmse_deg"], 0.001)
                    self.assertLess(rec["sim3"]["ate_3d_rmse_mm"], 0.01)
                    self.assertEqual(len(rec["calibration_digest"]), 64)
                for key, value in (("calibration_truth_sha256", payload["evaluation_truth_sha256"]),
                                   ("available_ns", 2_000_000_000), ("fit_interval_ns", [10, 5]),
                                   ("calibration_recording", "M3DGR-dynamic_01/clip_0")):
                    calibrated.write_text(json.dumps(dict(payload, **{key: value})))
                    with self.assertRaises(ValueError):
                        benchmark.evaluate_tum_against_gt(est, gt, dataset=dataset, algo="new_arm",
                                                          calibration_path=calibrated, scoring_as_of_ns=2000)
                payload["calibration_recording"] = dataset
                calibrated.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "同一录制"):
                    benchmark.evaluate_tum_against_gt(est, gt, dataset=dataset, algo="new_arm",
                                                      calibration_path=calibrated)
                payload.update(fit_clock_id="evaluation_sensor", fit_interval_ns=[1_000_000_000, 1_000_000_001])
                calibrated.write_text(json.dumps(payload))
                with self.assertRaisesRegex(ValueError, "不重叠"):
                    benchmark.evaluate_tum_against_gt(est, gt, dataset=dataset, algo="new_arm", calibration_path=calibrated)
                payload.update(fit_interval_ns=[100_000_000_000, 101_000_000_000], available_ns=102_000_000_000)
                calibrated.write_text(json.dumps(payload))
                later = benchmark.evaluate_tum_against_gt(est, gt, dataset=dataset, algo="new_arm",
                                                          calibration_path=calibrated, scoring_as_of_ns=110_000_000_000)
                self.assertEqual(later["status"], "ok")

    def test_batch_missing_calibration_on_clipped_sequence(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            dataset = root / "M3DGR_Dynamic01_segment_A"
            arm = dataset / "run"
            arm.mkdir(parents=True)
            path = dataset / "gt.tum"
            path.write_text("0 0 0 0 0 0 0 1\n1 1 0 0 0 0 0 1\n")
            (arm / "traj.tum").write_bytes(path.read_bytes())
            with patch.object(cli, "_save_dataset_plot"), patch.object(
                    benchmark, "estimate_constant_sensor_rotation", side_effect=AssertionError("发生测试段拟合")):
                cli.main(["batch", "--batch-dir", str(root)])
            row = json.loads((root / "summary/benchmark_summary.json").read_text())["records"][0]
            self.assertEqual(row["status"], "missing_independent_calibration")
            self.assertIsNone(json.loads((root / "summary/benchmark_summary.json").read_text())["rows"][0]["ate_ume_rmse_mm"])

    def test_explicit_historical_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "traj.tum"
            t = np.arange(10.)
            benchmark.save_tum_trajectory(path, t, np.column_stack([t, t**2, np.sin(t)]),
                                          Rotation.from_euler("x", 0.2*t).as_quat())
            with patch.object(benchmark, "estimate_constant_sensor_rotation", side_effect=AssertionError("官方算法调用拟合")):
                official = benchmark.evaluate_tum_against_gt(path, path, dataset="indoor", algo="glim_odom")
                self.assertEqual(official["scoring_protocol"], "strict")
            rec = benchmark.evaluate_tum_against_gt(path, path, dataset="Dynamic01", algo="old",
                                                    scoring_protocol="historical_fit")
            self.assertEqual(rec["scoring_protocol"], "historical_fit")
            self.assertEqual(rec["status"], "ok")
