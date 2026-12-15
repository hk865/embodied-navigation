"""四尺子评测工具单元测试：遥测解析、SE(3) 对齐与路径/周期合规检查。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from embodied_navigation.localization_mapping.frontend_four_ruler_eval import (
    compute_umeyama_se3_transform,
    parse_frontend_telemetry,
    score_heldout_wall_thickness,
)


class FrontendFourRulerEvalTests(unittest.TestCase):
    """验证统一前端四尺子评测核心辅助逻辑。"""

    def test_compute_umeyama_se3_transform_exact_rigid(self) -> None:
        """无噪声刚体点云对齐应零误差恢复旋转和平移。"""
        rng = np.random.default_rng(7)
        est = rng.normal(size=(40, 3))
        theta = 0.37
        rot_true = np.array(
            [
                [np.cos(theta), -np.sin(theta), 0.0],
                [np.sin(theta), np.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        trans_true = np.array([1.2, -0.8, 0.4], dtype=np.float64)
        gt = est @ rot_true.T + trans_true
        rot, trans = compute_umeyama_se3_transform(est, gt)
        np.testing.assert_allclose(rot, rot_true, atol=1e-10)
        np.testing.assert_allclose(trans, trans_true, atol=1e-10)

    def test_distinct_voxels_and_heldout_outliers(self) -> None:
        """正负同号体素各自拟合，半径内超百毫米残差单列。"""
        centers = [(0.75, 0.75, 0.15), (-0.25, -0.25, 0.25)]
        centers.extend((i + 0.25, 0.25, 0.15) for i in range(2, 20))
        offsets = np.array([(x, y, 0) for x in np.linspace(-0.1, 0.1, 5)
                            for y in np.linspace(-0.1, 0.1, 5)])
        train = np.vstack([c + offsets for c in centers])
        held = np.repeat(centers[:2], 50, axis=0)
        held[::4, 2] += 0.15
        with tempfile.TemporaryDirectory() as tmp:
            tum, cfg = Path(tmp) / "pose.tum", Path(tmp) / "frontend.yaml"
            tum.write_text("".join(f"{i} 0 0 0 0 0 0 1\n" for i in range(1, 21)))
            cfg.write_text("/**: {ros__parameters: {extrin_calib: {extrinsic_T: [0, 0, 0], "
                           "extrinsic_R: [1, 0, 0, 0, 1, 0, 0, 0, 1]}}}")
            wall = score_heldout_wall_thickness(
                [(1., train), (2., held)], tum, cfg, total_bag_scans=2, holdout_mod=2,
            )
        self.assertEqual(wall["status"], "ok")
        self.assertEqual(wall["train_plane_voxels"], 20)
        self.assertEqual(wall["heldout_matched_pts"], 100)
        self.assertAlmostEqual(wall["heldout_wall_median_mm"], 0.)
        self.assertAlmostEqual(wall["heldout_wall_p90_mm"], 150.)
        self.assertAlmostEqual(wall["search_radius_m"], 0.4)
        self.assertAlmostEqual(wall["outlier_gt100mm_pct"], 25.)
        self.assertAlmostEqual(wall["gross_outlier_gt500mm_pct"], 0.)

    def test_parse_frontend_telemetry_extracts_summary_and_perf(self) -> None:
        """应完整提取 rev 生命周期、帧计数、耗时分布与峰值内存。"""
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "frontend.log"
            log.write_text(
                "\n".join(
                    [
                        "[INFO] ready",
                        "[INFO] [UNIFIED_FRONTEND] summary pre_dyn_box=12 zupt_fired=1 zupt_cv_blocked=2 "
                        "rev_kfs=1539 rev_verified=4000 rev_active=259 rev_disputed=751 rev_archived=3",
                        "[INFO] [UNIFIED_FRONTEND] perf calls=1540 bootstrap=1 tracking=1538 "
                        "rejected=1 commit_fail=0 solve_mean_ms=8.125 solve_p95_ms=14.500 "
                        "solve_max_ms=21.000 rss_hwm_mb=412.5",
                        "Average time: 0.008125",
                    ]
                ),
                encoding="utf-8",
            )
            parsed = parse_frontend_telemetry(log)
            self.assertEqual(parsed["sync_warnings"], 0)
            self.assertEqual(parsed["skipped_markers"], 0)
            self.assertAlmostEqual(parsed["logged_avg_time_raw"], 0.008125)
            self.assertEqual(parsed["rev_summary"]["rev_kfs"], 1539)
            self.assertEqual(parsed["rev_summary"]["rev_verified"], 4000)
            self.assertEqual(parsed["rev_summary"]["rev_archived"], 3)
            self.assertEqual(parsed["frame_perf"]["tracking"], 1538)
            self.assertEqual(parsed["frame_perf"]["rejected"], 1)
            self.assertAlmostEqual(parsed["frame_perf"]["solve_p95_ms"], 14.5)
            self.assertAlmostEqual(parsed["frame_perf"]["rss_hwm_mb"], 412.5)


if __name__ == "__main__":
    unittest.main()
