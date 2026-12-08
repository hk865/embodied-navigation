"""测试带准确噪声标定的本体运动代理与 B6 动态 SLAM 闭环验证。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.proprio_observer import (
    SurrogateNoiseConfig,
    build_surrogate_motion_trajectory,
)
from embodied_navigation.perception.dynamic_slam_ablation import (
    run_ablation_suite,
    sample_truth_trajectory,
)


class ProprioSurrogateDynamicTests(unittest.TestCase):
    """验证带噪真值代理的协议合规性、标定统计区分度与 B6 消融联动。"""

    def test_config_rejects_invalid_inputs(self) -> None:
        """非法噪声标准差、打滑窗或随机种子应显式抛出 ValueError。"""
        with self.assertRaises(ValueError):
            SurrogateNoiseConfig(odom_trans_sigma_m=(0.0, 0.002, 0.002))
        with self.assertRaises(ValueError):
            SurrogateNoiseConfig(slip_events=((1.5, 1.0, 2.0),))
        with self.assertRaises(ValueError):
            SurrogateNoiseConfig(slip_events=((1.0, 1.5, 0.5),))
        with self.assertRaises(ValueError):
            SurrogateNoiseConfig(gps_period_s=-0.1)

    def test_deterministic_reproducibility_and_prior_quarantine(self) -> None:
        """同种子下生成结果完全一致，且所有先验均显式隔离标注 surrogate 标签。"""
        truth = sample_truth_trajectory(duration_s=1.6, dt_s=0.005)
        cfg = SurrogateNoiseConfig(
            gps_period_s=0.20,
            slip_events=((1.0, 1.4, 3.0),),
            calibrated=True,
            seed=2026,
        )
        b1 = build_surrogate_motion_trajectory(truth, cfg)
        b2 = build_surrogate_motion_trajectory(truth, cfg)

        self.assertEqual(len(b1.est_samples), len(truth))
        self.assertEqual(len(b1.priors), len(truth) - 1)
        self.assertGreater(b1.metrics.gps_update_count, 5)
        self.assertEqual(len(b1.b6_inputs), b1.metrics.gps_update_count)

        for (_, p1), (_, p2) in zip(b1.est_samples, b2.est_samples):
            np.testing.assert_allclose(p1, p2)

        regimes = {p.regime for p in b1.priors}
        self.assertEqual(regimes, {"surrogate_nominal_noisy_truth", "surrogate_slip_noisy_truth"})
        for prior in b1.priors:
            self.assertTrue(prior.valid)
            self.assertTrue(np.all(prior.cov_delta_diag > 0.0))
            self.assertTrue(np.all(prior.cov_vel_diag > 0.0))

    def test_calibrated_vs_uncalibrated_nees_and_gate_weight(self) -> None:
        """准确标定组 NEES 应贴近自由度 6/3，未标定打滑组 NEES 暴涨且门控权重大降。"""
        truth = sample_truth_trajectory(duration_s=3.0, dt_s=0.005)
        cal = build_surrogate_motion_trajectory(
            truth,
            SurrogateNoiseConfig(gps_period_s=0.20, slip_events=((1.0, 1.5, 3.0),), calibrated=True, seed=2026),
        )
        uncal = build_surrogate_motion_trajectory(
            truth,
            SurrogateNoiseConfig(gps_period_s=0.20, slip_events=((1.0, 1.5, 3.0),), calibrated=False, seed=2026),
        )
        self.assertGreaterEqual(cal.metrics.delta_nees_mean, 4.5)
        self.assertLessEqual(cal.metrics.delta_nees_mean, 7.5)
        self.assertGreaterEqual(cal.metrics.vel_nees_mean, 2.0)
        self.assertLessEqual(cal.metrics.vel_nees_mean, 4.0)
        self.assertLess(cal.metrics.pose_pos_rmse_m, 0.05)
        self.assertGreater(uncal.metrics.delta_nees_mean, cal.metrics.delta_nees_mean * 1.4)
        self.assertLess(uncal.metrics.min_gate_weight, cal.metrics.min_gate_weight)

    def test_end_to_end_dynamic_slam_with_calibrated_surrogate(self) -> None:
        """注入准确标定的轮速+GPS代理轨迹后 B6 动态过滤与跟踪仍应维持高质量指标。"""
        truth = sample_truth_trajectory(duration_s=3.0, dt_s=0.005)
        truth_static = sample_truth_trajectory(duration_s=1.3, dt_s=0.005)
        cfg = SurrogateNoiseConfig(gps_period_s=0.20, slip_events=((1.0, 1.5, 3.0),), calibrated=True, seed=2026)
        bundle = build_surrogate_motion_trajectory(truth, cfg)
        static_bundle = build_surrogate_motion_trajectory(truth_static, cfg)

        report = run_ablation_suite(
            duration_s=3.0,
            estimator_traj_samples=list(bundle.est_samples),
            static_estimator_traj_samples=list(static_bundle.est_samples),
        )
        self.assertLess(report["static_32beam_false_clear_rate"], 0.02)
        crossing_imm = report["lidar_kf_imm"]["crossing"]
        crossing = report["lidar_kf_imm_tangential_photo"]["crossing"]
        self.assertGreaterEqual(crossing["f1"], 0.65)
        self.assertLess(crossing["ghost_residual_rate"], 0.35)
        self.assertGreaterEqual(crossing["track_coverage"], 0.80)
        self.assertLess(crossing["transverse_rmse_m"], crossing_imm["transverse_rmse_m"])


if __name__ == "__main__":
    unittest.main()
