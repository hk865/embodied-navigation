#!/usr/bin/env python3
"""用准确标定噪声的真值代理轨迹验证 B6 动态建图与跟踪性能（离线纯 CPU）。"""

from __future__ import annotations

import argparse
import json
import math
import sys

from embodied_navigation.localization_mapping.proprio_observer.surrogate import (
    SurrogateNoiseConfig,
    build_surrogate_motion_trajectory,
)
from embodied_navigation.perception.dynamic_slam_ablation import (
    run_ablation_suite,
    sample_truth_trajectory,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="执行带噪运动代理三路对照与协方差标定门禁检查。",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=3.0,
        help="仿真时长秒数（默认 3.0）。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="随机数种子（默认 2026）。",
    )
    return parser.parse_args(argv)


def _check_smoke_assertions(report: dict) -> list[str]:
    """核验真值基线、标定轮速+GPS代理及未标定打滑失配对照门禁。"""
    failures: list[str] = []

    truth_slam = report["truth_pose"]["slam"]
    if truth_slam["static_32beam_false_clear_rate"] != 0.0:
        failures.append(f"truth static_32beam_false_clear_rate={truth_slam['static_32beam_false_clear_rate']:.6f} != 0.0")
    if truth_slam["static_32beam_gt_voxel_overlap_count"] != 0:
        failures.append(f"truth static_32beam_gt_voxel_overlap_count={truth_slam['static_32beam_gt_voxel_overlap_count']} != 0")
    t_imm = truth_slam["lidar_kf_imm"]["crossing"]
    t_pho = truth_slam["lidar_kf_imm_tangential_photo"]["crossing"]
    if t_pho["f1"] < 0.70 or t_pho["ghost_residual_rate"] >= 0.35 or t_pho["track_coverage"] < 0.80:
        failures.append("truth crossing baseline gate failed")
    if t_pho["transverse_rmse_m"] >= t_imm["transverse_rmse_m"]:
        failures.append("truth tangential photometric did not improve over lidar_kf_imm")

    cal_entry = report["calibrated_wheel_gps"]
    cal_m = cal_entry["calibration"]
    cal_s = cal_entry["slam"]
    if not (4.5 <= cal_m["delta_nees_mean"] <= 7.5):
        failures.append(f"calibrated delta_nees_mean={cal_m['delta_nees_mean']:.3f} out of [4.5, 7.5]")
    if not (2.0 <= cal_m["vel_nees_mean"] <= 4.0):
        failures.append(f"calibrated vel_nees_mean={cal_m['vel_nees_mean']:.3f} out of [2.0, 4.0]")
    if cal_m["pose_pos_rmse_m"] >= 0.05:
        failures.append(f"calibrated pose_pos_rmse_m={cal_m['pose_pos_rmse_m']:.4f} >= 0.05")
    if cal_s["static_32beam_false_clear_rate"] >= 0.02:
        failures.append(f"calibrated static_32beam_false_clear_rate={cal_s['static_32beam_false_clear_rate']:.4f} >= 0.02")

    c_imm = cal_s["lidar_kf_imm"]["crossing"]
    c_pho = cal_s["lidar_kf_imm_tangential_photo"]["crossing"]
    c_weak = cal_s["lidar_kf_imm_tangential_photo"]["weak_texture"]
    c_occ = cal_s["lidar_kf_imm_tangential_photo"]["occluded"]
    if not math.isfinite(c_pho["f1"]) or c_pho["f1"] < 0.65:
        failures.append(f"calibrated crossing f1={c_pho['f1']:.3f} < 0.65")
    if c_pho["ghost_residual_rate"] >= 0.35:
        failures.append(f"calibrated ghost_residual_rate={c_pho['ghost_residual_rate']:.3f} >= 0.35")
    if c_pho["track_coverage"] < 0.80:
        failures.append(f"calibrated track_coverage={c_pho['track_coverage']:.3f} < 0.80")
    if (
        not math.isfinite(c_imm["transverse_rmse_m"])
        or not math.isfinite(c_pho["transverse_rmse_m"])
        or c_pho["transverse_rmse_m"] >= c_imm["transverse_rmse_m"]
    ):
        failures.append(
            f"calibrated tangential photo transverse_rmse_m={c_pho['transverse_rmse_m']:.4f} "
            f"did not improve over lidar_kf_imm={c_imm['transverse_rmse_m']:.4f}"
        )
    if c_weak["vision_attempts"] <= 0 or c_weak["reject_rate"] < 0.90:
        failures.append(f"calibrated weak_texture reject_rate={c_weak['reject_rate']:.3f} < 0.90")
    if c_occ["vision_attempts"] <= 0 or c_occ["reject_rate"] < 0.80:
        failures.append(f"calibrated occluded reject_rate={c_occ['reject_rate']:.3f} < 0.80")

    uncal_m = report["uncalibrated_slip_spike"]["calibration"]
    if uncal_m["delta_nees_mean"] <= cal_m["delta_nees_mean"] * 1.4:
        failures.append(
            f"uncalibrated delta_nees_mean={uncal_m['delta_nees_mean']:.3f} "
            f"<= 1.4 * calibrated ({cal_m['delta_nees_mean']:.3f})"
        )
    if uncal_m["min_gate_weight"] >= cal_m["min_gate_weight"]:
        failures.append(
            f"uncalibrated min_gate_weight={uncal_m['min_gate_weight']:.4e} "
            f">= calibrated ({cal_m['min_gate_weight']:.4e})"
        )
    return failures


def run_surrogate_dynamic_eval(*, duration_s: float = 3.0, seed: int = 2026) -> dict:
    """运行真值、准确标定轮速+GPS、及未标定打滑三组同输入动态对照。"""
    truth_samples = sample_truth_trajectory(duration_s=duration_s, dt_s=0.005)
    truth_static = sample_truth_trajectory(duration_s=1.3, dt_s=0.005)

    cal_cfg = SurrogateNoiseConfig(
        gps_period_s=0.20,
        slip_events=((1.0, 1.5, 3.0),),
        calibrated=True,
        seed=seed,
    )
    uncal_cfg = SurrogateNoiseConfig(
        gps_period_s=0.20,
        slip_events=((1.0, 1.5, 3.0),),
        calibrated=False,
        seed=seed,
    )

    cal_bundle = build_surrogate_motion_trajectory(truth_samples, cal_cfg)
    cal_static_bundle = build_surrogate_motion_trajectory(truth_static, cal_cfg)
    uncal_bundle = build_surrogate_motion_trajectory(truth_samples, uncal_cfg)
    uncal_static_bundle = build_surrogate_motion_trajectory(truth_static, uncal_cfg)

    truth_slam = run_ablation_suite(duration_s=duration_s)
    cal_slam = run_ablation_suite(
        duration_s=duration_s,
        estimator_traj_samples=list(cal_bundle.est_samples),
        static_estimator_traj_samples=list(cal_static_bundle.est_samples),
    )
    uncal_slam = run_ablation_suite(
        duration_s=duration_s,
        estimator_traj_samples=list(uncal_bundle.est_samples),
        static_estimator_traj_samples=list(uncal_static_bundle.est_samples),
    )

    return {
        "duration_s": float(duration_s),
        "seed": int(seed),
        "truth_pose": {"slam": truth_slam},
        "calibrated_wheel_gps": {
            "regime_tags": sorted({p.regime for p in cal_bundle.priors}),
            "calibration": cal_bundle.metrics.to_dict(),
            "slam": cal_slam,
        },
        "uncalibrated_slip_spike": {
            "regime_tags": sorted({p.regime for p in uncal_bundle.priors}),
            "calibration": uncal_bundle.metrics.to_dict(),
            "slam": uncal_slam,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """脚本主入口。"""
    args = _parse_args(argv)
    report = run_surrogate_dynamic_eval(duration_s=args.duration_s, seed=args.seed)
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.smoke:
        failures = _check_smoke_assertions(report)
        if failures:
            for item in failures:
                print(f"SMOKE_FAIL: {item}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
