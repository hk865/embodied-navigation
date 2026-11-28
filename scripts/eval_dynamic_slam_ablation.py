#!/usr/bin/env python3
"""Thin CLI for same-input 3-way dynamic SLAM + tangential photometric ablation."""

from __future__ import annotations

import argparse
import json
import math
import sys

from embodied_navigation.perception.dynamic_slam_ablation import run_ablation_suite


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run same-input dynamic SLAM ablation (static_only vs lidar_kf_imm vs lidar_kf_imm_tangential_photo)."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run deterministic 32-beam LiDAR + 30 Hz 0.311 m camera smoke benchmark.",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=3.0,
        help="Simulation horizon in seconds (default: 3.0).",
    )
    return parser.parse_args(argv)


def _check_smoke_assertions(report: dict) -> list[str]:
    failures: list[str] = []
    if report["static_32beam_false_clear_rate"] != 0.0:
        failures.append(
            f"static_32beam_false_clear_rate={report['static_32beam_false_clear_rate']:.6f} != 0.0"
        )
    if report["static_32beam_gt_voxel_overlap_count"] != 0:
        failures.append(
            f"static_32beam_gt_voxel_overlap_count={report['static_32beam_gt_voxel_overlap_count']} != 0"
        )
    c_imm = report["lidar_kf_imm"]["crossing"]
    c_pho = report["lidar_kf_imm_tangential_photo"]["crossing"]
    if c_pho["f1"] < 0.70:
        failures.append(f"crossing dynamic F1 too low: {c_pho['f1']:.3f}")
    if c_pho["ghost_residual_rate"] >= 0.35:
        failures.append(f"ghost_residual_rate too high: {c_pho['ghost_residual_rate']:.3f}")
    if c_pho["track_coverage"] < 0.80:
        failures.append(f"crossing track_coverage too low: {c_pho['track_coverage']:.3f}")
    if (
        not math.isfinite(c_imm["transverse_rmse_m"])
        or not math.isfinite(c_pho["transverse_rmse_m"])
        or c_pho["transverse_rmse_m"] >= c_imm["transverse_rmse_m"]
    ):
        failures.append(
            f"tangential photometric transverse_rmse_m ({c_pho['transverse_rmse_m']:.4f}) "
            f"did not improve over lidar_kf_imm ({c_imm['transverse_rmse_m']:.4f})"
        )
    if (
        not math.isfinite(c_imm["common_transverse_rmse_m"])
        or not math.isfinite(c_pho["common_transverse_rmse_m"])
        or c_pho["common_transverse_rmse_m"] >= c_imm["common_transverse_rmse_m"]
    ):
        failures.append(
            f"common-step transverse_rmse_m ({c_pho['common_transverse_rmse_m']:.4f}) "
            f"did not improve over lidar_kf_imm ({c_imm['common_transverse_rmse_m']:.4f})"
        )
    h_imm = report["lidar_kf_imm"]["headon"]
    h_pho = report["lidar_kf_imm_tangential_photo"]["headon"]
    if (
        not math.isfinite(h_imm["radial_rmse_m"])
        or not math.isfinite(h_pho["radial_rmse_m"])
        or h_pho["radial_rmse_m"] > h_imm["radial_rmse_m"] + 0.015
    ):
        failures.append(
            f"head-on radial_rmse_m degraded: {h_pho['radial_rmse_m']:.4f} > {h_imm['radial_rmse_m']:.4f}"
        )
    if (
        not math.isfinite(h_imm["common_radial_rmse_m"])
        or not math.isfinite(h_pho["common_radial_rmse_m"])
        or h_pho["common_radial_rmse_m"] > h_imm["common_radial_rmse_m"] + 0.015
    ):
        failures.append(
            f"head-on common_radial_rmse_m degraded: {h_pho['common_radial_rmse_m']:.4f} > {h_imm['common_radial_rmse_m']:.4f}"
        )
    weak = report["lidar_kf_imm_tangential_photo"]["weak_texture"]
    if weak["vision_attempts"] <= 0 or weak["reject_rate"] < 0.90:
        failures.append(
            f"weak_texture gate failed: attempts={weak['vision_attempts']} reject_rate={weak['reject_rate']:.3f}"
        )
    occ = report["lidar_kf_imm_tangential_photo"]["occluded"]
    if occ["vision_attempts"] <= 0 or occ["reject_rate"] < 0.80:
        failures.append(
            f"occluded gate failed: attempts={occ['vision_attempts']} reject_rate={occ['reject_rate']:.3f}"
        )
    return failures


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_ablation_suite(duration_s=args.duration_s)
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
