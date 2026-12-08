#!/usr/bin/env python3
"""Thin CLI for same-input 4D object segmentation, tracking, and causal evolution benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys

from embodied_navigation.localization_mapping.semantic_mapping.four_d_eval import (
    run_4d_benchmark_suite,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 4D object tracking, free-ray clearing, disambiguation, and articulation promotion."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run deterministic 5-scenario 4D smoke benchmark and verify quantitative gates.",
    )
    return parser.parse_args(argv)


def _check_smoke_assertions(report: dict) -> list[str]:
    failures: list[str] = []
    sc = report["scenarios"]
    summary = report["summary"]

    s1 = sc["loop_shift_15cm"]
    if s1["causal_false_moves"] != 0 or s1["unstripped_false_moves"] <= 0:
        failures.append(
            f"loop_shift failed: causal={s1['causal_false_moves']} unstripped={s1['unstripped_false_moves']}"
        )

    s2 = sc["moved_and_occluded"]
    if s2["stale_revisit_relative_reduction"] < 0.25:
        failures.append(
            f"stale_revisit_relative_reduction={s2['stale_revisit_relative_reduction']:.4f} < 0.25"
        )
    if s2["causal_false_deletion_rate"] != 0.0:
        failures.append(
            f"causal_false_deletion_rate={s2['causal_false_deletion_rate']:.4f} != 0.0"
        )

    s3 = sc["crossing_ambiguity_swap"]
    if not s3["crossing_ambiguity_observed"]:
        failures.append("crossing_ambiguity_swap did not enter pending_ambiguity")
    if not s3["swap_recorded"]:
        failures.append("crossing_ambiguity_swap did not record identity_swapped")
    if not s3["wrong_swap_rejected"]:
        failures.append("crossing_ambiguity_swap did not reject mismatched appearance swap")
    if not s3["zero_future_leak_before_learned_ns"]:
        failures.append("crossing_ambiguity_swap leaked identity_swapped before system_learned_ns")

    if summary["causal_total_id_switches"] >= summary["naive_total_id_switches"]:
        failures.append(
            f"id_switches did not drop: causal={summary['causal_total_id_switches']} "
            f"naive={summary['naive_total_id_switches']}"
        )
    if summary["causal_mean_idf1"] <= summary["naive_mean_idf1"]:
        failures.append(
            f"idf1 did not improve: causal={summary['causal_mean_idf1']:.4f} "
            f"naive={summary['naive_mean_idf1']:.4f}"
        )

    s4 = sc["articulated_door_vs_static"]
    if not s4["swinging_door_promoted"] or s4["swinging_door_kind"] != "articulated_revolute":
        failures.append(f"swinging_door not promoted as revolute: {s4}")
    if (
        s4["swinging_door_heldout_rmse_m"] is None
        or not math.isfinite(s4["swinging_door_heldout_rmse_m"])
        or s4["swinging_door_heldout_rmse_m"] >= s4["swinging_door_static_rmse_m"]
        or s4["swinging_door_heldout_rmse_m"] >= s4["swinging_door_rigid_rmse_m"]
    ):
        failures.append(f"swinging_door held-out RMSE did not beat baselines: {s4}")
    if not s4["sliding_drawer_promoted"] or s4["sliding_drawer_kind"] != "articulated_prismatic":
        failures.append(f"sliding_drawer not promoted as prismatic: {s4}")
    if s4["stationary_half_open_door_promoted"]:
        failures.append("stationary half-open door was falsely promoted")
    if s4["wobbling_cart_promoted"]:
        failures.append("wobbling cart was falsely promoted")

    s5 = sc["stopped_pedestrian_and_occlusion"]
    if not s5["stopped_stays_dynamic_agent"] or not s5["excluded_from_static_layer"]:
        failures.append(f"stopped pedestrian violated dynamic_agent persistence: {s5}")
    if not s5["occluded_predicted_seen"]:
        failures.append("stopped_pedestrian_and_occlusion did not enter occluded_predicted")
    if not (s5["skeleton_disabled_is_none"] and s5["skeleton_upper_only_is_none"] and s5["skeleton_full_built"]):
        failures.append(f"skeleton gating check failed: {s5}")

    return failures


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report = run_4d_benchmark_suite()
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
