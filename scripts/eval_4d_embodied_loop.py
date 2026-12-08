#!/usr/bin/env python3
"""Thin offline CLI for full-stack 4D embodied loop smoke benchmark (< 300 lines)."""

from __future__ import annotations

import argparse
import json
import sys

from embodied_navigation.agent.adapters.four_d_embodied_eval import (
    run_4d_embodied_loop_eval_suite,
)


def _check_smoke_assertions(report: dict) -> list[str]:
    failures: list[str] = []
    sc = report["scenarios"]
    summary = report["summary"]

    s1 = sc["static_multifloor_and_28cm_loop"]
    if s1["static_false_cancels"] != 0:
        failures.append(f"static_false_cancels={s1['static_false_cancels']} != 0")
    if s1["not_visible_false_deltas"] != 0:
        failures.append(f"not_visible_false_deltas={s1['not_visible_false_deltas']} != 0")
    if s1["loop_gate_decision"] != "continue" or not s1["arrived_multifloor"] or not s1["stop_verified"]:
        failures.append(f"s1 gate/arrival/stop failed: {s1}")

    s2 = sc["dynamic_pedestrian_preempt_cancel_resume"]
    if not (
        s2["preempt_action"] == "preempt"
        and s2["preempt_accepted"]
        and s2["cancel_action"] == "cancel"
        and s2["cancel_accepted"]
        and s2["cancel_run_continues"]
        and not s2["terminal_stop_emitted"]
        and s2["resumed_waypoint_reached"]
    ):
        failures.append(f"s2 dynamic preempt/cancel/resume failed: {s2}")

    s3 = sc["furniture_moved_and_pre_stop"]
    if not (
        s3["stale_delta_emitted"]
        and s3["old_waypoint_cancelled"]
        and not s3["stop_old_allowed"]
        and s3["stale_excluded_from_retrieval"]
        and s3["stop_new_allowed"]
    ):
        failures.append(f"s3 furniture moved failed: {s3}")

    s4 = sc["crossing_ambiguity_and_swap"]
    if not (
        s4["ambiguity_action"] == "continue"
        and s4["ambiguity_false_deltas"] == 0
        and not s4["stop_during_ambiguity_allowed"]
        and s4["zero_future_leak"]
        and s4["swap_action"] == "preempt"
        and s4["rerouted_instance_id"] == s4["true_instance_id"]
        and not s4["stop_wrong_id_allowed"]
        and s4["stop_true_id_allowed"]
    ):
        failures.append(f"s4 crossing swap failed: {s4}")

    s5 = sc["loop_clearance_crisis"]
    if not (
        s5["loop_gate_decision"] == "cancel"
        and s5["loop_gate_recoverable"]
        and s5["cancel_accepted"]
        and s5["cancel_run_continues"]
        and s5["replanned_arrived"]
    ):
        failures.append(f"s5 loop clearance crisis failed: {s5}")

    if summary["static_false_cancels"] != 0 or not summary["all_stops_verified"] or not summary["invalid_stops_rejected"]:
        failures.append(f"summary check failed: {summary}")

    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run full-stack 4D perception -> memory -> gate -> arbiter -> mailbox benchmark."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run deterministic 5-scenario full-stack 4D loop smoke benchmark.",
    )
    args = parser.parse_args(argv)

    report = run_4d_embodied_loop_eval_suite()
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
