#!/usr/bin/env python3
"""Thin CLI for offline Habitat Official Scorer Parity & Dual-Radius reconciliation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    format_reconciliation_markdown,
    replay_run_directory,
)
from embodied_navigation.common.runtime_io import atomic_write_json


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay closed-loop Habitat reports/traces under HM3D/OVON/GOAT official "
            "viewpoint-geodesic parity and 1.0 m / 1.8 m dual-radius criteria."
        )
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to a Habitat run directory containing habitat_eval_report.json files.",
    )
    parser.add_argument(
        "--expected-scenes",
        nargs="*",
        default=[],
        help="Optional expected scene IDs or 5-digit scene codes for denominator accounting.",
    )
    parser.add_argument(
        "--profile",
        choices=("all", *tuple(BENCHMARK_PROFILES.keys())),
        default="all",
        help="Optional benchmark profile highlight (default: all columns).",
    )
    parser.add_argument(
        "--out-json",
        default="",
        help="Optional output path to write the full JSON parity report.",
    )
    parser.add_argument(
        "--out-md",
        default="",
        help="Optional output path to write the Markdown reconciliation report.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stdout format (default: markdown).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = replay_run_directory(
        args.run_dir,
        expected_scenes=args.expected_scenes,
    )
    if args.profile != "all":
        report["highlighted_profile"] = args.profile

    if args.out_json:
        atomic_write_json(Path(args.out_json), report)
    if args.out_md:
        md_path = Path(args.out_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_reconciliation_markdown(report), encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_reconciliation_markdown(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
