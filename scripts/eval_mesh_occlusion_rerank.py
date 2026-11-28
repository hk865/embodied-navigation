#!/usr/bin/env python3
"""Thin offline CLI for local Mesh first-hit vs voxel/depth occlusion reranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.semantic_mapping import run_occlusion_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate mesh first-hit vs voxel/depth occlusion reranking."
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Frozen occlusion benchmark JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output report path.")
    parser.add_argument("--smoke", action="store_true", help="Run built-in synthetic smoke benchmark.")
    parser.add_argument("--top-k", type=int, default=20, help="Top-K candidates per query.")
    args = parser.parse_args(argv)

    report = run_occlusion_eval(
        dataset=args.dataset,
        output=args.output,
        smoke=args.smoke,
        top_k=args.top_k,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
