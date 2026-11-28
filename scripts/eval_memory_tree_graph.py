#!/usr/bin/env python3
"""Thin offline CLI for CPU Tree+Graph retrieval, rerank, and paired eval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.semantic_mapping import run_tree_graph_eval


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate hierarchical Tree + 4-edge Graph retrieval and reranker."
    )
    parser.add_argument(
        "--dataset", type=Path, default=None, help="Optional paired episode benchmark JSON."
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Optional JSON output report path."
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Run built-in deterministic CPU smoke suite."
    )
    args = parser.parse_args(argv)

    report = run_tree_graph_eval(
        smoke=bool(args.smoke or args.dataset is None),
        dataset_path=args.dataset,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
