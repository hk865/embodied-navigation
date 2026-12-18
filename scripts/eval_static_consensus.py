#!/usr/bin/env python3
"""离线比较雷达静态重访、射线留出和入图准入。"""
import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.consensus_benchmark import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dynamic03", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--mechanism", action="store_true", help="追加真实雷达静态支持机制对照")
    args = parser.parse_args()
    if args.mechanism and not args.dynamic03:
        parser.error("--mechanism requires --dynamic03")
    run(args.output, args.dynamic03, args.workers, mechanism=args.mechanism)


if __name__ == "__main__":
    main()
