#!/usr/bin/env python3
"""离线复核历史面元在独立时间窗口的可见性。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_evidence.records import DEVELOPMENT
from embodied_navigation.localization_mapping.ghost_evidence.study import ARMS, panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint", type=Path, required=True, help="联合实验目录，仅只读访问开发集")
    parser.add_argument("--destination", type=Path, required=True, help="全新离线评分输出目录")
    parser.add_argument("--sequence", required=True, choices=DEVELOPMENT)
    parser.add_argument("--cpu", required=True, choices=("P", "E"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--samples", nargs="+", choices=("deciles", "centers", "all"), default=["deciles"])
    parser.add_argument("--candidate", type=Path, help="额外真实前端 J 的同格式回放目录")
    parser.add_argument("--reuse", type=Path, help="仅复用已完结同核基准的 panels 与 holdout")
    parser.add_argument("--recorded", type=Path, help="单列可记录原始算法的回放，另与原版核对")
    args = parser.parse_args()
    extra = {}
    if args.candidate:
        extra["J"] = args.candidate
    if args.recorded:
        extra["recorded"] = args.recorded
    panel(args.joint, args.sequence, args.cpu, args.destination, args.arms, args.samples, extra, args.reuse)


if __name__ == "__main__":
    main()
