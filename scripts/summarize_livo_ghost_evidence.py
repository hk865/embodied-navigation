#!/usr/bin/env python3
"""复核原始文件完整性，按核型、序列、取样和候选输出机器可读对照。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_evidence.paired import paired
from embodied_navigation.localization_mapping.ghost_evidence.tables import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="本次独立复核根目录")
    parser.add_argument("--source-tree", required=True, type=Path, help="联合前端评分实现")
    parser.add_argument("--frontend", required=True, type=Path, help="含关闭维护对照的真实回放根目录")
    parser.add_argument("--destination", required=True, type=Path, help="新建汇总目录")
    parser.add_argument("--paired-only", action="store_true", help="只输出后验的双向对照和逐簇尺度")
    args = parser.parse_args()
    if args.paired_only:
        paired(args.results, args.destination)
        return
    collect(args.results, args.source_tree, args.frontend, args.destination)


if __name__ == "__main__":
    main()
