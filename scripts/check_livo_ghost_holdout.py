#!/usr/bin/env python3
"""用未入图的激光通道检查历史面元矛盾与背景恢复。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_evidence.holdout import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path, help="含 panel.json 的同核评分目录")
    parser.add_argument("--joint", required=True, type=Path, help="联合前端回放根目录")
    parser.add_argument("--auxiliary", required=True, type=Path, help="仅含独立传感器通道的素材根目录")
    parser.add_argument("--source-tree", required=True, type=Path, help="联合前端评分实现所在工作树")
    parser.add_argument("--destination", required=True, type=Path, help="新建核查输出目录")
    parser.add_argument("--sample", choices=("deciles", "all", "centers"), default="deciles")
    args = parser.parse_args()
    verify(args.panel, args.joint, args.auxiliary, args.source_tree, args.destination, args.sample)


if __name__ == "__main__":
    main()
