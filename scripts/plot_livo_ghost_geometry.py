#!/usr/bin/env python3
"""从独立复核记录重画几何样例，不按图形效果挑帧。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_evidence.event_views import event_figure
from embodied_navigation.localization_mapping.ghost_evidence.figures import overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="独立复核运行根目录")
    parser.add_argument("--source-tree", required=True, type=Path, help="联合前端评分实现")
    parser.add_argument("--auxiliary", required=True, type=Path, help="独立激光数据根目录")
    args = parser.parse_args()
    root = args.results
    overview(root/"reference/P/Dynamic01/00O/deciles", root/"figures")
    event_figure(root/"candidates/dev2-views-P/events/P/Dynamic01",
                 args.source_tree, args.auxiliary, root/"figures")


if __name__ == "__main__":
    main()
