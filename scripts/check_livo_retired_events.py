#!/usr/bin/env python3
"""独立复核在线清退的历史版本在未来是否重新获得几何支持。"""

import argparse
from pathlib import Path

from embodied_navigation.localization_mapping.ghost_evidence.events import audit_events
from embodied_navigation.localization_mapping.ghost_evidence.records import DEVELOPMENT
from embodied_navigation.localization_mapping.ghost_evidence.revisit import inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path, help="带 ghost_events.csv 的回放")
    parser.add_argument("--sequence", required=True, choices=DEVELOPMENT)
    parser.add_argument("--source-tree", required=True, type=Path, help="联合前端打分树")
    parser.add_argument("--auxiliary", required=True, type=Path, help="独立传感器目录")
    parser.add_argument("--destination", required=True, type=Path, help="新建输出目录")
    args = parser.parse_args()
    audit_events(args.folder, args.sequence, args.auxiliary, args.source_tree, args.destination)
    inspect(args.destination)


if __name__ == "__main__":
    main()
