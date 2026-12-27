#!/usr/bin/env python3
"""仅用于离线评测。导出私有四维事件与可见性证据，不发布 ROS 消息。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.curation import export_private_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已完成记录的社区采集目录")
    args = parser.parse_args()
    for row in export_private_events(args.run):
        print(row["event_id"], row["kind"], row["sim_time_s"], row["first_visible_s"])


if __name__ == "__main__":
    main()
