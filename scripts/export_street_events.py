#!/usr/bin/env python3
"""仅用于离线评测。导出私有四维事件与可见性证据，不发布 ROS 消息。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.curation import export_private_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已完成记录的社区或原生门店采集目录")
    parser.add_argument("--isaac-root", type=Path, help="原生门店复核时指定 Isaac 安装目录以读取 USD 蒙皮")
    args = parser.parse_args()
    if args.isaac_root:
        from embodied_navigation.simulation.street.native_curation import export_native_events

        rows = export_native_events(args.run, args.isaac_root.resolve())
    else:
        rows = export_private_events(args.run)
    for row in rows:
        print(row["event_id"], row["kind"], row["sim_time_s"], row["first_visible_s"])


if __name__ == "__main__":
    main()
