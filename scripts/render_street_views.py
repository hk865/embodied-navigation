#!/usr/bin/env python3
"""从街区传感器包导出前视图和 360° 自车占据切片。"""

import argparse
from pathlib import Path

from embodied_navigation.visualization.street_replay import export_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="只含六路白名单消息的 ROS 2 街区包目录")
    parser.add_argument("--indices", nargs="+", type=int, required=True, help="从零起算的帧号")
    args = parser.parse_args()
    export_views(args.bag, args.indices)


if __name__ == "__main__":
    main()
