#!/usr/bin/env python3
"""从街区传感器包导出前视图和 360° 自车占据切片。"""

import argparse
from pathlib import Path

from embodied_navigation.visualization.street_replay import export_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="六路 CARLA 包或三路原生 Go2 观测包")
    parser.add_argument("--imu-mount", nargs=3, type=float, help="处理原生 Go2 包时指定惯导相对基座的三维标定偏移，单位为米")
    parser.add_argument("--indices", nargs="+", type=int, required=True, help="从零起算的帧号")
    args = parser.parse_args()
    export_views(args.bag, args.indices, args.imu_mount)


if __name__ == "__main__":
    main()
