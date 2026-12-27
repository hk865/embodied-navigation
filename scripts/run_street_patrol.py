#!/usr/bin/env python3
"""按四公顷街区标定路线采集六路记录，自动退出专用进程。"""

import argparse

from embodied_navigation.simulation.street.patrol import run_patrol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=24680, help="独占的连续四个本地端口起点")
    parser.add_argument("--profile", default="sg_office", help="选择 community.json 中的人流配置")
    parser.add_argument("--seconds", type=int, help="只录制开头指定秒数，默认采集整圈")
    parser.add_argument("--keep-case", action="store_true", help="保留行李，作为存在性复查阴性对照")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65532:
        parser.error("请指定有效非特权端口，须为交通管理器预留第 4 个端口")
    run_patrol(args.port, args.profile, args.seconds, args.keep_case)


if __name__ == "__main__":
    main()
