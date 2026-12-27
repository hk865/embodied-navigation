#!/usr/bin/env python3
"""隔离回放原生 Go2 的 MCAP 并记录 FAST-LIVO2 输出，不启动仿真或机器人控制器。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.livo_replay import replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="封存的原生采集目录")
    parser.add_argument("--domain", type=int, required=True, help="空闲的本地 ROS 域")
    parser.add_argument("--lio-prefix", type=Path, required=True, help="带原生扫描消息的构建前缀")
    args = parser.parse_args()
    replay(args.run, args.domain, args.lio_prefix)


if __name__ == "__main__":
    main()
