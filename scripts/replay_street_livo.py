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
    parser.add_argument("--indexed-views", action="store_true",
                        help="只在私卷索引三路原始载荷，保留四路估计与七路源包，不写额外视图包")
    args = parser.parse_args()
    replay(args.run, args.domain, args.lio_prefix, indexed_views=args.indexed_views)


if __name__ == "__main__":
    main()
