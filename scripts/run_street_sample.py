#!/usr/bin/env python3
"""用本地 CARLA 发行包运行街角采集，退出或中断时关闭专用实例。"""

import argparse

from embodied_navigation.simulation.street.launch import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=24680, help="独占的连续三个本地端口起点")
    parser.add_argument("--episodes", type=int, default=1, help="在同一引擎中逐集重新加载配置和世界")
    parser.add_argument("--preview", action="store_true", help="显示人类调试面板，按 q 停止")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65533 or args.episodes < 1:
        parser.error("请指定有效的非特权端口和正整数集数")
    run(args.port, args.episodes, args.preview)


if __name__ == "__main__":
    main()
