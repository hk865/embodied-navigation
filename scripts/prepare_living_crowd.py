#!/usr/bin/env python3
"""准备街道人物的在线动作库。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.living.bank import build_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-root", type=Path, required=True, help="本机 Isaac Sim 安装目录")
    args = parser.parse_args()
    build_bank(args.isaac_root.resolve())


if __name__ == "__main__":
    main()
