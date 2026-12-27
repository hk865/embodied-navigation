#!/usr/bin/env python3
"""在单一原生室内场景核验路线并保存 RGB-D，需使用相应引擎的解释器。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.indoor import run_indoor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["flat", "office", "duplex", "lift", "split", "hospital"])
    parser.add_argument("--hm3d-root", type=Path, help="已获许可的实扫数据目录，包含 val 及场景索引")
    args = parser.parse_args()
    if args.scene != "hospital" and args.hm3d_root is None:
        parser.error("实扫场景需要指定 --hm3d-root")
    run_indoor(args.scene, args.hm3d_root)


if __name__ == "__main__":
    main()
