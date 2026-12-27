#!/usr/bin/env python3
"""运行原生街景的骨骼人物、实体店招、彩深和独立物理检查。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.storefront import run_storefront


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", choices=["fall", "parcel", "keep"], help="跌倒起身、长椅取走、保留对照")
    parser.add_argument("--urbanverse", type=Path, required=True, help="已通过支撑检查的派生街景目录")
    parser.add_argument("--isaac-root", type=Path, required=True, help="包含原生解释器的 Isaac 安装目录")
    run_storefront(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
