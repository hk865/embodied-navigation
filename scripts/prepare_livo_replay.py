#!/usr/bin/env python3
"""从原始 M3DGR ROS1 数据生成三通道前端回放，或逐条检验已有缓存。"""

import argparse
from pathlib import Path

from embodied_navigation.perception.m3dgr_stream import convert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    convert(args.source, args.output, args.reference)


if __name__ == "__main__":
    main()
