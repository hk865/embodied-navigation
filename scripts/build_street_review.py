#!/usr/bin/env python3
"""把已完成的本地评分制作成逐帧复查页面。整页只允许人审，禁止给 Agent 挂载。"""

import argparse
from pathlib import Path

from embodied_navigation.visualization.street_review import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", nargs="+", type=Path, help="一个或多个原生评分目录")
    parser.add_argument("--events", type=Path, action="append", default=[], help="对应的原生四维审查目录，可重复")
    args = parser.parse_args()
    build(args.scores, args.events)


if __name__ == "__main__":
    main()
