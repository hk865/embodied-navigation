#!/usr/bin/env python3
"""只对已封存的原生 RGB 整帧识字，封存识别结果后在私有目录按同戳证据判卷。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.living.reading import audit_signs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="封存的原生采集目录")
    parser.add_argument("--score", type=Path, help="同次采集的私有评分目录，默认 private/score")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--interval-s", type=float, default=.5, help="模拟秒间隔，默认 0.5")
    sampling.add_argument("--all", action="store_true", help="逐张前视曝光验收")
    args = parser.parse_args()
    folder = audit_signs(args.run, None if args.all else args.interval_s, args.score)
    print(folder / "summary.json")


if __name__ == "__main__":
    main()
