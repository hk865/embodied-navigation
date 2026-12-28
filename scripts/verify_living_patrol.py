#!/usr/bin/env python3
"""汇合已评分的原生巡查收据。只写私卷，退出码表示核对能否完成，各项结论单列。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.living.verification import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="人审片目录，自动追溯该片的评分目录")
    parser.add_argument("boundary", type=Path, help="同场白名单核验目录")
    parser.add_argument("determinism", type=Path, help="同场居民复算目录")
    parser.add_argument("localization", type=Path, help="同场定位复播评分目录")
    parser.add_argument("--reports", type=Path, help="原场目录外单独保存的报警原件")
    parser.add_argument("--answers", type=Path, help="原场目录外单独保存的终局作答原件")
    out, row = verify(**vars(parser.parse_args()))
    print(out)
    print("七路消息", sum(row["sensor_counts"].values()), "停车", row["parked"],
          "固定输入复算", row["fixed_input_exact"], "安全", row["safety_gate_passed"],
          "两阶段全帧位姿精度未退化", row["replay_accuracy"]["preserved"])


if __name__ == "__main__":
    main()
