#!/usr/bin/env python3
"""核对已封存的七路原生街区录包，在私有目录生成几何、碰撞、时序与终局问答证据。"""

import argparse
from pathlib import Path

from embodied_navigation.simulation.street.living.scorecard import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="本次原生录包的根目录")
    parser.add_argument("--reports", type=Path, help="可选的报警数组，各项含 category 和仿真秒 sim_time_s")
    parser.add_argument("--answers", type=Path, help="可选的终局问答提交，使用题号到答案的 JSON 对象")
    args = parser.parse_args()
    result = review(args.run, args.reports, args.answers)
    print("有效曝光", result["observations"], "非地面碰撞", result["contacts"]["collision_count"],
          "惊扰", result["startle_count"], "异常", result["emergencies"], "直接可见", result["visible_emergencies"])
    print("运动对照", result["freeze_probe"]["evidence"])
    return int(result["freeze_probe"]["evidence"] == "frozen")


if __name__ == "__main__":
    raise SystemExit(main())
