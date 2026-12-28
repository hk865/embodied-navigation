#!/usr/bin/env python3
"""一键复核已封存的原生巡查。命令成功表示完成核验，安全、行程与位姿精度另列。"""

import argparse
from pathlib import Path

from embodied_navigation.visualization.living_review import prepare_review, review_patrol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="完整封存的原生采集目录")
    parser.add_argument("--isaac-root", type=Path, required=True, help="复算与旁观片使用的原生安装目录")
    parser.add_argument("--lio-prefix", type=Path, help="含完整扫描消息的构建目录。已注册消息且复用复播时可省略")
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--domain", type=int, help="选择新的空闲域执行同配置复播，私卷用三路原包索引")
    select.add_argument("--replay", type=Path, help="复用本场完结的原始复播，不另开 ROS 域")
    parser.add_argument("--reports", type=Path, help="操作者或智能体的报警数组")
    parser.add_argument("--answers", type=Path, help="终局问卷的题号与回答")
    parser.add_argument("--ocr", action="store_true", help="另以本地识字模型核验全部原图上的招牌")
    args = parser.parse_args()
    options = dict(reports=args.reports, answers=args.answers, ocr=args.ocr)
    if args.domain is not None and args.lio_prefix is None:
        parser.error("新复播须提供 --lio-prefix")
    if args.lio_prefix is not None:
        prepare_review(args.run, args.lio_prefix, args.isaac_root, previous=args.replay, domain=args.domain, **options)
    folder, row = review_patrol(args.run, args.replay, args.isaac_root, **options)
    print(folder / "REPORT.md")
    print("安全", row["safety_gate_passed"], "按序走完", row["observations"]["complete_in_order"],
          "停车", row["parked"], "两阶段精度未退化", row["replay_accuracy"]["preserved"])


if __name__ == "__main__":
    main()
