#!/usr/bin/env python3
"""面向百米级连续实时导航的 DynaNav 滚动前沿自主导航 CLI。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_navigation.planning.exploration.long_range_navigator import (
    LongRangeNavigator,
    NavigatorConfig,
)


def parse_args(argv=None) -> argparse.Namespace:
    """解析长程导航启动参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="capture 运行目录（含 interactive 邮箱）")
    parser.add_argument("--goals-json", type=Path, required=True, help="估计系高层任务航点列表 JSON 文件")
    parser.add_argument("--pose-source", default="backend_corrected", help="观测位姿来源，默认为 backend_corrected")
    parser.add_argument("--body-support-offset", type=float, default=0.3148910446837544, help="机体参考点到地面的竖向偏置")
    parser.add_argument("--start-blind-radius", type=float, default=1.5, help="起点盲区实测平面推断半径")
    parser.add_argument("--target-travel-m", type=float, default=105.0, help="目标累计估计行驶里程（米）")
    parser.add_argument("--timeout-s", type=float, default=260.0, help="最长墙钟监督时长（秒）")
    parser.add_argument("--min-step-m", type=float, default=3.5, help="前沿子目标最小步距")
    parser.add_argument("--max-step-m", type=float, default=16.0, help="前沿子目标最大步距")
    parser.add_argument("--preempt-dist-m", type=float, default=2.8, help="触发下一子目标抢占的剩余距离阈值")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """启动长程滚动选点循环并打印最终结果摘要 JSON。"""
    args = parse_args(argv)
    goals_raw = json.loads(args.goals_json.read_text(encoding="utf-8"))
    if isinstance(goals_raw, dict):
        goals = goals_raw["mission_goals_xyz"]
    else:
        goals = goals_raw
    goals_xyz = [[float(v) for v in pt] for pt in goals]
    cfg = NavigatorConfig(
        run_dir=args.run_dir,
        mission_goals_xyz=goals_xyz,
        pose_source=args.pose_source,
        body_support_offset_m=args.body_support_offset,
        start_blind_radius_m=args.start_blind_radius,
        target_travel_m=args.target_travel_m,
        timeout_s=args.timeout_s,
        min_step_m=args.min_step_m,
        max_step_m=args.max_step_m,
        preempt_trigger_dist_m=args.preempt_dist_m,
    )
    summary = LongRangeNavigator(cfg).run()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
