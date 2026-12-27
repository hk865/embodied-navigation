#!/usr/bin/env python3
"""在街区或医院原生仿真上启动单指令 S0/S1/S2 具身导航闭环。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.agent.adapters.street_embodied_orchestrator import (
    run_single_prompt_street_episode,
)


def main() -> int:
    """解析命令行参数并执行单集街区具身闭环。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="执行日常巡查任务并保障现场人员安全。", help="单指令自然语言任务描述")
    parser.add_argument("--urbanverse", type=Path, help="已核查支撑的派生街区目录，省略时使用医院")
    parser.add_argument("--storefront", type=Path, help="在同一街区挂接通过彩深与碰撞检查的动作层")
    parser.add_argument("--isaac-root", type=Path, help="指定 Isaac 安装目录，覆盖原生启动器默认值")
    parser.add_argument("--domain", type=int, required=True, help="独占的 ROS 2 域")
    parser.add_argument("--seconds", type=int, default=150, help="仿真秒数上限")
    parser.add_argument("--max-steps", type=int, default=5, help="慢脑最大决策步数")
    parser.add_argument("--speed", type=float, default=0.50, help="请求的速度上限，单位米每秒")
    parser.add_argument("--scan-prefix", type=Path, required=True, help="与本检出匹配的 SCAN 安装目录")
    parser.add_argument("--lio-prefix", type=Path, required=True, help="含扫描消息和原生前端的构建前缀")
    parser.add_argument("--opening-scan", action="store_true", help="启动前执行原地 360 度全景扫描")
    parser.add_argument("--provider", default="deepseek_official", help="LLM 服务商预设名")
    parser.add_argument("--planner-model", help="慢脑规划模型 ID，省略时采用服务商默认值")
    parser.add_argument("--sentinel-model", help="快选与 OCR 模型 ID，省略时采用服务商默认值")
    parser.add_argument("--max-hedges", type=int, default=2, help="S1 阶梯对冲最大并发槽位数")
    parser.add_argument("--stagger-ms", type=float, default=100.0, help="S1 阶梯对冲错峰间隔（毫秒）")
    args = parser.parse_args()

    if args.storefront and not args.urbanverse:
        parser.error("商铺动作必须配合原来核查的街区")
    if not 8 <= args.seconds <= 1800 or not 0 < args.speed <= 1:
        parser.error("原生时长须在 8 至 1800 秒之间，速度须大于零且不超过 1 米每秒")
    if args.max_steps < 1 or args.max_hedges < 1 or args.stagger_ms < 0:
        parser.error("max-steps 与 max-hedges 须 >= 1，stagger-ms 须 >= 0")

    result = run_single_prompt_street_episode(
        task_instruction=args.task,
        domain=args.domain,
        seconds=args.seconds,
        speed=args.speed,
        scan_prefix=args.scan_prefix,
        lio_prefix=args.lio_prefix,
        urbanverse=args.urbanverse,
        storefront=args.storefront,
        isaac_root=args.isaac_root,
        max_steps=args.max_steps,
        opening_scan=args.opening_scan,
        provider=args.provider,
        planner_model=args.planner_model,
        sentinel_model=args.sentinel_model,
        max_hedges=args.max_hedges,
        stagger_ms=args.stagger_ms,
    )
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
