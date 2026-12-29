#!/usr/bin/env python3
"""在街区或医院原生仿真上启动单指令 S0/S1/S2 具身导航闭环。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.agent.adapters.street_embodied_orchestrator import (
    run_single_prompt_street_episode,
)
from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root


def main() -> int:
    """解析命令行参数并执行单集街区具身闭环。"""
    spec = load_json(project_root() / "configs/simulation/street/living.json")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="执行日常巡查任务并保障现场人员安全。", help="单指令自然语言任务描述")
    parser.add_argument("--urbanverse", type=Path, help="已核查支撑的派生街区目录，省略时使用医院")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--storefront", type=Path, help="在同一街区挂接通过彩深与碰撞检查的动作层")
    mode.add_argument("--living", choices=list(spec["episodes"]), help="按实际物理步驱动活体街区居民")
    parser.add_argument("--bank", type=Path, help="经核验的重定向动作库目录")
    parser.add_argument("--population", type=int, help="同场居民人数，关卡关键角色优先")
    parser.add_argument("--seed", type=int, help="覆盖本关的居民种子")
    parser.add_argument("--patrol-until", type=float, help="移动巡查到指定估计时戳时申请停车")
    parser.add_argument("--lio-threads", type=int, help="前端并行运行库线程限制")
    parser.add_argument("--imu-profile", type=Path, help="冻结前端陀螺噪声和零偏估计参数的差量配置")
    parser.add_argument("--operator-resolution-m", type=float, help="人审栅格米制分辨率")
    parser.add_argument("--isaac-root", type=Path, help="指定 Isaac 安装目录，覆盖原生启动器默认值")
    parser.add_argument("--domain", type=int, required=True, help="独占的 ROS 2 域")
    parser.add_argument("--seconds", type=int, help="仿真秒数上限，活体关卡默认读取配置时长")
    parser.add_argument("--agent-config", type=Path, help="可选街区巡查配置 overlay JSON")
    parser.add_argument("--max-steps", type=int, default=None, help="慢脑最大决策步数，省略时读配置")
    parser.add_argument("--speed", type=float, default=None, help="请求的速度上限（米每秒），省略时读配置")
    parser.add_argument("--scan-prefix", type=Path, required=True, help="与本检出匹配的 SCAN 安装目录")
    parser.add_argument("--lio-prefix", type=Path, required=True, help="含扫描消息和原生前端的构建前缀")
    parser.add_argument("--opening-scan", action="store_true", help="启动前执行原地 360 度全景扫描")
    parser.add_argument("--provider", default="deepseek_official", help="LLM 服务商预设名")
    parser.add_argument("--planner-model", help="慢脑规划模型 ID，省略时采用服务商默认值")
    parser.add_argument("--sentinel-model", help="快选与 OCR 模型 ID，省略时采用服务商默认值")
    parser.add_argument("--max-hedges", type=int, default=None, help="S1 阶梯对冲最大并发槽位数，省略时读配置")
    parser.add_argument("--stagger-ms", type=float, default=None, help="S1 阶梯对冲错峰间隔（毫秒），省略时读配置")
    args = parser.parse_args()

    if args.living and args.bank is None:
        parser.error("在线人群需要 --bank")
    if not args.living and any(x is not None for x in (args.population, args.seed, args.bank)):
        parser.error("动作库、人口、种子仅用于在线人群")
    if args.population is not None and not 12 <= args.population <= 100:
        parser.error("同场人数须在 12 至 100 之间")
    if args.operator_resolution_m is not None and not 0.02 <= args.operator_resolution_m <= 0.5:
        parser.error("人审分辨率须在 0.02 到 0.5 米之间")
    if args.lio_threads is not None and args.lio_threads <= 0:
        parser.error("前端线程数须为正整数")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("需使用无符号三十二位种子")
    eff_seconds = (
        args.seconds
        if args.seconds is not None
        else (int(spec["episodes"][args.living]["seconds"]) if args.living else 150)
    )
    if args.patrol_until is not None and not 0 < args.patrol_until < eff_seconds - 5:
        parser.error("请求停车后须预留超过五秒，请另留估计与通信余量")
    if args.storefront and not args.urbanverse:
        parser.error("商铺动作必须配合原来核查的街区")
    if not 8 <= eff_seconds <= 1800 or (args.speed is not None and not 0 < args.speed <= 1):
        parser.error("原生时长须在 8 至 1800 秒之间，速度须大于零且不超过 1 米每秒")
    if (args.max_steps is not None and args.max_steps < 1) or (args.max_hedges is not None and args.max_hedges < 1) or (args.stagger_ms is not None and args.stagger_ms < 0):
        parser.error("max-steps 与 max-hedges 须 >= 1，stagger-ms 须 >= 0")

    result = run_single_prompt_street_episode(
        task_instruction=args.task,
        domain=args.domain,
        seconds=eff_seconds,
        speed=args.speed,
        scan_prefix=args.scan_prefix,
        lio_prefix=args.lio_prefix,
        urbanverse=args.urbanverse,
        storefront=args.storefront,
        living=args.living,
        bank=args.bank,
        population=args.population,
        seed=args.seed,
        patrol_until=args.patrol_until,
        lio_threads=args.lio_threads,
        imu_profile=args.imu_profile,
        operator_resolution_m=args.operator_resolution_m,
        isaac_root=args.isaac_root,
        max_steps=args.max_steps,
        opening_scan=args.opening_scan,
        provider=args.provider,
        planner_model=args.planner_model,
        sentinel_model=args.sentinel_model,
        max_hedges=args.max_hedges,
        stagger_ms=args.stagger_ms,
        agent_config=args.agent_config,
    )
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
