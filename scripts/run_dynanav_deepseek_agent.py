#!/usr/bin/env python3
"""面向 Isaac Sim / DynaNav 实时闭环的 DeepSeek 自主导航薄 CLI 入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from embodied_navigation.agent.adapters.dynanav_live_agent import (
    run_dynanav_deepseek_navigation,
)


def parse_args(argv=None) -> argparse.Namespace:
    """解析 DeepSeek 实测导航启动参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="capture 或 run 根目录")
    parser.add_argument("--task", required=True, help="高层自然语言导航探索任务")
    parser.add_argument("--provider", default="deepseek_official", help="LLM 提供方标识")
    parser.add_argument("--model", default="deepseek-flash", help="模型名称")
    parser.add_argument("--thinking", default="disabled", help="推理模式: disabled/enabled")
    parser.add_argument("--max-turns", type=int, default=24, help="最大多轮工具交互步数")
    parser.add_argument("--preempt-lead-m", type=float, default=2.8, help="靠近子目标前触发不停顿滚动抢占的距离阈值（米）")
    parser.add_argument("--pose-source", default="backend_corrected", help="观测位姿来源")
    parser.add_argument(
        "--body-support-offset",
        type=float,
        default=0.3148910446837544,
        help="机体参考点到地面的竖向偏置（米）",
    )
    parser.add_argument("--ready-timeout-s", type=float, default=90.0, help="等待邮箱就绪的超时秒数")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    """拉起 DeepSeek 实时自主导航闭环并打印最终汇总 JSON。"""
    args = parse_args(argv)
    summary = run_dynanav_deepseek_navigation(
        run_dir=args.run_dir,
        task=args.task,
        provider=args.provider,
        model=args.model,
        thinking_mode=args.thinking,
        max_turns=args.max_turns,
        preempt_lead_m=args.preempt_lead_m,
        pose_source=args.pose_source,
        body_support_offset_m=args.body_support_offset,
        ready_timeout_s=args.ready_timeout_s,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
