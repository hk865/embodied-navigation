#!/usr/bin/env python3
"""Phase 5 薄 CLI 入口：在活跃 Isaac Sim Go2 运行目录上执行全栈闭环任务。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import (
    OpenCodeTaskPlanner,
    resolve_thinking_options,
)
from embodied_navigation.common.llm_config import LlmClientConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="执行 Phase 5 Isaac Sim Go2 闭环实走任务。")
    parser.add_argument("--run-dir", required=True, help="活跃 DynaNav 运行目录。")
    parser.add_argument("--task", required=True, help="自然语言任务指令。")
    parser.add_argument("--target-label", default=None, help="目标物体类别。")
    parser.add_argument("--target-alias", action="append", default=[], help="目标别名。")
    parser.add_argument("--provider", default="deepseek_official", help="LLM 提供方预设。")
    parser.add_argument("--planner-model", default="deepseek-chat", help="慢脑模型 ID。")
    parser.add_argument("--sentinel-model", default="deepseek-chat", help="快选模型 ID。")
    parser.add_argument("--pose-source", default="backend_corrected", help="定位位姿源。")
    parser.add_argument("--max-steps", type=int, default=5, help="最大执行步数。")
    parser.add_argument("--step-timeout-s", type=float, default=90.0, help="单步动作超时秒数。")
    parser.add_argument("--fast-selector-hz", type=float, default=3.0, help="运动中快选提交频率。")
    parser.add_argument("--run-yield-drill", action="store_true", default=False, help="执行 YIELD_LEFT 实走测试。")
    parser.add_argument("--no-stop-on-exit", action="store_true", default=False, help="退出时不发送 stop。")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """初始化云端规划/快选/OCR 配置并启动闭环运行器。"""
    args = parse_args(argv)
    planner_extra, planner_timeout, planner_tokens = resolve_thinking_options(
        args.planner_model, "disabled", base_timeout_s=30.0, base_max_tokens=420,
    )
    planner_cfg = LlmClientConfig(
        provider=args.provider,
        model=args.planner_model,
        timeout_s=planner_timeout,
        max_tokens=planner_tokens,
        temperature=0.1,
        supports_vision=True,
        stream=True,
        extra_body=planner_extra,
    )
    sentinel_cfg = None
    if args.sentinel_model and args.sentinel_model.strip():
        sentinel_cfg = LlmClientConfig(
            provider=args.provider,
            model=args.sentinel_model.strip(),
            timeout_s=12.0,
            max_tokens=64,
            temperature=0.1,
            supports_vision=True,
            stream=True,
        )
    ocr_cfg = LlmClientConfig(
        provider=args.provider,
        model=args.planner_model,
        timeout_s=15.0,
        max_tokens=128,
        temperature=0.0,
        supports_vision=True,
        stream=True,
    )
    runner = Phase5EmbodiedLiveRunner(
        args.run_dir,
        task_instruction=args.task,
        planner=OpenCodeTaskPlanner(planner_cfg, allowed_image_roots=(Path(args.run_dir),)),
        sentinel_config=sentinel_cfg,
        ocr_config=ocr_cfg,
        target_label=args.target_label,
        pose_source=args.pose_source,
        step_timeout_s=args.step_timeout_s,
        fast_selector_hz=args.fast_selector_hz,
        run_yield_drill=bool(args.run_yield_drill),
        stop_on_exit=not args.no_stop_on_exit,
    )
    report = runner.run(max_steps=args.max_steps)
    compact = {
        "terminal_status": report["terminal_status"],
        "wall_s": report["wall_s"],
        "steps_executed": report["steps_executed"],
        "estimated_travel_m": report["estimated_travel_m"],
        "accepted_goals": report["accepted_goals"],
        "reached_goals": report["reached_goals"],
        "yield_drill": report["yield_drill"],
        "fast_selector": report["fast_selector"],
        "vlm_ocr": {k: report["vlm_ocr"][k] for k in ("calls", "non_empty")},
        "stop_accepted": (report.get("stop_receipt") or {}).get("event") == "stop_accepted",
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
