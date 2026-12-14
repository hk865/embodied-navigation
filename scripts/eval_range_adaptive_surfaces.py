#!/usr/bin/env python3
"""距离自适应表面几何表示三模式消融评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.range_adaptive_eval import (
    evaluate_range_adaptive_run,
)


def build_parser() -> argparse.ArgumentParser:
    """构造距离自适应消融评测参数解析器。"""
    parser = argparse.ArgumentParser(description="距离自适应多表面三模式因果消融评测")
    parser.add_argument("--stream", type=Path, required=True, help="观测流 .umcobs 文件")
    parser.add_argument("--binary", type=Path, default=None, help="eval_range_adaptive_surfaces 可执行文件")
    parser.add_argument("--umc-build-dir", type=Path, default=None,
                        help="unified_map_core 构建目录，默认取其下的 eval_range_adaptive_surfaces")
    parser.add_argument("--ref-tum", type=Path, default=None,
                        help="参考位姿轨迹；省略时只运行 online_pose 分支")
    parser.add_argument("--out", type=Path, required=True, help="合并指标 metrics.json 输出路径")
    parser.add_argument("--dataset", default=None, help="评测序列名称")
    parser.add_argument("--warmup", type=int, default=5, help="因果评测预热帧数")
    parser.add_argument("--stride", type=int, default=1, help="激光留出探针抽样步长")
    parser.add_argument("--allow-constant-ref", action="store_true",
                        help="允许几乎恒定的参考位姿轨迹")
    parser.add_argument("--allow-legacy-v1", action="store_true",
                        help="允许旧版 v1 观测流诊断解析")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数、运行消融评测并打印关键对比摘要。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.binary is None and args.umc_build_dir is None:
        parser.error("必须提供 --binary 或 --umc-build-dir 之一")
    binary = args.binary if args.binary is not None else (
        args.umc_build_dir / "eval_range_adaptive_surfaces")
    result = evaluate_range_adaptive_run(
        args.stream, args.out, binary_path=binary, ref_tum_path=args.ref_tum,
        dataset=args.dataset, warmup=args.warmup, stride=args.stride,
        allow_constant_ref=args.allow_constant_ref,
        allow_legacy_v1=args.allow_legacy_v1,
    )
    summary = {
        "out": str(args.out),
        "schema": result["schema"],
        "dataset": result["dataset"],
        "pose_sources": result["parameters"]["pose_sources"],
        "ablation": result["ablation"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
