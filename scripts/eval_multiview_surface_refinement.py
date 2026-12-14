#!/usr/bin/env python3
"""多视角表面优化离线评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.multiview_refinement_eval import (
    run_multiview_refinement_eval,
)


def build_parser() -> argparse.ArgumentParser:
    """构造多视角表面优化评测参数解析器。"""
    parser = argparse.ArgumentParser(description="多视角表面优化的重访桶与四路联合优化对照评测")
    parser.add_argument("--stream", type=Path, required=True,
                        help="观测流文件路径（observations.umcobs）")
    parser.add_argument("--out", type=Path, required=True,
                        help="带溯源的多视角评测合并指标 JSON 输出路径")
    parser.add_argument("--umc-build-dir", type=Path, required=True,
                        help="已构建 eval_multiview_refinement 的 unified_map_core 构建目录")
    parser.add_argument("--ref-tum", type=Path, default=None,
                        help="GT 对齐参考 IMU 轨迹 TUM 路径，提供时同时评测 ref_pose")
    parser.add_argument("--warmup", type=int, default=5, help="因果评测预热帧数")
    parser.add_argument("--stride", type=int, default=1, help="帧内激光探针的索引步长")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数、委托模块执行评测并打印结果 JSON。"""
    args = build_parser().parse_args(argv)
    result = run_multiview_refinement_eval(
        args.stream,
        args.out,
        umc_build_dir=args.umc_build_dir,
        ref_tum_path=args.ref_tum,
        warmup=args.warmup,
        stride=args.stride,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
