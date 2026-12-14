#!/usr/bin/env python3
"""高斯表面重建六档对照、语义复算与 COLMAP/2DGS dry-run 离线评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.gaussian_recon_eval import (
    evaluate_gaussian_surface_reconstruction,
)


def build_parser() -> argparse.ArgumentParser:
    """构造高斯表面重建评测参数解析器。"""
    parser = argparse.ArgumentParser(description="高斯表面重建六档对照与语义/COLMAP dry-run 评测")
    binary_group = parser.add_mutually_exclusive_group(required=True)
    binary_group.add_argument("--build-dir", type=Path, default=None, help="已构建 eval_gaussian_reconstruction 的 unified_map_core 构建目录")
    binary_group.add_argument("--binary", type=Path, default=None, help="eval_gaussian_reconstruction 可执行文件路径")
    parser.add_argument("--run-dir", type=Path, default=None, help="包含 run_manifest.json 与观测流的运行目录（真实模式必填）")
    parser.add_argument("--stream", type=Path, default=None, help="显式覆盖观测流路径，默认使用 run 目录下 observations.umcobs")
    parser.add_argument("--ref-tum", type=Path, default=None, help="参考位姿 TUM 轨迹，--pose-mode ref/both 必填")
    parser.add_argument("--pose-mode", choices=("online", "ref", "both"), default="online", help="真实流位姿分支模式")
    parser.add_argument("--start-frame", type=int, default=0, help="观测流窗口起始帧")
    parser.add_argument("--max-frames", type=int, default=180, help="观测流窗口最大帧数")
    parser.add_argument("--base-frames", type=int, default=120, help="建图前缀帧数")
    parser.add_argument("--heldout-views", type=int, default=8, help="留出评估视角数")
    parser.add_argument("--revisit-frames", type=int, default=8, help="局部重访帧数")
    parser.add_argument("--out-dir", type=Path, required=True, help="评测产物输出目录")
    parser.add_argument("--synthetic-only", action="store_true", help="仅运行合成多视角语义基准并跳过真实流与清单校验")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数、调用评测编排并打印 metrics 摘要 JSON。"""
    args = build_parser().parse_args(argv)
    metrics = evaluate_gaussian_surface_reconstruction(
        args.out_dir,
        build_dir=args.build_dir,
        binary=args.binary,
        run_dir=args.run_dir,
        stream=args.stream,
        ref_tum=args.ref_tum,
        pose_mode=args.pose_mode,
        start_frame=args.start_frame,
        max_frames=args.max_frames,
        base_frames=args.base_frames,
        heldout_views=args.heldout_views,
        revisit_frames=args.revisit_frames,
        synthetic_only=args.synthetic_only,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
