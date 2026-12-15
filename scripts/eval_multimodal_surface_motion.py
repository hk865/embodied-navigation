#!/usr/bin/env python3
"""多模态表面运动三臂消融与 Dynamic01/Dynamic03 实包评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.multimodal_motion_eval import (
    evaluate_multimodal_surface_motion_run,
)


def build_parser() -> argparse.ArgumentParser:
    """构造多模态表面运动评测参数解析器。"""
    parser = argparse.ArgumentParser(description="多模态表面运动三臂消融与实包评测")
    parser.add_argument("--stream", type=Path, required=True, help="UMCOBS01 v2 观测流")
    parser.add_argument("--ref-tum", type=Path, required=True,
                        help="reference_imu_in_slam_world.tum 参考轨迹")
    parser.add_argument("--calib-json", type=Path, required=True,
                        help="dynamic02_vrpn_calib.json 独立安装标定收据")
    parser.add_argument("--npz-dir", type=Path, default=None,
                        help="含 M3DGR_Dynamic03.npz 的目录或 npz 文件；省略时跳过 Dynamic03")
    parser.add_argument("--umc-build-dir", type=Path, required=True,
                        help="已构建 eval_multimodal_surface_motion 的 unified_map_core 构建目录")
    parser.add_argument("--out", type=Path, required=True, help="合并指标 JSON 输出路径")
    parser.add_argument("--warmup", type=int, default=5, help="因果预热帧数")
    parser.add_argument("--visual-probes", type=int, default=256, help="每帧视觉留出探针上限")
    parser.add_argument("--scenes", choices=("all", "none"), default="all", help="受控基准场景开关")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数、调用评测封装并打印结果 JSON。"""
    args = build_parser().parse_args(argv)
    result = evaluate_multimodal_surface_motion_run(
        args.stream,
        args.ref_tum,
        args.calib_json,
        args.npz_dir,
        args.umc_build_dir,
        args.out,
        warmup=args.warmup,
        visual_probes=args.visual_probes,
        scenes=args.scenes,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
