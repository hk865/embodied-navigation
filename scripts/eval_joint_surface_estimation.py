#!/usr/bin/env python3
"""联合表面估计离线评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.joint_estimation_eval import (
    evaluate_joint_surface_estimation_run,
)


def build_parser() -> argparse.ArgumentParser:
    """构造联合表面估计评测参数解析器。"""
    parser = argparse.ArgumentParser(description="联合表面估计的 C++ 基准与官方轨迹指标评测")
    parser.add_argument("--run-dir", type=Path, required=True, help="包含观测流与参考轨迹的回放目录")
    parser.add_argument("--corridor-npz", type=Path, required=True, help="走廊序列原始压缩 npz 路径")
    parser.add_argument("--umc-build-dir", type=Path, required=True,
                        help="已构建 eval_joint_surface_estimation 的 unified_map_core 构建目录")
    parser.add_argument("--out", type=Path, required=True, help="最终指标 JSON 输出路径")
    parser.add_argument("--stream", type=Path, default=None, help="显式覆盖观测流路径")
    parser.add_argument("--ref-tum", type=Path, default=None, help="显式覆盖参考 IMU 轨迹 TUM 路径")
    parser.add_argument("--traj-dir", type=Path, default=None,
                        help="轨迹输出目录，默认与 --out 同目录下的 trajectories")
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="中间产物目录，默认与 --out 同目录下的 work")
    parser.add_argument("--max-stream-frames", type=int, default=None, help="最多处理的观测流帧数（诊断）")
    parser.add_argument("--ablation-frames", type=int, default=None, help="走廊退化消融使用帧数（诊断）")
    parser.add_argument("--mask-threshold", type=float, default=None, help="走廊退化消融法向屏蔽阈值")
    parser.add_argument("--forward-bias-mps2", type=float, default=None, help="走廊退化消融注入的前向加速度偏差")
    parser.add_argument("--corridor-velocity-offset", type=float, default=None,
                        help="走廊序列初始前向速度偏差")
    parser.add_argument("--skip-dynamic", action="store_true", help="跳过动态流基准")
    parser.add_argument("--skip-corridor", action="store_true", help="跳过走廊基准")
    parser.add_argument("--jacobian-only", action="store_true", help="仅运行雅可比/自检诊断")
    parser.add_argument("--timeout-s", type=float, default=None, help="C++ 子进程超时秒数，默认不限")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数、执行联合表面估计评测并打印简要 JSON 摘要。"""
    args = build_parser().parse_args(argv)
    result = evaluate_joint_surface_estimation_run(
        args.run_dir, args.corridor_npz, args.umc_build_dir, args.out,
        stream_path=args.stream, ref_tum_path=args.ref_tum,
        traj_dir=args.traj_dir, work_dir=args.work_dir,
        max_stream_frames=args.max_stream_frames, ablation_frames=args.ablation_frames,
        mask_threshold=args.mask_threshold, forward_bias_mps2=args.forward_bias_mps2,
        corridor_velocity_offset=args.corridor_velocity_offset,
        skip_dynamic=args.skip_dynamic, skip_corridor=args.skip_corridor,
        jacobian_only=args.jacobian_only, timeout_s=args.timeout_s,
    )
    summary = {
        "schema": result["schema"],
        "official_scorable": result["official_scorable"],
        "diagnostic_reasons": result["diagnostic_reasons"],
        "metrics_path": str(args.out),
        "cpp_report_source": result["reproduce"]["cpp_report_source"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
