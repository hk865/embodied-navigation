#!/usr/bin/env python3
"""统一表面观测离线评测 CLI。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.verified_map.observation_eval import (
    evaluate_surface_observation_run,
)


def build_parser() -> argparse.ArgumentParser:
    """构造统一表面观测评测参数解析器。"""
    parser = argparse.ArgumentParser(description="统一表面观测的因果预测与轨迹评测")
    parser.add_argument("--run-dir", type=Path, required=True, help="包含观测流与导出轨迹的回放目录")
    parser.add_argument("--gt-tum", type=Path, required=True, help="GT 刚体 TUM 轨迹")
    parser.add_argument("--calib-json", type=Path, required=True, help="独立安装外参标定收据 JSON")
    parser.add_argument("--umc-build-dir", type=Path, required=True,
                        help="已构建 eval_surface_prediction 的 unified_map_core 构建目录")
    parser.add_argument("--out", type=Path, required=True, help="合并指标 JSON 输出路径")
    parser.add_argument("--out-ref-tum", type=Path, default=None,
                        help="GT 对齐参考 IMU 轨迹输出路径，默认与 --out 同目录")
    parser.add_argument("--stream", type=Path, default=None,
                        help="显式覆盖观测流路径，默认使用 run 目录下的 observations.umcobs")
    parser.add_argument("--aft-tum", type=Path, default=None,
                        help="显式覆盖 /aft_mapped_to_init 轨迹 TUM 路径")
    parser.add_argument("--vio-tum", type=Path, default=None,
                        help="显式覆盖 /post_vio_odometry 轨迹 TUM 路径")
    parser.add_argument("--allow-constant-ref", action="store_true",
                        help="允许常量参考轨迹通过 eval_surface_prediction 检查")
    parser.add_argument("--allow-missing-post-vio", action="store_true",
                        help="允许缺失 post_vio_odometry 轨迹，仅校验主轨迹与观测流对齐")
    parser.add_argument("--allow-legacy-v1", action="store_true",
                        help="允许旧版 v1 观测流诊断解析（仍须满足严格摘要字段），并透传 --allow-legacy-v1 给评测二进制")
    parser.add_argument("--allow-missing-manifest", action="store_true",
                        help="允许缺少 run_manifest.json 的诊断运行，结果标记为非正式可评分")
    parser.add_argument("--dataset", default=None, help="覆盖标定收据绑定的评测序列名称")
    parser.add_argument("--warmup", type=int, default=5, help="因果评测预热帧数")
    parser.add_argument("--stride", type=int, default=1, help="激光留出探测抽样步长")
    parser.add_argument("--max-diff-s", type=float, default=0.05, help="轨迹时间关联阈值（秒）")
    parser.add_argument("--scoring-as-of-ns", type=int, default=None,
                        help="标定收据可知时刻，省略时使用当前时间")
    return parser


def main(argv: list[str] | None = None) -> int:
    """解析参数并写出合并评测 JSON。"""
    args = build_parser().parse_args(argv)
    result = evaluate_surface_observation_run(
        args.run_dir,
        args.gt_tum,
        args.calib_json,
        args.umc_build_dir,
        args.out,
        dataset=args.dataset,
        warmup=args.warmup,
        stride=args.stride,
        max_diff_s=args.max_diff_s,
        scoring_as_of_ns=args.scoring_as_of_ns,
        out_ref_tum_path=args.out_ref_tum,
        stream_path=args.stream,
        aft_tum_path=args.aft_tum,
        vio_tum_path=args.vio_tum,
        allow_constant_ref=args.allow_constant_ref,
        allow_missing_post_vio=args.allow_missing_post_vio,
        allow_legacy_v1=args.allow_legacy_v1,
        allow_missing_manifest=args.allow_missing_manifest,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
