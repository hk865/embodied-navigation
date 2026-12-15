#!/usr/bin/env python3
"""统一前端四把尺子在线回放评测 CLI 入口。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodied_navigation.localization_mapping.frontend_four_ruler_eval import (
    evaluate_arm_suite,
)


def main() -> int:
    """解析参数、调用包内四尺子评测并输出 JSON 报告。"""
    ap = argparse.ArgumentParser(description="Score Stage4 baseline vs unified frontend runs.")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--sensor-bag", type=Path, required=True)
    ap.add_argument("--gt-tum", type=Path, required=True)
    ap.add_argument("--calibration-json", type=Path, default=None)
    ap.add_argument("--protocols", nargs="+", default=["strict", "historical_fit"])
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    results = evaluate_arm_suite(
        dataset=args.dataset,
        run_root=args.run_root,
        sensor_bag=args.sensor_bag,
        gt_tum=args.gt_tum,
        calibration_json=args.calibration_json,
        protocols=tuple(args.protocols),
    )
    for arm, item in results.items():
        if "bench" not in item:
            print(f"[{arm}] {item.get('status')}")
            continue
        bench = item["bench"]
        nees = item["nees"]
        wall = item["heldout_wall"]
        print(
            f"[{arm}] ({bench.get('scoring_protocol')}) "
            f"ATE={bench.get('umeyama_se3', {}).get('ate_3d_rmse_mm')}mm "
            f"RPE1m={bench.get('rpe_se3', {}).get('1m', {}).get('trans_rmse_mm')}mm "
            f"NEES={nees.get('normalized_nees_mean', nees.get('status'))} "
            f"WallMed={wall.get('heldout_wall_median_mm', wall.get('status'))}mm"
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
