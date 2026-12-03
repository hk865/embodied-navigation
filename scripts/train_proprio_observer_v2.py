#!/usr/bin/env python3
"""运行 V2 两级解耦因果 Transformer 本体运动观测器三阶段训练。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_navigation.localization_mapping.proprio_observer.v2_training import train_v2_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs-a", type=int, default=25)
    parser.add_argument("--epochs-b", type=int, default=35)
    parser.add_argument("--epochs-c", type=int, default=25)
    parser.add_argument("--lr-a", type=float, default=1e-3)
    parser.add_argument("--lr-b", type=float, default=1e-3)
    parser.add_argument("--lr-c", type=float, default=1.5e-3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=5e-3)
    parser.add_argument("--moe-dropout", type=float, default=0.15)
    parser.add_argument("--transformer-dropout", type=float, default=0.15)
    parser.add_argument("--gravity-aug-deg", type=float, default=2.0)
    parser.add_argument("--sensor-jitter", type=float, default=1.0)
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--unfreeze-vel-stage-c", action="store_true")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    report = train_v2_pipeline(
        args.dataset_dir,
        args.output_dir,
        window_size=args.window_size,
        batch_size=args.batch_size,
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        epochs_c=args.epochs_c,
        lr_a=args.lr_a,
        lr_b=args.lr_b,
        lr_c=args.lr_c,
        weight_decay=args.weight_decay,
        beta_nll=args.beta,
        use_moe=not args.no_moe,
        moe_dropout=args.moe_dropout,
        transformer_dropout=args.transformer_dropout,
        gravity_aug_deg=args.gravity_aug_deg,
        sensor_jitter=args.sensor_jitter,
        freeze_vel_in_stage_c=not args.unfreeze_vel_stage_c,
        ranking_weight=args.ranking_weight,
        seed=args.seed,
        device=args.device,
    )
    val = report["val_after_temp"]
    print(
        f"训练完成：macro_f1={val['stage_a']['macro_f1']}, "
        f"vel_rmse={val['overall']['vel_rmse']}, "
        f"nees_3d={val['overall']['nees_3d']}, "
        f"spearman={val['overall']['spearman_err_std']}, "
        f"ratios={val['ratios']}"
    )


if __name__ == "__main__":
    main()
