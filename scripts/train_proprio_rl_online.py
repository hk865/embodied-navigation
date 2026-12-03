#!/usr/bin/env python3
"""启动 4096 并行纯 GPU Isaac Lab RL 环境与 FK-EKF 物理主导观测器在线训练。"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--eval-envs", type=int, default=256)
    parser.add_argument("--num-iters", type=int, default=100)
    parser.add_argument("--chunk-len", type=int, default=64)
    parser.add_argument("--batch-envs", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--leg-aux-weight", type=float, default=0.25)
    parser.add_argument("--zupt-aux-weight", type=float, default=0.05)
    parser.add_argument("--moe-dropout", type=float, default=0.15)
    parser.add_argument("--no-moe", action="store_true")
    parser.add_argument("--eval-offline-dataset", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    from embodied_navigation.simulation.proprio_rl_env import run_online_rl_training

    report = run_online_rl_training(
        args.output_dir,
        num_envs=args.num_envs,
        eval_envs=args.eval_envs,
        num_iters=args.num_iters,
        chunk_len=args.chunk_len,
        batch_envs=args.batch_envs,
        lr=args.lr,
        beta_nll=args.beta,
        leg_aux_weight=args.leg_aux_weight,
        zupt_aux_weight=args.zupt_aux_weight,
        use_moe=not args.no_moe,
        moe_dropout=args.moe_dropout,
        eval_offline_dataset=args.eval_offline_dataset,
        seed=args.seed,
    )
    ev = report["online_eval"]["overall"]
    print(
        f"V3 RL 在线训练完成：frames={report['total_train_frames']:,}, elapsed={report['elapsed_sec']}s, "
        f"online_rmse={ev['vel_rmse']}, mae={ev['vel_mae']}, nees={ev['nees_3d']}, "
        f"rho={ev['spearman_err_std']}, cpu_latency={report['cpu_latency']}"
    )


if __name__ == "__main__":
    main()
