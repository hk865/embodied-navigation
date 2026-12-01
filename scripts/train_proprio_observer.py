#!/usr/bin/env python3
"""从数据卷的滑窗数据训练本体运动观测器。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--init-mode", choices=("from_scratch", "from_airio_backbone",
                                               "joint_rl_finetune_planned"))
    parser.add_argument("--airio-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true", help="最多三轮，每轮最多八个训练批次")
    args = parser.parse_args()
    if args.init_mode == "joint_rl_finetune_planned":
        parser.error("联合强化学习微调模式已预留，当前尚未实现")
    from embodied_navigation.localization_mapping.proprio_observer.training import train_observer

    metrics = train_observer(args.dataset_dir, args.output_dir, args.config, args.init_mode,
                             args.smoke, args.device, args.airio_checkpoint)
    print(f"最佳轮次 {metrics['best_epoch']}，验证 NLL {metrics['val_nll']:.6f}")


if __name__ == "__main__":
    main()
