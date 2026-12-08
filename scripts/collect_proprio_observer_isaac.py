#!/usr/bin/env python3
"""在 Isaac Lab 中运行并行本体观测器轨迹采集。"""

import argparse
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from embodied_navigation.localization_mapping.proprio_observer.run_io import read_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/localization_mapping/proprio_observer_train.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--steps-per-env", type=int)
    parser.add_argument("--policy-path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.smoke:
        config.update(num_envs=8, steps_per_env=128)
    for name in ("num_envs", "steps_per_env"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    default_dir = Path("smoke-collect" if args.smoke else stamp) / "dataset"
    try:
        from embodied_navigation.simulation.proprio_collection import collect
        collect(config, args.output_dir or default_dir, args.policy_path)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"采集环境缺少 {exc.name}，请使用安装了 Isaac Lab 和 Isaac Sim 的 Python 启动此脚本。\n")


if __name__ == "__main__":
    main()
