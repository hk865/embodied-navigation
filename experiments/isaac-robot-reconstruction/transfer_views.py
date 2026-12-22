"""只用于独立复访评分。在第一个模型的坐标系评估另一趟实际拍到的画面。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def transfer(first, visit, output):
    """两次起步姿态各自独立。由评价端恢复同一仿真世界，训练、导航和定位均不读取此变换。"""
    source = visit/"synchronized"
    with np.load(first/"truth.npz") as a, np.load(visit/"truth.npz") as b:
        T = a["anchor"] @ np.linalg.inv(b["anchor"])
    output.mkdir(parents=True)
    for name in ("laser", "rgb", "depth", "config.json"):
        (output/name).symlink_to((source/name).resolve(strict=True))
    for name in ("withheld.json", "beam_poses.json"):
        poses = load_json(source/name)
        atomic_write_json(output/name, {k: (T @ np.array(p)).tolist() for k, p in poses.items()})
    info = load_json(source/"training.json")
    info["region"] = load_json(first/"synchronized"/"training.json")["region"]
    info["keys"] = []
    atomic_write_json(output/"training.json", info)
    atomic_write_json(output/"transform.json", dict(
        scoring_only=True, first_from_visit=T.tolist(), frames=len(poses),
        inputs=[sha256_file(d/"truth.npz") for d in (first, visit)]), indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "visit", "output"):
        cli.add_argument(name, type=Path)
    transfer(**vars(cli.parse_args()))
