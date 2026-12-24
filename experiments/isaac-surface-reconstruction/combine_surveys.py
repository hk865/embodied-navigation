"""把同一静态空间的两次采集接到统一的训练索引，隔离各自的测试帧和评价标签。"""

import argparse
import os
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file, load_json
from observations import Training


def select(first, second, balanced):
    """等预算时交错取两条轨迹的偶数帧与奇数帧，每条轨迹内部保持时序。"""
    if balanced and len(first) != len(second):
        raise ValueError("等预算对照要求两个等长回环")
    for branch, keys in enumerate((first, second)):
        for index, key in enumerate(keys):
            if not balanced or index % 2 == branch:
                yield branch, key, f"{branch}{key}" if branch else key


def join(args):
    """合并两次采集的训练索引，隔离各自的留出帧和标签。"""
    sources = (args.primary, args.secondary)
    routes = [Training.open(c) for c in sources]
    first, second = routes
    if first.rig != second.rig or not np.array_equal(first.region, second.region):
        raise ValueError("采集标定或空间范围不同")
    pose_paths = (args.primary_poses, args.secondary_poses)
    estimates = [load_json(p) for p in pose_paths]
    streams = (("rgb", ".png"), ("depth", ".png"), ("laser", ".npz"))
    for name, _ in streams:
        (args.out/name).mkdir(parents=True, exist_ok=False)
    mapping, joined = {}, {}
    for branch, key, target in select(first.keys, second.keys, args.balanced):
        if target in mapping:
            raise ValueError("两组训练帧编号冲突")
        joined[target] = estimates[branch][key]
        mapping[target] = [branch, key]
        for name, ext in streams:
            original = sources[branch]/name/(key+ext)
            destination = args.out/name/(target+ext)
            destination.symlink_to(os.path.relpath(original, destination.parent))
    info = load_json(args.primary/"training.json")
    info["keys"] = list(joined)
    atomic_write_json(args.out/"training.json", info)
    atomic_write_json(args.out/"poses.json", joined)
    atomic_write_json(args.out/"surveys.json", dict(training=[sha256_file(c/"training.json") for c in sources],
                      pose_inputs=[sha256_file(p) for p in pose_paths], balanced=args.balanced, frames=mapping))
    print("训练视角", len(mapping), "等预算", args.balanced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("primary", "secondary", "primary_poses", "secondary_poses", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--balanced", action="store_true")
    join(parser.parse_args())
