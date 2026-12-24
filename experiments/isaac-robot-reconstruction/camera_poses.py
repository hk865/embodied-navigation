"""从渲染关键点到实际曝光插值，同时把跨扫描位姿修正传播到所有关联图像。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from observations import Training
from robot_stream import propagate
from shutter import exposure_pose


def exposures(times, original, indices, prefix, revised, selected):
    """每趟只传播这一趟的跨帧校正，索引保持在该次录包内。"""
    fixed = propagate(times, original, indices, revised)
    first = revised[0] @ np.linalg.inv(original[indices[0]])
    all_cameras = np.concatenate([first @ prefix, fixed])
    return fixed, np.stack([exposure_pose(all_cameras, i+len(prefix)) for i in selected])


def segment_poses(source, optimized, visit):
    """不同录包从同一编号开始，必须先匹配所属段及源文件，再取段内下标。"""
    info = load_json(optimized.parent/"visits.json")["segments"]
    if not 0 <= visit < len(info):
        raise ValueError("选择的轨迹段不存在")
    segment = info[visit]
    if (sha256_file(source/"training.json") != segment["training"] or
            sha256_file(source/"camera.json") != segment["poses"]):
        raise ValueError("选择的轨迹段与本次录包不符")
    samples = np.array(segment["ticks"], dtype=int)
    poses = load_json(optimized)
    return samples, np.stack([poses[f"{visit}_{i:05d}"] for i in samples])


def pair_images(source, optimized, target, output, visit=None):
    """将关键位姿修正插值到关联图像的实际曝光时刻。"""
    with np.load(source/"path.npz") as paths:
        times, original, indices, prefix = (paths[k] for k in ("ticks", "camera", "indices", "history"))
    if visit is None:
        training = Training.open(source)
        np.testing.assert_array_equal(indices, list(map(int, training.keys)))
        revised = training.poses(optimized)
    else:
        indices, revised = segment_poses(source, optimized, visit)
    chosen = Training.open(target)
    selected = np.array(list(map(int, chosen.keys)))
    fixed, corrected = exposures(times, original, indices, prefix, revised, selected)
    atomic_write_json(output, {k: p.tolist() for k, p in zip(chosen.keys, corrected)})
    atomic_write_json(output.with_suffix(".receipt.json"), dict(source=sha256_file(source/"path.npz"),
                      training=sha256_file(target/"training.json"), poses=sha256_file(optimized),
                      first=int(times[0]), last=int(times[-1]), prefix=len(prefix), visit=visit), indent=2)
    return fixed, corrected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "optimized", "target", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--visit", type=int, help="联合位姿中所属的采集段，从零计数")
    pair_images(**vars(cli.parse_args()))
