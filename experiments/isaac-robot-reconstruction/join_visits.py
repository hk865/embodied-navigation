"""在相同起步配置下，以各自的估计坐标为近似初值，共同拟合多段无跨段里程计的平面图。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from camera_poses import exposures
from map_refine import refine
from observations import Training


def select_keys(keys, rank, total, budget):
    """等总预算对照按各段内的观测次序轮流取帧，整段对照保留全部帧。"""
    return keys[rank::total] if budget == "shared" else keys


def join(first, revisit, output, budget, additional=(), region=None):
    """输入只包含训练段实收射线、图像和估计轨迹。跨段约束只能来自共同观测。"""
    output.mkdir(parents=True)
    for folder in ("rgb", "laser"):
        (output/folder).mkdir()
    info = load_json(first/"training.json")
    initial, segments, images = {}, [], {}
    sources = [first, revisit, *additional]
    for rank, src in enumerate(sources):
        training = Training.open(src)
        extra = load_json(src/"training.json")
        if extra["calibration"] != info["calibration"]:
            raise ValueError("共享投影需要相同的相机模型")
        # 各趟原始射线保留完整视野。原裁剪框不同时必须明确指定联合建模范围。
        if region is None and extra["region"] != info["region"]:
            raise ValueError("各段建模范围不同，请指定联合建模范围")
        selected = select_keys(training.keys, rank, len(sources), budget)
        poses = load_json(src/"camera.json")
        start = len(initial)
        for key in selected:
            label = f"{rank}_{key}"
            for folder, ext in [("rgb", ".png"), ("laser", ".npz")]:
                (output/folder/(label+ext)).symlink_to((src/folder/(key+ext)).resolve(strict=True))
            initial[label] = poses[key]
        segments.append(dict(start=start, stop=len(initial), ticks=list(map(int, selected)),
                             training=sha256_file(src/"training.json"), poses=sha256_file(src/"camera.json")))
    if region is not None:
        # 只改变融合体积，保持选帧、原始逐束数据和位姿求解不变。
        info["region"] = [region[:3], region[3:]]
    atomic_write_json(output/"training.json", {**info, "keys": list(initial)})
    atomic_write_json(output/"visits.json", dict(segments=segments, budget=budget), indent=2)
    atomic_write_json(output/"camera.json", initial)
    result = refine(output, output/"camera.json", output/"planes.json")
    for rank, (src, part) in enumerate(zip(sources, segments)):
        indices = np.asarray(part["ticks"])
        revised = result[part["start"]:part["stop"]]
        with np.load(src/"path.npz") as raw:
            _, photo = exposures(raw["ticks"], raw["camera"], indices, raw["history"], revised, indices)
        for i, pose in zip(indices, photo):
            images[f"{rank}_{i:05d}"] = pose.tolist()
    atomic_write_json(output/"photo.json", images)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "revisit", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--budget", choices=["shared", "all"], required=True)
    cli.add_argument("--additional", type=Path, nargs="+", default=(), help="原有两段之后的独立采集")
    cli.add_argument("--region", type=float, nargs=6, help="输出区域的两个角点，顺序为最小值和最大值")
    join(**vars(cli.parse_args()))
