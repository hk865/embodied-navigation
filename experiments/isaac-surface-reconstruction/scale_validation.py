"""用建模序列内部未参建的整扫选激光网格间距，位姿固定。评价相机和参考轨迹不参与。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from assessment import scores
from observations import Training, beam_measurements, inside, read_beams
from surface_mesh import FirstReturn, load

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import (
    atomic_write_json,
    load_json,
    sha256_file,
)


def split(keys):
    """每八扫留一整扫，按索引取第五扫，保留原始键和顺序。"""
    if len(keys) < 8:
        raise ValueError("轨迹不足八扫，无法按整段划分建模和验证观测")
    return ([key for i, key in enumerate(keys) if i % 8 != 4], list(keys[4::8]))


def prepare(capture, output):
    """在建模序列内部留出整扫作为网格尺度验证集。"""
    data = load_json(capture / "training.json")
    fit, check = split(data["keys"])
    for name, ids in (("build", fit), ("check", check)):
        root = output / name
        (root / "laser").mkdir(parents=True)
        for k in ids:
            file = Path("laser") / (k + ".npz")
            (root / file).symlink_to(os.path.relpath(capture / file, (root / file).parent))
        atomic_write_json(root / "training.json", dict(data, keys=ids), indent=2)
    print("建模", len(fit), "内部验证", len(check), flush=True)


def compare_beams(bvh, pose, ends, origins, region):
    """以实际束原点发射。分母含未穿过已建网格的有效测量，另报范围外的提前误挡。"""
    rays, measured = beam_measurements(ends, origins)
    predicted, face, _ = bvh.cast(pose, rays, origins)
    valid = inside(transform_points(pose, ends), region)
    hit = face >= 0
    error = predicted - measured
    return error[valid & hit], int(valid.sum()), int(np.count_nonzero(~valid & hit & (error < -0.03)))


def evaluate(check, poses, path):
    """固定估计位姿，用未参建的整扫核验指定网格。"""
    bvh = FirstReturn(load(path))
    values, total, exterior = [], 0, 0
    for k, pose in zip(check.keys, check.poses(poses)):
        residuals, count, false = compare_beams(bvh, pose, *read_beams(check.root, k), check.region)
        values.append(residuals)
        total += count
        exterior += false
    return dict(
        **scores(np.concatenate(values), total),
        exterior_false=exterior,
        faces=bvh.mesh.num_faces,
        mesh=sha256_file(path),
    )


def choose(capture, output, poses, candidates):
    """只依据内部留出结果选择激光网格间距。"""
    fit, hold = split(Training.open(capture).keys)
    build = Training.open(output / "build")
    check = Training.open(output / "check")
    if list(build.keys) != fit or list(check.keys) != hold:
        raise ValueError("内部划分与原始扫描序列不一致")
    origin = sha256_file(build.root / "training.json")
    reference = sha256_file(poses)
    results = []
    for root in candidates:
        model = load_json(root / "source/model.json")
        adj = load_json(root / "fit/adjust.json")
        if (
            model["training"] != origin
            or model["poses"] != reference
            or model["sensor"] != "laser"
            or model["input_keys"] != fit
            or adj["source"] != sha256_file(root / "source/surface.npz")
        ):
            raise ValueError(f"候选网格未使用同一组建模扫描和位姿 {root.name}")
        row = evaluate(check, poses, root / "fit/refined.npz")
        results.append(dict(name=root.name, pitch=model["pitch"], **row))
    if not results[0]["n"]:
        raise ValueError("验证扫描在指定区域内没有回波，无法比较网格")
    best = max(results, key=lambda row: (row["ok10"], row["pitch"]))
    atomic_write_json(
        output / "choice.json",
        {
            "poses": reference,
            "selected": best["name"],
            "build": origin,
            "validation": sha256_file(check.root / "training.json"),
            "candidates": results,
        },
        indent=2,
    )
    print("选择", best["name"], [round(x["ok10"] * 100, 3) for x in results], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("split", "choose"):
        sub = commands.add_parser(cmd)
        sub.add_argument("capture", type=Path)
        sub.add_argument("output", type=Path)
        if cmd == "choose":
            sub.add_argument("poses", type=Path)
            sub.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "split":
        prepare(args.capture, args.output)
    else:
        choose(args.capture, args.output, args.poses, args.candidates)
