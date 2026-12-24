"""独立复核同一支撑面上的区域假设，检查不存在目标时的误收与遮挡已有实例的代价。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from assessment import HeldOut
from instance_eval import readout
from planar_items import assign_regions
from room_audit import object_lookup, subtotal
from surface_mesh import FirstReturn, load

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import (
    atomic_write_json,
    load_json,
    sha256_file,
)


def score_region(histogram, seen, names):
    """目标之外的所有像素仍计入误收。空场景的平均交并比没有定义。"""
    target = np.array([False] + [name.startswith("SM_MousePad") for name in names])
    table = histogram.copy()
    table[0] = histogram[~target].sum(0)
    table[1:][~target[1:]] = 0
    proposals = table.shape[1] - 1
    if (target & (table.sum(1) >= 1000) & (seen >= 3)).any():
        score = subtotal(table, seen, names, ["none"] + ["mouse pad"] * proposals)
    else:
        score = {
            "objects": {},
            "matched_half": 0,
            "targets": 0,
            "mean_iou": None,
            "instances": int((table[:, 1:].sum(0) > 0).sum()),
        }
    area = int(table[:, 1:].sum())
    intersection = int(table[1:, 1:].sum())
    return {
        "objects": score["objects"],
        "hits": score["matched_half"],
        "targets": score["targets"],
        "iou": score["mean_iou"],
        "emitted": proposals,
        "visible": score["instances"],
        "area": area,
        "intersection": intersection,
        "gt": int(table[1:].sum()),
        "false": area - intersection,
    }


def accumulate(table, reference, prediction):
    """按共享评测区域累积预测与参考的命中统计。"""
    pair = reference * table.shape[1] + prediction
    table += np.bincount(pair, minlength=table.size).reshape(table.shape)


def evaluate(capture, mesh, regions, faces=None):
    """核对支撑面分区对空目标误收和已有实例遮挡的影响。"""
    held = HeldOut(capture, 1)
    items = load_json(regions)
    if items["mesh"] != sha256_file(mesh):
        raise ValueError("区域与评分网格不匹配")
    methods = items["variants"]
    names, lut = object_lookup(load_json(capture / "labels.json"))
    seen = np.zeros(len(names) + 1, np.int64)
    index = FirstReturn(load(mesh))
    tables = {k: np.zeros((len(seen), len(values) + 1), np.int64) for k, values in methods.items()}
    combined = {}
    if faces:
        if load_json(faces / "components.json")["mesh"] != items["mesh"]:
            raise ValueError("原实例标签使用了其他网格")
        base, classes = readout(faces)["repeated"]
        combined = {
            k: np.zeros((len(seen), len(values) + len(classes)), np.int64) for k, values in methods.items()
        }
    for key, value in held.poses.items():
        pose = np.asarray(value)
        ref = cv2.imread(str(capture / "instances" / (key + ".png")), -1)
        _, groups = held.view(key, pose)
        truth = np.where(groups["all"], lut[ref], 0).ravel()
        seen[np.unique(truth)] += 1
        depth, face, _ = index.cast(pose, held.rays)
        world = transform_points(pose, held.rays.reshape(-1, 3) * depth[:, None])
        used = face >= 0
        if faces:
            previous = np.where(face >= 0, base[face], 0)
        for label, values in methods.items():
            candidate = np.zeros(len(depth), np.int32)
            candidate[used] = assign_regions(world[used], values, items["height"])
            accumulate(tables[label], truth, candidate)
            if faces:
                merged = np.where(candidate > 0, len(classes) - 1 + candidate, previous)
                accumulate(combined[label], truth, merged)
    result = {}
    for key, table in tables.items():
        row = score_region(table, seen, names)
        if faces:
            mixed = subtotal(combined[key], seen, names, classes + ["mouse pad"] * len(methods[key]))
            row.update(all=mixed["matched_half"], all_iou=mixed["mean_iou"], all_assignments=mixed["objects"])
        result[key] = row
        print(key, row["hits"], row["targets"], row["visible"], row["false"], row.get("all", ""), flush=True)
    return {
        "estimate": sha256_file(regions),
        "test": sha256_file(held.root / "withheld.json"),
        "conditions": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "mesh", "regions", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--faces", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    report = evaluate(args.capture, args.mesh, args.regions, args.faces)
    atomic_write_json(args.out, report, indent=2)
