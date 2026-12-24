"""按原办公室可见资产进行全量审计，预先明示结构排除与可见门槛。"""

from collections import defaultdict
from pathlib import Path
import argparse
import re

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from assessment import HeldOut
from instance_eval import one_assignment, readout
from surface_mesh import FirstReturn, load


STRUCTURES = ("SM_Floor", "SM_Wall", "SM_Column", "SM_Window", "SM_Blinds", "SM_Ceiling", "SM_Buildings")


def object_lookup(labels):
    """同一资产根下的子网格共用一个编号，成组书籍可能是一个资产。"""
    lookup = np.zeros(max(labels.values())+1, dtype=np.int32)
    names = {}
    for path, label in labels.items():
        if path.startswith("/Root/SM_"):
            name = path.split("/")[2]
            if not name.startswith(STRUCTURES):
                lookup[label] = names.setdefault(name, len(names)+1)
    return list(names), lookup


def subtotal(hist, visible, targets, names):
    """小于门槛的真值合到背景，误收像素仍计入预测掩码面积。"""
    count = hist.sum(1)
    keep = (count >= 1000) & (visible >= 3)
    keep[0] = False
    table = np.vstack((hist[~keep].sum(0), hist[keep]))
    selected = [targets[i-1] for i in np.flatnonzero(keep)]
    result = one_assignment(table, selected, names)
    groups = defaultdict(list)
    for key, row in result["objects"].items():
        group = "books" if re.match(r"^SM_Book(sSet)?(_|[0-9]|$)", key) else "other"
        groups[group].append(row)
    result["targets"] = len(selected)
    result["strata"] = {}
    for key, data in groups.items():
        result["strata"][key] = dict(n=len(data), matched=sum(row["iou"] >= .5 for row in data),
                                      mean_iou=float(np.mean([row["iou"] for row in data])))
    return result


def audit(args):
    """按预先规定的结构排除和可见性门槛核查办公室资产。"""
    held = HeldOut(args.capture, 1)
    names, lut = object_lookup(load_json(args.capture/"labels.json"))
    if load_json(args.source/"components.json")["mesh"] != sha256_file(args.mesh):
        raise ValueError("实例标签与三角形不匹配")
    bvh = FirstReturn(load(args.mesh))
    methods = readout(args.source)
    totals = {k: np.zeros((len(names)+1, len(categories)), np.int64)
              for k, (_, categories) in methods.items()}
    seen = np.zeros(len(names)+1, np.int64)
    for key, t in held.poses.items():
        ref = cv2.imread(str(held.root/"instances"/(key+".png")), -1)
        pose = np.asarray(t)
        _, masks = held.view(key, pose)
        target = np.where(masks["all"], lut[ref], 0).ravel()
        seen[np.unique(target)] += 1
        face = bvh.cast(pose, held.rays)[1]
        for k, (labels, categories) in methods.items():
            prediction = np.where(face >= 0, labels[face], 0)
            table = totals[k]
            pair = target*len(categories)+prediction
            table += np.bincount(pair, minlength=table.size).reshape(table.shape)
    results = {}
    for k, table in totals.items():
        item = subtotal(table, seen, names, methods[k][1])
        print(k, item["targets"], item["instances"], item["matched_half"], round(item["mean_iou"], 4), item["strata"])
        results[k] = item
    return dict(exclude=STRUCTURES, min_pixels=1000, min_views=3, holdout=sha256_file(args.capture/"withheld.json"),
                mesh=sha256_file(args.mesh), groups=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "source", "mesh", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    atomic_write_json(args.out, audit(args), indent=2)
