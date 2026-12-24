"""按留出视角的整段累计交并比一次分配预测实例，拆分、串号和误收均扣分。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from assessment import HeldOut
from surface_mesh import FirstReturn, load


def truth_ids(held):
    """桌椅组评全部八件物体。未改房间单独评价重复的会议椅和桌面物件。"""
    if held.assets:
        return held.assets
    result = {}
    for path, index in load_json(held.root/"labels.json").items():
        if path.startswith(("/Root/SM_Chair", "/Root/SM_Laptop", "/Root/SM_PlasticCup")):
            result.setdefault(path.split("/")[2], []).append(index)
    return result


def one_assignment(hist, target, names):
    """行零是真值域外，列零是无物体预测。匹配不以类别为条件，另报类别。"""
    truth_area = hist[1:, :].sum(1)
    estimate_area = hist[:, 1:].sum(0)
    intersect = hist[1:, 1:]
    area = truth_area[:, None]+estimate_area[None, :]-intersect
    iou = intersect/np.maximum(1, area)
    a, b = linear_sum_assignment(-iou)
    paired = dict(zip(a, b))
    rows = {}
    for i, name in enumerate(target):
        if truth_area[i] == 0:
            continue
        j = paired.get(i)
        record = dict(n=int(truth_area[i]), iou=0., category="unmatched", prediction=0)
        if j is not None and intersect[i, j]:
            record.update(iou=float(iou[i, j]), prediction=int(j+1), category=names[j+1],
                          precision=float(intersect[i, j]/estimate_area[j]),
                          recall=float(intersect[i, j]/truth_area[i]))
        rows[name] = record
    values = [r["iou"] for r in rows.values()]
    return dict(mean_iou=float(np.mean(values)), matched_half=int(np.sum(np.array(values) >= .5)),
                instances=int(np.count_nonzero(estimate_area)), objects=rows)


def readout(folder):
    """读取留出视角对应的实例预测记录。"""
    result = {}
    detail = load_json(folder/"components.json")
    with np.load(folder/"assignment.npz") as data:
        for k in ("geometry", "semantic"):
            result[k] = (data[k], detail[k])
    for k in ("supported", "exclusive", "repeated"):
        with np.load(folder/(k+".npz")) as data:
            result[k] = (data["assembled"], load_json(folder/(k+".json"))["assembled"])
    return result


def score(capture, source, mesh_path, step):
    """按全段累计交并比分配实例并统计拆分、串号和误收。"""
    held = HeldOut(capture, step)
    info = load_json(source/"components.json")
    if info["mesh"] != sha256_file(mesh_path):
        raise ValueError("物体归属对应的三角形索引已经改变")
    bvh = FirstReturn(load(mesh_path))
    proposals = readout(source)
    with np.load(source/"linked.npz") as linked:
        proposals["linked"] = (linked["linked"], load_json(source/"links.json")["linked"])
    groups = load_json(source/"assembly.json")
    with np.load(source/"assemblies.npz") as grouped:
        for name in ("cleaned", "assembled"):
            proposals[name] = (grouped[name], groups[name])
    targets = truth_ids(held)
    lookup = np.zeros(65536, dtype=np.int64)
    for i, indices in enumerate(targets.values()):
        lookup[indices] = i+1
    totals = {k: np.zeros((len(targets)+1, len(names)), dtype=np.int64) for k, (_, names) in proposals.items()}
    for key, pose in held.poses.items():
        truth = cv2.imread(str(capture/"instances"/(key+".png")), -1)[::step, ::step].ravel()
        label = lookup[truth]
        face = bvh.cast(np.array(pose), held.rays)[1]
        for method, (assignment, names) in proposals.items():
            pred = np.where(face >= 0, assignment[face], 0)
            table = totals[method]
            pairs = label*len(names)+pred
            table += np.bincount(pairs, minlength=table.size).reshape(table.shape)
    return {k: one_assignment(table, targets, proposals[k][1]) for k, table in totals.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "source", "mesh", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--step", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    result = score(args.capture, args.source, args.mesh, args.step)
    for name, row in result.items():
        print(name, row["instances"], round(row["mean_iou"], 4), row["matched_half"],
              [(k, round(v["iou"], 2)) for k, v in row["objects"].items()])
    atomic_write_json(args.out, result, indent=2)
