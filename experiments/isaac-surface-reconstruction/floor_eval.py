"""按同一批查点与落点比较两套独立的物理查询。未命中保留为未知。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import label

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def counts(target, found):
    """正类为与球面相交的测点，三角面查询不把物体内部视为实心。"""
    tp = int((target & found).sum())
    fp = int((~target & found).sum())
    fn = int((target & ~found).sum())
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1))


def clear(grid):
    """筛出高度在允许误差内且上方无占据的支撑格。"""
    return (np.abs(grid["height"]) <= .04) & ~grid["occupied"].any(2)


def component(grid, start):
    """从首帧所在格作四邻域连通筛选，不将未知空洞作为通路。"""
    ids, _ = label(clear(grid))
    cell = int(np.argmin(np.linalg.norm(grid["xy"]-start, axis=2)))
    origin = ids.ravel()[cell]
    if not origin:
        return np.zeros_like(ids, bool)
    return ids == origin


def compare(source, prediction):
    """单点误差与穿越风险分开。无返回的格子不计入误判为畅通的格子。"""
    for key in ("xy", "levels", "radius"):
        if not np.array_equal(source[key], prediction[key]):
            raise ValueError("物理采样网格不一致")
    blocked, estimate = source["occupied"], prediction["occupied"]
    truth, guess = clear(source), clear(prediction)
    dh = np.abs(prediction["height"] - source["height"])
    measured = truth & np.isfinite(dh)
    supported = truth & guess
    missing = ~np.isfinite(prediction["height"])
    record = dict(total=int(dh.size), layers=counts(blocked, estimate),
                  columns=counts(blocked.any(2), estimate.any(2)), clear=counts(truth, guess),
                  true_clear=int(truth.sum()), false_clear=int((guess & ~truth).sum()),
                  unknown=int((missing & ~estimate.any(2)).sum()),
                  lost_clear=int((truth & missing).sum()), within10=int((supported & (dh <= .01)).sum()),
                  within30=int((supported & (dh <= .03)).sum()),
                  median_present_mm=float(np.median(dh[measured])*1000) if measured.any() else None)
    return record


def read(path):
    """读取碰撞查询网格与各落球的时间位置序列。"""
    summary = load_json(path/"audit.json")
    for name in ("grid", "positions"):
        if summary[name] != sha256_file(path/(name+".npz")):
            raise ValueError(f"物理查询被修改 {path.name} {name}")
    with np.load(path/"grid.npz") as grid, np.load(path/"positions.npz") as probe:
        packed = probe["sample"]
        return dict(grid), dict(xyz=packed[:, 1:].reshape(len(packed), -1, 3),
                                start=probe["start"], indices=probe["indices"], time=packed[:, 0])


def balls(truth, prediction, selection=slice(None)):
    """沿用参考原图预先选定的同一批落球位置，单独计数缺面、偏高及侧向漂移。"""
    for key in ("indices", "start"):
        if not np.array_equal(truth[key], prediction[key]):
            raise ValueError("两组落球位置不一致")
    pos = prediction["xyz"][-1, selection]
    dt = prediction["time"][-1]-prediction["time"][0]
    if abs(dt - (truth["time"][-1]-truth["time"][0])) > .02:
        raise ValueError("两组落球持续时间相差超过两个采样周期")
    dz = pos[:, 2]-truth["xyz"][-1, selection, 2]
    drift = np.linalg.norm(pos[:, :2]-prediction["start"][selection, :2], axis=1)
    delta = np.linalg.norm(pos-truth["xyz"][-1, selection], axis=1)
    return dict(total=len(dz), seconds=float(dt), median_side_mm=float(np.median(drift)*1000),
                final30=int((delta <= .03).sum()), median_motion_error_mm=float(np.median(delta)*1000), falls=int((pos[:, 2] < -.02).sum()),
                high=int((dz > .01).sum()), side30=int((drift > .03).sum()),
                accurate=int(((np.abs(dz) <= .01) & (drift <= .03)).sum()),
                median_abs_mm=float(np.median(np.abs(dz))*1000))


def evaluate(root, experiments, training):
    """用共同查点和落点比较不同地面的支撑与碰撞结果。"""
    source, control = read(root/"source")
    first = np.asarray(load_json(training)["anchor"])[:2, 3]
    start = first-np.asarray(load_json(root/"source"/"audit.json")["origin"])[:2]
    accessible = component(source, start)
    chosen = accessible[tuple(control["indices"].T)]
    result = {}
    for name in experiments:
        grid, probes = read(root/name)
        entry = compare(source, grid)
        entry["balls"] = balls(control, probes)
        estimated = component(grid, start)
        entry["access"] = dict(start=start.tolist(), area=counts(accessible, estimated),
                               predicted_clear_unsafe=int((estimated & ~clear(source)).sum()),
                               balls=balls(control, probes, chosen))
        result[name] = entry
        b = entry["access"]["balls"]
        print(name, entry["within10"], entry["false_clear"], entry["balls"]["falls"],
              b["total"], b["falls"], b["side30"], round(b["median_side_mm"], 3), b["accurate"])
    atomic_write_json(root/"scores.json", result, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("experiments", nargs="+")
    parser.add_argument("--training", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.root, args.experiments, args.training)
