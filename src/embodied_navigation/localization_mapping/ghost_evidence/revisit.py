"""同一回放时空系内匹配重复退役。异臂只给出同坐标范围的候选。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json
from .events import risk_cases
from .study import write_csv
from .visibility import HIT, consensus


def pairs(planes, times, threshold=.10, require_box=True):
    """保留时距充分且无向法向一致的近邻对，先前事件在前。"""
    a, b = cKDTree(planes[:, :3]).query_pairs(threshold, output_type="ndarray").T
    angle = np.abs(np.einsum("ij,ij->i", planes[a, 3:6], planes[b, 3:6]))
    use = (np.abs(times[b]-times[a]) >= 6) & (angle >= np.cos(np.deg2rad(15)))
    if require_box:
        use &= (planes[a, 6:10] == planes[b, 6:10]).all(axis=1)
    lo = np.where(times[a] <= times[b], a, b)
    hi = np.where(times[a] <= times[b], b, a)
    return np.column_stack((lo[use], hi[use]))


def describe(planes, links, risk, recurring):
    idx = np.unique(links)
    return dict(pairs=len(links), events=int(idx.size), later=int(np.unique(links[:, 1]).size),
                boxes=len(np.unique(planes[idx, 6:10], axis=0)),
                static_risk=int(risk[idx].sum()), future_hit=int(recurring[idx].sum()),
                both_static=int(risk[links].all(axis=1).sum()))


def inspect(root: Path):
    """输出每个实际退役事件的复现证据，事件编号与前端原表一致。"""
    with np.load(root/"events.npz") as f:
        p = f["planes"]
        ts = f["records"]["time"]
        keys = f["records"]["id"].astype(int)
        checked = f["checked"]
        votes = f["independent"]
        core = f["core"]
    risk = np.zeros(len(ts), bool)
    risk[risk_cases(votes)] = True
    future = (consensus(votes[:, 6:12]) == HIT) | (consensus(votes[:, 12:]) == HIT)
    near = np.all((p[:, :3] >= [-2., .5, -.5]) & (p[:, :3] < [-1.5, 1., 0.]), axis=1)
    links = pairs(p, ts)
    metrics = dict(n=len(ts), ids=int(np.unique(keys).size), boxes=len(np.unique(p[:, 6:10], axis=0)),
                   at_site=int(near.sum()), at_site_static=int((risk & near).sum()),
                   static=int(risk.sum()), default=describe(p, links, risk, future))
    for kind, limit, same_box in (("tight", .05, True), ("wide", .20, True), ("cross_box", .10, False)):
        metrics[kind] = describe(p, pairs(p, ts, limit, same_box), risk, future)
    if len(links):
        rows = []
        for a, b in sorted(links.tolist()):
            gap = float(np.linalg.norm(p[a, :3]-p[b, :3]))
            angle = float(np.rad2deg(np.arccos(np.clip(abs(p[a, 3:6] @ p[b, 3:6]), 0, 1))))
            rows.append(dict(first=a, second=b, first_id=int(keys[a]), second_id=int(keys[b]),
                             separation_s=ts[b]-ts[a], distance_m=gap, angle_deg=angle,
                             first_checked=int(checked[a]), second_checked=int(checked[b]),
                             first_risk=int(risk[a]), second_risk=int(risk[b])))
        write_csv(root/"repeated.csv", rows)
    if len(p):
        rows = []
        for i in range(len(p)):
            rows.append(dict(row=i, id=int(keys[i]), time=ts[i], x=p[i, 0], y=p[i, 1], z=p[i, 2],
                             nx=p[i, 3], ny=p[i, 4], nz=p[i, 5], half=p[i, 9], radius=p[i, 10],
                             checked=int(checked[i]), at_site=int(near[i]),
                             static_risk=int(risk[i]), future_support=int(future[i]),
                             votes="".join(map(str, votes[i])), core="".join(map(str, core[i]))))
        write_csv(root/"locations.csv", rows)
    atomic_write_json(root/"revisit.json", metrics, indent=2, ensure_ascii=False)
    return metrics
