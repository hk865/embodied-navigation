"""仅用现有打分记录量化选择偏置、帧密度和空间分量，不重跑前端与预测。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from .analysis import geometry
from .holdout import same_rays
from .study import write_csv
from .tables import panel_list
from .visibility import FREE, HIT, consensus


def paired_counts(base, trial):
    """双时刻命中以各自预测的两张树独立判定，分母保持全体原始光束。"""
    truth = same_rays(base, trial)
    a, b = [((np.abs(d["now"]-truth) <= .10) & (np.abs(d["later"]-truth) <= .10))
            for d in (base, trial)]
    out = dict(n=len(a), reference=int(a.sum()), trial=int(b.sum()), common=int((a & b).sum()),
               only_reference=int((a & ~b).sum()), only_trial=int((~a & b).sum()),
               neither=int((~a & ~b).sum()), trial_missing=int((a & ~np.isfinite(trial["now"])).sum()),
               reference_missing=int((b & ~np.isfinite(base["now"])).sum()))
    mask = base["clustered"] & (truth-base["now"] > .30)
    frames, index, count = np.unique(base["frame"][mask], return_inverse=True, return_counts=True)
    out.update(background=int(mask.sum()), frames=len(frames),
               densest_fraction=float(count.max()/count.sum()) if len(count) else None)
    for when in ("now", "later"):
        hits = np.abs(trial[when][mask]-truth[mask]) <= .10
        out[when+"_rays"] = int(hits.sum())
        out[when+"_balanced"] = float(np.mean(np.bincount(index, hits)/count)) if len(count) else None
    return out


def region_rows(data):
    """在原始帧内用已存分量号直接分组，保留全部端点坐标的尺度。"""
    frame, label = data["frame"], data["label"]
    active = np.flatnonzero(data["size"] >= 5)
    if len(active) == 0:
        return
    order = active[np.lexsort((label[active], frame[active]))]
    split = (np.diff(frame[order]) != 0) | (np.diff(label[order]) != 0)
    finite = None
    if "finite_votes" in data:
        finite = np.all([consensus(v) == FREE for v in np.split(data["finite_votes"], 3, axis=1)], axis=0)
    planes, later = data["planes"], data["later"]
    for idx in np.split(order, np.flatnonzero(split)+1):
        centers = planes[idx, :3]
        bounds = {axis+"_"+stat: float(value) for stat, func in (("min", np.min), ("max", np.max))
                  for axis, value in zip("xyz", func(centers, axis=0))}
        yield dict(frame=int(frame[idx[0]]), label=int(label[idx[0]]), **bounds, **geometry(planes[idx]),
                   later_free=int((later[idx] == FREE).sum()), later_hit=int((later[idx] == HIT).sum()),
                   finite_all=int(finite[idx].sum()) if finite is not None else None)


def paired(results: Path, destination: Path):
    """后验描述，基准已复用，保留每臂每帧原分量标签。"""
    pairs, regions = [], []
    for experiment, panel, holdout in panel_list(results):
        if experiment == "reference":
            continue
        meta = load_json(panel/"panel.json")
        seq, cpu = meta["sequence"], meta["cpu"]
        path = results/"holdout"/cpu/seq/"all"/"00O.npz"
        with np.load(path) as data:
            base = dict(data)
        for arm in meta["paths"]:
            if arm == "00O" and experiment != "panels":
                continue
            key = dict(sequence=seq, cpu=cpu, experiment=experiment, arm=arm)
            with np.load(holdout/"all"/(arm+".npz")) as data:
                pairs.append(dict(**key, **paired_counts(base, dict(data))))
            for sample in ("deciles", "all"):
                path = panel/arm/sample
                with np.load(path/"records.npz") as data:
                    groups = list(region_rows(data))
                if sum(d["count"] for d in groups) != load_json(path/"summary.json")["clustered"]:
                    raise ValueError(f"分量总数与主表不符 {path}")
                regions.extend(dict(**key, sample=sample, **r) for r in groups)
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination/"paired.csv", pairs)
    write_csv(destination/"regions.csv", regions)
    print(destination, "对照数", len(pairs), "成簇分量数", len(regions))
