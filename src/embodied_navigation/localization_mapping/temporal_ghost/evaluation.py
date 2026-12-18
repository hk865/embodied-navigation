"""未来证据、版本持续时长、面积体积代理和控制组的统一分母。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .recording import FrameIndex
from .replay import publish
from .visibility import FREE, HIT, OCCLUDED


def classify(votes):
    """六种互斥状态；稀疏票不归入已证实的反证或静态类。"""
    hit = (votes == HIT).sum(axis=1)
    free = (votes == FREE).sum(axis=1)
    hidden = (votes == OCCLUDED).any(axis=1)
    empty = (hit == 0) & (free == 0)
    return dict(
        free=(free >= 3) & (hit == 0), hit=(hit >= 3) & (free == 0),
        mixed=(hit > 0) & (free > 0), occluded=empty & hidden,
        unknown=empty & ~hidden,
        sparse=((hit > 0) ^ (free > 0)) & (hit + free < 3),
    )


def persistence(index, frames, versions):
    """扫描每个未抽样时刻，计算同一精确几何版本在快照内连续可见时长下界。"""
    unique, inverse = np.unique(versions, return_inverse=True)
    present = np.zeros((len(unique), len(index.times)), bool)
    for i in range(len(index.times)):
        payload = index.read(i).view("V48").ravel()
        where = unique.searchsorted(payload)
        where[where == len(unique)] = 0
        match = where[unique[where] == payload]
        present[match, i] = True
    if not present[inverse, frames].all():
        raise ValueError("version changed since prediction")
    start, end = frames.copy(), frames.copy()
    for frame in np.unique(frames):
        active = frames == frame
        seen = present[inverse[active]]
        previous = ~seen[:, :frame + 1][:, ::-1]
        later = ~seen[:, frame:]
        start[active] = np.where(previous.any(axis=1), frame - previous.argmax(axis=1) + 1, 0)
        end[active] = np.where(later.any(axis=1), frame + later.argmax(axis=1) - 1,
                               len(index.times) - 1)
    now = index.times[frames]
    return dict(
        before=now - index.times[start], after=index.times[end] - now,
        initial=start == 0, terminal=end == len(index.times) - 1,
    )


def _quantiles(x):
    return np.percentile(x, [10, 50, 90]).tolist() if len(x) else None


def _vote_counts(states, chosen):
    return {k: int(v[chosen].sum()) for k, v in states.items()}


def describe(data, duration, future, selection):
    """原始记录和每版本首次选中两种计数，不将重复发现视作独立确认。"""
    first, second = future
    samples = np.flatnonzero(selection)
    _, initial = np.unique(data["version"][samples], return_index=True)
    unique = samples[initial]
    leaves = np.unique(data["leaf"][samples])
    k = np.isfinite(data["last_hit"][samples])
    since_hit = data["stamp"][samples] - data["last_hit"][samples]
    return dict(
        n=len(samples), versions=len(unique), leaves=len(leaves),
        area=float(data["area"][samples].sum()), volume=float(data["volume"][samples].sum()),
        version_area=float(data["area"][unique].sum()),
        version_volume=float(data["volume"][unique].sum()),
        early=_vote_counts(first, samples), late=_vote_counts(second, samples),
        early_unique=_vote_counts(first, unique), late_unique=_vote_counts(second, unique),
        continuous=int((first["free"] & second["free"])[samples].sum()),
        return_hits=int((first["free"] & second["hit"])[samples].sum()),
        continuous_unique=int((first["free"] & second["free"])[unique].sum()),
        left_censored=int((~k).sum()), seconds_since_hit=_quantiles(since_hit[k]),
        before=_quantiles(duration["before"][unique]), after=_quantiles(duration["after"][unique]),
        present_six=int((duration["after"][unique] >= 5.9).sum()),
        terminal=int(duration["terminal"][unique].sum()),
        local=int(data["local_valid"][samples].sum()),
        local_support=int(data["local_support"][samples].sum()),
        corrected=int(data["corrected"][samples].sum()),
    )


def summarize(matrix, output, name):
    def read(group):
        with np.load(output / group / (name + ".npz")) as d:
            return dict(d)

    data = read("decisions")
    history, scores, extras = read("history"), read("scores"), read("additional")
    for other in (history, scores, extras):
        if not all(np.array_equal(data[k], other[k]) for k in ("frame", "row")):
            raise ValueError("unmatched snapshot or row")
    if ((history["times"] > data["stamp"][:, None]).any()
            or (scores["times"] <= data["stamp"][:, None]).any()):
        raise ValueError("leaking score window")
    index = FrameIndex(matrix / name / "00O" / "planes.bin", 12)
    duration = persistence(index, data["frame"], data["version"])
    early, late = (classify(x) for x in np.split(scores["votes"], 2, axis=1))
    publish(output / "duration" / (name + ".npz"), dict(
        frame=data["frame"], row=data["row"], **duration,
    ))
    run = load_json(output / (name + ".json"))
    fits = [fit for frame in run["frames"] for fit in frame["fits"]]
    pose = [frame["pose"] for frame in run["frames"]]
    additional = load_json(output / "additional" / (name + ".json"))
    expanded = [s["stats"] for s in additional]
    audits = [s["audit"] for s in run["frames"] if s["audit"]]
    arms = dict(
        all=np.ones(len(data["row"]), dtype=bool), added=data["g"] & ~data["f"],
        angle_rejected=data["d"] & ~extras["parallax"],
    )
    for k in ("d", "e", "f", "g", "i", "fixed", "no_view", "short", "long", "spatial_e",
              "spatial_f", "core"):
        arms[k] = data[k]
    arms.update({k: v for k, v in extras.items() if v.dtype == bool})
    out = dict(
        snapshots=len(run["frames"]),
        timing_ms={k: np.percentile([s["timings"][k] * 1000 for s in run["frames"]], [50, 95]).tolist()
                   for k in ("rays", "local_pose", "graph", "total", "future")},
        audit={k: sum(row[k] for row in audits) for k in audits[0]},
        fits=len(fits), accepted=sum(s["accepted"] for s in fits),
        broken=sum(s["piecewise"] and s["accepted"] for s in fits),
        permuted_expected=sum(s["permuted"] for s in fits),
        pose_ready=sum(s["ready"] for s in pose), pose_applied=sum(s["accepted"] for s in pose),
        extended_ready=sum(s["ready"] for s in expanded),
        extended_applied=sum(s["accepted"] for s in expanded),
        view_span=_quantiles(extras["view_span"][data["d"]]),
        arms={k: describe(data, duration, (early, late), v) for k, v in arms.items()},
    )
    if run["unstable"] is not None:
        stable = data["stamp"] + 6 < run["unstable"]
        out["stable"] = {k: describe(data, duration, (early, late), v & stable) for k, v in arms.items()}
        out["stable_frames"] = len(np.unique(data["frame"][stable]))
    atomic_write_json(output / (name + "-summary.json"), out, allow_nan=False, indent=2)
    return out


def view_sensitivity(output):
    """同输入下逐视角计净增命中，再按快照顺序分三段并逐段留出。"""
    summary = {}
    for group in ("heldout", "additional_heldout"):
        for path in sorted((output / group).glob("*.npz")):
            with np.load(path) as data:
                f, truth, ref = data["frame"], data["truth"], data["reference"]
                arms = ("d", "e", "f", "g", "i") if group == "heldout" else ("backed", "verified_wide")
                frames, ids = np.unique(f, return_inverse=True)
                support = np.bincount(ids)
                original = (np.abs(ref - truth) <= 0.1).astype(int)
                view = summary.setdefault(path.stem, {})
                for key in arms:
                    pred = data[key]
                    gained = (np.abs(pred - truth) <= 0.1).astype(int) - original
                    delta = np.bincount(ids, weights=gained)
                    lost = np.bincount(ids, weights=np.isfinite(ref) & ~np.isfinite(pred))
                    blocks = []
                    for use in np.array_split(np.arange(len(frames)), 3):
                        keep = np.ones(len(frames), dtype=bool)
                        keep[use] = False
                        blocks.append(dict(
                            n=int(support[use].sum()), net_hits=int(delta[use].sum()),
                            loss_pp=float(100 * lost[use].sum() / support[use].sum()),
                            rest_pp=float(100 * delta[keep].sum() / support[keep].sum()),
                        ))
                    view[key] = dict(
                        gained=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                        over_budget=int((lost / support > 0.005).sum()),
                        maximum=int(delta.max()), minimum=int(delta.min()), blocks=blocks,
                    )
    atomic_write_json(output / "view-sensitivity.json", summary, allow_nan=False, indent=2)
    return summary
