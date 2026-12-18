"""解释性分解无光度双视线效果，验证视野、早期命中与后方回波的增量。"""

from __future__ import annotations

import shutil

import numpy as np

from .archive import Sequence, nearest, record
from .pairs import distinct_views
from .scoring import categories, count, frozen, future, unroll
from .support import Visibility, directions, dot, inside, plane_grid


METHODS = ("laser", "lever", "frustum", "reference_depth", "comparison_depth", "both")
DRAWS = tuple(f"sample_{i:02}" for i in range(16))


def compatible(dirs, normals, times):
    cosine = dirs @ dirs.swapaxes(1, 2)
    side = dot(dirs, normals[:, None])
    return (((times[None, :] - times[:, None]) >= .4) &
            ((side[:, :, None] * side[:, None, :]) > 0) &
            (cosine <= np.cos(np.deg2rad(1.))) & (cosine >= np.cos(np.deg2rad(55.))))


def choose(obs, dirs, times):
    """选出有较早命中的时刻后，再检查至少两次互异反证。"""
    rows, slots = np.nonzero(np.any(obs, axis=1))
    evidence = dict(index=rows, cur_stamp=times[slots], direction=dirs[rows, slots])
    return distinct_views(len(obs), evidence, np.ones(len(rows), bool))


def overlap(seq, planes, slots, state):
    grid = plane_grid(planes)
    mask = np.zeros((len(planes), len(slots), 81), np.uint8)
    inside_leaf = inside(grid, planes[:, None])
    for i, k in enumerate(slots):
        rows = np.flatnonzero(state[:, i] >= Visibility.OCCLUDED)
        obs = seq.observe(k, seq.times[k])
        optical = obs.optical(grid[rows])
        uv = obs.camera.project(optical)
        mask[rows, i] = (inside_leaf[rows] & (optical[..., 2] > .05) &
                         np.all((uv >= 0) & (uv < [639., 479.]), axis=-1))
    return (mask @ mask.swapaxes(1, 2)) >= 60


def per_frame(seq, planes, state, stamps, votes):
    slots = nearest(seq.times, stamps)
    times = seq.times[slots]
    hit = votes == 1
    latest = np.max(np.where(hit, times, -np.inf), axis=1)
    freed = (votes == 2) & (np.arange(24) >= 12) & (times > latest[:, None])
    directed = hit[:, :, None] & freed[:, None, :]
    c = planes[:, None, :3]
    laser = directions(c - seq.lasers[slots])
    camera = directions(c - seq.origins[slots])
    raw = directed & compatible(laser, planes[:, 3:6], times)
    moved = directed & compatible(camera, planes[:, 3:6], times)
    cone = moved & overlap(seq, planes, slots, state)
    early = cone & (state[:, :, None] == Visibility.HIT)
    late = cone & (state[:, None, :] == Visibility.THROUGH)
    return dict(laser=choose(raw, laser, times), lever=choose(moved, camera, times),
                frustum=choose(cone, camera, times), reference_depth=choose(early, camera, times),
                comparison_depth=choose(late, camera, times), both=choose(early & late, camera, times))


def matched_draws(rng, available, target):
    """从每一帧较大的视野集合中抽与双深度候选数相同的样本。"""
    ids = np.flatnonzero(available)
    if np.any(target & ~available):
        raise ValueError("双深度候选不在视锥对照内")
    return [rng.choice(ids, int(target.sum()), replace=False) for _ in DRAWS]


def split(seq, data, history, physical):
    n = len(data["g"])
    selection = {k: np.zeros(n, bool) for k in METHODS + DRAWS}
    planes = unroll(data)
    times, votes = history["times"], history["votes"]
    rng = np.random.default_rng(9187)
    candidates = ~data["g"] & (data["free_count"] >= 2) & (data["hit_count"] > 0)
    for f in np.unique(data["frame"]):
        rows = np.flatnonzero(candidates & (data["frame"] == f))
        if not len(rows):
            continue
        native = per_frame(seq, planes[rows], data["state"][rows], times[rows[0]], votes[rows])
        for key, flag in native.items():
            selection[key][rows] = flag
        for key, choices in zip(DRAWS, matched_draws(rng, native["frustum"], native["both"])):
            selection[key][rows[choices]] = True
    if not np.array_equal(selection["both"], physical & ~data["g"]):
        raise ValueError("双深度分解与原始无灰度对照不同")
    return selection


def factorial(joint, geometry, sensors, images, result, virtual, output, name):
    from livo_research import map_query
    from temporal_ghost.heldout import predict

    seq = Sequence(joint / "matrix" / name / "00O", images / name)
    data, _, _ = frozen(result / name)
    filename = name + ".npz"
    with np.load(geometry / "history" / filename) as history, np.load(result / name / "controls.npz") as ctl:
        if not all(np.array_equal(raw[k], data[k]) for raw in (history, ctl) for k in ("frame", "row")):
            raise ValueError("预登记的历史票、对照和判定索引不符")
        extra = split(seq, data, history, ctl["physical"])
    for key in ("decisions", "additional"):
        (output / key).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(virtual / "decisions" / filename, output / "decisions" / filename)
    shutil.copyfile(virtual / (name + ".json"), output / (name + ".json"))
    masks = {k: data["g"] | v for k, v in extra.items()}
    np.savez_compressed(output / "additional" / filename, frame=data["frame"], row=data["row"], g=data["g"], **masks)
    votes = future(geometry / "scores" / filename, data)
    near, far = categories(votes[:, :12]), categories(votes[:, 12:])
    report = {k: dict(n=int(v.sum()), near=count(v, near), far=count(v, far)) for k, v in extra.items()}
    with np.load(geometry / "decisions" / filename) as geo, np.load(geometry / "additional" / filename) as details:
        if not all(np.array_equal(raw[k], data[k]) for raw in (geo, details) for k in ("frame", "row")):
            raise ValueError("几何候选掩码与判定索引不符")
        for k in METHODS:
            in_d = extra[k] & geo["d"]
            report[k]["in_d"] = int(in_d.sum())
            report[k]["backed"] = int((in_d & details["backed"]).sum())
    if name == "Hilti_Exp18":
        channels = {"laser": sensors / name / "heldout.npz"}
    else:
        channels = {"depth": joint / "depth" / filename, "avia": sensors / ("M3DGR_" + name) / "avia.npz"}
    for channel, path in channels.items():
        metrics = predict(map_query, joint, name, channel, path, output, additional=True)
        for gap, summary in metrics.items():
            if summary["views"] == 0:
                continue
            label = f"{name}-{channel}-{gap}"
            fname = label + ".npz"
            with np.load(output / "additional_heldout" / fname) as new:
                with np.load(virtual / "additional_heldout" / fname) as reference:
                    for k in ("frame", "ids", "truth", "delay", "reference", "d", "g", "physical"):
                        if not np.array_equal(new["both" if k == "physical" else k], reference[k], equal_nan=True):
                            raise ValueError(f"测距交叉核验失败 {label} {k}")
                for k in extra:
                    pred, base = new[k], new["g"]
                    gain = (np.abs(pred - new["truth"]) <= .10).astype(int) - (np.abs(base - new["truth"]) <= .10)
                    cover = np.isfinite(pred).astype(int) - np.isfinite(base)
                    report[k][label] = dict(hit=int(gain.sum()), coverage=int(cover.sum()),
                                            helped=int(sum(gain > 0)), harmed=int(sum(gain < 0)),
                                            affected_frames=len(np.unique(new["frame"][gain != 0])))
    record(output / f"{name}-summary.json", report)
    return report
