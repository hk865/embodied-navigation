"""复用几何组冻结的逐射线评分器，测量 H 相对 G 的真实增量。"""

from __future__ import annotations

import numpy as np

from .archive import digest, record
from .scoring import frozen


def increments(data, selected):
    """按 G 的变化计数，同时保留丢失、新增覆盖和共同区域误差变化。"""
    g, truth = data["g"][selected], data["truth"][selected]
    baseline = np.abs(g - truth)
    hit = baseline <= .10
    counts = {}
    for key in ("h", "enhanced", "long_enhanced", "physical", "texture_ref", "shifted", "strict_version"):
        pred = data[key][selected]
        ok = np.isfinite(pred)
        error = np.abs(pred - truth)
        changed = (np.isfinite(g) != ok) | (ok & (pred != g))
        counts[key] = dict(
            changed=int(changed.sum()), frames=len(np.unique(data["frame"][selected][changed])),
            lost=int(np.sum(np.isfinite(g) & ~ok)), gained=int(np.sum(~np.isfinite(g) & ok)),
            helped=int(np.sum((error <= .10) & ~hit)), harmed=int(np.sum(~(error <= .10) & hit)),
            improved=int(np.sum(error < baseline)), worsened=int(np.sum(error > baseline)))
    return counts


def virtual_holdout(name, joint, geometry, sensors, images_result, output):
    """只写本组输出，校验每条原目标、时差、原预测和 G 均与上游逐位相同。"""
    from livo_research import map_query
    from temporal_ghost.heldout import predict

    data, _, receipt = frozen(images_result / name)
    source = geometry / "decisions" / (name + ".npz")
    if digest(source) != receipt["geometry"]["decisions"]:
        raise ValueError("几何输入已变化")
    with np.load(source) as raw:
        decision = {k: raw[k] for k in ("frame", "row", "version", "d")}
    for key in ("decisions", "additional"):
        (output / key).mkdir(parents=True, exist_ok=True)
    frame_list, first = np.unique(data["frame"], return_index=True)
    record(output / (name + ".json"), dict(unstable=receipt["instability_s"],
           frames=[dict(frame=int(k), stamp=t) for k, t in zip(frame_list, data["stamp"][first])]))
    np.savez_compressed(output / "decisions" / source.name, **decision)
    with np.load(images_result / name / "controls.npz") as controls:
        if not all(np.array_equal(controls[k], data[k]) for k in ("frame", "row")):
            raise ValueError("几何对照未对齐")
        g = data["g"]
        np.savez_compressed(output / "additional" / source.name, frame=data["frame"], row=data["row"],
                            g=g, h=data["h"], enhanced=data["enhanced"], long_enhanced=data["long_enhanced"],
                            physical=g | controls["physical"], texture_ref=g | data["geometry_only"],
                            shifted=(g | data["shift_strengthen"]) & ~data["shift_defer"],
                            strict_version=(g | data["seen_strengthen"]) & ~data["seen_defer"])
    if name == "Hilti_Exp18":
        channels = {"laser": sensors / name / "heldout.npz"}
    else:
        channels = {"depth": joint / "depth" / source.name,
                    "avia": sensors / ("M3DGR_" + name) / "avia.npz"}
    rows = {}
    for channel, path in channels.items():
        stats = predict(map_query, joint, name, channel, path, output, additional=True)
        for gap, summary in stats.items():
            if summary["views"] == 0:
                continue
            label = f"{name}-{channel}-{gap}"
            filename = label + ".npz"
            baseline = geometry / "heldout" / filename
            with np.load(output / "additional_heldout" / filename) as raw:
                scores = dict(raw)
            with np.load(baseline) as other:
                for field in ("frame", "ids", "truth", "delay", "reference", "d", "g"):
                    if not np.array_equal(scores[field], other[field], equal_nan=True):
                        raise ValueError(f"留出基线不一致 {filename} {field}")
            result = dict(source_sha=digest(path), baseline_sha=digest(baseline),
                          all=increments(scores, np.ones(len(scores["g"]), bool)))
            if receipt["instability_s"] is not None:
                stable = data["stamp"][first] + gap + .26 < receipt["instability_s"]
                result["stable"] = increments(scores, np.isin(scores["frame"], frame_list[stable]))
            rows[label] = result
    record(output / f"{name}-increments.json", rows)
    return rows
