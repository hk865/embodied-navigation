"""固定查询轨迹，虚拟撤去目标行，比较地图对未入估计的传感器测量的预测。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .replay import publish

ARMS = ("reference", "d", "e", "f", "g", "i")


def assess(truth, predictions):
    """覆盖与正确分母是全部目标；共同区限定所有方案都有测距。"""
    common = np.logical_and.reduce([np.isfinite(p) for p in predictions.values()])
    ref = predictions["reference"]
    ref_hit = np.abs(ref - truth) <= 0.10
    result = dict(rays=len(truth), common=int(common.sum()), arms={})

    def millimeters(error):
        return (1000 * np.percentile(error, [50, 90])).tolist() if len(error) else [None, None]

    for key, pred in predictions.items():
        valid = np.isfinite(pred)
        error = np.abs(pred - truth)
        hit = error <= 0.10
        changed = (ref < pred) & valid
        if ((pred < ref) | (valid & ~np.isfinite(ref))).any():
            raise ValueError("removal created a nearer surface")
        result["arms"][key] = dict(
            coverage=float(valid.mean()), hit=float(hit.mean()),
            native_mm=millimeters(error[valid]), common_mm=millimeters(error[common]),
            lost=int((np.isfinite(ref) & ~valid).sum()), revealed=int(changed.sum()),
            recovered=int((~ref_hit & hit).sum()), harmed=int((ref_hit & ~hit).sum()),
            revealed_correct=int((changed & hit).sum()),
        )
    return result


def check_reference(ref, stamp, target, ids, truth, pred):
    """按快照时间和目标索引逐射线检查原联合实验的同一份 00O 记录。"""
    rows = np.flatnonzero((ref["frames"][:, 0] == stamp) & (ref["frames"][:, 1] == target))
    if len(rows) != 1:
        raise ValueError(f"missing reference frame at {stamp}")
    i = rows[0]
    q = slice(*ref["offsets"][i:i + 2])
    for name, current in (("ids", ids), ("truth", truth.astype("f4")), ("pred", pred)):
        if not np.array_equal(ref[name][q], current, equal_nan=True):
            raise ValueError(f"reference mismatch: {stamp} {name}")


def predict(query, root, name, channel, source, output, additional=False):
    """只读调用联合实验的解码、留出目标与原生渲染，不载入或运行前端。"""
    folder = root / "matrix" / name / "00O"
    with np.load(output / "decisions" / (name + ".npz")) as data:
        decision = dict(data)
    arms = ARMS
    if additional:
        with np.load(output / "additional" / (name + ".npz")) as extra:
            if not all(np.array_equal(extra[k], decision[k]) for k in ("frame", "row")):
                raise ValueError("misaligned diagnostic results")
            arms = ("reference", "d") + tuple(k for k in extra if extra[k].dtype == bool)
            decision.update({k: extra[k] for k in arms[2:]})
    run = load_json(output / (name + ".json"))
    frames = {s["frame"] for s in run["frames"]}
    ref_dir = "avia" if channel == "avia" else "matrix"
    with np.load(root / "scores" / ref_dir / name / "00O.npz") as reference:
        ref = dict(reference)
    sensor = query.Depth(source) if channel == "depth" else query.Laser(source)
    sensor.bind(folder, np.loadtxt(folder / "post_vio_odometry.tum", ndmin=2))
    size = query.config(folder)["lio"]["voxel_size"]
    render = query.renderer(root / "render.so")
    destination = "additional_heldout" if additional else "heldout"
    output_name = output / destination / (name + "-" + channel)
    batches = {1: [], 3: []}
    missing = {1: [], 3: []}
    for frame, (stamp, raw) in enumerate(query.snapshots(folder / "planes.bin")):
        if frame not in frames:
            continue
        sample = decision["frame"] == frame
        row = decision["row"][sample]
        if not np.array_equal(raw[row].view("V48").ravel(), decision["version"][sample]):
            raise ValueError(f"leaf identity mismatch: {frame}")
        for gap in batches:
            target = int(np.argmin(np.abs(sensor.time - (stamp + gap))))
            delay = float(sensor.time[target] - stamp)
            if abs(delay - gap) > 0.26:
                missing[gap].append([frame, "delay"])
                continue
            ids, truth, origins, rays = sensor.targets(target)
            if not len(ids):
                missing[gap].append([frame, "empty"])
                continue
            base = render(raw, size, origins, rays)
            if gap == 1:
                check_reference(ref, stamp, target, ids, truth, base)
            result = dict(frame=np.full(len(ids), frame, dtype="i4"), ids=ids, truth=truth,
                          delay=np.full(len(ids), delay), reference=base)
            cache = {b"": base}
            for key in arms[1:]:
                deleted = row[decision[key][sample]]
                fingerprint = deleted.tobytes()
                if fingerprint not in cache:
                    cache[fingerprint] = render(np.delete(raw, deleted, axis=0), size, origins, rays)
                result[key] = cache[fingerprint]
            batches[gap].append(result)
    summary = {}
    for gap, batch in batches.items():
        if not batch:
            summary[gap] = dict(views=0, missing=missing[gap])
            continue
        arrays = {key: np.concatenate([row[key] for row in batch]) for key in batch[0]}
        publish(output_name.with_name(f"{output_name.name}-{gap}.npz"), arrays)
        views, first = np.unique(arrays["frame"], return_index=True)
        stats = assess(arrays["truth"], {k: arrays[k] for k in arms})
        stats.update(views=len(views), missing=missing[gap],
                     delays=np.percentile(arrays["delay"][first], [0, 50, 100]).tolist())
        if run["unstable"] is not None:
            stable = [s["frame"] for s in run["frames"]
                      if s["stamp"] + gap + 0.26 < run["unstable"]]
            keep = np.isin(arrays["frame"], stable)
            if keep.any():
                stats["stable"] = assess(arrays["truth"][keep], {k: arrays[k][keep] for k in arms})
        summary[gap] = stats
    output_name.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_name.with_suffix(".json"), summary, allow_nan=False, indent=2)
    return summary
