"""仅依据已发布的历史快照，检验短时窗左删失能否恢复。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .components import adjacency, motion
from .evaluation import classify
from .recording import Recording, sample_indices
from .replay import publish
from .visibility import HIT, UNKNOWN, Ledger, measure


def version_start(index, frame, current, limit):
    """向过去逐帧追索；版本一旦不连续，就不再跨缺口复用早期记录。"""
    start = np.full(len(current), index.times[frame])
    active = np.ones(len(current), bool)
    for previous in range(frame - 1, -1, -1):
        raw = index.read(previous).view("V48").ravel()
        active &= np.isin(current, raw)
        start[active] = index.times[previous]
        if not active.any() or index.times[previous] <= limit:
            break
    return start


def restore(record, frame, data, votes):
    stamp, _, rows, raw, planes = record.snapshot(frame)
    sample = data["frame"] == frame
    if not np.array_equal(rows, data["row"][sample]):
        raise ValueError("misaligned historical query")
    count = min(120, int((stamp - record.updates.times[0]) // 0.25))
    times = record.updates.times
    selected = sample_indices(times, stamp - count * 0.25, count)
    start = version_start(record.planes, frame, raw.view("V48").ravel(), stamp - 30)
    extra = [record.scan(i) for i in selected[:-24]]
    older = measure(extra, planes, stamp)[1].votes if extra else np.empty((len(rows), 0), np.uint8)
    permitted = times[selected[:-24]][None, :] >= start[:, None]
    onset = np.where(permitted, older, UNKNOWN)
    edges = adjacency(planes)[1]
    result = dict(frame=data["frame"][sample], row=rows, version_start=start)
    diagnostics = {}
    for name, earlier in (("strict", onset), ("geometry", older)):
        combined = np.column_stack([earlier, votes[sample]])
        history = Ledger(stamp, combined, times[selected], record.origins[selected])
        pred, fits = motion(planes, edges, data["d"][sample], data["f"][sample], history)
        result[name] = pred
        result[name + "_hit"] = history.last_hit
        diagnostics[name] = dict(eligible=len(fits), accepted=sum(f["accepted"] for f in fits))
    result["supported_since_birth"] = ((votes[sample] == HIT)
                                        & (times[selected[-24:]] >= start[:, None])).any(axis=1)
    return result, diagnostics


def extended(matrix, output, sequence):
    record = Recording(matrix / sequence / "00O")
    run = load_json(output / (sequence + ".json"))
    with np.load(output / "decisions" / (sequence + ".npz")) as f:
        data = dict(f)
    with np.load(output / "history" / (sequence + ".npz")) as f:
        votes = f["votes"]
    parts, diagnostic = [], []
    for item in run["frames"]:
        part, row = restore(record, item["frame"], data, votes)
        parts.append(part)
        diagnostic.append(dict(frame=item["frame"], **row))
    arrays = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    publish(output / "long_history" / (sequence + ".npz"), arrays)
    # 下方全部为未来复核，候选已发布，不再参与计算。
    with np.load(output / "scores" / (sequence + ".npz")) as f:
        first, late = (classify(x) for x in np.split(f["votes"], 2, axis=1))
    censored = data["d"] & ~np.isfinite(data["last_hit"])
    summary = dict(
        snapshots=diagnostic, left=int(censored.sum()),
        supported_before_version=int((data["d"] & np.isfinite(data["last_hit"])
                                      & ~arrays["supported_since_birth"]).sum()),
    )
    for key in ("strict", "geometry"):
        recovered = censored & np.isfinite(arrays[key + "_hit"])
        new = arrays[key] & ~data["g"]
        summary[key] = dict(
            recovered=int(recovered.sum()), n=int(arrays[key].sum()),
            revoked=int((data["g"] & ~arrays[key]).sum()), added=int(new.sum()),
            added_free=int((new & first["free"]).sum()), added_hit=int((new & first["hit"]).sum()),
            added_both=int((new & first["free"] & late["free"]).sum()),
            fits=sum(x[key]["eligible"] for x in diagnostic),
            accepted=sum(x[key]["accepted"] for x in diagnostic),
        )
    path = output / "long_history" / (sequence + ".json")
    atomic_write_json(path, summary, allow_nan=False, indent=2)
    return summary
