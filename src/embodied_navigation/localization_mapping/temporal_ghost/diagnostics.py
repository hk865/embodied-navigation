"""不改变预登记判定，另存背景、视角和增加水平锚点的诊断结果。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .alignment import refit, verify
from .background import check_background
from .components import compare
from .long_history import version_start
from .recording import Recording
from .replay import publish
from .visibility import UNKNOWN, Ledger, measure, normalize


def _more_anchors(raw, rows, origin, stamp, scans, record, ledger, candidate):
    planes = normalize(raw)
    distance = np.linalg.norm(planes[:, :3] - origin, axis=1)
    extra = (distance >= 1) & (distance <= 6)
    extra[rows] = False
    _, horizontal = measure(scans, planes[extra], stamp)
    votes = np.vstack([ledger.votes, horizontal.votes])
    all_planes = np.vstack([planes[rows], planes[extra]])
    extended = Ledger(stamp, votes, ledger.times, ledger.origins)
    test = np.r_[candidate, np.zeros(extra.sum(), dtype=bool)]
    local = refit(all_planes[:, :3], record.local_points(stamp))
    result, stats = verify(all_planes, extended, test, local, origin)
    stats["horizontal_anchors"] = int(result["anchor"][len(rows):].sum())
    return result["i"][:len(rows)], stats


def expand(query, folder, output, name):
    """按完全相同的快照重新读取原树，全部新增诊断均只依赖历史及当前测量。"""
    folder = folder / "matrix" / name / "00O"
    renderer = query.renderer(folder.parents[2] / "render.so")
    size = query.config(folder)["lio"]["voxel_size"]
    record = Recording(folder)
    with np.load(output / "decisions" / (name + ".npz")) as d:
        decision = dict(d)
    with np.load(output / "history" / (name + ".npz")) as f:
        votes = f["votes"]
    run = load_json(output / (name + ".json"))
    batches, details = [], []
    for item in run["frames"]:
        frame = item["frame"]
        stamp, origin, rows, _, planes = record.snapshot(frame)
        full = record.planes.read(frame)
        mask = decision["frame"] == frame
        if not np.array_equal(rows, decision["row"][mask]):
            raise ValueError(f"wrong trial at {frame}")
        scans = record.window(stamp - 6)
        times = np.array([s.stamp for s in scans])
        origins = np.array([s.origin for s in scans])
        ledger = Ledger(stamp, votes[mask], times, origins)
        d = decision["d"][mask]
        if not np.array_equal(d, ledger.test()[0]):
            raise ValueError("mismatched history")
        background = np.delete(full, rows[d], axis=0)
        selected = Ledger(stamp, ledger.votes[d], times, origins)
        fields = check_background(planes[d], selected, scans, background, renderer, size)
        extended, stats = _more_anchors(
            full, rows, origin, stamp, scans, record, ledger, decision["g"][mask],
        )
        details.append(dict(frame=frame, stats=stats))
        batch = dict(frame=decision["frame"][mask], row=rows, extra_anchors=extended)
        for key, values in fields.items():
            batch[key] = np.zeros(len(rows), dtype=values.dtype)
            batch[key][d] = values
        start = version_start(record.planes, frame, full[rows].view("V48").ravel(), stamp - 6)
        current = Ledger(stamp, np.where(times >= start[:, None], ledger.votes, UNKNOWN), times, origins)
        restricted, _ = compare(planes, current)
        for key in "defg":
            batch["lifetime_" + key] = restricted[key]
        batch["lifetime_added"] = restricted["g"] & ~restricted["f"]
        batches.append(batch)
    arrays = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    publish(output / "additional" / (name + ".npz"), arrays)
    atomic_write_json(output / "additional" / (name + ".json"), details, allow_nan=False, indent=2)
