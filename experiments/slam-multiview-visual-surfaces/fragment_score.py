"""在全段推断冻结后取标签，分别核对几何流失位置、补回与新增误收。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from baseline import NAMES, checked_file, load_sequence
from evaluate import _truth
from scoring import _events


def _score(name, source, reference, prediction, manifest, original, audit, extra):
    rec, file = load_sequence(reference / "paired", name)
    with np.load(file, allow_pickle=False) as f:
        valid = f["valid"]
        domain = valid & f["visible"]
    candidate = load_json(reference / "candidates/manifest.json")["sequences"][name]
    with np.load(checked_file(reference / "candidates" / f"{name}.npz", candidate["masks_sha256"])) as f:
        base = f["dynamic_mask"] | (f["point_track_ids"] > 0)
        early, cont, assigned = f["early"], f["continuation"], f["candidate_track_ids"] > 0
    labels, uncertain, offsets, ground = _truth(source, rec, audit[name])
    if ground != original["ground"][name]:
        raise ValueError("标签或疑点清单已改变")
    labels[uncertain] = -1
    truth = np.concatenate([labels[m["offset"]:m["offset"] + m["count"]] for m in rec["frames"]])
    missed = domain & ~base & (truth == 1)
    background = domain & ~base & (truth == 0)
    row = manifest["sequences"][name]
    file = checked_file(prediction / f"{name}.npz", row["masks_sha256"])
    with np.load(file, allow_pickle=False) as f:
        p = dict(f)
    ids = p["index"]
    if np.any(np.diff(ids) <= 0) or np.any(early[ids]) or not np.array_equal(cont[ids], p["cluster"] > 0):
        raise ValueError("候选点序与冻结输入不符")
    count = Counter(dict(visible_missed=int(missed.sum()), assigned_missed=int(missed[assigned].sum()),
                         early_missed=int(missed[early].sum()), continuation_missed=int(missed[cont].sum()),
                         frames=len(rec["frames"]), all_returns=len(truth)))
    pos = missed[ids]
    neg = background[ids]
    frame = np.searchsorted(np.cumsum([m["count"] for m in rec["frames"]]), ids, side="right")
    passing = pos & cont[ids]
    count["missed_clusters"] = len(set(zip(frame[passing], p["cluster"][passing])))
    count["smaller_rejected_with_primary"] = int(
        (passing & p["smaller"] & p["occupied"] & p["size_rejected"]).sum())
    count["near_missed"] = int(pos.sum())
    # 无活动预测的帧不代表预测球过小。单列有预测时的遗漏。
    no_pred = [not m["predictions"] for m in row["frames"]]
    no_pred = np.repeat(no_pred, [m["count"] for m in rec["frames"]])
    count["outside_missed"] = int(missed.sum() - pos.sum() - missed[early].sum())
    count["no_prediction_missed"] = int(np.sum(missed & no_pred & ~early))
    count["missed_with_prediction_outside"] = count["outside_missed"] - count["no_prediction_missed"]
    # 从真实门的优先顺序逐层剔除。小簇由仅放开六点下限的同一连通算法复核。
    remaining = pos & ~cont[ids]
    for key in ("ground", "locked", "small"):
        count[key + "_missed"] = int(np.sum(remaining & p[key]))
        remaining &= ~p[key]
    count["residual_missed"] = int(remaining.sum())
    groups = {k: p[k] for k in ("broad", "conservative", "competitive")}
    groups.update(competition=p["count"] > 1, near=np.ones(len(ids), bool), continuation=cont[ids])
    if extra is not None:
        path = checked_file(extra / f"{name}.npz", load_json(extra / "manifest.json")["sequences"][name])
        with np.load(path, allow_pickle=False) as x:
            if not np.array_equal(x["index"], ids):
                raise ValueError("复核证据点序不匹配")
            groups.update({k: x[k] for k in x.files if k != "index"})
        # 双时距探针原本覆盖整个预测框，这里另列和保守组的交集以及真正额外的补点。
        for key in ("both_views", "timed_views", "motion", "timed", "history", "protected_history"):
            groups["conservative_" + key] = groups[key] & p["conservative"]
        groups["outside_protected_history"] = groups["protected_history"] & ~p["conservative"]
    edges = np.cumsum([0] + [m["count"] for m in rec["frames"]])
    base_errors = np.add.reduceat((base & domain & (truth == 0)).astype(np.int32), edges[:-1])
    count["base_false_frames"] = int(np.sum(base_errors >= 4))
    count["prediction_frames"] = sum(bool(m["predictions"]) for m in row["frames"])
    union = {"base": base}
    for key, mask in groups.items():
        if mask.shape != ids.shape or mask.dtype != bool:
            raise ValueError(f"{key} 不是逐点掩码")
        count[key + "_tp"] = int(np.sum(mask & pos))
        count[key + "_fp"] = int(np.sum(mask & neg))
        incremental = np.bincount(frame[mask & neg], minlength=len(base_errors))
        count[key + "_any_fp_frames"] = int(np.count_nonzero(incremental))
        count[key + "_fp_frames"] = int(np.sum(incremental >= 4))
        count[key + "_union_false_frames"] = int(np.sum(base_errors + incremental >= 4))
        if key in ("broad", "conservative", "competitive", "timed", "history", "protected_history"):
            union[key] = base.copy()
            union[key][ids[mask]] = True
        for conflict in ("ground", "locked", "small"):
            count[key + "_" + conflict + "_tp"] = int(np.sum(mask & pos & p[conflict]))
    # 首检按整扫原始阳性束和模拟交付时刻算，不能把分母改成相机可见的漏检点。
    events = _events(rec["frames"], valid & (truth == 1), union, offsets)
    return dict(count), events


def evaluate(source, reference, prediction, output, extra=None):
    """在预测结果封存后统计补回、误收与候选流失。"""
    if output.exists():
        raise FileExistsError(output)
    m = load_json(prediction / "manifest.json")
    if extra and load_json(extra / "manifest.json")["prediction"] != sha256_file(prediction / "manifest.json"):
        raise ValueError("补充实验与几何预测不来自同一轮")
    original = load_json(reference / "candidate-score.json")
    if (m["paired"] != sha256_file(reference / "paired/manifest.json")
            or m["candidates"] != sha256_file(reference / "candidates/manifest.json")
            or original["evidence_sha256"] != m["candidates"] or original["base_sha256"] != m["paired"]):
        raise ValueError("实验引用已变更")
    audit = load_json(source / "dataset_audit.json")
    rows = {name: _score(name, source, reference, prediction, m, original, audit, extra) for name in NAMES}
    events = {key: pair[1] for key, pair in rows.items()}
    rows = {key: pair[0] for key, pair in rows.items()}
    totals = {k: sum(row[k] for row in rows.values()) for k in rows[NAMES[0]]}
    atomic_write_json(output, dict(totals=totals, sequences=rows, events=events, ground=original["ground"],
                                   prediction=sha256_file(prediction / "manifest.json"),
                                   extra=sha256_file(extra / "manifest.json") if extra else None), indent=2)
    print(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "prediction", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--extra", type=Path)
    evaluate(**vars(parser.parse_args()))
