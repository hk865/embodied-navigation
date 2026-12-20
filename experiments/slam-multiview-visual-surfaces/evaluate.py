"""只在八段预测全部冻结后取出标签，按原扫描和点号独立评分。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from baseline import NAMES, checked_file, load_sequence
from paired_input import scans
from scoring import score_sequence, summarize_scores


def _truth(source, rec, audit):
    name = rec["name"]
    root = source / "input" / name
    for file, digest in rec["inputs"].items():
        checked_file(source / file, digest)
        if file.startswith("input/") and audit["sha256"][Path(file).name] != digest:
            raise ValueError(f"传感器数据与采集清单不符 {file}")
    pose = "aft_mapped_to_init"
    receipt = load_json(source / "results" / name / "ref" / "receipt.json")
    checked_file(source / "results" / name / "ref" / f"{pose}.tum", receipt[pose]["sha256"])
    target = checked_file(root / "person.i8", audit["sha256"]["person.i8"])
    labels = np.fromfile(target, dtype="i1")
    ann = source / "annotations" / f"{name}-uncertain.txt"
    uncertain = np.array(ann.read_text(encoding="utf-8").split(), dtype=np.int64)
    used = {f["frame_id"]: f for f in rec["frames"]}
    offsets, cursor = [], 0
    for fid, (stamp, points) in enumerate(scans(root)):
        if fid in used:
            m = used[fid]
            if (cursor, stamp, len(points)) != (m["offset"], m["start_ns"], m["count"]):
                raise ValueError(f"回波原始序号与冻结扫描不匹配 {name}/{fid}")
            offsets.append(points["ns"])
        cursor += len(points)
    if len(labels) != cursor or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError(f"评分标签损坏 {name}")
    if (len(uncertain) != len(np.unique(uncertain)) or np.any(uncertain < 0)
            or np.any(uncertain >= cursor) or np.any(labels[uncertain] != 1)):
        raise ValueError(f"时序疑点未对应原始人物标签 {name}")
    return labels, uncertain, np.concatenate(offsets), dict(
        labels_sha256=sha256_file(target), uncertain_sha256=sha256_file(ann),
        total_points=cursor, raw_person=int((labels == 1).sum()), uncertain=len(uncertain),
    )


def evaluate(source: Path, base: Path, output: Path, *, evidence: Path | None = None,
             reference: Path | None = None) -> dict:
    """固定同一组有效束和指标。基准与视觉组须引用相同的记录和标注。"""
    if output.exists():
        raise FileExistsError(output)
    base_hash = sha256_file(base / "manifest.json")
    if (evidence is None) != (reference is None):
        raise ValueError("视觉评测须同时指定视觉证据与纯激光评分")
    if evidence is not None:
        predictions = load_json(evidence / "manifest.json")
        original = load_json(reference)
        if (set(predictions["sequences"]) != set(NAMES) or predictions["base_sha256"] != base_hash
                or original["base_sha256"] != base_hash or original["evidence_sha256"] is not None):
            raise ValueError("视觉结果不完整或使用了不同的基准")
    scores, ground = {}, {}
    audit = load_json(source / "dataset_audit.json")
    for name in NAMES:
        rec, path = load_sequence(base, name)
        with np.load(path, allow_pickle=False) as data:
            masks = {k: data[k] for k in ("valid", "visible", "lidar")}
        if evidence is None:
            masks.update(checked=np.zeros_like(masks["valid"]), motion=np.zeros_like(masks["valid"]))
        else:
            entry = predictions["sequences"][name]
            mask_file = checked_file(evidence / f"{name}.npz", entry["masks_sha256"])
            with np.load(mask_file, allow_pickle=False) as pred:
                masks.update(checked=pred["checked"], motion=pred["motion"])
        labels, uncertain, offsets, ground[name] = _truth(source, rec, audit[name])
        result = score_sequence(labels, uncertain, rec["frames"], masks, point_offsets_ns=offsets)
        if evidence is not None:
            previous = original["sequences"][name]
            if ground[name] != original["ground"][name] or any(
                result[scope]["lidar"] != previous[scope]["lidar"] for scope in ("all", "visible")
            ):
                raise ValueError(f"标签或纯激光计数与基准不符 {name}")
        scores[name] = result
    groups = {kind: summarize_scores({k: v for k, v in scores.items() if k.endswith(kind)})
              for kind in ("static", "walk")}
    report = dict(
        base_sha256=base_hash, ground=ground, sequences=scores, groups=groups,
        evidence_sha256=sha256_file(evidence / "manifest.json") if evidence else None,
        pooled=summarize_scores(scores),
    )
    atomic_write_json(output, report, indent=2, allow_nan=False)
    return report
