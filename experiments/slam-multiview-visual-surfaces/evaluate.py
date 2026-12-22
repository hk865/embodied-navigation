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
             reference: Path | None = None, candidates: Path | None = None) -> dict:
    """固定同一组有效束和指标。基准与视觉组须引用相同的记录和标注。"""
    if output.exists():
        raise FileExistsError(output)
    base_hash = sha256_file(base / "manifest.json")
    if candidates is not None and evidence is not None:
        raise ValueError("关联前的激光对照与首轮激光对照必须独立评分")
    arm = candidates or evidence
    if (arm is None) != (reference is None):
        raise ValueError("视觉评测须提供同批次纯激光评分以核对标签和疑点清单")
    if arm is not None:
        predictions = load_json(arm / "manifest.json")
        if set(predictions["sequences"]) != set(NAMES) or predictions["base_sha256"] != base_hash:
            raise ValueError("视觉结果不完整或使用了不同的基准")
        if (predictions.get("variant") == "pre_association") != (candidates is not None):
            raise ValueError("候选和首轮结果不能混用")
        original = load_json(reference)
        if original["base_sha256"] != base_hash or original["evidence_sha256"] is not None:
            raise ValueError("视觉结果与纯激光基准不匹配")
    scores, ground = {}, {}
    audit = load_json(source / "dataset_audit.json")
    for name in NAMES:
        rec, path = load_sequence(base, name)
        with np.load(path, allow_pickle=False) as data:
            masks = {k: data[k] for k in ("valid", "visible", "lidar")}
        if arm is None:
            masks.update(checked=np.zeros_like(masks["valid"]), motion=np.zeros_like(masks["valid"]))
        else:
            entry = predictions["sequences"][name]
            mask_file = checked_file(arm / f"{name}.npz", entry["masks_sha256"])
            with np.load(mask_file, allow_pickle=False) as pred:
                masks.update(checked=pred["checked"], motion=pred["motion"])
                if candidates is not None:
                    # 同一次关联中的确认实例和占据判决构成激光对照，不能沿用首轮结果。
                    masks.update(
                        lidar=pred["dynamic_mask"] | (pred["point_track_ids"] > 0),
                        early=pred["early"], continuation=pred["continuation"],
                        assigned=pred["candidate_track_ids"] > 0,
                    )
        labels, uncertain, offsets, ground[name] = _truth(source, rec, audit[name])
        result = score_sequence(labels, uncertain, rec["frames"], masks, point_offsets_ns=offsets)
        if arm is not None and ground[name] != original["ground"][name]:
            raise ValueError(f"评分标签或疑点清单与基准不符 {name}")
        if evidence is not None:
            previous = original["sequences"][name]
            if any(
                result[scope]["lidar"] != previous[scope]["lidar"] for scope in ("all", "visible")
            ):
                raise ValueError(f"标签或纯激光计数与基准不符 {name}")
        scores[name] = result
    groups = {kind: summarize_scores({k: v for k, v in scores.items() if k.endswith(kind)})
              for kind in ("static", "walk")}
    report = dict(
        base_sha256=base_hash, ground=ground, sequences=scores, groups=groups,
        evidence_sha256=sha256_file(arm / "manifest.json") if arm else None,
        pooled=summarize_scores(scores),
    )
    atomic_write_json(output, report, indent=2, allow_nan=False)
    return report
