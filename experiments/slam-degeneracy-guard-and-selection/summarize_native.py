#!/usr/bin/env python3
"""从原生逐帧日志复算标定线、选点与耗时，分别汇总因果轨迹和终局评分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEQUENCES = ("Corridor02", "degenerate_seq_00", "Dynamic03")
ARMS = ("baseline", "select", "project")


def calibration(folder: Path) -> dict:
    """在长廊的大厅和第一段直廊标定物理量纲，不读取位置或评分。"""
    start = json.loads((folder / "input/inputs.json").read_text())["start_ns"] / 1e9
    data = np.genfromtxt(folder / "calibration/frames.csv", delimiter=",", names=True)
    if np.any(data["early"] + data["projected"]) or np.any(data["lambda_min"] < 0):
        raise ValueError("标定需要原生全量无投影谱")
    dt = data["stamp"] - start
    hall = data[(dt >= 0) & (dt < 40)]
    corridor = data[(dt >= 60) & (dt < 115)]
    raw = [np.percentile(hall["lambda_min"], 5),
           np.percentile(corridor["lambda_min"], 10), np.median(corridor["lambda_min"])]
    support = np.median(corridor["total"] * corridor["mean_weight"])
    return dict(hall_frames=len(hall), corridor_frames=len(corridor),
                hall_weight_median=float(np.median(hall["mean_weight"])),
                corridor_weight_median=float(np.median(corridor["mean_weight"])),
                raw_eigenvalues=raw, raw_reference_weight=support,
                reference_weight=round(support / 50000) * 50000,
                **dict(zip(("lambda_early_stop", "lambda_degenerate", "lambda_recover"),
                           [math.ceil(x / 2500) * 2500 for x in raw])))


def summarize_frames(rows: np.ndarray, reference: np.ndarray, enabled: bool) -> dict:
    """按末次线性化统计判别用点，投影标志取帧内任意一次，保留无约束帧。"""
    if not np.array_equal(rows["stamp"], reference["stamp"]):
        raise ValueError("三臂时间轴不一致")
    used = rows["selected"]
    total = rows["total"]
    if np.any(used > total) or np.any((rows["early"] != 0) & (used >= total)):
        raise ValueError("选点数量或早停记录异常")
    if np.any((rows["degenerate"] != 0) & (used != total)):
        raise ValueError("退化列未吃满全部有效行")
    xyz = np.column_stack([rows[k] for k in "xyz"])
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(rows["stamp"])
    projected = np.flatnonzero(rows["projected"])
    return dict(frames=len(rows), selected_ratio=float(used.sum() / total.sum()),
                degenerate_frames=int(rows["degenerate"].sum()) if enabled else None,
                early_frames=int(rows["early"].sum()), projected_frames=len(projected),
                first_projected_s=float(rows["stamp"][projected[0]] - rows["stamp"][0]) if len(projected) else None,
                zero_constraints=int(np.sum(total == 0)), max_speed_mps=float(speed.max()),
                p50_ms=float(np.percentile(rows["ms"], 50)), p95_ms=float(np.percentile(rows["ms"], 95)))


def summarize(root: Path) -> dict:
    """复核时间轴、完整性及数值等价，按阶段分开返回实测指标。"""
    result = {"calibration": calibration(root / "Corridor02"), "online": [], "final": []}
    for sequence in SEQUENCES:
        folder = root / sequence
        baseline = folder / "baseline/online.txt"
        frames = np.genfromtxt(folder / "baseline/frames.csv", delimiter=",", names=True)
        for arm in ARMS + (("noise_control",) if (folder / "noise_control").is_dir() else ()):
            path = folder / arm
            data = np.genfromtxt(path / "frames.csv", delimiter=",", names=True)
            stats = summarize_frames(data, frames, arm != "baseline")
            poses = (path / "online.txt").read_bytes()
            stats["same_as_original"] = poses == baseline.read_bytes()
            stats["sha256"] = hashlib.sha256(poses).hexdigest()
            for stage in ("online", "final"):
                rec = json.loads((path / f"{stage}_metrics.json").read_text())
                if (rec["stage"], rec["sequence"], rec["arm"], rec["frames"]) != (stage, sequence, arm, len(data)):
                    raise ValueError(f"评测收据与回放不匹配 {path}")
                if stage == "online":
                    rec.update(stats)
                result[stage].append(rec)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    output = calibration(args.run / "Corridor02") if args.calibrate_only else summarize(args.run)
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
