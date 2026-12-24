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
    kind = "damped" if "damped" in rows.dtype.names else "projected"
    projected = np.flatnonzero(rows[kind])
    stats = dict(frames=len(rows), selected_ratio=float(used.sum() / total.sum()),
                degenerate_frames=int(rows["degenerate"].sum()) if enabled else None,
                early_frames=int(rows["early"].sum()), projected_frames=len(projected),
                first_projected_s=float(rows["stamp"][projected[0]] - rows["stamp"][0]) if len(projected) else None,
                zero_constraints=int(np.sum(total == 0)), max_speed_mps=float(speed.max()),
                p50_ms=float(np.percentile(rows["ms"], 50)), p95_ms=float(np.percentile(rows["ms"], 95)))

    if kind == "damped":
        stats["damped_frames"] = stats.pop("projected_frames")
        stats["first_damped_s"] = stats.pop("first_projected_s")
        stats.update(visual_frames=int(rows["visual"].sum()), wheel_frames=int(rows["wheel"].sum()),
                     joint_frames=int(np.sum((rows["visual"] != 0) & (rows["wheel"] != 0))))
        if enabled:
            support = rows["mean_weight"] * total
            ref = np.maximum(support, rows["lambda_max"])
            ratio = np.divide(rows["lambda_min"], ref, out=np.zeros_like(ref), where=ref > 0)
            if not np.allclose(ratio, rows["ratio"], atol=1e-12, rtol=1e-12):
                raise ValueError("全量谱归一化与实际权重不符")
            stats.update(median_length_m=float(np.median(rows["length"])),
                         median_ratio=float(np.median(ratio)), min_ratio=float(ratio.min()))
    return stats


def snapshot_counts(path: Path, rows: np.ndarray, enabled: bool) -> dict:
    """每份快照都通过实际中端接口读取，交叉校验时间、全量谱、退化标志和弱轴。"""
    from embodied_navigation.localization_mapping.backend.keyframes import ready_directories
    from embodied_navigation.localization_mapping.midterm_map import MidtermMapStore

    store = MidtermMapStore()
    count = weak = fine = keys = 0
    for directory in ready_directories(path / "spool"):
        frame = store.ingest_snapshot_bridge_dir(directory)
        state, _ = store.read_observability_snapshot()
        count += 1
        if not enabled:
            if state is not None:
                raise ValueError("关闭保护时发布了观测状态")
            continue
        if state is None or state.stamp_ns != frame.stamp_ns:
            raise ValueError(f"中端未发布对应帧 {directory}")
        idx = np.argmin(abs(rows["stamp"] - state.stamp_ns / 1e9))
        row = rows[idx]
        if (abs(row["stamp"] - state.stamp_ns / 1e9) > 1e-5 or state.is_degenerate != bool(row["degenerate"])
                or not np.isclose(state.min_eigenvalue, row["lambda_min"])):
            raise ValueError(f"谱或时钟与前端不符 {directory}")
        axis = np.array([row[name] for name in ("vx", "vy", "vz")])
        if np.linalg.norm(axis) > 1e-6 and not np.allclose(axis / np.linalg.norm(axis), state.weak_direction_odom):
            raise ValueError(f"导出的平移弱轴不在里程计系 {directory}")
        weak += int(state.is_degenerate)
        fine += int(bool(state.fine_voxel_keys))
        keys += len(state.fine_voxel_keys)
    return dict(snapshots=count, weak_snapshots=weak, fine_snapshots=fine, keys=keys)


def corridor_window(rows: np.ndarray, aiding: Path) -> dict:
    """相对首输出计时。核对实际可用的因果速度，仅作同源一致性分析。"""
    from scipy.spatial.transform import Rotation

    t = rows["stamp"]
    ends = t[1:] - t[0]
    delta = np.diff(t)
    xyz = np.column_stack([rows[k] for k in "xyz"])
    rot = Rotation.from_quat(np.column_stack([rows["q"+k] for k in "xyzw"])[1:])
    body = rot.inv().apply(np.diff(xyz, axis=0)) / delta[:, None]
    speed = np.linalg.norm(body, axis=1)
    forward = np.loadtxt(aiding / "forward.txt")
    v = body @ forward
    before = ends < 225.8
    reversal = (ends >= 193.15) & (ends < 193.85)
    jumps = np.flatnonzero(speed > 10)
    out = dict(peak_before=float(speed[before].max()), p95_before=float(np.percentile(speed[before], 95)),
               first_jump_s=float(ends[jumps[0]]) if jumps.size else None,
               reverse_window_m=float(v[reversal] @ delta[reversal]),
               reverse_frames=int(np.sum(v[reversal] < 0)))
    for source, file in (("visual", "visual.txt"), ("wheel", "proprio.txt")):
        measurements = np.loadtxt(aiding / file)
        idx = np.searchsorted(measurements[:, 0], t[1:], side="right") - 1
        available = (idx >= 0) & (measurements[idx, 0] > t[:-1])
        active = rows[source][1:] > 0
        if np.any(active & ~available):
            raise ValueError("复用了过期或未来观测")
        z = measurements[idx, 1:4] @ forward
        match = available & (ends < 40)
        out[source] = dict(before=int(np.sum(active & before)), window=int(np.sum(active & reversal)),
                           matched=int(np.sum(available & reversal)),
                           travel_m=float(z[available & reversal] @ delta[available & reversal]),
                           correlation=float(np.corrcoef(v[match], z[match])[0, 1]),
                           rmse=float(np.sqrt(np.mean((v[match] - z[match])**2))))
    return out


def summarize(root: Path, reference_run: Path | None = None) -> dict:
    """复核时间轴、完整性及数值等价，按阶段分开返回实测指标。"""
    current = reference_run is not None
    result = {"online": [], "final": []}
    if not current:
        result["calibration"] = calibration(root / "Corridor02")
    for sequence in SEQUENCES:
        folder = root / sequence
        baseline = folder / "baseline/online.txt"
        frames = np.genfromtxt(folder / "baseline/frames.csv", delimiter=",", names=True)
        if current:
            original = reference_run / sequence / "baseline"
            if baseline.read_bytes() != (original / "online.txt").read_bytes():
                raise ValueError(f"关闭保护与原版轨迹不一致 {sequence}")
            paths = [folder / name for name in ("baseline", "select", "soft")]
            if sequence == "Corridor02":
                for run in (root, root / "recovery"):
                    if run.is_dir():
                        paths.extend(run / sequence / name for name in ("visual", "wheel", "fused"))
        else:
            paths = [folder / name for name in ARMS]
            if (folder / "noise_control").is_dir():
                paths.append(folder / "noise_control")
        for path in paths:
            arm = path.name
            data = np.genfromtxt(path / "frames.csv", delimiter=",", names=True)
            stats = summarize_frames(data, frames, arm != "baseline")
            poses = (path / "online.txt").read_bytes()
            stats["same_as_original"] = poses == baseline.read_bytes()
            stats["sha256"] = hashlib.sha256(poses).hexdigest()
            if current:
                stats.update(snapshot_counts(path, data, arm != "baseline"))
                if sequence == "Corridor02":
                    stats.update(corridor_window(data, folder / "aiding"))
            for stage in ("online", "final"):
                rec = json.loads((path / f"{stage}_metrics.json").read_text())
                if (rec["stage"], rec["sequence"], rec["arm"], rec["frames"]) != (stage, sequence, arm, len(data)):
                    raise ValueError(f"评测收据与回放不匹配 {path}")
                if stage == "online":
                    rec.update(stats)
                if current:
                    rec["comparison"] = "primary" if path.parent == folder else "recovery"
                    if stage == "final":
                        if rec["keyframes"] != stats["snapshots"]:
                            raise ValueError("中端和后端关键帧数不一致")
                        rec["same_as_original"] = (path / "final.tum").read_bytes() == (original / "final.tum").read_bytes()
                result[stage].append(rec)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--reference-run", type=Path, help="给出原版三序列目录以核验连续阻尼及传感器消融")
    args = parser.parse_args()
    output = calibration(args.run / "Corridor02") if args.calibrate_only else summarize(args.run, args.reference_run)
    print(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False))
