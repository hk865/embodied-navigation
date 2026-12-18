"""按因果顺序回放和独立评分，合成与实测结果分列。"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns
import hashlib
import json
import os
import platform
import subprocess

import numpy as np
import scipy
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry.lie import project_so3
from embodied_navigation.common.geometry.rigid import inverse_transform, rotation_angle, transform_points
from .backend.trajectory_metrics import align_umeyama_se3
from .consensus_cases import CASES, SEEDS, STARTS, dynamic03, synthetic
from .static_consensus import ARMS, Evidence, StaticConsensus


def replay(arm, scans):
    """只把点云传给算法，固定扫描周期，使用前两帧估计作恒速外推。"""
    estimator = StaticConsensus(arm)
    recent = previous = np.eye(4)
    rows, elapsed = [], []
    for scan in scans:
        t = perf_counter_ns()
        prior = recent @ inverse_transform(previous) @ recent
        # 连续使用转置作逆时，外推会放大前一步的微小非正交误差。
        prior[:3, :3] = project_so3(prior[:3, :3])
        state = estimator.update(prior, scan)
        previous, recent = recent, state.pose
        rows.append(state)
        elapsed.append((perf_counter_ns() - t) / 1e6)
    return rows, np.asarray(elapsed)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _pct(mask, eligible):
    return float(100 * mask[eligible].mean()) if np.any(eligible) else None


def score(seq, states, elapsed):
    poses = np.stack([row.pose for row in states])
    estimate = poses[:, :3, 3]
    gt = seq.position
    valid = np.isfinite(gt).all(axis=1)
    first, last = np.flatnonzero(valid)[[0, -1]]
    pair = valid[10:] & valid[:-10]
    index = np.flatnonzero(pair)
    lengths = lambda p: np.linalg.norm(p[index+10] - p[index], axis=1)
    rot, shift = align_umeyama_se3(estimate[valid], gt[valid])
    aligned_error = estimate[valid] @ rot.T + shift - gt[valid]
    used = np.concatenate([x.weight > 0 for x in states[1:]])
    labels = np.concatenate([x.evidence for x in states[1:]])
    inserted = np.concatenate([x.insert for x in states[1:]])
    out = dict(n=len(states), matched=int(valid.sum()), pairs=len(index),
               first=float(seq.timestamps[first]), last=float(seq.timestamps[last]),
               scan_begin=float(seq.timestamps[0]), scan_end=float(seq.timestamps[-1]),
               failures=sum(not x.success for x in states),
               retries=sum(x.fallback for x in states),
               used_pct=100*used.mean(), inserted_pct=100*inserted.mean(),
               unknown_pct=100*(labels == Evidence.UNKNOWN).mean(),
               foreground_pct=100*(labels == Evidence.FOREGROUND).mean(),
               cleared_pct=100*(labels == Evidence.CLEARED).mean(),
               p50_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
               max_ms=float(elapsed.max()), aligned_mm=_rms(np.linalg.norm(aligned_error, axis=1))*1000,
               displacement_mm=_rms(lengths(estimate)-lengths(gt))*1000,
               truth_displacement_mm=_rms(lengths(gt))*1000)
    if seq.dynamic is None:
        return out
    moving = np.concatenate(seq.dynamic[1:])
    flags = np.concatenate([x.excluded for x in states[1:]])
    result = np.concatenate([transform_points(s.pose, cloud[s.insert]) for cloud, s in zip(seq.scans, states)])
    held = seq.validation
    to_map = cKDTree(result).query(held)[0]
    to_scene = cKDTree(held).query(result)[0]
    out.update(
        initial_mm=_rms(np.linalg.norm(estimate-gt, axis=1))*1000,
        orientation_deg=np.degrees(_rms([rotation_angle(a, b) for a, b in zip(poses[:, :3, :3], seq.rotation)])),
        dynamic_points=int(moving.sum()), static_points=int((~moving).sum()),
        leak_pct=_pct(used, moving), static_unused_pct=_pct(~used, ~moving),
        recall_pct=_pct(flags, moving), false_pct=_pct(flags, ~moving),
        dynamic_inserted_pct=_pct(inserted, moving), contamination_pct=_pct(moving, inserted),
        map_points=len(result), to_map_mm=1000*_rms(to_map), coverage_pct=100*(to_map < 0.1).mean(),
        to_scene_mm=1000*_rms(to_scene))
    return out


def _one(args):
    case, seed, source, directory, arms = args
    seq = dynamic03(source, seed) if case == "real" else synthetic(case, seed)
    stem = f"{seq.case}-{seq.seed}"
    result = dict(case=seq.case, seed=seq.seed, digest=seq.digest, raw_sha256=seq.cdr_hash,
                  samples=sum(map(len, seq.scans)), arms={})
    for arm in arms:
        rows, times = replay(arm, seq.scans)
        result["arms"][arm] = score(seq, rows, times)
        np.savez_compressed(directory / f"{stem}-{arm}.npz",
                            pose=np.stack([x.pose for x in rows]), milliseconds=times, stamps=seq.timestamps,
                            weight=np.concatenate([x.weight for x in rows]),
                            evidence=np.concatenate([x.evidence for x in rows]),
                            excluded=np.concatenate([x.excluded for x in rows]),
                            insert=np.concatenate([x.insert for x in rows]),
                            success=np.array([x.success for x in rows]),
                            offsets=np.cumsum([0] + list(map(len, seq.scans))))
    (directory / f"{stem}.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(stem, "ok", flush=True)
    return result


def summarize(results):
    summary = {}
    for case in dict.fromkeys(row["case"] for row in results):
        rows = [row["arms"] for row in results if row["case"] == case]
        arms = {}
        for arm in rows[0]:
            arms[arm] = {k: float(np.mean([row[arm][k] for row in rows]))
                         for k, v in rows[0][arm].items() if v is not None}
        for interaction, joint, left, right in (
            ("selector_interaction", "static_rays", "static", "rays"),
            ("write_interaction", "both", "static_rays", "map"),
        ):
            if joint not in arms:
                continue
            arms[interaction] = {k: arms[joint][k] - arms[left][k] - arms[right][k] + v
                                 for k, v in arms["robust"].items()}
        summary[case] = arms
    return summary


def run(directory: Path, source: Path, workers: int, *, mechanism=False):
    directory.mkdir(parents=True, exist_ok=False)
    if mechanism:
        arms = ("robust", "balance", "history", "static", "shuffled", "retain")
        tasks = [("real", start, source, directory, arms) for start in (*STARTS, 1400, 2100)]
    else:
        arms = ("square", "robust", "static", "rays", "static_rays", "map", "component", "component_map", "both")
        tasks = [(case, seed, None, directory, arms) for case in CASES for seed in SEEDS]
        if source:
            tasks.extend(("real", start, source, directory, arms) for start in STARTS)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_one, tasks))
    summary = directory / "summary.json"
    summary.write_text(json.dumps(summarize(results), indent=2, allow_nan=False))
    git = lambda *args: subprocess.check_output(["git", *args]).decode().strip()
    changes = git("-c", "core.quotepath=false", "ls-files", "-mo", "--exclude-standard").splitlines()
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {
        "branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"),
        "file_hashes": {f: sha(f) for f in changes},
        "runs": [{k: v for k, v in r.items() if k != "arms"} for r in results],
        "config": {arm: vars(v) for arm, v in ARMS.items() if arm in arms}, "workers": workers,
        "cpu": sorted(os.sched_getaffinity(0)), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "ros": os.getenv("ROS_DISTRO"),
        "source": str(source) if source else None,
        "source_detail": "Dynamic03/sensors_livo_10hz_mcap /livox/mid360/points CDR, 帧头秒, 雷达坐标, 无外参",
        "gt": "解析固定轨迹与独立静态视点，真实 gt.tum 仅位置，评分专用",
        "gt_sha256": sha(source / "gt.tum") if source else None,
        "frame": "首帧为原点，10 Hz。解析扫时间为相对秒。真实帧不补偿去畸变及杆臂。",
        "report": "experiments/livo-static-consensus/REPORT.md",
        "command": "python3 scripts/eval_static_consensus.py --output <新目录> --workers " +
                   str(workers) + (" --dynamic03 <数据目录>" if source else "") + (" --mechanism" if mechanism else ""),
        "results": {p.name: sha(p) for p in directory.iterdir()},
        "status": "completed", "backup": None,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
