"""对照回放的独立位置/姿态评测。按参考时间取样，同时报告每臂与交集。"""

import argparse
import csv
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from .backend.trajectory_metrics import (
    align_umeyama_se3,
    position_errors,
    relative_pose_errors,
)

# 本地 HKairport01 校准记录中的 IMU 到天线平移，在 IMU 系下表示。
LEVER = [-0.10545, -0.28164, 0.3164]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def closest_status(records, values, times, target, tolerance=100_000_000):
    """状态按记录时钟配对，超出 100 ms 或同刻取值冲突的记录不参与评分。"""
    records = np.asarray(records, dtype=np.int64)
    values = np.asarray(values)
    if not len(records) or (np.diff(records) < 0).any():
        raise ValueError("missing or unordered status")
    if np.any((np.diff(records) == 0) & (np.diff(values) != 0)):
        raise ValueError("conflicting duplicated status")
    j = np.searchsorted(records, times)
    left, right = (j - 1).clip(min=0), j.clip(max=len(records) - 1)
    idx = np.where(abs(times - records[left]) <= abs(times - records[right]), left, right)
    return (abs(times - records[idx]) <= tolerance) & (values[idx] == target)


def local_position(llh):
    """经纬度按 WGS84 零椭球高投影至本地水平面，垂直分量单列相对海拔。"""
    lat, lon = np.radians(llh[:, :2].T)
    e2 = 6.6943799901413165e-3
    n = 6378137.0 / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    xyz = np.c_[n * np.cos(lat) * np.cos(lon), n * np.cos(lat) * np.sin(lon), n * (1 - e2) * np.sin(lat)]
    east = [-np.sin(lon[0]), np.cos(lon[0]), 0.0]
    up = [np.cos(lat[0]) * np.cos(lon[0]), np.cos(lat[0]) * np.sin(lon[0]), np.sin(lat[0])]
    xy = (xyz - xyz[0]) @ np.array([east, np.cross(up, east)]).T
    return np.c_[xy, llh[:, 2] - llh[0, 2]]


def mars_reference(folder):
    with (folder / "rtk_positions.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "rtk_status_events.csv").open() as f:
        events = list(csv.DictReader(f))
    ts = np.array([int(r["record_ns"]) for r in rows], dtype=np.int64)
    headers = np.array([int(r["header_ns"]) for r in rows], dtype=np.int64)
    llh = np.array([[float(r[k]) for k in ("latitude_deg", "longitude_deg", "altitude_m")] for r in rows])
    ok = np.isfinite(llh).all(axis=1) & (abs(llh[:, 0]) <= 90) & (abs(llh[:, 1]) <= 180)
    audit = {
        "raw": len(ts),
        "record_minus_header_s": np.quantile((ts - headers) / 1e9, [0, 0.5, 1]).tolist(),
    }
    for topic, code in [("rtk_info_position", 50), ("rtk_connection_status", 1)]:
        pairs = [
            (int(r["record_ns"]), int(r["raw_value"]))
            for r in events
            if r["topic"] == "/dji_osdk_ros/" + topic
        ]
        records, values = zip(*pairs)
        audit[topic] = dict(Counter(values))
        ok &= closest_status(records, values, ts, code)
    audit["qualified"] = int(ok.sum())
    return np.c_[headers[ok] * 1e-9, local_position(llh[ok])], audit


def validate(a):
    if len(a) < 2 or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("non-finite or non-monotonic trajectory")


def sample(traj, t, max_gap=0.16):
    """只在有效里程计支撑内插值。绝不把相邻拒帧产生的长空洞补齐。"""
    validate(traj)
    x = traj[:, 0]
    ids = np.searchsorted(x, t).clip(1, len(x) - 1)
    close = np.minimum(abs(t - x[ids]), abs(t - x[ids - 1])) < 1e-6
    ok = (t >= x[0]) & (t <= x[-1]) & ((x[ids] - x[ids - 1] <= max_gap) | close)
    p = np.column_stack([np.interp(t[ok], x, y) for y in traj[:, 1:4].T])
    r = Slerp(x, Rotation.from_quat(traj[:, 4:8]))(t[ok]) if ok.any() else None
    return ok, p, r


def metrics(reference, p, r, lever, pose_truth):
    if len(p) < 10:
        return {"n": len(p), "unscored": "too few matches"}
    estimate = p + r.apply(lever)
    truth = reference[:, 1:4]
    singular = np.linalg.svd(truth - truth.mean(axis=0), compute_uv=False)
    if singular[1] < 1e-3 * singular[0] or singular[0] < 1e-6:
        return {"n": len(p), "unscored": "collinear or stationary"}
    rot, trans = align_umeyama_se3(estimate, truth)
    aligned = estimate @ rot.T + trans
    d, xy, z = position_errors(aligned, truth)
    result = {
        "reference_singular_ratio": float(singular[1] / singular[0]),
        "n": len(p),
        "span_s": float(np.ptp(reference[:, 0])),
        "rmse_m": rms(d),
        "horizontal_m": rms(xy),
        "z_m": rms(z),
        "p95_m": float(np.quantile(d, 0.95)),
        "last_pair_time": float(reference[-1, 0]),
        "last_pair_error_m": float(d[-1]),
    }
    if pose_truth:
        dr = Rotation.from_quat(reference[:, 4:8]).inv() * Rotation.from_matrix(rot) * r
        result["orientation_rmse_deg"] = rms(np.degrees(dr.magnitude()))
        initial = Rotation.from_quat(reference[0, 4:8]) * r[0].inv()
        result["first_pose_aligned_last_m"] = float(
            np.linalg.norm(initial.apply(estimate[-1] - estimate[0]) - (truth[-1] - truth[0]))
        )
        # 检查连续约一秒的相对运动，对狭长场景不依赖全局旋转对齐。
        t = reference[:, 0]
        groups = np.cumsum(np.r_[0, np.diff(t) > 0.16])
        k = np.minimum(np.searchsorted(t, t + 0.95), len(t) - 1)
        indices = np.flatnonzero((groups == groups[k]) & (abs(t[k] - t - 1) < 0.05))
        if len(indices):
            rotations, shifts = relative_pose_errors(
                r.as_matrix(),
                estimate,
                Rotation.from_quat(reference[:, 4:8]).as_matrix(),
                truth,
                indices,
                k[indices],
            )
            result.update(
                relative_pairs=len(indices),
                relative_1s_m=rms(np.linalg.norm(shifts, axis=1)),
                relative_1s_deg=rms(np.degrees(Rotation.from_matrix(rotations).magnitude())),
            )
    return result


def paired(reference, traces, delta, lever, pose_truth):
    # 文献记号 delta = t_GNSS - t_IMU。非零值仅用于冻结时差敏感性测试。
    t = reference[:, 0] - delta
    rows = {key: sample(a, t) for key, a in traces.items()}
    both = np.logical_and.reduce([row[0] for row in rows.values()])
    shared = {}
    for key, (mask, p, r) in rows.items():
        if r is None:
            shared[key] = {"all": {"n": 0}, "common": {"n": 0}}
            continue
        sub = both[mask]
        shared[key] = {
            "all": metrics(reference[mask], p, r, lever, pose_truth),
            "common": metrics(reference[both], p[sub], r[sub], lever, pose_truth),
        }
    return shared


def trace_statistics(folder):
    """按实际终态读取逐帧诊断，不能从剩余增益反推被预算截断的面数。"""
    lines = (folder / "frontend.log").read_text(errors="replace").splitlines()
    rows = []
    info = {"pcl_overflow": sum("Integer indices would overflow" in line for line in lines)}
    for line in lines:
        if "IMU Initials: Gravity:" in line:
            # 打印精度只能区分已知初始化差异，不能证明内部浮点状态完全相同。
            info["imu_initial_printed"] = line.split("Gravity:")[-1].split(";")[0].strip()
        if "[UNIFIED_FRONTEND] perf calls=" in line:
            info["counters"] = {k: float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", line)}
        if "[observation_budget]:" in line and " ok=1 " in line:
            rows.append(dict(item.split("=") for item in line.split("]: ")[-1].split()))
    if not rows:
        return info
    if "counters" in info:
        info["calls_after_last_convergence"] = int(info["counters"]["calls"]) - int(rows[-1]["call"])

    def col(key):
        return np.array([float(r[key]) for r in rows])

    cfg = yaml.safe_load((folder / "frontend.yaml").read_text())["/**"]["ros__parameters"]["unified_map"]
    info["terminal_converged"] = {
        "n": len(rows),
        "selected_median": float(np.median(col("points"))),
        "selected_max": int(col("points").max()),
        "point_cap_count": int((col("points") >= cfg["max_selected"]).sum()),
        "groups_median": float(np.median(col("groups"))),
        "groups_max": int(col("groups").max()),
        "groups_above_baseline": int((col("groups") > 64).sum()),
        "group_cap_count": int((col("groups") >= cfg["max_selected_surfaces"]).sum()),
        "ambiguous_over_input": float(col("ambig").sum() / col("input").sum()),
        "gated_over_input": float(col("gated").sum() / col("input").sum()),
        "gain_floor_count": int(col("floor").sum()),
        "selection_deficit_count": int((col("status") == 1).sum()),
        "geometry_deficit_count": int((col("status") == 2).sum()),
    }
    return info


def sparse_distances(source, traces):
    """稀疏标记单独按 IMU 原点的点间距核查，不使用三点反求对齐。"""
    ref = np.loadtxt(source, ndmin=2)
    validate(ref)
    result = {}
    for name, traj in traces.items():
        ok, points, _ = sample(traj, ref[:, 0])
        ids = np.flatnonzero(ok)
        residuals = {}
        for a, b in combinations(range(len(ids)), 2):
            residuals[f"{ids[a]}-{ids[b]}"] = float(
                np.linalg.norm(points[b] - points[a]) - np.linalg.norm(ref[ids[b], 1:4] - ref[ids[a], 1:4])
            )
        result[name] = {"ids": ids.tolist(), "distance_delta_m": residuals}
    return result


def evaluate(dataset, truth, dirs, sparse=None):
    receipts = [json.loads((d / "receipt.json").read_text()) for d in dirs]
    if len(dirs) < 2 or len({d.name for d in dirs}) != len(dirs):
        raise ValueError("need two or more uniquely named arms")
    if any(
        r["status"] or not r["complete_input_and_output"] or r["args"]["dataset"] != dataset
        for r in receipts
    ):
        raise ValueError("cannot score a failed or mismatched replay")
    if len({(r["published_stream_sha256"], r["args"]["rate"]) for r in receipts}) != 1:
        raise ValueError("input hash or rate mismatch")
    traces = {d.name: np.loadtxt(d / "poses.tum", ndmin=2) for d in dirs}
    if dataset == "mars":
        ref, audit = mars_reference(truth)
        offsets = (0.0, -0.2, -0.1, 0.1)
    else:
        ref = np.loadtxt(truth, ndmin=2)
        audit, offsets = {}, (0.0,)
    validate(ref)
    audit.update(max_reference_gap_s=float(np.diff(ref[:, 0]).max()), reference_rows=len(ref))
    lever = LEVER if dataset == "mars" else [0.0] * 3
    report = {
        "dataset": dataset,
        "reference": truth.name,
        "quality": audit,
        "lever_imu": lever,
        "input_sha256": receipts[0]["published_stream_sha256"],
        "rate": receipts[0]["args"]["rate"],
        "counts": receipts[0]["sent_imu_lidar"],
        "max_interpolation_gap_s": 0.16,
    }
    report["diagnostics"] = {d.name: trace_statistics(d) for d in dirs}
    report["coverage"] = {
        k: {"poses": len(a), "max_gap": float(np.diff(a[:, 0]).max()), "first": a[0, 0], "last": a[-1, 0]}
        for k, a in traces.items()
    }
    report["gt_minus_imu_seconds"] = {
        str(dt): paired(ref, traces, dt, lever, dataset == "hilti") for dt in offsets
    }
    if dataset == "m3dgr":
        # 保留原评分。短间隔同位置去重和小量时空偏差仅作敏感性对照。
        same = (np.diff(ref[:, 1:4], axis=0) == 0).all(axis=1) & (np.diff(ref[:, 0]) < 0.01)
        unique = ref[np.r_[True, ~same]]
        audit["short_repeat_pairs"] = int(same.sum())
        report["collapsed_short_repeats"] = paired(unique, traces, 0.0, lever, False)
        common = np.logical_and.reduce(
            [sample(a, ref[:, 0] - dt)[0] for a in traces.values() for dt in (0.0, -0.02, 0.02)]
        )
        variants = {"center": (0.0, lever), "early": (0.02, lever), "late": (-0.02, lever)}
        for axis, vec in zip("xyz", np.eye(3)):
            for amount in [-0.02, 0.02]:
                variants[f"{axis}{amount:+.2f}"] = (0.0, amount * vec)
        report["local_sensitivity"] = {
            label: {k: v["common"] for k, v in paired(ref[common], traces, dt, arm, False).items()}
            for label, (dt, arm) in variants.items()
        }
    if sparse is not None:
        report["sparse_separate"] = sparse_distances(sparse, traces)
    if dataset == "hilti":
        for d, row in zip(dirs, receipts):
            input_stop = row["record_ns"][-1] * 1e-9
            report["coverage"][d.name]["tail_to_input_s"] = input_stop - traces[d.name][-1, 0]
            report["coverage"][d.name]["reference_after_last"] = int(
                (ref[:, 0] > traces[d.name][-1, 0]).sum()
            )
    if dataset == "mars":
        # 以相同的参考行横向比较不同对时假设，排除分母变化和杆臂选择的影响。
        common = np.logical_and.reduce(
            [sample(a, ref[:, 0] - dt)[0] for a in traces.values() for dt in offsets]
        )
        report["sensitivity_same_reference"] = {
            label: {
                str(dt): {k: v["common"] for k, v in paired(ref[common], traces, dt, arm, False).items()}
                for dt in offsets
            }
            for label, arm in [("cad", LEVER), ("no_lever", [0.0] * 3)]
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mars", "m3dgr", "hilti"], required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--sparse", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("arms", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            evaluate(args.dataset, args.reference, args.arms, args.sparse), indent=2, allow_nan=False
        )
        + "\n"
    )
