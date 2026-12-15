"""统一前端四把尺子在线回放评测核心库：ATE/AOE、分段 RPE、位置 NEES、留出壁厚与帧账本解析。"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml
from scipy.spatial import cKDTree

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    associate_trajectories,
    evaluate_tum_against_gt,
    load_tum_trajectory,
    quats_xyzw_to_matrices,
)

DEFAULT_ARMS: tuple[tuple[str, str, str], ...] = (
    ("baseline_fast_livo2_lio", "aft_mapped_to_init", "/aft_mapped_to_init"),
    ("baseline_fast_livo2_livo", "post_vio_odometry", "/post_vio_odometry"),
    ("stage4_unified_lio", "aft_mapped_to_init", "/aft_mapped_to_init"),
    ("stage4_unified_livo", "post_vio_odometry", "/post_vio_odometry"),
)


def compute_umeyama_se3_transform(
    est_p: np.ndarray, gt_p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """计算无尺度 Umeyama SE(3) 刚体对齐矩阵 (R, t)，将 est_p 映射到 gt_p。"""
    mu_e = est_p.mean(axis=0)
    mu_g = gt_p.mean(axis=0)
    cov = ((gt_p - mu_g).T @ (est_p - mu_e)) / float(len(est_p))
    u, _, vt = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        d[-1] = -1.0
    rot = u @ np.diag(d) @ vt
    trans = mu_g - rot @ mu_e
    return rot, trans


def score_position_nees(recorded_bag: Path, topic: str, gt_tum: Path) -> dict:
    """从 recorded_odom 读取世界系位置协方差，区分全零、1e12 占位与有效 3x3 协方差并计算 NEES。"""
    import rosbag2_py as rb
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message

    reader = rb.SequentialReader()
    reader.open(
        rb.StorageOptions(uri=str(recorded_bag), storage_id="mcap"),
        rb.ConverterOptions("", ""),
    )
    stamps, poss, covs = [], [], []
    all_zero_cov = 0
    placeholder_1e12 = 0
    while reader.has_next():
        tp, raw, _ = reader.read_next()
        if tp != topic:
            continue
        msg = deserialize_message(raw, Odometry)
        st = msg.header.stamp
        stamps.append(st.sec + st.nanosec * 1e-9)
        p = msg.pose.pose.position
        poss.append([p.x, p.y, p.z])
        mat6 = np.asarray(msg.pose.covariance, dtype=np.float64).reshape(6, 6)
        if np.all(mat6 == 0.0):
            all_zero_cov += 1
        elif np.allclose(np.diag(mat6), 1e12, rtol=1e-6, atol=1.0):
            placeholder_1e12 += 1
        covs.append(mat6[:3, :3])

    total_msgs = len(stamps)
    if total_msgs < 10:
        return {"status": "too_few_poses", "total_msgs": total_msgs}

    stamps_arr = np.asarray(stamps, dtype=np.float64)
    poss_arr = np.asarray(poss, dtype=np.float64)
    covs_arr = np.asarray(covs, dtype=np.float64)
    gt_t, gt_p, _ = load_tum_trajectory(gt_tum)
    idx_e, idx_g = associate_trajectories(stamps_arr, gt_t, max_diff_s=0.05)
    if len(idx_e) < 10:
        return {"status": "too_few_matched", "matched": int(len(idx_e)), "total_msgs": total_msgs}

    rot_align, trans_align = compute_umeyama_se3_transform(poss_arr[idx_e], gt_p[idx_g])
    nees_vals = []
    unavailable = 0
    for ie, ig in zip(idx_e, idx_g):
        cov = covs_arr[ie]
        diag = np.diag(cov)
        if not np.all(np.isfinite(cov)) or np.any(diag <= 0.0) or np.any(diag >= 1e9):
            unavailable += 1
            continue
        sym = 0.5 * (cov + cov.T)
        cov_w = rot_align @ sym @ rot_align.T + 1e-12 * np.eye(3)
        err = (rot_align @ poss_arr[ie] + trans_align) - gt_p[ig]
        try:
            chi2 = float(err.T @ np.linalg.solve(cov_w, err))
        except np.linalg.LinAlgError:
            unavailable += 1
            continue
        if np.isfinite(chi2):
            nees_vals.append(chi2)

    cov_diag_summary = {
        "total_msgs": total_msgs,
        "all_zero_cov_msgs": all_zero_cov,
        "placeholder_1e12_msgs": placeholder_1e12,
    }
    if not nees_vals:
        return {
            "status": "unavailable",
            "matched": int(len(idx_e)),
            "valid_cov_count": 0,
            "unavailable_cov_count": unavailable,
            **cov_diag_summary,
        }

    arr = np.asarray(nees_vals, dtype=np.float64)
    in_95 = float(np.mean((arr >= 0.2158) & (arr <= 9.3484)) * 100.0)
    overconf = float(np.mean(arr > 9.3484) * 100.0)
    return {
        "status": "ok",
        "matched": int(len(idx_e)),
        "valid_cov_count": int(len(arr)),
        "unavailable_cov_count": int(unavailable),
        "nees_3dof_mean": float(np.mean(arr)),
        "nees_3dof_median": float(np.median(arr)),
        "nees_3dof_p95": float(np.percentile(arr, 95)),
        "normalized_nees_mean": float(np.mean(arr) / 3.0),
        "in_chi2_95_pct": in_95,
        "overconfident_pct": overconf,
        **cov_diag_summary,
    }


def _decode_pc2_xyz(msg: PointCloud2) -> np.ndarray:
    """解码 sensor_msgs/PointCloud2 中的有限有效激光点坐标。"""
    offsets = {f.name: f.offset for f in msg.fields}
    if "x" not in offsets or "y" not in offsets or "z" not in offsets:
        return np.empty((0, 3), dtype=np.float64)
    ox, oy, oz = offsets["x"], offsets["y"], offsets["z"]
    step = msg.point_step
    n = msg.width * msg.height
    if n == 0 or len(msg.data) < n * step:
        return np.empty((0, 3), dtype=np.float64)
    buf = memoryview(msg.data)
    pts = np.empty((n, 3), dtype=np.float64)
    if ox + 4 == oy and oy + 4 == oz:
        unpack_from = struct.Struct("<fff").unpack_from
        for i in range(n):
            pts[i] = unpack_from(buf, i * step + ox)
    else:
        uf = struct.Struct("<f").unpack_from
        for i in range(n):
            base = i * step
            pts[i, 0] = uf(buf, base + ox)[0]
            pts[i, 1] = uf(buf, base + oy)[0]
            pts[i, 2] = uf(buf, base + oz)[0]
    pts = pts[np.isfinite(pts).all(axis=1)]
    r2 = np.sum(pts * pts, axis=1)
    return pts[(r2 >= 0.25) & (r2 <= 1600.0)]


def load_subsampled_bag_scans(
    sensor_bag: Path,
    lidar_topic: str = "/livox/mid360/points",
    max_pts_per_scan: int = 800,
    scan_stride: int = 3,
) -> tuple[list[tuple[float, np.ndarray]], int]:
    """按固定步长读取原包点云并返回子采样扫描列表与原始扫描总数。"""
    import rosbag2_py as rb
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    reader = rb.SequentialReader()
    reader.open(
        rb.StorageOptions(uri=str(sensor_bag), storage_id="mcap"),
        rb.ConverterOptions("", ""),
    )
    scans: list[tuple[float, np.ndarray]] = []
    idx = 0
    while reader.has_next():
        tp, raw, _ = reader.read_next()
        if tp != lidar_topic:
            continue
        if idx % scan_stride == 0:
            msg = deserialize_message(raw, PointCloud2)
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            pts = _decode_pc2_xyz(msg)
            if len(pts) > max_pts_per_scan:
                pts = pts[np.linspace(0, len(pts) - 1, max_pts_per_scan, dtype=np.int64)]
            if len(pts) >= 50:
                scans.append((t, pts))
        idx += 1
    return scans, idx


def score_heldout_wall_thickness(
    scans: list[tuple[float, np.ndarray]],
    est_tum: Path,
    frontend_yaml: Path,
    *,
    total_bag_scans: int,
    holdout_mod: int = 5,
    voxel_size: float = 0.5,
) -> dict:
    """用非留出扫描体素建立离线局部平面，并在留出扫描上测定点到面几何壁厚及匹配覆盖。"""
    cfg = yaml.safe_load(frontend_yaml.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    ext_t = np.asarray(cfg["extrin_calib"]["extrinsic_T"], dtype=np.float64)
    ext_r = np.asarray(cfg["extrin_calib"]["extrinsic_R"], dtype=np.float64).reshape(3, 3)

    est_t, est_p, est_q = load_tum_trajectory(est_tum)
    if len(est_t) < 20:
        return {"status": "too_few_poses"}
    est_mats = quats_xyzw_to_matrices(est_q)

    train_pts_list, held_pts_list = [], []
    for k, (st, pts_l) in enumerate(scans):
        j = int(np.searchsorted(est_t, st))
        cands = []
        if j < len(est_t):
            cands.append((abs(est_t[j] - st), j))
        if j > 0:
            cands.append((abs(est_t[j - 1] - st), j - 1))
        dt, best = min(cands)
        if dt > 0.06:
            continue
        pts_w = (pts_l @ ext_r.T + ext_t) @ est_mats[best].T + est_p[best]
        if k % holdout_mod == holdout_mod - 1:
            held_pts_list.append(pts_w)
        else:
            train_pts_list.append(pts_w)

    if not train_pts_list or not held_pts_list:
        return {"status": "no_matched_scans"}

    train_pts = np.vstack(train_pts_list)
    held_pts = np.vstack(held_pts_list)
    vox = np.floor(train_pts / voxel_size).astype(np.int64)
    # 按完整坐标划分体素，避免异号坐标产生相同散列值后混合拟合。
    order = np.lexsort((vox[:, 2], vox[:, 1], vox[:, 0]))
    svox, spts = vox[order], train_pts[order]
    splits = np.flatnonzero(np.any(np.diff(svox, axis=0) != 0, axis=1)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(svox)]))

    centers, normals = [], []
    for a, b in zip(starts, ends):
        if b - a < 20:
            continue
        block = spts[a:b]
        mu = block.mean(axis=0)
        cov = ((block - mu).T @ (block - mu)) / float(b - a)
        eigvals, eigvecs = np.linalg.eigh(cov)
        if eigvals[0] > 0.04 * 0.04 or eigvals[1] < 4.0 * eigvals[0]:
            continue
        centers.append(mu)
        normals.append(eigvecs[:, 0])

    if len(centers) < 20:
        return {"status": "too_few_planes", "plane_count": len(centers)}

    centers_arr = np.asarray(centers, dtype=np.float64)
    normals_arr = np.asarray(normals, dtype=np.float64)
    search_radius_m = voxel_size * 0.8
    dists, nn_idx = cKDTree(centers_arr).query(held_pts, distance_upper_bound=search_radius_m)
    valid = np.isfinite(dists) & (nn_idx < len(centers_arr))
    if np.sum(valid) < 50:
        return {"status": "too_few_heldout_matches", "plane_count": len(centers)}

    diff = held_pts[valid] - centers_arr[nn_idx[valid]]
    p2p_mm = np.abs(np.sum(diff * normals_arr[nn_idx[valid]], axis=1)) * 1000.0
    inlier_mm = p2p_mm[p2p_mm <= 500.0]
    return {
        "status": "ok",
        "isolation_scope": "offline_causal_traj_scan_split_not_build_time_holdout",
        "total_bag_scans": int(total_bag_scans),
        "subsampled_scans": int(len(scans)),
        "train_scans": int(len(train_pts_list)),
        "heldout_scans": int(len(held_pts_list)),
        "heldout_total_pts": int(len(held_pts)),
        "train_plane_voxels": int(len(centers)),
        "heldout_matched_pts": int(len(p2p_mm)),
        "heldout_match_ratio_pct": float(len(p2p_mm) * 100.0 / max(1, len(held_pts))),
        "heldout_wall_median_mm": float(np.median(inlier_mm)) if len(inlier_mm) else None,
        "heldout_wall_p90_mm": float(np.percentile(inlier_mm, 90)) if len(inlier_mm) else None,
        "heldout_wall_mean_mm": float(np.mean(inlier_mm)) if len(inlier_mm) else None,
        "search_radius_m": float(search_radius_m),
        "outlier_gt100mm_pct": float(np.mean(p2p_mm > 100.0) * 100.0),
        "gross_outlier_gt500mm_pct": float(np.mean(p2p_mm > 500.0) * 100.0),
    }


def parse_frontend_telemetry(front_log: Path) -> dict:
    """从 frontend.log 解析逐帧计数、求解耗时 P50/P95/Max、RSS 内存与五态生命周期摘要。"""
    txt = front_log.read_text(errors="replace") if front_log.exists() else ""
    avg_times = [float(x) for x in re.findall(r"Average time:\s*([0-9.]+)", txt)]
    summary_m = re.findall(
        r"\[UNIFIED_FRONTEND\] summary pre_dyn_box=(\d+) zupt_fired=(\d+) "
        r"zupt_cv_blocked=(\d+) rev_kfs=(\d+) rev_verified=(\d+) "
        r"rev_active=(\d+) rev_disputed=(\d+) rev_archived=(\d+)",
        txt,
    )
    perf_m = re.findall(
        r"\[UNIFIED_FRONTEND\] perf calls=(\d+) bootstrap=(\d+) tracking=(\d+) "
        r"rejected=(\d+) commit_fail=(\d+) solve_mean_ms=([0-9.]+) "
        r"solve_p95_ms=([0-9.]+) solve_max_ms=([0-9.]+) rss_hwm_mb=([0-9.]+)",
        txt,
    )
    out = {
        "logged_avg_time_raw": avg_times[-1] if avg_times else None,
        "sync_warnings": txt.count("not synced"),
        "skipped_markers": len(re.findall(r"lio_skipped|VioSkipped", txt)),
        "rev_summary": None,
        "frame_perf": None,
    }
    if summary_m:
        v = [int(x) for x in summary_m[-1]]
        out["rev_summary"] = {
            "pre_dyn_box": v[0],
            "zupt_fired": v[1],
            "zupt_cv_blocked": v[2],
            "rev_kfs": v[3],
            "rev_verified": v[4],
            "rev_active": v[5],
            "rev_disputed": v[6],
            "rev_archived": v[7],
        }
    if perf_m:
        p = perf_m[-1]
        out["frame_perf"] = {
            "calls": int(p[0]),
            "bootstrap": int(p[1]),
            "tracking": int(p[2]),
            "rejected": int(p[3]),
            "commit_fail": int(p[4]),
            "solve_mean_ms": float(p[5]),
            "solve_p95_ms": float(p[6]),
            "solve_max_ms": float(p[7]),
            "rss_hwm_mb": float(p[8]),
        }
    return out


def evaluate_arm_suite(
    *,
    dataset: str,
    run_root: Path,
    sensor_bag: Path,
    gt_tum: Path,
    calibration_json: Path | None = None,
    protocols: Iterable[str] = ("strict", "historical_fit"),
    arms: Iterable[tuple[str, str, str]] = DEFAULT_ARMS,
) -> dict:
    """对同一数据集下的基线与候选臂按指定协议统一完成四把尺子评测。"""
    scans, total_bag_scans = load_subsampled_bag_scans(sensor_bag)
    results: dict[str, dict] = {}
    for arm, stem, topic in arms:
        adir = run_root / arm
        tum_path = adir / f"{stem}.tum"
        if not tum_path.exists():
            results[arm] = {"status": "missing_tum"}
            continue
        proto_results = {}
        for proto in protocols:
            cal = calibration_json if (proto == "strict" and calibration_json is not None) else None
            proto_results[proto] = evaluate_tum_against_gt(
                tum_path,
                gt_tum,
                dataset=dataset,
                algo=arm,
                rpe_distances_m=(1.0, 10.0),
                trajectory_type="causal_online",
                scoring_protocol=proto,
                calibration_path=cal,
            )
        nees = score_position_nees(adir / "recorded_odom", topic, gt_tum)
        wall = score_heldout_wall_thickness(
            scans,
            tum_path,
            adir / "frontend.yaml",
            total_bag_scans=total_bag_scans,
        )
        telemetry = parse_frontend_telemetry(adir / "frontend.log")
        receipt_path = adir / "replay_receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            telemetry["odom_stats"] = receipt.get("odom_stats", {})
            telemetry["input_bag_stats"] = receipt.get("input_stats", {})
        primary_proto = "strict" if "strict" in proto_results else next(iter(proto_results))
        entry = {
            "primary_topic": topic,
            "bench": proto_results[primary_proto],
            "bench_by_protocol": proto_results,
            "nees": nees,
            "heldout_wall": wall,
            "telemetry": telemetry,
        }
        if stem == "post_vio_odometry" and (adir / "aft_mapped_to_init.tum").exists():
            cal = calibration_json if (primary_proto == "strict" and calibration_json is not None) else None
            entry["aft_mapped_bench"] = evaluate_tum_against_gt(
                adir / "aft_mapped_to_init.tum",
                gt_tum,
                dataset=dataset,
                algo=f"{arm}__aft",
                rpe_distances_m=(1.0, 10.0),
                trajectory_type="causal_online",
                scoring_protocol=primary_proto,
                calibration_path=cal,
            )
        results[arm] = entry
    return results
