#!/usr/bin/env python3
"""真实退化与对照 ROS1 Livox bag 上的 Wave 2C DALIO 护栏离线评测脚本。

纯标准库流式读取未压缩 ROSBAG V2.0 的 Livox CustomMsg，结合 KDTree 局部平面拟合构造
6-DOF 点到面雅可比，在同一输入上对比 full / fixed_budget / dalio_guard 三种策略。
所有路径均通过 CLI 传入，源码不包含本机绝对路径。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from embodied_navigation.localization_mapping.midterm_map import (  # noqa: E402
    DegeneracyGuardConfig,
    FineStructureProtector,
    SurfaceElement,
    dalio_incremental_select,
    project_observable_subspace_update,
)


def _parse_fields(buf: bytes | memoryview) -> dict[str, bytes]:
    """解析包含长度前缀的 ROS1 记录头。"""
    pos, out, mv = 0, {}, memoryview(buf)
    while pos < len(mv):
        (fl,) = struct.unpack_from("<I", mv, pos)
        key, val = bytes(mv[pos + 4 : pos + 4 + fl]).split(b"=", 1)
        out[key.decode("ascii")] = val
        pos += 4 + fl
    return out


def iter_bag_messages(bag_path: Path, topics: set[str]):
    """按记录顺序返回指定话题和原始消息体，仅接收无压缩的 ROS1 包。"""
    conns: dict[int, str] = {}
    with bag_path.open("rb") as f:
        if f.read(13) != b"#ROSBAG V2.0\n":
            raise ValueError(f"非 ROSBAG V2.0 文件: {bag_path}")
        (hl,) = struct.unpack("<I", f.read(4))
        f.seek(hl, 1)
        (dl,) = struct.unpack("<I", f.read(4))
        f.seek(dl, 1)
        while True:
            raw_hl = f.read(4)
            if len(raw_hl) < 4:
                break
            rh = _parse_fields(f.read(struct.unpack("<I", raw_hl)[0]))
            (rdl,) = struct.unpack("<I", f.read(4))
            op = rh["op"][0]
            if op != 0x05:
                f.seek(rdl, 1)
                continue
            if rh.get("compression", b"none") != b"none":
                raise ValueError("仅支持未压缩 ROSBAG V2.0 chunk")
            chunk, pos = memoryview(f.read(rdl)), 0
            while pos + 4 <= len(chunk):
                (shl,) = struct.unpack_from("<I", chunk, pos)
                sub_h = _parse_fields(chunk[pos + 4 : pos + 4 + shl])
                pos += 4 + shl
                (sdl,) = struct.unpack_from("<I", chunk, pos)
                sub_d = chunk[pos + 4 : pos + 4 + sdl]
                pos += 4 + sdl
                sop = sub_h["op"][0]
                if sop in (0x07, 0x02):
                    cid = struct.unpack("<I", sub_h["conn"])[0]
                    if sop == 0x07:
                        name = sub_h["topic"].decode("utf-8")
                        if name in topics:
                            conns[cid] = name
                    elif cid in conns:
                        yield conns[cid], sub_d


def iter_livox_scans(
    bag_path: Path, topic: str, *, stride: int = 10, max_frames: int = 60,
    start_s: float = 0.0, end_s: float | None = None,
):
    """流式读取未压缩 ROSBAG V2.0 指定 Livox CustomMsg 话题点云。"""
    t0: float | None = None
    seen = yielded = 0
    if max_frames <= 0:
        return
    for _, sub_d in iter_bag_messages(bag_path, {topic}):
        if len(sub_d) < 36:
            continue
        _, sec, nsec, flen = struct.unpack_from("<IIII", sub_d, 0)
        ts = sec + nsec * 1e-9
        t0 = ts if t0 is None else t0
        rel_s = ts - t0
        if rel_s < start_s:
            continue
        if end_s is not None and rel_s > end_s:
            return
        seen += 1
        if (seen - 1) % stride != 0:
            continue
        off = 16 + flen
        _, pt_num = struct.unpack_from("<QI", sub_d, off)
        (vec_len,) = struct.unpack_from("<I", sub_d, off + 16)
        pts_off = off + 20
        if pt_num != vec_len or vec_len < 60 or pts_off + 19 * vec_len > len(sub_d):
            continue
        xyz = np.ndarray((vec_len, 3), dtype="<f4", buffer=sub_d, offset=pts_off + 4, strides=(19, 4))
        yield rel_s, np.array(xyz, dtype=np.float64, copy=True)
        yielded += 1
        if yielded >= max_frames:
            break


def extract_planar_jacobians(
    pts: np.ndarray, *, max_points: int = 1200, min_range: float = 0.5, max_range: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用 15 邻域 PCA 提取有效平面点与 6-DOF 点到面雅可比。"""
    dist = np.linalg.norm(pts, axis=1)
    pts = pts[np.isfinite(pts).all(axis=1) & (dist >= min_range) & (dist <= max_range)]
    if pts.shape[0] < 40:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 6))
    tree = cKDTree(pts)
    query = pts[np.linspace(0, pts.shape[0] - 1, max_points, dtype=int)] if pts.shape[0] > max_points else pts
    dists, nn_idx = tree.query(query, k=15)
    vp, vn = [], []
    for i in range(query.shape[0]):
        if dists[i, -1] > 0.45:
            continue
        nbrs = pts[nn_idx[i]]
        evals, evecs = np.linalg.eigh(np.cov((nbrs - nbrs.mean(axis=0)).T))
        if evals[1] > 1e-5 and evals[0] / evals[1] < 0.12:
            vp.append(query[i])
            vn.append(evecs[:, 0])
    if not vp:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 6))
    p_arr, n_arr = np.asarray(vp, dtype=np.float64), np.asarray(vn, dtype=np.float64)
    return p_arr, n_arr, np.hstack([np.cross(p_arr, n_arr), n_arr])


def evaluate_bag(
    label: str, bag_path: Path, topic: str, config: DegeneracyGuardConfig, *,
    variance: float, fixed_budget: int, stride: int, max_frames: int, start_s: float, end_s: float | None,
) -> dict[str, object]:
    """在单段真实 bag 上评估 full / fixed_budget / dalio_guard 三种策略。"""
    rng, protector = np.random.default_rng(42), FineStructureProtector(config)
    full_cfg = DegeneracyGuardConfig(**{**asdict(config), "lambda_early_stop": 1e18})
    n_frames = total_pts = total_pts_ok = total_pts_deg = 0
    full_deg = ok_frames = fix_det = fix_fp = dal_det = dal_fp = dal_starved = dal_early_ok = 0
    fix_pts = dal_pts_all = dal_pts_ok = dal_pts_deg = 0
    drift_raw, drift_proj, prot_ratios, min_eigs = [], [], [], []
    prev_deg = False

    for fid, (_, raw_pts) in enumerate(
        iter_livox_scans(bag_path, topic, stride=stride, max_frames=max_frames, start_s=start_s, end_s=end_s)
    ):
        pts, nrms, jac = extract_planar_jacobians(raw_pts)
        if jac.shape[0] < 30:
            continue
        perm = rng.permutation(jac.shape[0])
        pts, nrms, jac = pts[perm], nrms[perm], jac[perm]
        n_frames += 1
        total_pts += jac.shape[0]

        _, full_an = dalio_incremental_select(jac, None, variance, full_cfg, prev_degenerate=False)
        gt_deg = full_an.is_degenerate
        min_eigs.append(float(full_an.eigenvalues[0]))
        full_deg += int(gt_deg)
        ok_frames += int(not gt_deg)
        total_pts_deg += jac.shape[0] if gt_deg else 0
        total_pts_ok += 0 if gt_deg else jac.shape[0]

        _, fix_an = dalio_incremental_select(jac, None, variance, config, max_selected_count=fixed_budget)
        fix_pts += fix_an.selected_count
        fix_deg = float(fix_an.eigenvalues[0]) < config.lambda_degenerate
        fix_det += int(gt_deg and fix_deg)
        fix_fp += int((not gt_deg) and fix_deg)

        _, dal_an = dalio_incremental_select(jac, None, variance, config, prev_degenerate=prev_deg)
        prev_deg = dal_an.is_degenerate
        dal_pts_all += dal_an.selected_count
        dal_starved += int(dal_an.is_budget_starved)
        if gt_deg:
            dal_pts_deg += dal_an.selected_count
            if dal_an.is_degenerate:
                dal_det += 1
                u_w = dal_an.weak_basis_Uw[:, 0]
                g_dist = np.array([0.0, 0.0, 0.0, *(u_w[3:6] * -5.0)], dtype=np.float64)
                prior, h_pose = np.eye(6), (jac.T / variance) @ jac
                dx_r = -np.linalg.solve(prior + h_pose, g_dist)
                _, _, dx_p = project_observable_subspace_update(h_pose, g_dist, prior, dal_an)
                drift_raw.append(abs(float(np.dot(dx_r[3:6], u_w[3:6]))))
                drift_proj.append(abs(float(np.dot(dx_p[3:6], u_w[3:6]))))
                m_s = min(pts.shape[0], 300)
                surfs = [SurfaceElement(i + 1, "eval", pts[i], nrms[i], 0.2, np.eye(3) * 1e-4, 15, source_frames=(fid,)) for i in range(m_s)]
                protector.update_frame_health(fid, is_degenerate=True)
                prot_ratios.append(len(protector.protect_surfaces(surfs, dal_an).protected_surface_ids) / m_s)
        else:
            dal_pts_ok += dal_an.selected_count
            protector.update_frame_health(fid, is_degenerate=False)
            dal_early_ok += int(dal_an.early_stopped)
            dal_fp += int(dal_an.is_degenerate)

    mr, mp = (float(np.mean(drift_raw)) if drift_raw else 0.0), (float(np.mean(drift_proj)) if drift_proj else 0.0)
    return {
        "label": label, "topic": topic, "window_s": [start_s, end_s], "frames": n_frames,
        "avg_valid_pts": round(total_pts / max(1, n_frames), 1),
        "median_full_min_eig": round(float(np.median(min_eigs)), 2) if min_eigs else 0.0,
        "p10_full_min_eig": round(float(np.percentile(min_eigs, 10)), 2) if min_eigs else 0.0,
        "full_deg_frames": full_deg, "full_ok_frames": ok_frames,
        "fixed_pt_ratio": round(fix_pts / max(1, total_pts), 4),
        "fixed_recall": round(fix_det / full_deg, 4) if full_deg else None,
        "fixed_fp_rate": round(fix_fp / ok_frames, 4) if ok_frames else None,
        "dalio_pt_ratio_all": round(dal_pts_all / max(1, total_pts), 4),
        "dalio_pt_ratio_ok": round(dal_pts_ok / max(1, total_pts_ok), 4) if ok_frames else None,
        "dalio_pt_ratio_deg": round(dal_pts_deg / max(1, total_pts_deg), 4) if full_deg else None,
        "dalio_early_stop_ok": round(dal_early_ok / ok_frames, 4) if ok_frames else None,
        "dalio_recall": round(dal_det / full_deg, 4) if full_deg else None,
        "dalio_fp_rate": round(dal_fp / ok_frames, 4) if ok_frames else None,
        "dalio_starved_frames": dal_starved,
        "weak_drift_suppression": round(1.0 - mp / mr, 4) if mr > 1e-9 else None,
        "mean_protected_ratio": round(float(np.mean(prot_ratios)), 4) if prot_ratios else None,
    }


def main() -> None:
    """按命令行指定的时间窗和代理方差评估各序列。"""
    p = argparse.ArgumentParser(description="Wave 2C 真实退化 bag 评测")
    p.add_argument("--spec", action="append", required=True, help="label:bag_path:topic:start_s:end_s")
    p.add_argument("--variance", type=float, default=0.05)
    p.add_argument("--fixed-budget", type=int, default=128)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--lambda-deg", type=float, default=45.0)
    p.add_argument("--lambda-recover", type=float, default=65.0)
    p.add_argument("--lambda-early-stop", type=float, default=180.0)
    p.add_argument("--output-json", type=Path, default=None)
    args = p.parse_args()
    cfg = DegeneracyGuardConfig(lambda_degenerate=args.lambda_deg, lambda_recover=args.lambda_recover, lambda_early_stop=args.lambda_early_stop)
    results = []
    for item in args.spec:
        parts = item.split(":")
        label, bag_s, topic = parts[0], parts[1], parts[2]
        start_s = float(parts[3]) if len(parts) > 3 and parts[3] else 0.0
        end_s = float(parts[4]) if len(parts) > 4 and parts[4] else None
        results.append(evaluate_bag(label, Path(bag_s), topic, cfg, variance=args.variance, fixed_budget=args.fixed_budget, stride=args.stride, max_frames=args.max_frames, start_s=start_s, end_s=end_s))
    text = json.dumps({"config": asdict(cfg), "variance": args.variance, "fixed_budget": args.fixed_budget, "results": results}, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
