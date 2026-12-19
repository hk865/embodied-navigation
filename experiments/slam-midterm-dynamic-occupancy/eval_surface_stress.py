"""在线体素 PCA 建面 + trace_ordered_rays 真实面元压力与静态误清退评测脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig, MidtermDynamicOccupancyEngine, MidtermSpatialMap,
    RawRayFrame, SurfaceElement, SurfaceLifecycleState,
)
import embodied_navigation.localization_mapping.midterm_map.dynamic_occupancy as dyn_mod

_LOBBY_DTYPE = np.dtype([("xyz", "<f4", 3), ("ns", "<u4"), ("ch", "<u2")])
_LOBBY_HDR = struct.Struct("<qI")
_KITTI_DYN_SEMS = (252, 253, 254, 255)
_KITTI_IGN_SEMS = (0, 1)


def _load_lobby_frames(data_dir: Path, traj_file: Path, limit: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """读取 lobby-walk 前 limit 个轨迹覆盖帧: (stamp_ns, T_world_lidar, pts_lidar, is_static_gt)。"""
    traj = np.loadtxt(traj_file, dtype=np.float64)
    traj = traj[np.argsort(traj[:, 0])]
    t_ns = np.round(traj[:, 0] * 1e9).astype(np.int64)
    pos = traj[:, 1:4]
    slerp = Slerp(t_ns.astype(np.float64), Rotation.from_quat(traj[:, 4:8]))
    t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
    out = []
    with (data_dir / "cloud.bin").open("rb") as cf, (data_dir / "person.i8").open("rb") as lf:
        while hdr := cf.read(_LOBBY_HDR.size):
            stamp_ns, n_pts = _LOBBY_HDR.unpack(hdr)
            pts = np.fromfile(cf, dtype=_LOBBY_DTYPE, count=n_pts)
            lbl = np.fromfile(lf, dtype="i1", count=n_pts)
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = slerp(float(stamp_ns)).as_matrix()
            T[:3, 3] = [float(np.interp(float(stamp_ns), t_ns.astype(np.float64), pos[:, ax])) for ax in range(3)]
            out.append((int(stamp_ns), T, pts["xyz"].astype(np.float32), lbl == 0))
            if len(out) >= limit:
                break
    return out


def _load_kitti_frames(data_dir: Path, limit: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """读取 KITTI-00 前 limit 帧: (stamp_ns, T_world_lidar, pts_lidar, is_static_gt)。"""
    pcds = sorted((data_dir / "pcd").glob("*.pcd"))[:limit]
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
    out: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, path in enumerate(pcds):
        hdr: dict[str, list[str]] = {}
        with path.open("rb") as f:
            while True:
                parts = f.readline().decode("ascii").strip().split()
                if parts:
                    hdr[parts[0]] = parts[1:]
                    if parts[0] == "DATA":
                        break
            arr = np.fromfile(f, dtype=dt, count=int(hdr["POINTS"][0]))
        vp = [float(x) for x in hdr["VIEWPOINT"]]
        t = np.asarray(vp[:3], dtype=np.float64)
        qw, qx, qy, qz = vp[3:7]
        rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3], T[:3, 3] = rot, t
        pts_w = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
        pts_l = ((pts_w - t) @ rot).astype(np.float32)
        sem = arr["intensity"].astype(np.int64) & 0xFFFF
        out.append((i * 100_000_000, T, pts_l, (~np.isin(sem, _KITTI_DYN_SEMS)) & (~np.isin(sem, _KITTI_IGN_SEMS))))
    return out


def _build_pca_surfaces(
    frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], *,
    pca_voxel_size: float, build_stride: int, min_pts: int, max_thickness: float,
    max_planarity_ratio: float, target_surfaces: int, frozen_ratio: float, max_radius: float,
) -> tuple[list[SurfaceElement], dict[int, bool]]:
    """从前 N 帧盲做体素 PCA 建面；返回 (面元列表, 离线静态真值字典)。"""
    all_w, all_s, all_fid = [], [], []
    for fid, (_, T, pts_l, is_sta) in enumerate(frames):
        pl = pts_l[::build_stride].astype(np.float64)
        pw = pl @ T[:3, :3].T + T[:3, 3]
        fin = np.isfinite(pw).all(axis=1)
        all_w.append(pw[fin])
        all_s.append(is_sta[::build_stride][fin])
        all_fid.append(np.full(int(np.sum(fin)), fid, dtype=np.int32))
    pts = np.vstack(all_w)
    sta = np.concatenate(all_s)
    fids = np.concatenate(all_fid)

    c = np.floor(pts / pca_voxel_size).astype(np.int64) + (1 << 20)
    keys = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
    order = np.argsort(keys, kind="mergesort")
    bounds = np.flatnonzero(np.diff(keys[order])) + 1
    starts, ends = np.concatenate(([0], bounds)), np.concatenate((bounds, [order.size]))
    cands, first_ts, last_ts = [], frames[0][0], frames[-1][0]
    for s, e in zip(starts, ends):
        cnt = int(e - s)
        if cnt < min_pts:
            continue
        idx = order[s:e]
        vp = pts[idx]
        center = vp.mean(axis=0)
        rel = vp - center
        cov = (rel.T @ rel) / float(cnt)
        evals, evecs = np.linalg.eigh(cov)
        if evals[1] <= 1e-8 or np.sqrt(max(evals[0], 0.0)) > max_thickness:
            continue
        if (evals[0] / evals[1]) > max_planarity_ratio:
            continue
        normal = evecs[:, 0]
        dists = np.linalg.norm(rel - np.outer(rel @ normal, normal), axis=1)
        radius = float(np.clip(np.percentile(dists, 90), 0.15, max_radius))
        src_fids = tuple(int(x) for x in np.unique(fids[idx])[:16])
        gt_static_pure = bool(np.mean(sta[idx]) >= 0.95)
        cands.append((cnt, center, normal, radius, cov, src_fids, gt_static_pure))

    cands.sort(key=lambda item: -item[0])
    chosen = cands[:target_surfaces]
    surfaces: list[SurfaceElement] = []
    gt_static_map: dict[int, bool] = {}
    for i, (cnt, center, normal, radius, cov, src_fids, is_pure_sta) in enumerate(chosen, start=1):
        frozen = (frozen_ratio > 0.0) and ((i % 100) < int(round(frozen_ratio * 100)))
        surfaces.append(SurfaceElement(
            surface_id=i, submap_id="s0", center=center, normal=normal,
            radius=radius, covariance=cov, point_count=cnt, frozen=frozen,
            first_hit_ns=first_ts, last_hit_ns=last_ts,
            hit_count=max(3, len(src_fids)), source_frames=src_fids, active=True,
        ))
        gt_static_map[i] = is_pure_sta
    return surfaces, gt_static_map


def _run_stress(args: argparse.Namespace) -> dict[str, object]:
    """执行建面、挂图、分帧 trace_ordered_rays 计时与静态误清退/误拆分统计。"""
    total_need = args.build_frames + args.eval_frames
    if args.source == "lobby":
        frames = _load_lobby_frames(args.data_dir, args.traj_file, total_need)
        max_range, free_vs, pca_vs, max_rad = 30.0, 0.25, args.pca_voxel_size or 0.5, 0.6
    else:
        frames = _load_kitti_frames(args.data_dir, total_need)
        max_range, free_vs, pca_vs, max_rad = 50.0, 0.35, args.pca_voxel_size or 1.0, 0.9
    build_frames, eval_frames = frames[:args.build_frames], frames[args.build_frames:total_need]
    surfaces, gt_sta = _build_pca_surfaces(
        build_frames, pca_voxel_size=pca_vs, build_stride=args.build_stride, min_pts=args.min_pts,
        max_thickness=args.max_thickness, max_planarity_ratio=args.max_planarity_ratio,
        target_surfaces=args.target_surfaces, frozen_ratio=args.frozen_ratio, max_radius=max_rad,
    )
    ms = MidtermSpatialMap(voxel_size=args.map_voxel_size)
    ms.register_submap("s0")
    for surf in surfaces:
        ms.upsert_surface(surf)
    engine = MidtermDynamicOccupancyEngine(ms, DynamicOccupancyConfig(max_range=max_range, free_voxel_size=free_vs))

    orig_trace, trace_ms_buf = dyn_mod.trace_ordered_rays, []
    def _timed_trace(*t_args, **t_kwargs):
        t0 = time.perf_counter(); r = orig_trace(*t_args, **t_kwargs)
        trace_ms_buf.append((time.perf_counter() - t0) * 1000.0); return r
    dyn_mod.trace_ordered_rays = _timed_trace
    proc_ms, evicted_f1, split_total, rays_per_frame = [], 0, 0, []
    try:
        for idx, (stamp_ns, T, pts_l, _) in enumerate(eval_frames):
            pl = pts_l[::args.eval_stride]
            rays_per_frame.append(int(pl.shape[0]))
            frame = RawRayFrame(
                frame_id=args.build_frames + idx, stamp_ns=stamp_ns, submap_id="s0",
                T_odom_body=T, T_body_lidar=np.eye(4, dtype=np.float64),
                points_lidar=pl, ray_origins_lidar=np.zeros(3, dtype=np.float32),
            )
            t0 = time.perf_counter()
            res = engine.process_frame(frame)
            proc_ms.append((time.perf_counter() - t0) * 1000.0)
            if idx == 0:
                evicted_f1 = len([sid for sid in res.evicted_surface_ids if sid in gt_sta])
            split_total += len(res.split_surface_ids)
    finally:
        dyn_mod.trace_ordered_rays = orig_trace

    sta_ids = [s.surface_id for s in surfaces if gt_sta[s.surface_id]]
    touched = [sid for sid in sta_ids if engine.get_surface_state(sid) is not None]
    disputed = [sid for sid in sta_ids if engine.get_surface_state(sid) is SurfaceLifecycleState.DISPUTED]
    evicted = [sid for sid in sta_ids if engine.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
    frz_sta = [s.surface_id for s in surfaces if gt_sta[s.surface_id] and s.frozen]
    frz_ev = [sid for sid in frz_sta if engine.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
    split_sta_frz = [sid for sid in frz_ev if (ms.get_surface(sid) is not None and ms.get_surface(sid).free_count >= 3)]
    overhang = sum(1 for s in surfaces if s.radius > 0.5 * args.map_voxel_size)
    avg_t = float(np.mean(trace_ms_buf)) if trace_ms_buf else 0.0
    avg_p = float(np.mean(proc_ms)) if proc_ms else 0.0
    mean_rays = float(np.mean(rays_per_frame)) if rays_per_frame else 0.0
    return {
        "source": args.source, "build_frames": len(build_frames), "eval_frames": len(eval_frames),
        "eval_stride": args.eval_stride, "mean_rays_eval": round(mean_rays, 1),
        "surfaces_mounted": len(surfaces), "static_gt_surfaces": len(sta_ids),
        "frozen_static_surfaces": len(frz_sta), "overhang_radius_gt_half_voxel": overhang,
        "touched_static": len(touched), "disputed_static": len(disputed),
        "evicted_static": len(evicted), "evicted_frozen_static": len(frz_ev),
        "evicted_on_first_eval_frame": evicted_f1, "split_events_total": split_total,
        "disputed_rate_all": round(len(disputed) / len(sta_ids), 4) if sta_ids else 0.0,
        "evicted_rate_all": round(len(evicted) / len(sta_ids), 4) if sta_ids else 0.0,
        "disputed_rate_touched": round(len(disputed) / len(touched), 4) if touched else 0.0,
        "evicted_rate_touched": round(len(evicted) / len(touched), 4) if touched else 0.0,
        "frozen_evicted_rate_all": round(len(frz_ev) / len(frz_sta), 4) if frz_sta else 0.0,
        "split_like_frozen_evicted": len(split_sta_frz),
        "trace_ms_avg": round(avg_t, 2), "trace_ms_p95": round(float(np.percentile(trace_ms_buf, 95)), 2) if trace_ms_buf else 0.0,
        "trace_x100ms": round(avg_t / 100.0, 2), "proc_ms_avg": round(avg_p, 2),
        "proc_x100ms": round(avg_p / 100.0, 2), "est_full_density_trace_ms": round(avg_t * args.eval_stride, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="在线建面与 trace_ordered_rays 真实压力评测")
    for flag, kw in [
        ("--source", {"choices": ("lobby", "kitti00"), "required": True}),
        ("--data-dir", {"type": Path, "required": True}), ("--traj-file", {"type": Path, "default": None}),
        ("--build-frames", {"type": int, "default": 40}), ("--eval-frames", {"type": int, "default": 5}),
        ("--build-stride", {"type": int, "default": 2}), ("--eval-stride", {"type": int, "default": 16}),
        ("--target-surfaces", {"type": int, "default": 2000}), ("--pca-voxel-size", {"type": float, "default": None}),
        ("--map-voxel-size", {"type": float, "default": 0.5}), ("--min-pts", {"type": int, "default": 15}),
        ("--max-thickness", {"type": float, "default": 0.05}), ("--max-planarity-ratio", {"type": float, "default": 0.08}),
        ("--frozen-ratio", {"type": float, "default": 0.5}), ("--json-out", {"type": Path, "default": None}),
    ]:
        p.add_argument(flag, **kw)
    args = p.parse_args()
    if args.source == "lobby" and args.traj_file is None:
        raise ValueError("--source lobby 必须提供 --traj-file")
    res = _run_stress(args)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
