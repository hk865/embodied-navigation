"""Wave 2A 阶段 1 三臂淘汰赛脚本：Arm 0 (OctoMap) vs Arm 1 (修复3D栅格) vs Arm 2 (四态球面深度图)。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

import eval_public_kitti00 as ek
import eval_local_isaac_walk as ei
import eval_surface_stress as es
from tournament_baselines import (
    FixedFreeSpaceBaselineEngine,
    FixedFreeSpaceConfig,
    OctoMapBaselineEngine,
    OctoMapConfig,
)

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    SurfaceLifecycleState,
    sensor_profile_preset,
)


def _make_engine(arm: str, scene: str, ms: MidtermSpatialMap, args: argparse.Namespace):
    """按场景传感器与淘汰赛臂构造对应引擎。"""
    if scene == "kitti00":
        max_r, vs, prof_name, sup_cell = 50.0, 0.35, "kitti64", 1.8
    else:
        max_r, vs, prof_name, sup_cell = 30.0, 0.25, "os1_32", 0.8
    if arm == "octomap":
        return OctoMapBaselineEngine(ms, OctoMapConfig(voxel_size=vs, max_range=max_r, support_cell_size=sup_cell))
    if arm == "fixed_grid":
        return FixedFreeSpaceBaselineEngine(ms, FixedFreeSpaceConfig(voxel_size=vs, max_range=max_r, support_cell_size=sup_cell))
    if arm == "spherical":
        prof = sensor_profile_preset(prof_name)
        cfg = SphericalOccupancyConfig(
            profile=prof,
            margin_base_m=args.margin_base,
            margin_range_coeff=args.margin_coeff,
            min_valid_neighbors=args.min_valid_neighbors,
            min_free_votes=args.min_free_votes,
            max_hit_votes=args.max_hit_votes,
            min_free_vote_ratio=args.min_free_ratio,
            min_dynamic_neighbors_5x5=args.min_dyn_5x5,
            neighbor_depth_spread_ratio=args.spread_ratio,
            retire_free_streak=args.retire_streak,
            retire_min_span_ns=int(round(args.retire_span_s * 1e9)),
        )
        return SphericalOccupancyEngine(ms, cfg)
    raise ValueError(f"未知 arm: {arm}")


def _eval_kitti00(args: argparse.Namespace, arm: str) -> dict[str, object]:
    """在 KITTI-00 全部帧上同口径运行单臂并汇总全套指标与语义分解。"""
    pcds = sorted((args.dataset_dir / "pcd").glob("*.pcd"))
    if args.max_frames is not None:
        pcds = pcds[: args.max_frames]
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    eng = _make_engine(arm, "kitti00", ms, args)
    cnt_in, cnt_all = [0, 0, 0, 0], [0, 0, 0, 0]
    cls_in = {k: [0, 0] for k in ek._REPORT_GROUPS}
    s_all_v, s_kept_v, d_all_v, d_res_v = set(), set(), set(), set()
    s_in_v, s_in_kept_v, d_in_v, d_in_res_v = set(), set(), set(), set()
    lat: list[float] = []
    for i, path in enumerate(pcds):
        T, pw, pl, sm = ek._load_kitti_pcd(path)
        pw, pl, sm = pw[:: args.point_stride], pl[:: args.point_stride], sm[:: args.point_stride]
        frame = RawRayFrame(i, i * 100_000_000, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32))
        t0 = time.perf_counter()
        res = eng.process_frame(frame)
        lat.append((time.perf_counter() - t0) * 1000.0)
        pred = res.dynamic_mask
        is_dyn, is_ign = np.isin(sm, ek._DYN_SEMS), np.isin(sm, ek._IGN_SEMS)
        is_sta = (~is_dyn) & (~is_ign)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= 50.0)
        for acc, m in ((cnt_in, in_r), (cnt_all, np.ones_like(in_r))):
            acc[0] += int(np.sum(pred & is_dyn & m))
            acc[1] += int(np.sum((~pred) & is_dyn & m))
            acc[2] += int(np.sum((~pred) & is_sta & m))
            acc[3] += int(np.sum(pred & is_sta & m))
        for k, ids in ek._REPORT_GROUPS.items():
            gm = np.isin(sm, ids) & in_r
            cls_in[k][0] += int(np.sum(pred & gm))
            cls_in[k][1] += int(np.sum(gm))
        vk = ek._pack_world_voxels(pw, 0.2)
        s_all_v.update(np.unique(vk[is_sta]).tolist())
        s_kept_v.update(np.unique(vk[is_sta & (~pred)]).tolist())
        d_all_v.update(np.unique(vk[is_dyn]).tolist())
        d_res_v.update(np.unique(vk[is_dyn & (~pred)]).tolist())
        s_in_v.update(np.unique(vk[is_sta & in_r]).tolist())
        s_in_kept_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_in_v.update(np.unique(vk[is_dyn & in_r]).tolist())
        d_in_res_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())
    return {
        "arm": arm, "mode": "kitti00", "frames": len(pcds), "stride": args.point_stride,
        "in_range": ek._binary_metrics(*cnt_in), "all_points": ek._binary_metrics(*cnt_all),
        "voxel_02m_in_range": ek._voxel_summary(s_in_v, s_in_kept_v, d_in_v, d_in_res_v),
        "voxel_02m_all_points": ek._voxel_summary(s_all_v, s_kept_v, d_all_v, d_res_v),
        "class_rates_in_range": {k: {"pred_dyn": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0} for k, v in cls_in.items()},
        "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
    }


def _eval_isaac(args: argparse.Namespace, arm: str) -> dict[str, object]:
    """在 livo-isaac-walk 四区全密度序列上运行单臂（person.i8 仅离线打分）。"""
    zones = ("corridor-walk", "lobby-walk", "room-walk", "stairs-walk")
    per_zone = []
    for z in zones:
        data_dir = args.dataset_dir / "input" / z
        traj = args.dataset_dir / "results" / z / "ref" / "post_vio_odometry.tum"
        t_ns, pos, slerp = ei._load_tum_trajectory(traj)
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        eng = _make_engine(arm, "isaac", ms, args)
        tp = fn = tn = fp = 0
        s_all_v, s_kept_v, d_all_v, d_res_v = set(), set(), set(), set()
        lat: list[float] = []
        frames_eval = 0
        for idx, (stamp_ns, raw_pts, raw_lbl) in enumerate(ei._iter_labeled_scans(data_dir, args.max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz = raw_pts["xyz"][:: args.point_stride]
            T = ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            frame = RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"][:: args.point_stride].astype(np.int64))
            t0 = time.perf_counter()
            res = eng.process_frame(frame)
            lat.append((time.perf_counter() - t0) * 1000.0)
            lbl = raw_lbl[:: args.point_stride]
            r = np.linalg.norm(xyz.astype(np.float64), axis=1)
            valid = ((lbl == 0) | (lbl == 1)) & np.isfinite(r) & (r > 0.0) & (r <= 30.0)
            is_d, is_s, pred = lbl == 1, lbl == 0, res.dynamic_mask
            tp += int(np.sum(pred & is_d & valid))
            fn += int(np.sum((~pred) & is_d & valid))
            tn += int(np.sum((~pred) & is_s & valid))
            fp += int(np.sum(pred & is_s & valid))
            pw = xyz[valid].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            vk = ek._pack_world_voxels(pw, 0.2)
            md, ms_m, pr = is_d[valid], is_s[valid], pred[valid]
            s_all_v.update(np.unique(vk[ms_m]).tolist())
            s_kept_v.update(np.unique(vk[ms_m & (~pr)]).tolist())
            d_all_v.update(np.unique(vk[md]).tolist())
            d_res_v.update(np.unique(vk[md & (~pr)]).tolist())
            frames_eval += 1
        m = ek._binary_metrics(tp, fn, tn, fp)
        vm = ek._voxel_summary(s_all_v, s_kept_v, d_all_v, d_res_v)
        per_zone.append({"zone": z, "frames": frames_eval, **m, "voxel_02m": vm, "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2)})
    return {
        "arm": arm, "mode": "isaac", "zones": per_zone,
        "mean_SA": round(float(np.mean([z["SA"] for z in per_zone])), 4),
        "mean_DA": round(float(np.mean([z["DA"] for z in per_zone])), 4),
        "mean_AA": round(float(np.mean([z["AA"] for z in per_zone])), 4),
        "mean_dyn_precision": round(float(np.mean([z["dyn_precision"] for z in per_zone])), 4),
        "mean_vox_static_ret": round(float(np.mean([z["voxel_02m"]["static_retention"] for z in per_zone])), 4),
        "mean_ms": round(float(np.mean([z["avg_ms"] for z in per_zone])), 2),
    }


def _eval_stress(args: argparse.Namespace, arm: str) -> dict[str, object]:
    """在真实在线 PCA 面元（3,908 / 5,000 面）上评测耗时与静态误清退/拆分率。"""
    total_need = args.build_frames + args.eval_frames
    if args.stress_source == "lobby":
        frames = es._load_lobby_frames(args.dataset_dir, args.traj_file, total_need)
        scene, pca_vs, max_rad = "isaac", args.pca_voxel_size or 0.4, 0.6
    else:
        frames = es._load_kitti_frames(args.dataset_dir, total_need)
        scene, pca_vs, max_rad = "kitti00", args.pca_voxel_size or 1.0, 0.9
    b_fr, e_fr = frames[: args.build_frames], frames[args.build_frames : total_need]
    surfs, gt_sta = es._build_pca_surfaces(
        b_fr, pca_voxel_size=pca_vs, build_stride=2, min_pts=15, max_thickness=0.05,
        max_planarity_ratio=0.08, target_surfaces=args.target_surfaces, frozen_ratio=0.5, max_radius=max_rad,
    )
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    for s in surfs:
        ms.upsert_surface(s)
    eng = _make_engine(arm, scene, ms, args)
    proc_ms, surf_ms, ev_f1, split_tot = [], [], 0, 0
    if arm == "spherical":
        orig_bw = eng._backward_surface_check
        def _timed_bw(*bw_args, **bw_kwargs):
            tb = time.perf_counter(); out = orig_bw(*bw_args, **bw_kwargs)
            surf_ms.append((time.perf_counter() - tb) * 1000.0); return out
        eng._backward_surface_check = _timed_bw
    for idx, (stamp_ns, T, pl, _) in enumerate(e_fr):
        pl_s = pl[:: args.point_stride]
        frame = RawRayFrame(args.build_frames + idx, stamp_ns, "s0", T, np.eye(4), pl_s, np.zeros(3, dtype=np.float32))
        t0 = time.perf_counter()
        res = eng.process_frame(frame)
        proc_ms.append((time.perf_counter() - t0) * 1000.0)
        if idx == 0:
            ev_f1 = len([sid for sid in res.evicted_surface_ids if gt_sta.get(sid, False)])
        split_tot += len(res.split_surface_ids)
    sta_ids = [s.surface_id for s in surfs if gt_sta[s.surface_id]]
    disp = [sid for sid in sta_ids if eng.get_surface_state(sid) is SurfaceLifecycleState.DISPUTED]
    ev = [sid for sid in sta_ids if eng.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
    frz_sta = [s.surface_id for s in surfs if gt_sta[s.surface_id] and s.frozen]
    frz_ev = [sid for sid in frz_sta if eng.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
    return {
        "arm": arm, "mode": f"stress_{args.stress_source}", "surfaces": len(surfs), "static_surfaces": len(sta_ids),
        "eval_frames": len(e_fr), "stride": args.point_stride, "evicted_first_frame": ev_f1,
        "disputed_static": len(disp), "disputed_rate": round(len(disp) / max(1, len(sta_ids)), 4),
        "evicted_static": len(ev), "evicted_rate": round(len(ev) / max(1, len(sta_ids)), 4),
        "frozen_evicted": len(frz_ev), "split_total": split_tot,
        "proc_ms_avg": round(float(np.mean(proc_ms)), 2),
        "backward_ms_avg": round(float(np.mean(surf_ms)), 2) if surf_ms else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 2A 阶段 1 三臂淘汰赛")
    for fl, kw in [
        ("--mode", {"choices": ("kitti00", "isaac", "stress"), "required": True}),
        ("--dataset-dir", {"type": Path, "required": True}), ("--traj-file", {"type": Path, "default": None}),
        ("--stress-source", {"choices": ("lobby", "kitti00"), "default": "lobby"}),
        ("--arms", {"nargs": "+", "default": ["octomap", "fixed_grid", "spherical"], "choices": ("octomap", "fixed_grid", "spherical")}),
        ("--point-stride", {"type": int, "default": 1}), ("--max-frames", {"type": int, "default": None}),
        ("--build-frames", {"type": int, "default": 40}), ("--eval-frames", {"type": int, "default": 20}),
        ("--target-surfaces", {"type": int, "default": 5000}), ("--pca-voxel-size", {"type": float, "default": None}),
        ("--margin-base", {"type": float, "default": 0.25}), ("--margin-coeff", {"type": float, "default": 0.015}),
        ("--min-valid-neighbors", {"type": int, "default": 2}), ("--min-free-votes", {"type": int, "default": None}),
        ("--max-hit-votes", {"type": int, "default": 10}), ("--min-free-ratio", {"type": float, "default": 0.55}),
        ("--min-dyn-5x5", {"type": int, "default": 4}), ("--spread-ratio", {"type": float, "default": 0.0}),
        ("--retire-streak", {"type": int, "default": 4}), ("--retire-span-s", {"type": float, "default": 0.3}),
        ("--json-out", {"type": Path, "default": None}),
    ]:
        p.add_argument(fl, **kw)
    args = p.parse_args()
    fn = {"kitti00": _eval_kitti00, "isaac": _eval_isaac, "stress": _eval_stress}[args.mode]
    out = {"mode": args.mode, "results": [fn(args, a) for a in args.arms]}
    txt = json.dumps(out, ensure_ascii=False, indent=2)
    print(txt)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
