"""Wave 2A 纯 LiDAR 召回补强严格单变量增量消融脚本（L-0..L-3b，全密度 stride=1）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

_EXP_PREV = Path(__file__).resolve().parents[1] / "slam-midterm-dynamic-occupancy"
if str(_EXP_PREV) not in sys.path:
    sys.path.insert(0, str(_EXP_PREV))

import eval_local_isaac_walk as ei
import eval_public_kitti00 as ek
import eval_surface_stress as es

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    SurfaceLifecycleState,
    sensor_profile_preset,
)

# 预设单变量增量消融阶梯（也可通过 CLI 覆盖细调参数）。
_STAGES: dict[str, dict[str, object]] = {
    "L-0": {"enable_exact_pixel_hit": False, "enable_temporal_monotonicity": False, "enable_downward_support_recovery": False},
    "L-1a": {"enable_exact_pixel_hit": True, "enable_temporal_monotonicity": False, "enable_downward_support_recovery": False},
    "L-2": {"enable_exact_pixel_hit": True, "enable_temporal_monotonicity": True, "enable_downward_support_recovery": False},
    "L-3b-down": {"enable_exact_pixel_hit": True, "enable_temporal_monotonicity": True, "enable_downward_support_recovery": True},
}


def _make_engine(prof_name: str, ms: MidtermSpatialMap, args: argparse.Namespace) -> SphericalOccupancyEngine:
    kw: dict[str, object] = dict(_STAGES[args.stage])
    if args.override_json:
        kw.update(json.loads(args.override_json))
    cfg = SphericalOccupancyConfig(profile=sensor_profile_preset(prof_name), **kw)
    return SphericalOccupancyEngine(ms, cfg)


def _eval_kitti(args: argparse.Namespace) -> dict[str, object]:
    pcds = sorted((args.kitti_dir / "pcd").glob("*.pcd"))
    if args.max_frames is not None:
        pcds = pcds[: args.max_frames]
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    eng = _make_engine("kitti64", ms, args)
    cnt = [0, 0, 0, 0]
    cls_in = {k: [0, 0] for k in ek._REPORT_GROUPS}
    cyc_near, cyc_far = [0, 0], [0, 0]
    s_v, sk_v, d_v, dr_v = set(), set(), set(), set()
    lat: list[float] = []
    for i, path in enumerate(pcds):
        T, pw, pl, sm = ek._load_kitti_pcd(path)
        frame = RawRayFrame(i, i * 100_000_000, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32))
        t0 = time.perf_counter()
        res = eng.process_frame(frame)
        lat.append((time.perf_counter() - t0) * 1000.0)
        pred = res.dynamic_mask
        is_dyn, is_ign = np.isin(sm, ek._DYN_SEMS), np.isin(sm, ek._IGN_SEMS)
        is_sta = (~is_dyn) & (~is_ign)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= 50.0)
        cnt[0] += int(np.sum(pred & is_dyn & in_r))
        cnt[1] += int(np.sum((~pred) & is_dyn & in_r))
        cnt[2] += int(np.sum((~pred) & is_sta & in_r))
        cnt[3] += int(np.sum(pred & is_sta & in_r))
        for k, ids in ek._REPORT_GROUPS.items():
            gm = np.isin(sm, ids) & in_r
            cls_in[k][0] += int(np.sum(pred & gm))
            cls_in[k][1] += int(np.sum(gm))
        cm = np.isin(sm, [253, 255]) & in_r
        cyc_near[0] += int(np.sum(pred & cm & (r_l < 5.0)))
        cyc_near[1] += int(np.sum(cm & (r_l < 5.0)))
        cyc_far[0] += int(np.sum(pred & cm & (r_l >= 5.0)))
        cyc_far[1] += int(np.sum(cm & (r_l >= 5.0)))
        vk = ek._pack_world_voxels(pw, 0.2)
        s_v.update(np.unique(vk[is_sta & in_r]).tolist())
        sk_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_v.update(np.unique(vk[is_dyn & in_r]).tolist())
        dr_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())
    cls_out = {k: {"pred_dyn": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0} for k, v in cls_in.items()}
    cls_out["cyclist_near_lt5m"] = {"pred_dyn": cyc_near[0], "total": cyc_near[1], "rate": round(cyc_near[0] / cyc_near[1], 4) if cyc_near[1] else 0.0}
    cls_out["cyclist_far_ge5m"] = {"pred_dyn": cyc_far[0], "total": cyc_far[1], "rate": round(cyc_far[0] / cyc_far[1], 4) if cyc_far[1] else 0.0}
    return {
        "frames": len(pcds), "in_range": ek._binary_metrics(*cnt),
        "voxel_02m": ek._voxel_summary(s_v, sk_v, d_v, dr_v),
        "classes": cls_out,
        "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
    }


def _eval_isaac(args: argparse.Namespace) -> dict[str, object]:
    zones = ("corridor-walk", "lobby-walk", "room-walk", "stairs-walk")
    per_zone = []
    for z in zones:
        zdir = args.isaac_dir / "input" / z
        traj = args.isaac_dir / "results" / z / "ref" / "post_vio_odometry.tum"
        t_ns, pos, slerp = ei._load_tum_trajectory(traj)
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        eng = _make_engine("os1_32", ms, args)
        tp = fn = tn = fp = 0
        s_v, sk_v, d_v, dr_v = set(), set(), set(), set()
        lat: list[float] = []
        n_fr = 0
        for idx, (stamp_ns, raw_pts, raw_lbl) in enumerate(ei._iter_labeled_scans(zdir, args.max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz = raw_pts["xyz"]
            T = ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            frame = RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64))
            t0 = time.perf_counter()
            res = eng.process_frame(frame)
            lat.append((time.perf_counter() - t0) * 1000.0)
            r = np.linalg.norm(xyz.astype(np.float64), axis=1)
            valid = ((raw_lbl == 0) | (raw_lbl == 1)) & np.isfinite(r) & (r > 0.0) & (r <= 30.0)
            is_d, is_s, pred = raw_lbl == 1, raw_lbl == 0, res.dynamic_mask
            tp += int(np.sum(pred & is_d & valid))
            fn += int(np.sum((~pred) & is_d & valid))
            tn += int(np.sum((~pred) & is_s & valid))
            fp += int(np.sum(pred & is_s & valid))
            pw = xyz[valid].astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            vk = ek._pack_world_voxels(pw, 0.2)
            md, ms_m, pr = is_d[valid], is_s[valid], pred[valid]
            s_v.update(np.unique(vk[ms_m]).tolist())
            sk_v.update(np.unique(vk[ms_m & (~pr)]).tolist())
            d_v.update(np.unique(vk[md]).tolist())
            dr_v.update(np.unique(vk[md & (~pr)]).tolist())
            n_fr += 1
        m = ek._binary_metrics(tp, fn, tn, fp)
        vm = ek._voxel_summary(s_v, sk_v, d_v, dr_v)
        per_zone.append({"zone": z, "frames": n_fr, **m, "voxel_02m": vm, "avg_ms": round(float(np.mean(lat)), 2)})
    return {
        "zones": per_zone,
        "mean_SA": round(float(np.mean([z["SA"] for z in per_zone])), 4),
        "mean_DA": round(float(np.mean([z["DA"] for z in per_zone])), 4),
        "mean_AA": round(float(np.mean([z["AA"] for z in per_zone])), 4),
        "mean_dyn_precision": round(float(np.mean([z["dyn_precision"] for z in per_zone])), 4),
        "mean_vox_static_ret": round(float(np.mean([z["voxel_02m"]["static_retention"] for z in per_zone])), 4),
        "mean_ms": round(float(np.mean([z["avg_ms"] for z in per_zone])), 2),
    }


def _eval_stress(args: argparse.Namespace) -> dict[str, object]:
    out = {}
    configs = (
        ("lobby", "os1_32", 0.4, 0.6, 3155, 40, 20),
        ("kitti00", "kitti64", 0.7, 0.9, 5000, 25, 20),
    )
    for src, prof_name, pca_vs, max_rad, tgt, b_n, e_n in configs:
        if src == "lobby":
            traj = args.isaac_dir / "results" / "lobby-walk" / "ref" / "post_vio_odometry.tum"
            frames = es._load_lobby_frames(args.isaac_dir / "input" / "lobby-walk", traj, b_n + e_n)
            b_stride, min_p = 2, 15
        else:
            frames = es._load_kitti_frames(args.kitti_dir, b_n + e_n)
            b_stride, min_p = 1, 10
        surfs, gt_sta = es._build_pca_surfaces(
            frames[:b_n], pca_voxel_size=pca_vs, build_stride=b_stride, min_pts=min_p,
            max_thickness=0.05, max_planarity_ratio=0.08, target_surfaces=tgt, frozen_ratio=0.5, max_radius=max_rad,
        )
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        for s in surfs:
            ms.upsert_surface(s)
        eng = _make_engine(prof_name, ms, args)
        orig_bw = eng._backward_surface_check
        bw_ms: list[float] = []
        def _timed_bw(*a, **kw):
            t0 = time.perf_counter(); r = orig_bw(*a, **kw)
            bw_ms.append((time.perf_counter() - t0) * 1000.0); return r
        eng._backward_surface_check = _timed_bw
        ev_f1 = 0
        for idx, (stamp_ns, T, pl, _) in enumerate(frames[b_n : b_n + e_n]):
            res = eng.process_frame(RawRayFrame(b_n + idx, stamp_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)))
            if idx == 0:
                ev_f1 = len([sid for sid in res.evicted_surface_ids if gt_sta.get(sid, False)])
        sta_ids = [s.surface_id for s in surfs if gt_sta[s.surface_id]]
        disp = [sid for sid in sta_ids if eng.get_surface_state(sid) is SurfaceLifecycleState.DISPUTED]
        ev = [sid for sid in sta_ids if eng.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
        out[src] = {
            "surfaces": len(surfs), "static_surfaces": len(sta_ids), "eval_frames": e_n,
            "evicted_first_frame": ev_f1,
            "disputed_static": len(disp), "disputed_rate": round(len(disp) / max(1, len(sta_ids)), 4),
            "evicted_static": len(ev), "evicted_rate": round(len(ev) / max(1, len(sta_ids)), 4),
            "backward_ms_avg": round(float(np.mean(bw_ms)), 2) if bw_ms else 0.0,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 2A 纯 LiDAR 召回补强严格单变量增量消融")
    p.add_argument("--stage", required=True, choices=tuple(_STAGES.keys()))
    p.add_argument("--kitti-dir", type=Path, required=True)
    p.add_argument("--isaac-dir", type=Path, required=True)
    p.add_argument("--override-json", default="")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--skip-stress", action="store_true")
    p.add_argument("--skip-isaac", action="store_true")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()
    payload: dict[str, object] = {"stage": args.stage, "override": args.override_json, "kitti00": _eval_kitti(args)}
    if not args.skip_isaac:
        payload["isaac"] = _eval_isaac(args)
    if not args.skip_stress:
        payload["stress"] = _eval_stress(args)
    txt = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")
    k = payload["kitti00"]
    print(f"[{args.stage}] KITTI SA={k['in_range']['SA']} DA={k['in_range']['DA']} Prec={k['in_range']['dyn_precision']} F1={k['in_range']['dyn_f1']} FP={k['in_range']['fp']} voxS={k['voxel_02m']['static_retention']} pureD={k['voxel_02m']['pure_dynamic_residual_rate']} ms={k['avg_ms']}")
    print("  classes:", {c: f"{k['classes'][c]['pred_dyn']}/{k['classes'][c]['total']}({k['classes'][c]['rate']})" for c in ("static_car_10", "trunk_71", "vegetation_70", "building_50", "moving_car_252", "moving_person_254", "cyclist_near_lt5m", "cyclist_far_ge5m")})
    if "isaac" in payload:
        ia = payload["isaac"]
        print(f"  ISAAC meanSA={ia['mean_SA']} meanDA={ia['mean_DA']} meanPrec={ia['mean_dyn_precision']} meanVoxS={ia['mean_vox_static_ret']} ms={ia['mean_ms']}")
        for z in ia["zones"]:
            print(f"    {z['zone']}: SA={z['SA']} DA={z['DA']} Prec={z['dyn_precision']} voxS={z['voxel_02m']['static_retention']} pureD={z['voxel_02m']['pure_dynamic_residual_rate']}")
    if "stress" in payload:
        print("  STRESS:", payload["stress"])


if __name__ == "__main__":
    main()
