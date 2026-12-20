"""Wave 2A Step 3：固定 C_multi10 底座下五臂单变量消融（Base / 2a / VoidGrid / Track续跟 / 联合）。"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import time

import numpy as np

_EXP_RECALL = Path(__file__).resolve().parents[1] / "slam-midterm-lidar-recall-refinement"
_EXP_PREV = Path(__file__).resolve().parents[1] / "slam-midterm-dynamic-occupancy"
for _p in (str(_EXP_RECALL), str(_EXP_PREV)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_local_isaac_walk as ei
import eval_public_kitti00 as ek
import eval_unseen_blind as eu

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    sensor_profile_preset,
)
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowMidtermTracker,
    ShadowTrackConfig,
    ShadowTrackLifecycle,
    extract_continuation_candidates,
    extract_shadow_candidates,
)
from embodied_navigation.localization_mapping.midterm_map.void_grid import (
    SparseVoidGrid,
    VoidGridConfig,
)

# 五臂开关：(use_void_grid, use_shadow_2a, use_continuation)
_ARMS = {
    "3_Base": (False, False, False),
    "3_2a": (False, True, False),
    "3_V": (True, False, False),
    "3_T": (False, True, True),
    "3_VT": (True, True, True),
}


def _add_aa_geo(m: dict[str, float | int]) -> dict[str, float | int]:
    out = dict(m)
    out["AA_geo"] = round(float(np.sqrt(max(0.0, float(m["SA"]) * float(m["DA"])))), 4)
    return out


def _run_pcd_arm(spec: tuple[str, str, str, str, str, float, int | None]) -> dict[str, object]:
    arm, ds_name, ds_str, prof_name, label_mode, dt_s, max_frames = spec
    use_vg, use_2a, use_cont = _ARMS[arm]
    ds_dir, prof = Path(ds_str), sensor_profile_preset(prof_name)
    pcds = eu._list_pcds(ds_dir)[:max_frames] if max_frames else eu._list_pcds(ds_dir)
    dyn_tree = eu._build_gt_dyn_tree(ds_dir) if label_mode == "gt-cloud" else None
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    cfg = SphericalOccupancyConfig(
        profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True,
        max_keyframes=10, kf_retention_policy="multiscale",
        record_diagnostics=(use_2a or use_cont),
    )
    eng = SphericalOccupancyEngine(ms, cfg)
    vg = SparseVoidGrid(VoidGridConfig()) if use_vg else None
    sh_trk = ShadowMidtermTracker(ShadowTrackConfig(enable_moving_continuation=use_cont)) if use_2a else None

    dt_ns = int(round(dt_s * 1e9))
    cnt_in, cnt_full, cls_cnt, lat, lf = [0, 0, 0, 0], [0, 0, 0, 0], {}, [], ""
    s_v, sk_v, d_v, dr_v = set(), set(), set(), set()
    seen_conf: set[int] = set()
    t0_all = time.perf_counter()
    for i, path in enumerate(pcds):
        hdr, T, arr = eu._read_pcd(path)
        lf = lf or eu._detect_label_field(hdr, "")
        pw, pl, lbl = eu._extract_pts_and_label(arr, T, lf)
        t0 = time.perf_counter()
        res = eng.process_frame(
            RawRayFrame(i, i * dt_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)),
            void_grid=vg,
        )
        pred = res.dynamic_mask
        if sh_trk is not None:
            pts_s = pl.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            diag = eng.last_forward_diag or {}
            cands = extract_shadow_candidates(pts_s, diag, mode="2a")
            if use_cont:
                m_preds = sh_trk.moving_predictions(i * dt_ns)
                if m_preds:
                    cands.extend(extract_continuation_candidates(pts_s, diag, m_preds, cands, cfg=sh_trk.config))
            sh_out = sh_trk.update(cands, i * dt_ns, pl.shape[0], sensor_origin=T[:3, 3])
            pred = pred | sh_out.confirmed_delete_mask
            for sn in sh_out.active_snapshots:
                if sn.lifecycle == ShadowTrackLifecycle.MOVING:
                    seen_conf.add(sn.track_id)
        lat.append((time.perf_counter() - t0) * 1000.0)

        is_dyn, is_sta = eu._decode_masks(lbl, label_mode, pw, dyn_tree)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        fin = np.isfinite(r_l) & (r_l > 0.0)
        in_r = fin & (r_l <= float(eng.config.profile.max_range))
        for c, m in ((cnt_in, in_r), (cnt_full, fin)):
            c[0] += int(np.sum(pred & is_dyn & m)); c[1] += int(np.sum((~pred) & is_dyn & m))
            c[2] += int(np.sum((~pred) & is_sta & m)); c[3] += int(np.sum(pred & is_sta & m))
        if label_mode != "gt-cloud":
            for code in (252, 253, 254, 255, 257):
                m = (lbl == code) & in_r
                if np.any(m):
                    pair = cls_cnt.setdefault(code, [0, 0])
                    pair[0] += int(np.sum(pred & m)); pair[1] += int(np.sum(m))
        vk = ek._pack_world_voxels(pw, 0.2)
        s_v.update(np.unique(vk[is_sta & in_r]).tolist()); sk_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_v.update(np.unique(vk[is_dyn & in_r]).tolist()); dr_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())

    return {
        "arm": arm, "dataset": ds_name, "frames": len(pcds),
        "wall_s": round(time.perf_counter() - t0_all, 1),
        "in_range": _add_aa_geo(ek._binary_metrics(*cnt_in)),
        "full_range": _add_aa_geo(ek._binary_metrics(*cnt_full)),
        "voxel_02m": ek._voxel_summary(s_v, sk_v, d_v, dr_v),
        "classes": {str(k): round(v[0] / v[1], 4) for k, v in sorted(cls_cnt.items()) if v[1] > 0},
        "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "peak_void_voxels": vg.peak_voxels if vg is not None else 0,
        "confirmed_tracks": len(seen_conf),
    }


def _run_isaac_arm(spec: tuple[str, str, int | None]) -> dict[str, object]:
    arm, root_str, max_frames = spec
    use_vg, use_2a, use_cont = _ARMS[arm]
    root, prof = Path(root_str), sensor_profile_preset("os1_32")
    tot_tn = tot_fp = tot_conf = peak_vox = 0
    zones = []
    for z in ("corridor-static", "lobby-static", "room-static", "stairs-static"):
        zdir = root / "input" / z
        t_ns, pos, slerp = ei._load_tum_trajectory(root / "results" / z / "ref" / "post_vio_odometry.tum")
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        cfg = SphericalOccupancyConfig(
            profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True,
            max_keyframes=10, kf_retention_policy="multiscale",
            record_diagnostics=(use_2a or use_cont),
        )
        eng = SphericalOccupancyEngine(ms, cfg)
        vg = SparseVoidGrid(VoidGridConfig()) if use_vg else None
        sh_trk = ShadowMidtermTracker(ShadowTrackConfig(enable_moving_continuation=use_cont)) if use_2a else None
        seen_conf: set[int] = set()
        tn = fp = n_fr = 0
        for idx, (stamp_ns, raw_pts, _) in enumerate(ei._iter_labeled_scans(zdir, max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz, T = raw_pts["xyz"], ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            res = eng.process_frame(
                RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64)),
                void_grid=vg,
            )
            pred = res.dynamic_mask
            if sh_trk is not None:
                pts_s = xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
                diag = eng.last_forward_diag or {}
                cands = extract_shadow_candidates(pts_s, diag, mode="2a")
                if use_cont:
                    m_preds = sh_trk.moving_predictions(stamp_ns)
                    if m_preds:
                        cands.extend(extract_continuation_candidates(pts_s, diag, m_preds, cands, cfg=sh_trk.config))
                sh_out = sh_trk.update(cands, stamp_ns, xyz.shape[0], sensor_origin=T[:3, 3])
                pred = pred | sh_out.confirmed_delete_mask
                for sn in sh_out.active_snapshots:
                    if sn.lifecycle == ShadowTrackLifecycle.MOVING:
                        seen_conf.add(sn.track_id)
            r_l = np.linalg.norm(xyz.astype(np.float64), axis=1)
            in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= eng.config.profile.max_range)
            fp += int(np.sum(pred & in_r)); tn += int(np.sum((~pred) & in_r)); n_fr += 1
        tot_tn += tn; tot_fp += fp; tot_conf += len(seen_conf)
        if vg is not None:
            peak_vox = max(peak_vox, vg.peak_voxels)
        zones.append({"zone": z, "frames": n_fr, "fp": fp, "SA": round(tn / (tn + fp), 6) if (tn + fp) else 0.0, "conf": len(seen_conf)})
    return {"arm": arm, "dataset": "isaac-static", "SA": round(tot_tn / (tot_tn + tot_fp), 6) if (tot_tn + tot_fp) else 0.0, "total_fp": tot_fp, "total_conf": tot_conf, "peak_void_voxels": peak_vox, "zones": zones}


def main() -> int:
    p = argparse.ArgumentParser(description="Wave 2A Step 3 五臂单变量消融")
    for flag in ("--kitti00", "--kitti05", "--av2", "--semindoor", "--isaac-static", "--out-json"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--arms", default="3_Base,3_2a,3_V,3_T,3_VT")
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    datasets = [
        ("kitti00", str(args.kitti00), "kitti64", "semkitti259", 0.1),
        ("kitti05", str(args.kitti05), "kitti64", "semkitti259", 0.1),
        ("av2", str(args.av2), "os1_32", "gt-cloud", 0.1),
        ("semindoor", str(args.semindoor), "os1_32", "gt-cloud", 0.1),
    ]
    pcd_tasks = [(arm, *ds, args.max_frames) for arm in arms for ds in datasets]
    isaac_tasks = [(arm, str(args.isaac_static), args.max_frames) for arm in arms]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        pcd_res = list(ex.map(_run_pcd_arm, pcd_tasks))
        isaac_res = list(ex.map(_run_isaac_arm, isaac_tasks))
    out = {"pcd_results": pcd_res, "isaac_results": isaac_res}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in pcd_res:
        ir, fr = r["in_range"], r["full_range"]
        print(f"[{r['dataset']}:{r['arm']}] SA={ir['SA']} DA={ir['DA']} AA={ir['AA_geo']} IoU={ir['dyn_iou']} FP={ir['fp']} (full={fr['DA']}) pureD={r['voxel_02m']['pure_dynamic_residual_rate']} {r['avg_ms']}ms vox={r['peak_void_voxels']} cls={r['classes']}")
    for r in isaac_res:
        print(f"[isaac-static:{r['arm']}] SA={r['SA']} fp={r['total_fp']} conf={r['total_conf']} vox={r['peak_void_voxels']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
