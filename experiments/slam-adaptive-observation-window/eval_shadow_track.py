"""Wave 2A Step 2：早期旁路 Track（Shadow Mode）离线单变量对照评测（2a vs 2b）。"""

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
    extract_shadow_candidates,
)


def _add_aa_geo(m: dict[str, float | int]) -> dict[str, float | int]:
    out = dict(m)
    out["AA_geo"] = round(float(np.sqrt(max(0.0, float(m["SA"]) * float(m["DA"])))), 4)
    return out


def _run_pcd_shadow(spec: tuple[str, str, str, str, str, float, int | None, int, str]) -> dict[str, object]:
    mode, ds_name, ds_str, prof_name, label_mode, dt_s, max_frames, max_kf, policy = spec
    ds_dir, prof = Path(ds_str), sensor_profile_preset(prof_name)
    pcds = eu._list_pcds(ds_dir)[:max_frames] if max_frames else eu._list_pcds(ds_dir)
    dyn_tree = eu._build_gt_dyn_tree(ds_dir) if label_mode == "gt-cloud" else None
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    cfg = SphericalOccupancyConfig(
        profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True,
        record_diagnostics=True, max_keyframes=max_kf, kf_retention_policy=policy,
    )
    eng = SphericalOccupancyEngine(ms, cfg)
    sh_trk = ShadowMidtermTracker(ShadowTrackConfig())
    dt_ns = int(round(dt_s * 1e9))
    cnt_base, cnt_union, cnt_cand = [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]
    cnt_full_u = [0, 0, 0, 0]
    cls_b, cls_u = {}, {}
    lat_eng, lat_sh = [], []
    peak_act = peak_dorm = conf_ids_len = 0
    seen_conf: set[int] = set()
    lf = ""
    t0_all = time.perf_counter()
    for i, path in enumerate(pcds):
        hdr, T, arr = eu._read_pcd(path)
        lf = lf or eu._detect_label_field(hdr, "")
        pw, pl, lbl = eu._extract_pts_and_label(arr, T, lf)
        t0 = time.perf_counter()
        res = eng.process_frame(RawRayFrame(i, i * dt_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)))
        t1 = time.perf_counter()
        pts_s = pl.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
        diag = eng.last_forward_diag
        assert diag is not None
        cands = extract_shadow_candidates(pts_s, diag, mode=mode)
        sh_out = sh_trk.update(cands, i * dt_ns, pl.shape[0], sensor_origin=T[:3, 3])
        t2 = time.perf_counter()
        lat_eng.append((t1 - t0) * 1000.0)
        lat_sh.append((t2 - t1) * 1000.0)
        peak_act = max(peak_act, len(sh_out.active_snapshots))
        peak_dorm = max(peak_dorm, sh_out.dormant_count)
        for sn in sh_out.active_snapshots:
            if sn.lifecycle == ShadowTrackLifecycle.MOVING:
                seen_conf.add(sn.track_id)

        is_dyn, is_sta = eu._decode_masks(lbl, label_mode, pw, dyn_tree)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        fin = np.isfinite(r_l) & (r_l > 0.0)
        in_r = fin & (r_l <= float(eng.config.profile.max_range))
        pred_b = res.dynamic_mask
        pred_u = pred_b | sh_out.confirmed_delete_mask
        pred_c = pred_b | sh_out.candidate_mask
        for c, pm, rm in ((cnt_base, pred_b, in_r), (cnt_union, pred_u, in_r), (cnt_cand, pred_c, in_r), (cnt_full_u, pred_u, fin)):
            c[0] += int(np.sum(pm & is_dyn & rm))
            c[1] += int(np.sum((~pm) & is_dyn & rm))
            c[2] += int(np.sum((~pm) & is_sta & rm))
            c[3] += int(np.sum(pm & is_sta & rm))
        if label_mode != "gt-cloud":
            for code in (252, 253, 254, 255, 257):
                m = (lbl == code) & in_r
                if np.any(m):
                    pb = cls_b.setdefault(code, [0, 0])
                    pu = cls_u.setdefault(code, [0, 0])
                    pb[0] += int(np.sum(pred_b & m))
                    pb[1] += int(np.sum(m))
                    pu[0] += int(np.sum(pred_u & m))
                    pu[1] += int(np.sum(m))
    conf_ids_len = len(seen_conf)
    return {
        "mode": mode, "dataset": ds_name, "frames": len(pcds), "wall_s": round(time.perf_counter() - t0_all, 1),
        "base": _add_aa_geo(ek._binary_metrics(*cnt_base)),
        "shadow_union": _add_aa_geo(ek._binary_metrics(*cnt_union)),
        "shadow_cand_cov": _add_aa_geo(ek._binary_metrics(*cnt_cand)),
        "full_union": _add_aa_geo(ek._binary_metrics(*cnt_full_u)),
        "cls_base": {str(k): round(v[0] / v[1], 4) for k, v in sorted(cls_b.items())},
        "cls_union": {str(k): round(v[0] / v[1], 4) for k, v in sorted(cls_u.items())},
        "eng_avg_ms": round(float(np.mean(lat_eng)), 2),
        "shadow_avg_ms": round(float(np.mean(lat_sh)), 2),
        "shadow_p95_ms": round(float(np.percentile(lat_sh, 95)), 2),
        "peak_active": peak_act, "peak_dormant": peak_dorm, "confirmed_track_ids": conf_ids_len,
    }


def _run_isaac_shadow(spec: tuple[str, str, int | None, int, str]) -> dict[str, object]:
    mode, root_str, max_frames, max_kf, policy = spec
    root, prof = Path(root_str), sensor_profile_preset("os1_32")
    zones = []
    tot_fp_u = tot_tn_u = tot_conf = tot_born = tot_fr = 0
    for z in ("corridor-static", "lobby-static", "room-static", "stairs-static"):
        zdir = root / "input" / z
        t_ns, pos, slerp = ei._load_tum_trajectory(root / "results" / z / "ref" / "post_vio_odometry.tum")
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        cfg = SphericalOccupancyConfig(
            profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True,
            record_diagnostics=True, max_keyframes=max_kf, kf_retention_policy=policy,
        )
        eng = SphericalOccupancyEngine(ms, cfg)
        sh_trk = ShadowMidtermTracker(ShadowTrackConfig())
        seen_conf: set[int] = set()
        fp_b = fp_u = tn_u = n_fr = conf_fr = 0
        for idx, (stamp_ns, raw_pts, _) in enumerate(ei._iter_labeled_scans(zdir, max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz = raw_pts["xyz"]
            T = ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            res = eng.process_frame(RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64)))
            pts_s = xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3]
            cands = extract_shadow_candidates(pts_s, eng.last_forward_diag or {}, mode=mode)
            sh_out = sh_trk.update(cands, stamp_ns, xyz.shape[0], sensor_origin=T[:3, 3])
            for sn in sh_out.active_snapshots:
                if sn.lifecycle == ShadowTrackLifecycle.MOVING:
                    seen_conf.add(sn.track_id)
            if np.any(sh_out.confirmed_delete_mask):
                conf_fr += 1
            r_l = np.linalg.norm(xyz.astype(np.float64), axis=1)
            in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= eng.config.profile.max_range)
            pred_u = res.dynamic_mask | sh_out.confirmed_delete_mask
            fp_b += int(np.sum(res.dynamic_mask & in_r))
            fp_u += int(np.sum(pred_u & in_r))
            tn_u += int(np.sum((~pred_u) & in_r))
            n_fr += 1
        born = sh_trk._next_track_id - 1
        tot_fp_u += fp_u
        tot_tn_u += tn_u
        tot_conf += len(seen_conf)
        tot_born += born
        tot_fr += n_fr
        zones.append({"zone": z, "frames": n_fr, "fp_base": fp_b, "fp_union": fp_u, "born": born, "confirmed_ids": len(seen_conf), "conf_frames": conf_fr})
    return {"mode": mode, "dataset": "isaac-static", "frames": tot_fr, "total_fp_union": tot_fp_u, "SA_union": round(tot_tn_u / (tot_tn_u + tot_fp_u), 6) if (tot_tn_u + tot_fp_u) else 0.0, "total_born": tot_born, "total_confirmed_ids": tot_conf, "zones": zones}


def main() -> int:
    p = argparse.ArgumentParser(description="Wave 2A Step 2 早期旁路 Track 对照评测")
    p.add_argument("--kitti00", type=Path, required=True)
    p.add_argument("--kitti05", type=Path, required=True)
    p.add_argument("--av2", type=Path, required=True)
    p.add_argument("--semindoor", type=Path, required=True)
    p.add_argument("--isaac-static", type=Path, required=True)
    p.add_argument("--max-keyframes", type=int, default=10)
    p.add_argument("--policy", choices=("fifo", "multiscale"), default="fifo")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    datasets = [
        ("kitti00", str(args.kitti00), "kitti64", "semkitti259", 0.1),
        ("kitti05", str(args.kitti05), "kitti64", "semkitti259", 0.1),
        ("av2", str(args.av2), "os1_32", "gt-cloud", 0.1),
        ("semindoor", str(args.semindoor), "os1_32", "gt-cloud", 0.1),
    ]
    pcd_tasks = [(m, *ds, args.max_frames, args.max_keyframes, args.policy) for m in ("2a", "2b") for ds in datasets]
    isaac_tasks = [(m, str(args.isaac_static), args.max_frames, args.max_keyframes, args.policy) for m in ("2a", "2b")]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        pcd_res = list(ex.map(_run_pcd_shadow, pcd_tasks))
        isaac_res = list(ex.map(_run_isaac_shadow, isaac_tasks))
    out = {"max_keyframes": args.max_keyframes, "policy": args.policy, "pcd_results": pcd_res, "isaac_results": isaac_res}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in pcd_res:
        b, u, c = r["base"], r["shadow_union"], r["shadow_cand_cov"]
        print(f"[{r['dataset']}:{r['mode']}] base(SA={b['SA']},DA={b['DA']},FP={b['fp']}) union(SA={u['SA']},DA={u['DA']},AA={u['AA_geo']},IoU={u['dyn_iou']},FP={u['fp']}) candDA={c['DA']} sh={r['shadow_avg_ms']}ms conf={r['confirmed_track_ids']} cls_u={r['cls_union']}")
    for r in isaac_res:
        print(f"[isaac-static:{r['mode']}] fr={r['frames']} SA_u={r['SA_union']} fp_u={r['total_fp_union']} born={r['total_born']} conf={r['total_confirmed_ids']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
