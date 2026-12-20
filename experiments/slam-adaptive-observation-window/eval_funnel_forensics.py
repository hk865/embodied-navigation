"""Wave 2A Step 0：逐级召回损失漏斗与纯静区假 Track 来源取证（纯观测零改决策）。"""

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
    DynamicTrackerConfig,
    MidtermDynamicTracker,
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    sensor_profile_preset,
)

_CLS_GROUPS = {
    "252_car": (252,), "253_255_cyc": (253, 255),
    "254_person": (254,), "257_bus": (257,), "258_other": (258,),
}
_BUCKETS = (
    "no_cluster", "no_seed_cluster", "seed_1_5",
    "seed_ge6_r_lt10", "seed_ge6_r_10_20", "seed_ge6_r_ge20", "oversized",
)
_STAGES = (
    "gt_dyn", "valid_nonground", "valid_nonsupport", "has_hist_obs",
    "weak_free_1", "weak_free_2", "survives_barrier", "barrier_killed",
    "passes_seed", "passes_dyn", "in_clusters_out", "cov_active_track", "cov_confirmed_track",
)


def _new_funnel() -> dict[str, int]:
    d = {k: 0 for k in _STAGES}
    d.update({f"blk_{b}": 0 for b in _BUCKETS})
    return d


def _accum_funnel(
    acc: dict[str, int], sel: np.ndarray, diag: dict[str, object],
    dyn_mask: np.ndarray, act_mask: np.ndarray, conf_mask: np.ndarray,
) -> None:
    if not np.any(sel):
        return
    cv, tg = diag["cur_valid"][sel], diag["true_ground"][sel]  # type: ignore[index]
    sup, vv = diag["support_mask"][sel], diag["valid_votes"][sel]  # type: ignore[index]
    fv, bar, seed = diag["free_votes"][sel], diag["barrier_mask"][sel], diag["seed_mask"][sel]  # type: ignore[index]
    vals = {
        "gt_dyn": int(sel.sum()), "valid_nonground": int(np.sum(cv & (~tg))),
        "valid_nonsupport": int(np.sum(cv & (~sup))), "has_hist_obs": int(np.sum(vv >= 1)),
        "weak_free_1": int(np.sum(fv >= 1)), "weak_free_2": int(np.sum(fv >= 2)),
        "survives_barrier": int(np.sum(cv & (~tg) & (~bar))), "barrier_killed": int(np.sum(bar)),
        "passes_seed": int(np.sum(seed)), "passes_dyn": int(np.sum(dyn_mask[sel])),
        "in_clusters_out": int(np.sum(act_mask[sel] | conf_mask[sel])),
        "cov_active_track": int(np.sum(act_mask[sel])), "cov_confirmed_track": int(np.sum(conf_mask[sel])),
    }
    for k, v in vals.items():
        acc[k] += v
    if "cluster_id" not in diag:
        acc["blk_no_cluster"] += int(sel.sum())
        return
    cid, n_s = diag["cluster_id"][sel], diag["cluster_n_seed"][sel]  # type: ignore[index]
    rat, ovr = diag["cluster_ratio"][sel], diag["cluster_oversized"][sel]  # type: ignore[index]
    in_c, ok = cid >= 0, (cid >= 0) & (~ovr)
    acc["blk_no_cluster"] += int(np.sum(~in_c))
    acc["blk_oversized"] += int(np.sum(in_c & ovr))
    acc["blk_no_seed_cluster"] += int(np.sum(ok & (n_s == 0)))
    acc["blk_seed_1_5"] += int(np.sum(ok & (n_s >= 1) & (n_s < 6)))
    acc["blk_seed_ge6_r_lt10"] += int(np.sum(ok & (n_s >= 6) & (rat < 0.10)))
    acc["blk_seed_ge6_r_10_20"] += int(np.sum(ok & (n_s >= 6) & (rat >= 0.10) & (rat < 0.20)))
    acc["blk_seed_ge6_r_ge20"] += int(np.sum(ok & (n_s >= 6) & (rat >= 0.20)))


def _cluster_track_masks(
    n_pts: int, clusters: tuple[object, ...], tracker: MidtermDynamicTracker, stamp_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """标记本帧已进入活跃 Track 与已确认 Track 的簇点掩码（纯观测）。"""
    act, conf = np.zeros(n_pts, dtype=bool), np.zeros(n_pts, dtype=bool)
    if not clusters:
        return act, conf
    recs = [r for r in tracker._tracks.values() if r.last_stamp_ns == stamp_ns]
    for cl in clusters:
        idx = cl.point_indices  # type: ignore[attr-defined]
        act[idx] = True
        center = cl.center  # type: ignore[attr-defined]
        if any(r.confirmed and float(np.linalg.norm(r.imm.position - center)) < 1.2 for r in recs):
            conf[idx] = True
    return act, conf


def _run_pcd_funnel(spec: tuple[str, str, str, str, float, int | None]) -> dict[str, object]:
    name, ds_str, prof_name, label_mode, dt_s, max_frames = spec
    ds_dir, prof = Path(ds_str), sensor_profile_preset(prof_name)
    pcds = eu._list_pcds(ds_dir)[:max_frames] if max_frames else eu._list_pcds(ds_dir)
    dyn_tree = eu._build_gt_dyn_tree(ds_dir) if label_mode == "gt-cloud" else None
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    cfg = SphericalOccupancyConfig(
        profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True, record_diagnostics=True,
    )
    eng = SphericalOccupancyEngine(ms, cfg)
    trk = MidtermDynamicTracker(DynamicTrackerConfig(enabled=True, read_only=True))
    dt_ns = int(round(dt_s * 1e9))
    funnels = {"in_range": _new_funnel(), "full_range": _new_funnel()}
    ranges = {"lt15": _new_funnel(), "15_30": _new_funnel(), "gt30": _new_funnel()}
    classes = {k: _new_funnel() for k in _CLS_GROUPS}
    cnt_in, cnt_full, lat, lf, t0_all = [0, 0, 0, 0], [0, 0, 0, 0], [], "", time.perf_counter()
    for i, path in enumerate(pcds):
        hdr, T, arr = eu._read_pcd(path)
        lf = lf or eu._detect_label_field(hdr, "")
        pw, pl, lbl = eu._extract_pts_and_label(arr, T, lf)
        t0 = time.perf_counter()
        res = eng.process_frame(
            RawRayFrame(i, i * dt_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)), tracker=trk,
        )
        lat.append((time.perf_counter() - t0) * 1000.0)
        diag = eng.last_forward_diag
        assert diag is not None
        is_dyn, is_sta = eu._decode_masks(lbl, label_mode, pw, dyn_tree)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        fin = np.isfinite(r_l) & (r_l > 0.0)
        in_r, pred = fin & (r_l <= float(eng.config.profile.max_range)), res.dynamic_mask
        for c, m in ((cnt_in, in_r), (cnt_full, fin)):
            c[0] += int(np.sum(pred & is_dyn & m)); c[1] += int(np.sum((~pred) & is_dyn & m))
            c[2] += int(np.sum((~pred) & is_sta & m)); c[3] += int(np.sum(pred & is_sta & m))
        act_m, conf_m = _cluster_track_masks(pl.shape[0], eng.last_dynamic_clusters, trk, i * dt_ns)
        _accum_funnel(funnels["in_range"], is_dyn & in_r, diag, pred, act_m, conf_m)
        _accum_funnel(funnels["full_range"], is_dyn & fin, diag, pred, act_m, conf_m)
        _accum_funnel(ranges["lt15"], is_dyn & fin & (r_l < 15.0), diag, pred, act_m, conf_m)
        _accum_funnel(ranges["15_30"], is_dyn & fin & (r_l >= 15.0) & (r_l < 30.0), diag, pred, act_m, conf_m)
        _accum_funnel(ranges["gt30"], is_dyn & fin & (r_l >= 30.0), diag, pred, act_m, conf_m)
        if label_mode != "gt-cloud":
            for gk, codes in _CLS_GROUPS.items():
                _accum_funnel(classes[gk], is_dyn & in_r & np.isin(lbl, codes), diag, pred, act_m, conf_m)
    pr = eng.config.profile
    return {
        "dataset": name, "frames": len(pcds), "wall_s": round(time.perf_counter() - t0_all, 1),
        "profile": [pr.az_bins, pr.el_bins, round(pr.el_min_deg, 2), round(pr.el_max_deg, 2), pr.max_range],
        "in_range": ek._binary_metrics(*cnt_in), "full_range": ek._binary_metrics(*cnt_full),
        "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "funnels": funnels, "by_range": ranges, "by_class_in_range": classes,
    }


def _run_isaac_static_tracks(root_str: str, max_frames: int | None) -> dict[str, object]:
    root, prof, zones = Path(root_str), sensor_profile_preset("os1_32"), []
    for z in ("corridor-static", "lobby-static", "room-static", "stairs-static"):
        zdir = root / "input" / z
        t_ns, pos, slerp = ei._load_tum_trajectory(root / "results" / z / "ref" / "post_vio_odometry.tum")
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        eng = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True))
        trk = MidtermDynamicTracker(DynamicTrackerConfig(enabled=True, read_only=True))
        seen_ge2, seen_conf, tn, fp, n_fr, conf_fr = set(), set(), 0, 0, 0, 0
        for idx, (stamp_ns, raw_pts, _) in enumerate(ei._iter_labeled_scans(zdir, max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz, T = raw_pts["xyz"], ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            res = eng.process_frame(
                RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64)), tracker=trk,
            )
            r_l = np.linalg.norm(xyz.astype(np.float64), axis=1)
            in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= eng.config.profile.max_range)
            fp += int(np.sum(res.dynamic_mask & in_r)); tn += int(np.sum((~res.dynamic_mask) & in_r))
            for r in trk._tracks.values():
                if r.hits >= 2:
                    seen_ge2.add(r.track_id)
                if r.confirmed:
                    seen_conf.add(r.track_id)
            conf_fr += int(bool(res.track_snapshots)); n_fr += 1
        zones.append({
            "zone": z, "frames": n_fr, "fp": fp, "SA": round(tn / (tn + fp), 6) if (tn + fp) else 0.0,
            "born_tracks": trk._next_track_id - 1, "ge2_hits_tracks": len(seen_ge2),
            "confirmed_tracks": len(seen_conf), "confirmed_frames": conf_fr,
        })
    return {"dataset": "isaac-static", "zones": zones}


def main() -> int:
    p = argparse.ArgumentParser(description="Wave 2A Step 0 逐级召回损失漏斗取证")
    for flag in ("--kitti00", "--kitti05", "--av2", "--semindoor", "--isaac-static", "--out-json"):
        p.add_argument(flag, type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=None)
    args = p.parse_args()
    specs = [
        ("kitti00", str(args.kitti00), "kitti64", "semkitti259", 0.1, args.max_frames),
        ("kitti05", str(args.kitti05), "kitti64", "semkitti259", 0.1, args.max_frames),
        ("av2", str(args.av2), "os1_32", "gt-cloud", 0.1, args.max_frames),
        ("semindoor", str(args.semindoor), "os1_32", "gt-cloud", 0.1, args.max_frames),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_pcd_funnel, s) for s in specs]
        f_isaac = ex.submit(_run_isaac_static_tracks, str(args.isaac_static), args.max_frames)
        pcd_res, isaac_res = [f.result() for f in futs], f_isaac.result()
    out = {"datasets": pcd_res, "isaac_static": isaac_res}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for d in pcd_res:
        f_in, gt = d["funnels"]["in_range"], max(1, d["funnels"]["in_range"]["gt_dyn"])
        print(f"[{d['dataset']}] fr={d['frames']} {d['wall_s']}s SA={d['in_range']['SA']} DA={d['in_range']['DA']} (full={d['full_range']['DA']}) nonG={f_in['valid_nonground']/gt:.3f} hist={f_in['has_hist_obs']/gt:.3f} wf1={f_in['weak_free_1']/gt:.3f} wf2={f_in['weak_free_2']/gt:.3f} barKill={f_in['barrier_killed']/gt:.3f} seed={f_in['passes_seed']/gt:.3f} dyn={f_in['passes_dyn']/gt:.3f} confT={f_in['cov_confirmed_track']/gt:.3f}")
    for z in isaac_res["zones"]:
        print(f"[isaac-static:{z['zone']}] fr={z['frames']} fp={z['fp']} born={z['born_tracks']} ge2={z['ge2_hits_tracks']} conf={z['confirmed_tracks']} conf_fr={z['confirmed_frames']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
