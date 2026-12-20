"""Wave 2A Step 1：最小历史跨度敏感性消融（Arm A:10 FIFO / B:20 FIFO / C:10 多时间尺度）。"""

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

_ARMS = {
    "A_fifo10": {"max_keyframes": 10, "kf_retention_policy": "fifo"},
    "B_fifo20": {"max_keyframes": 20, "kf_retention_policy": "fifo"},
    "C_multi10": {"max_keyframes": 10, "kf_retention_policy": "multiscale"},
}


def _add_aa_geo(metrics: dict[str, float | int]) -> dict[str, float | int]:
    sa = float(metrics["SA"])
    da = float(metrics["DA"])
    out = dict(metrics)
    out["AA_geo"] = round(float(np.sqrt(max(0.0, sa * da))), 4)
    return out


def _window_stats(eng: SphericalOccupancyEngine, stamp_ns: int) -> tuple[float, float]:
    kfs = eng._history_keyframes(stamp_ns)
    if len(kfs) < 2:
        return 0.0, 0.0
    span_s = (kfs[-1].stamp_ns - kfs[0].stamp_ns) * 1e-9
    pos = np.vstack([k.t_submap_lidar for k in kfs])
    dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    return float(span_s), float(np.max(dmat))


def _run_pcd_arm(spec: tuple[str, str, str, str, str, float, int | None]) -> dict[str, object]:
    arm, ds_name, ds_str, prof_name, label_mode, dt_s, max_frames = spec
    ds_dir, prof = Path(ds_str), sensor_profile_preset(prof_name)
    pcds = eu._list_pcds(ds_dir)[:max_frames] if max_frames else eu._list_pcds(ds_dir)
    dyn_tree = eu._build_gt_dyn_tree(ds_dir) if label_mode == "gt-cloud" else None
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    cfg = SphericalOccupancyConfig(
        profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True, **_ARMS[arm],
    )
    eng = SphericalOccupancyEngine(ms, cfg)
    dt_ns = int(round(dt_s * 1e9))
    cnt_in, cnt_full, cls_cnt, lat, spans, bases, lf = [0, 0, 0, 0], [0, 0, 0, 0], {}, [], [], [], ""
    s_v, sk_v, d_v, dr_v = set(), set(), set(), set()
    t0_all = time.perf_counter()
    for i, path in enumerate(pcds):
        hdr, T, arr = eu._read_pcd(path)
        lf = lf or eu._detect_label_field(hdr, "")
        pw, pl, lbl = eu._extract_pts_and_label(arr, T, lf)
        t0 = time.perf_counter()
        res = eng.process_frame(RawRayFrame(i, i * dt_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)))
        lat.append((time.perf_counter() - t0) * 1000.0)
        sp, bs = _window_stats(eng, i * dt_ns)
        spans.append(sp)
        bases.append(bs)
        is_dyn, is_sta = eu._decode_masks(lbl, label_mode, pw, dyn_tree)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        fin = np.isfinite(r_l) & (r_l > 0.0)
        in_r = fin & (r_l <= float(eng.config.profile.max_range))
        pred = res.dynamic_mask
        for c, m in ((cnt_in, in_r), (cnt_full, fin)):
            c[0] += int(np.sum(pred & is_dyn & m))
            c[1] += int(np.sum((~pred) & is_dyn & m))
            c[2] += int(np.sum((~pred) & is_sta & m))
            c[3] += int(np.sum(pred & is_sta & m))
        if label_mode != "gt-cloud":
            for code in (252, 253, 254, 255, 257):
                m = (lbl == code) & in_r
                if np.any(m):
                    pair = cls_cnt.setdefault(code, [0, 0])
                    pair[0] += int(np.sum(pred & m))
                    pair[1] += int(np.sum(m))
        vk = ek._pack_world_voxels(pw, 0.2)
        s_v.update(np.unique(vk[is_sta & in_r]).tolist())
        sk_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_v.update(np.unique(vk[is_dyn & in_r]).tolist())
        dr_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())
    cls_out = {str(k): round(v[0] / v[1], 4) for k, v in sorted(cls_cnt.items()) if v[1] > 0}
    return {
        "arm": arm, "dataset": ds_name, "frames": len(pcds),
        "wall_s": round(time.perf_counter() - t0_all, 1),
        "in_range": _add_aa_geo(ek._binary_metrics(*cnt_in)),
        "full_range": _add_aa_geo(ek._binary_metrics(*cnt_full)),
        "voxel_02m": ek._voxel_summary(s_v, sk_v, d_v, dr_v),
        "classes": cls_out,
        "avg_ms": round(float(np.mean(lat)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "win_span_s_p50": round(float(np.median(spans)), 2),
        "win_base_m_p50": round(float(np.median(bases)), 2),
    }


def _run_isaac_arm(spec: tuple[str, str, int | None]) -> dict[str, object]:
    arm, root_str, max_frames = spec
    root, prof = Path(root_str), sensor_profile_preset("os1_32")
    tot_tn = tot_fp = 0
    zones = []
    for z in ("corridor-static", "lobby-static", "room-static", "stairs-static"):
        zdir = root / "input" / z
        t_ns, pos, slerp = ei._load_tum_trajectory(root / "results" / z / "ref" / "post_vio_odometry.tum")
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        cfg = SphericalOccupancyConfig(
            profile=prof, enable_cluster_voting=True, auto_calibrate_sensor=True, **_ARMS[arm],
        )
        eng = SphericalOccupancyEngine(ms, cfg)
        tn = fp = n_fr = 0
        lat = []
        for idx, (stamp_ns, raw_pts, _) in enumerate(ei._iter_labeled_scans(zdir, max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz = raw_pts["xyz"]
            T = ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            t0 = time.perf_counter()
            res = eng.process_frame(RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64)))
            lat.append((time.perf_counter() - t0) * 1000.0)
            r_l = np.linalg.norm(xyz.astype(np.float64), axis=1)
            in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= eng.config.profile.max_range)
            fp += int(np.sum(res.dynamic_mask & in_r))
            tn += int(np.sum((~res.dynamic_mask) & in_r))
            n_fr += 1
        tot_tn += tn
        tot_fp += fp
        zones.append({"zone": z, "frames": n_fr, "fp": fp, "SA": round(tn / (tn + fp), 6) if (tn + fp) else 0.0, "avg_ms": round(float(np.mean(lat)), 2) if lat else 0.0})
    return {"arm": arm, "dataset": "isaac-static", "total_fp": tot_fp, "SA": round(tot_tn / (tot_tn + tot_fp), 6) if (tot_tn + tot_fp) else 0.0, "zones": zones}


def main() -> int:
    p = argparse.ArgumentParser(description="Wave 2A Step 1 A/B/C 窗口敏感性消融")
    p.add_argument("--kitti00", type=Path, required=True)
    p.add_argument("--kitti05", type=Path, required=True)
    p.add_argument("--av2", type=Path, required=True)
    p.add_argument("--semindoor", type=Path, required=True)
    p.add_argument("--isaac-static", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out-json", type=Path, required=True)
    args = p.parse_args()
    datasets = [
        ("kitti00", str(args.kitti00), "kitti64", "semkitti259", 0.1),
        ("kitti05", str(args.kitti05), "kitti64", "semkitti259", 0.1),
        ("av2", str(args.av2), "os1_32", "gt-cloud", 0.1),
        ("semindoor", str(args.semindoor), "os1_32", "gt-cloud", 0.1),
    ]
    pcd_tasks = [(arm, *ds, args.max_frames) for arm in _ARMS for ds in datasets]
    isaac_tasks = [(arm, str(args.isaac_static), args.max_frames) for arm in _ARMS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        pcd_res = list(ex.map(_run_pcd_arm, pcd_tasks))
        isaac_res = list(ex.map(_run_isaac_arm, isaac_tasks))
    out = {"pcd_results": pcd_res, "isaac_results": isaac_res}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in pcd_res:
        ir, fr = r["in_range"], r["full_range"]
        print(f"[{r['dataset']}:{r['arm']}] SA={ir['SA']} DA={ir['DA']} AA={ir['AA_geo']} IoU={ir['dyn_iou']} FP={ir['fp']} (full DA={fr['DA']}) pureD={r['voxel_02m']['pure_dynamic_residual_rate']} span={r['win_span_s_p50']}s base={r['win_base_m_p50']}m {r['avg_ms']}ms cls={r['classes']}")
    for r in isaac_res:
        print(f"[isaac-static:{r['arm']}] SA={r['SA']} total_fp={r['total_fp']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
