"""未见公开真值集（DynamicMap_Benchmark / Isaac 纯静态）零改参四阶梯盲验脚本。"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_EXP_PREV = Path(__file__).resolve().parents[1] / "slam-midterm-dynamic-occupancy"
if str(_EXP_PREV) not in sys.path:
    sys.path.insert(0, str(_EXP_PREV))

import eval_local_isaac_walk as ei
import eval_public_kitti00 as ek

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    sensor_profile_preset,
)

# 统一引擎盲验阶梯（与当前 SPRT + 物理死区 + 切簇投票实现一致）。
_STAGES: dict[str, dict[str, bool]] = {
    "seed-only": {"enable_cluster_voting": False, "auto_calibrate_sensor": False},
    "unified-cluster": {"enable_cluster_voting": True, "auto_calibrate_sensor": False},
    "unified-auto": {"enable_cluster_voting": True, "auto_calibrate_sensor": True},
}
_PCD_TYPE = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4", ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4"}
_DYN_259 = (252, 253, 254, 255, 256, 257, 258, 259)


def _list_pcds(ds_dir: Path) -> list[Path]:
    pcds = sorted((ds_dir / "pcd").glob("*.pcd")) if (ds_dir / "pcd").is_dir() else sorted(ds_dir.rglob("*.pcd"))
    return [p for p in pcds if p.name != "gt_cloud.pcd"]


def _read_pcd(path: Path) -> tuple[dict[str, list[str]], np.ndarray, np.ndarray]:
    """通用二进制 PCD 读取器，返回 (header, T_world_lidar, structured_array)。"""
    hdr: dict[str, list[str]] = {}
    with path.open("rb") as f:
        while raw := f.readline():
            parts = raw.decode("ascii", errors="ignore").strip().split()
            if parts and not parts[0].startswith("#"):
                hdr[parts[0]] = parts[1:]
                if parts[0] == "DATA":
                    break
        if hdr["DATA"][0] != "binary":
            raise ValueError(f"仅支持 binary PCD（实际 {hdr['DATA'][0]}）: {path}")
        fields, sizes, types = hdr["FIELDS"], [int(x) for x in hdr["SIZE"]], hdr["TYPE"]
        counts = [int(x) for x in hdr.get("COUNT", ["1"] * len(fields))]
        dt_list = [(nm, _PCD_TYPE[(tp, sz)]) if ct == 1 else (nm, _PCD_TYPE[(tp, sz)], (ct,)) for nm, sz, tp, ct in zip(fields, sizes, types, counts)]
        arr = np.fromfile(f, dtype=np.dtype(dt_list), count=int(hdr["POINTS"][0]))
    vp = [float(x) for x in hdr.get("VIEWPOINT", ["0", "0", "0", "1", "0", "0", "0"])]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_quat([vp[4], vp[5], vp[6], vp[3]]).as_matrix()
    T[:3, 3] = vp[:3]
    return hdr, T, arr


def _extract_pts_and_label(arr: np.ndarray, T: np.ndarray, label_field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts_w = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
    pts_l = ((pts_w - T[:3, 3]) @ T[:3, :3]).astype(np.float32)
    return pts_w, pts_l, arr[label_field].astype(np.int64) & 0xFFFF


def _detect_label_field(hdr: dict[str, list[str]], override: str) -> str:
    if override:
        return override
    for cand in ("label", "intensity", "dynamic"):
        if cand in hdr["FIELDS"]:
            return cand
    raise ValueError(f"未找到标签字段，可用字段: {hdr['FIELDS']}")


def _build_gt_dyn_tree(ds_dir: Path) -> cKDTree:
    """从 gt_cloud.pcd 仅抽取动态点 (intensity==1) 构建精确世界坐标检索树。"""
    _, _, g = _read_pcd(ds_dir / "gt_cloud.pcd")
    dm = g["intensity"].astype(np.int64) == 1
    d_pts = np.column_stack((g["x"][dm], g["y"][dm], g["z"][dm])).astype(np.float64)
    return cKDTree(d_pts)


def _decode_masks(lbl: np.ndarray, mode: str, pts_w: np.ndarray, dyn_tree: cKDTree | None) -> tuple[np.ndarray, np.ndarray]:
    """返回 (is_dyn, is_sta) 布尔掩码。"""
    if mode == "gt-cloud":
        assert dyn_tree is not None
        dist, _ = dyn_tree.query(pts_w, distance_upper_bound=1e-4)
        is_dyn = np.isfinite(dist)
        return is_dyn, ~is_dyn
    if mode == "semkitti":
        is_dyn, is_ign = np.isin(lbl, ek._DYN_SEMS), np.isin(lbl, ek._IGN_SEMS)
        return is_dyn, (~is_dyn) & (~is_ign)
    if mode == "semkitti259":
        is_dyn, is_ign = np.isin(lbl, _DYN_259), np.isin(lbl, ek._IGN_SEMS)
        return is_dyn, (~is_dyn) & (~is_ign)
    if mode == "binary":
        return lbl == 1, lbl == 0
    raise ValueError(f"未知 label-mode: {mode}")


def _inspect_dataset(ds_dir: Path, label_field: str) -> dict[str, object]:
    pcds = _list_pcds(ds_dir)
    if not pcds:
        return {"error": "未找到帧 PCD", "dir": str(ds_dir)}
    hdr0, _, _ = _read_pcd(pcds[0])
    lf = _detect_label_field(hdr0, label_field)
    sample = pcds[:: max(1, len(pcds) // 12)][:12]
    counts: dict[int, int] = {}
    pt_lens, els, rs = [], [], []
    for p in sample:
        _, T, arr = _read_pcd(p)
        _, pl, lbl = _extract_pts_and_label(arr, T, lf)
        pt_lens.append(int(pl.shape[0]))
        vals, cnts = np.unique(lbl, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            counts[v] = counts.get(v, 0) + int(c)
        r = np.linalg.norm(pl.astype(np.float64), axis=1)
        ok = np.isfinite(r) & (r > 0.2)
        if np.any(ok):
            els.append(np.degrees(np.arcsin(np.clip(pl[ok, 2] / r[ok], -1.0, 1.0)))[:: max(1, int(np.sum(ok)) // 4000)])
            rs.append(r[ok][:: max(1, int(np.sum(ok)) // 4000)])
    el_all = np.concatenate(els) if els else np.zeros(1)
    r_all = np.concatenate(rs) if rs else np.zeros(1)
    return {
        "frames": len(pcds), "first_file": pcds[0].name, "last_file": pcds[-1].name,
        "fields": hdr0["FIELDS"], "has_viewpoint": "VIEWPOINT" in hdr0, "has_gt_cloud": (ds_dir / "gt_cloud.pcd").is_file(),
        "label_field": lf, "pts_mean": round(float(np.mean(pt_lens)), 1),
        "range_p05_p50_p95_p99": [round(float(x), 2) for x in np.percentile(r_all, [5, 50, 95, 99])],
        "el_deg_p005_p995": [round(float(x), 2) for x in np.percentile(el_all, [0.5, 99.5])],
        "unique_labels_count": len(counts), "top_labels": sorted(counts.items(), key=lambda kv: -kv[1])[:20],
    }


def _eval_pcd_stage(task: tuple[str, str, str, str, str, int | None, float]) -> dict[str, object]:
    stage, ds_str, prof_name, label_mode, label_field, max_frames, dt_s = task
    ds_dir, prof = Path(ds_str), sensor_profile_preset(prof_name)
    pcds = _list_pcds(ds_dir)[:max_frames] if max_frames is not None else _list_pcds(ds_dir)
    dyn_tree = _build_gt_dyn_tree(ds_dir) if label_mode == "gt-cloud" else None
    ms = MidtermSpatialMap(voxel_size=0.5); ms.register_submap("s0")
    eng = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, **_STAGES[stage]))
    dt_ns, cnt, cls_counts, lat = int(round(dt_s * 1e9)), [0, 0, 0, 0], {}, []
    s_v, sk_v, d_v, dr_v, lf = set(), set(), set(), set(), label_field
    for i, path in enumerate(pcds):
        hdr, T, arr = _read_pcd(path)
        lf = lf or _detect_label_field(hdr, "")
        pw, pl, lbl = _extract_pts_and_label(arr, T, lf)
        t0 = time.perf_counter()
        res = eng.process_frame(RawRayFrame(i, i * dt_ns, "s0", T, np.eye(4), pl, np.zeros(3, dtype=np.float32)))
        lat.append((time.perf_counter() - t0) * 1000.0)
        pred = res.dynamic_mask
        is_dyn, is_sta = _decode_masks(lbl, label_mode, pw, dyn_tree)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= float(prof.max_range))
        cnt[0] += int(np.sum(pred & is_dyn & in_r)); cnt[1] += int(np.sum((~pred) & is_dyn & in_r))
        cnt[2] += int(np.sum((~pred) & is_sta & in_r)); cnt[3] += int(np.sum(pred & is_sta & in_r))
        if label_mode != "gt-cloud":
            for code in np.unique(lbl[in_r]).tolist():
                m = (lbl == code) & in_r
                pair = cls_counts.setdefault(int(code), [0, 0])
                pair[0] += int(np.sum(pred & m)); pair[1] += int(np.sum(m))
        vk = ek._pack_world_voxels(pw, 0.2)
        s_v.update(np.unique(vk[is_sta & in_r]).tolist()); sk_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_v.update(np.unique(vk[is_dyn & in_r]).tolist()); dr_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())
    cls_out = {str(k): {"pred_dyn": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0} for k, v in sorted(cls_counts.items()) if k in (10, 40, 48, 50, 51, 70, 71, 252, 253, 254, 255, 257, 258, 259)}
    return {"stage": stage, "frames": len(pcds), "profile": prof_name, "label_mode": label_mode, "in_range": ek._binary_metrics(*cnt), "voxel_02m": ek._voxel_summary(s_v, sk_v, d_v, dr_v), "classes": cls_out, "avg_ms": round(float(np.mean(lat)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2)}


def _eval_isaac_static_stage(task: tuple[str, str, int | None]) -> dict[str, object]:
    stage, root_str, max_frames = task
    root, prof = Path(root_str), sensor_profile_preset("os1_32")
    out_zones, tot_tn, tot_fp = [], 0, 0
    for z in ("corridor-static", "lobby-static", "room-static", "stairs-static"):
        zdir = root / "input" / z
        t_ns, pos, slerp = ei._load_tum_trajectory(root / "results" / z / "ref" / "post_vio_odometry.tum")
        t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
        ms = MidtermSpatialMap(voxel_size=0.5)
        ms.register_submap("s0")
        eng = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, **_STAGES[stage]))
        tn = fp = n_fr = 0
        s_v, sk_v, lat = set(), set(), []
        for idx, (stamp_ns, raw_pts, _) in enumerate(ei._iter_labeled_scans(zdir, max_frames)):
            if stamp_ns < t_lo or stamp_ns > t_hi:
                continue
            xyz = raw_pts["xyz"]
            T = ei._interpolate_pose(stamp_ns, t_ns, pos, slerp)
            t0 = time.perf_counter()
            res = eng.process_frame(RawRayFrame(idx, stamp_ns, "s0", T, np.eye(4), xyz, np.zeros(3, dtype=np.float32), raw_pts["ns"].astype(np.int64)))
            lat.append((time.perf_counter() - t0) * 1000.0)
            r_l = np.linalg.norm(xyz.astype(np.float64), axis=1)
            in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= prof.max_range)
            fp += int(np.sum(res.dynamic_mask & in_r))
            tn += int(np.sum((~res.dynamic_mask) & in_r))
            vk = ek._pack_world_voxels(xyz.astype(np.float64) @ T[:3, :3].T + T[:3, 3], 0.2)
            s_v.update(np.unique(vk[in_r]).tolist())
            sk_v.update(np.unique(vk[in_r & (~res.dynamic_mask)]).tolist())
            n_fr += 1
        tot_tn += tn
        tot_fp += fp
        out_zones.append({"zone": z, "frames": n_fr, "tn": tn, "fp": fp, "SA": round(tn / (tn + fp), 6) if (tn + fp) else 0.0, "vox_static_retain": round(len(sk_v) / len(s_v), 6) if s_v else 0.0, "avg_ms": round(float(np.mean(lat)), 2) if lat else 0.0})
    return {"stage": stage, "total_tn": tot_tn, "total_fp": tot_fp, "mean_SA": round(tot_tn / (tot_tn + tot_fp), 6) if (tot_tn + tot_fp) else 0.0, "zones": out_zones}


def _main_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Wave 2A 未见公开真值集零改参四阶梯盲验")
    for flag, kw in [
        ("--mode", {"choices": ("inspect", "pcd", "isaac-static"), "required": True}),
        ("--dataset-dir", {"type": Path, "default": None}), ("--isaac-static-dir", {"type": Path, "default": None}),
        ("--profile", {"choices": ("kitti64", "os1_32", "mid360", "avia"), "default": "kitti64"}),
        ("--label-mode", {"choices": ("semkitti", "semkitti259", "binary", "gt-cloud"), "default": "semkitti259"}),
        ("--label-field", {"default": ""}), ("--dt-s", {"type": float, "default": 0.1}),
        ("--max-frames", {"type": int, "default": None}), ("--out-json", {"type": Path, "required": True}),
    ]:
        p.add_argument(flag, **kw)
    return p.parse_args()


def main() -> int:
    args = _main_args()
    if args.mode == "inspect":
        res = _inspect_dataset(args.dataset_dir, args.label_field)
    elif args.mode == "pcd":
        tasks = [(st, str(args.dataset_dir), args.profile, args.label_mode, args.label_field, args.max_frames, args.dt_s) for st in _STAGES]
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            res = {"dataset": args.dataset_dir.name, "results": list(ex.map(_eval_pcd_stage, tasks))}
    else:
        tasks = [(st, str(args.isaac_static_dir), args.max_frames) for st in _STAGES]
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
            res = {"dataset": "isaac-static-4zones", "results": list(ex.map(_eval_isaac_static_stage, tasks))}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
