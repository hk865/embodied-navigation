"""Wave 2A L-4 非重复固态 Mid-360 稀疏适配离线消融脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

_EXP_PREV = Path(__file__).resolve().parents[1] / "slam-midterm-dynamic-occupancy"
if str(_EXP_PREV) not in sys.path:
    sys.path.insert(0, str(_EXP_PREV))

import eval_surface_stress as es

from embodied_navigation.localization_mapping.midterm_map import (
    MidtermSpatialMap,
    RawRayFrame,
    SensorProjectionProfile,
    SphericalOccupancyConfig,
    SphericalOccupancyEngine,
    SurfaceLifecycleState,
)

# 仅针对 mid360 的稀疏分辨率对比矩阵（多帧融合 L-4b 已在消融中淘汰并从 src 移除）。
_VARIANTS: dict[str, tuple[int, int, int]] = {
    "L-4-base": (1024, 64, 3),
    "L-4a-512-fv3": (512, 32, 3),
    "L-4a-512-fv2": (512, 32, 2),
    "L-4a-768-fv3": (768, 48, 3),
}


def _load_tum_slerp(path: Path) -> tuple[np.ndarray, np.ndarray, Slerp]:
    arr = np.loadtxt(path, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 0])]
    t_ns = np.rint(arr[:, 0] * 1e9).astype(np.int64)
    # 去重时间戳以满足 Slerp 严格递增要求。
    _, keep = np.unique(t_ns, return_index=True)
    arr, t_ns = arr[keep], t_ns[keep]
    return t_ns, arr[:, 1:4], Slerp(t_ns.astype(np.float64), Rotation.from_quat(arr[:, 4:8]))


def _interp_pose(stamp_ns: int, t_ns: np.ndarray, pos: np.ndarray, slerp: Slerp) -> np.ndarray:
    idx = int(np.searchsorted(t_ns, stamp_ns))
    idx = max(1, min(len(t_ns) - 1, idx))
    t0, t1 = float(t_ns[idx - 1]), float(t_ns[idx])
    alpha = 0.0 if t1 <= t0 else float(np.clip((stamp_ns - t0) / (t1 - t0), 0.0, 1.0))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = slerp(float(np.clip(stamp_ns, t_ns[0], t_ns[-1]))).as_matrix()
    T[:3, 3] = (1.0 - alpha) * pos[idx - 1] + alpha * pos[idx]
    return T


def _load_mcap_scans(
    mcap_dir: Path,
    topic: str,
    traj_tum: Path,
    max_frames: int | None,
    ext_t: tuple[float, float, float],
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs_py import point_cloud2 as pc2

    t_ns, pos, slerp = _load_tum_slerp(traj_tum)
    t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])
    T_b_l = np.eye(4, dtype=np.float64)
    T_b_l[:3, 3] = ext_t

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(mcap_dir), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    msg_cls = get_message("sensor_msgs/msg/PointCloud2")
    scans: list[tuple[int, np.ndarray, np.ndarray]] = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, msg_cls)
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        if stamp_ns < t_lo or stamp_ns > t_hi:
            continue
        pts = np.ascontiguousarray(pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True), dtype=np.float32)
        if pts.shape[0] == 0:
            continue
        # 与 FAST-LIVO2 一致：保留 blind>=0.5m 且有限点。
        r = np.linalg.norm(pts.astype(np.float64), axis=1)
        pts = pts[np.isfinite(r) & (r >= 0.5) & (r <= 35.0)]
        T_w_l = _interp_pose(stamp_ns, t_ns, pos, slerp) @ T_b_l
        scans.append((stamp_ns, T_w_l, pts))
        if max_frames is not None and len(scans) >= max_frames:
            break
    return scans


def _measure_coverage(
    eng: SphericalOccupancyEngine,
    pts_s: np.ndarray,
    support_mask: np.ndarray,
    stamp_ns: int,
    min_free_votes: int,
) -> tuple[int, int]:
    """统计非支撑有效点在当前滑窗中满足 valid_votes >= min_free_votes 的覆盖比例。"""
    hist = eng._history_keyframes(stamp_ns)
    if len(hist) < 2 or pts_s.shape[0] == 0:
        return 0, 0
    cand = np.flatnonzero(~support_mask)
    if cand.size == 0:
        return 0, 0
    pts_c = pts_s[cand]
    votes = np.zeros(cand.size, dtype=np.int16)
    prof = eng.config.profile
    min_vc = eng.config.min_valid_neighbors
    for kf in hist:
        pts_k = (pts_c - kf.t_submap_lidar) @ kf.R_lidar_submap.T
        r = np.linalg.norm(pts_k, axis=1)
        ok = np.isfinite(r) & (r > 1e-4) & (r <= prof.max_range)
        if not np.any(ok):
            continue
        ok_i = np.flatnonzero(ok)
        pk = pts_k[ok_i]
        rr = r[ok_i]
        az = np.degrees(np.arctan2(pk[:, 1], pk[:, 0]))
        el = np.degrees(np.arcsin(np.clip(pk[:, 2] / rr, -1.0, 1.0)))
        vf = (el - prof.el_min_deg) / (prof.el_max_deg - prof.el_min_deg) * prof.el_bins
        uf = (az - prof.az_min_deg) / (prof.az_max_deg - prof.az_min_deg) * prof.az_bins
        in_el = (vf >= 0.0) & (vf < prof.el_bins)
        if not np.any(in_el):
            continue
        sub = ok_i[in_el]
        v = np.floor(vf[in_el]).astype(np.int32)
        u = np.floor(uf[in_el]).astype(np.int32) % prof.az_bins
        votes[sub] += (kf.valid_count_3x3[v, u] >= min_vc).astype(np.int16)
    return int(np.sum(votes >= min_free_votes)), int(cand.size)


def _eval_variant(
    name: str,
    spec: tuple[int, int, int],
    scans: list[tuple[int, np.ndarray, np.ndarray]],
    stress_surfs: list | None,
    stress_sta: dict[int, bool] | None,
    base_kw: dict[str, object],
) -> dict[str, object]:
    az, el, fv = spec
    prof = SensorProjectionProfile(
        name=f"mid360_{az}x{el}",
        az_bins=az, el_bins=el, el_min_deg=-7.0, el_max_deg=52.0,
        max_range=35.0, support_cell_size=1.2, full_360=True,
        min_free_votes=fv,
    )
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    eng = SphericalOccupancyEngine(ms, SphericalOccupancyConfig(profile=prof, **base_kw))
    pts_in = pts_dyn = nz_frames = cov_ok = cov_tot = 0
    lat: list[float] = []
    for i, (stamp_ns, T_w_l, pl) in enumerate(scans):
        frame = RawRayFrame(i, stamp_ns, "s0", T_w_l, np.eye(4), pl, np.zeros(3, dtype=np.float32))
        t0 = time.perf_counter()
        res = eng.process_frame(frame)
        lat.append((time.perf_counter() - t0) * 1000.0)
        nd = int(np.sum(res.dynamic_mask))
        pts_in += pl.shape[0]
        pts_dyn += nd
        nz_frames += int(nd > 0)
        if i >= 12 and i % 10 == 0:
            pw = pl.astype(np.float64) @ T_w_l[:3, :3].T + T_w_l[:3, 3]
            c_ok, c_tot = _measure_coverage(eng, pw, res.support_mask, stamp_ns, fv)
            cov_ok += c_ok
            cov_tot += c_tot

    out: dict[str, object] = {
        "variant": name, "az": az, "el": el, "min_free_votes": fv,
        "frames": len(scans), "pts_in": pts_in, "pts_dyn": pts_dyn,
        "dyn_pct": round(100.0 * pts_dyn / max(1, pts_in), 4),
        "nz_frames": nz_frames,
        "coverage_ge_fv": round(cov_ok / max(1, cov_tot), 4),
        "avg_ms": round(float(np.mean(lat)), 2),
        "p95_ms": round(float(np.percentile(lat, 95)), 2),
    }
    if stress_surfs is not None and stress_sta is not None:
        ms_s = MidtermSpatialMap(voxel_size=0.5)
        ms_s.register_submap("s0")
        for s in stress_surfs:
            ms_s.upsert_surface(s)
        eng_s = SphericalOccupancyEngine(ms_s, SphericalOccupancyConfig(profile=prof, **base_kw))
        ev_f1 = 0
        for idx, (stamp_ns, T_w_l, pl) in enumerate(scans[40:60]):
            res = eng_s.process_frame(RawRayFrame(40 + idx, stamp_ns, "s0", T_w_l, np.eye(4), pl, np.zeros(3, dtype=np.float32)))
            if idx == 0:
                ev_f1 = len([sid for sid in res.evicted_surface_ids if stress_sta.get(sid, False)])
        sta_ids = [s.surface_id for s in stress_surfs if stress_sta[s.surface_id]]
        disp = [sid for sid in sta_ids if eng_s.get_surface_state(sid) is SurfaceLifecycleState.DISPUTED]
        ev = [sid for sid in sta_ids if eng_s.get_surface_state(sid) is SurfaceLifecycleState.EVICTED]
        out["stress_surfaces"] = len(stress_surfs)
        out["stress_ev_f1"] = ev_f1
        out["stress_disputed_rate"] = round(len(disp) / max(1, len(sta_ids)), 4)
        out["stress_evicted_rate"] = round(len(ev) / max(1, len(sta_ids)), 4)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Wave 2A L-4 Mid-360 稀疏适配离线消融")
    p.add_argument("--mcap-dir", type=Path, required=True)
    p.add_argument("--traj-tum", type=Path, required=True)
    p.add_argument("--topic", default="/livox/mid360/points")
    p.add_argument("--ext-t", type=float, nargs=3, default=[-0.011, -0.02329, 0.04412])
    p.add_argument("--max-frames", type=int, default=600)
    p.add_argument("--with-stress", action="store_true")
    p.add_argument("--base-override-json", default="")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    scans = _load_mcap_scans(args.mcap_dir, args.topic, args.traj_tum, args.max_frames, tuple(args.ext_t))
    base_kw = json.loads(args.base_override_json) if args.base_override_json else {}
    stress_surfs = stress_sta = None
    if args.with_stress and len(scans) >= 60:
        b_fr = [(st, T, pl, np.zeros(pl.shape[0], dtype=np.int8)) for st, T, pl in scans[:40]]
        stress_surfs, stress_sta = es._build_pca_surfaces(
            b_fr, pca_voxel_size=0.6, build_stride=1, min_pts=12, max_thickness=0.05,
            max_planarity_ratio=0.08, target_surfaces=3000, frozen_ratio=0.5, max_radius=0.8,
        )
    results = [_eval_variant(n, sp, scans, stress_surfs, stress_sta, base_kw) for n, sp in _VARIANTS.items()]
    txt = json.dumps({"mcap": args.mcap_dir.name, "frames": len(scans), "results": results}, ensure_ascii=False, indent=2)
    print(txt)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
