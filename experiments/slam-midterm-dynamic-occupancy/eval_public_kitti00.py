"""公开户外 KITTI-00（DynamicMap_Benchmark_00）Wave 2A 深度评测脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig,
    DynamicTrackerConfig,
    MidtermDynamicOccupancyEngine,
    MidtermDynamicTracker,
    MidtermSpatialMap,
    PointDynamicClass,
    RangeImageOcclusionDetector,
    RawRayFrame,
)

# SemanticKITTI 重点分析类别：动态类、忽略类与主要静态类。
_DYN_SEMS = (252, 253, 254, 255)
_IGN_SEMS = (0, 1)
_REPORT_GROUPS = {
    "road_40": (40,), "parking_44": (44,), "sidewalk_48": (48,), "building_50": (50,),
    "fence_51": (51,), "vegetation_70": (70,), "trunk_71": (71,), "terrain_72": (72,),
    "static_car_10": (10,), "moving_car_252": (252,), "moving_cyclist_253_255": (253, 255),
    "moving_person_254": (254,), "ignored_0_1": (0, 1),
}
_ARM_SPECS = {
    "A": {"kind": "engine", "max_range": 30.0, "free_voxel_size": 0.25, "tracker": False, "el": (-25.0, 25.0)},
    "B": {"kind": "engine", "max_range": 50.0, "free_voxel_size": 0.35, "tracker": False, "el": (-25.0, 25.0)},
    "C": {"kind": "engine", "max_range": 50.0, "free_voxel_size": 0.35, "tracker": True, "el": (-25.0, 25.0)},
    "D_out": {"kind": "occ", "max_range": 50.0, "free_voxel_size": 0.35, "tracker": False, "el": (-25.0, 5.0)},
    "D_def": {"kind": "occ", "max_range": 50.0, "free_voxel_size": 0.35, "tracker": False, "el": (-25.0, 25.0)},
}


def _pack_world_voxels(pts_w: np.ndarray, voxel_size: float = 0.2) -> np.ndarray:
    """将世界系点坐标量化为 0.2 m 体素并打包为 int64 键（21 位/轴）。"""
    c = np.floor(pts_w / voxel_size).astype(np.int64) + (1 << 20)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def _load_kitti_pcd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取二进制 XYZI PCD，返回 (T_world_lidar, pts_world, pts_lidar, sem_id)。"""
    hdr: dict[str, list[str]] = {}
    with path.open("rb") as f:
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"PCD 头截断: {path}")
            parts = raw.decode("ascii").strip().split()
            if parts:
                hdr[parts[0]] = parts[1:]
                if parts[0] == "DATA":
                    break
        if hdr["DATA"][0] != "binary":
            raise ValueError(f"仅支持 binary PCD: {path}")
        n = int(hdr["POINTS"][0])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4")])
        arr = np.fromfile(f, dtype=dt, count=n)
    vp = [float(x) for x in hdr["VIEWPOINT"]]
    t = np.asarray(vp[:3], dtype=np.float64)
    qw, qx, qy, qz = vp[3:7]
    rot = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = t
    pts_w = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float64)
    pts_l = ((pts_w - t) @ rot).astype(np.float32)
    sem = arr["intensity"].astype(np.int64) & 0xFFFF
    return T, pts_w, pts_l, sem


def _binary_metrics(tp: int, fn: int, tn: int, fp: int) -> dict[str, float | int]:
    """汇总二分类动态分割核心与揭短指标。"""
    sa = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    da = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "SA": round(sa, 4), "DA": round(da, 4), "AA": round(0.5 * (sa + da), 4),
        "dyn_precision": round(prec, 4), "dyn_recall": round(da, 4),
        "dyn_f1": round(f1, 4), "dyn_iou": round(iou, 4),
    }


def _voxel_summary(s_all: set[int], s_kept: set[int], d_all: set[int], d_res: set[int]) -> dict[str, object]:
    """汇总地图级 0.2 m 体素静态保留率与动态残余率（含纯动态体素口径）。"""
    pure_d = d_all - s_all
    pure_d_res = pure_d & d_res
    return {
        "static_voxels": len(s_all),
        "static_retention": round(len(s_kept) / len(s_all), 4) if s_all else 0.0,
        "dynamic_voxels": len(d_all),
        "dynamic_residual_rate": round(len(d_res) / len(d_all), 4) if d_all else 0.0,
        "pure_dynamic_voxels": len(pure_d),
        "pure_dynamic_residual_rate": round(len(pure_d_res) / len(pure_d), 4) if pure_d else 0.0,
        "mixed_voxels": len(d_all & s_all),
    }


def _run_arm(
    arm_name: str,
    pcds: list[Path],
    point_stride: int,
    max_frames: int | None,
) -> dict[str, object]:
    """运行单个评测臂并返回双口径指标、语义分类分解、体素指标与耗时统计。"""
    spec = _ARM_SPECS[arm_name]
    max_range = float(spec["max_range"])
    el_min, el_max = spec["el"]
    cfg = DynamicOccupancyConfig(
        max_range=max_range, free_voxel_size=float(spec["free_voxel_size"]),
        el_min_deg=el_min, el_max_deg=el_max,
    )
    ms = MidtermSpatialMap(voxel_size=0.5)
    ms.register_submap("s0")
    engine = MidtermDynamicOccupancyEngine(ms, cfg) if spec["kind"] == "engine" else None
    occ_only = RangeImageOcclusionDetector(cfg) if spec["kind"] == "occ" else None
    tracker = MidtermDynamicTracker(DynamicTrackerConfig(enabled=True)) if spec["tracker"] else None

    frames = pcds[:max_frames] if max_frames is not None else pcds
    cnt_in = [0, 0, 0, 0]
    cnt_all = [0, 0, 0, 0]
    cls_in = {k: [0, 0] for k in _REPORT_GROUPS}
    cls_all = {k: [0, 0] for k in _REPORT_GROUPS}
    s_all_v, s_kept_v, d_all_v, d_res_v = set(), set(), set(), set()
    s_in_v, s_in_kept_v, d_in_v, d_in_res_v = set(), set(), set(), set()
    latencies: list[float] = []
    max_tracks = 0
    total_pts = 0
    free_pts = occ_pts = sup_pts = 0

    for i, path in enumerate(frames):
        T, pts_w, pts_l, sem = _load_kitti_pcd(path)
        pw = pts_w[::point_stride]
        pl = pts_l[::point_stride]
        sm = sem[::point_stride]
        total_pts += int(pl.shape[0])

        t0 = time.perf_counter()
        if engine is not None:
            frame = RawRayFrame(
                frame_id=i, stamp_ns=i * 100_000_000, submap_id="s0",
                T_odom_body=T, T_body_lidar=np.eye(4, dtype=np.float64),
                points_lidar=pl, ray_origins_lidar=np.zeros(3, dtype=np.float32),
            )
            res = engine.process_frame(frame, tracker=tracker)
            pred = res.dynamic_mask
            sup_pts += int(np.sum(res.support_mask))
            free_pts += int(np.sum(res.point_classes == PointDynamicClass.DYNAMIC_FREE_SPACE))
            occ_pts += int(np.sum(res.point_classes == PointDynamicClass.DYNAMIC_OCCLUSION))
            max_tracks = max(max_tracks, len(res.track_snapshots))
        else:
            assert occ_only is not None
            ranges_l = np.linalg.norm(pl.astype(np.float64), axis=1)
            valid = np.isfinite(pw).all(axis=1) & (ranges_l > 0.0) & (ranges_l <= max_range)
            pred = occ_only.detect(pw, T, valid_mask=valid, support_mask=None)
            occ_only.update(pw, valid_mask=valid)
            occ_pts += int(np.sum(pred))
        latencies.append((time.perf_counter() - t0) * 1000.0)

        # 算法完成后再使用 SemanticKITTI 真值标签打分（忽略 0/1）。
        is_dyn = np.isin(sm, _DYN_SEMS)
        is_ign = np.isin(sm, _IGN_SEMS)
        is_sta = (~is_dyn) & (~is_ign)
        r_l = np.linalg.norm(pl.astype(np.float64), axis=1)
        in_r = np.isfinite(r_l) & (r_l > 0.0) & (r_l <= max_range)

        for acc, mask in ((cnt_in, in_r), (cnt_all, np.ones_like(in_r))):
            acc[0] += int(np.sum(pred & is_dyn & mask))
            acc[1] += int(np.sum((~pred) & is_dyn & mask))
            acc[2] += int(np.sum((~pred) & is_sta & mask))
            acc[3] += int(np.sum(pred & is_sta & mask))

        for name, ids in _REPORT_GROUPS.items():
            gm = np.isin(sm, ids)
            cls_all[name][0] += int(np.sum(pred & gm))
            cls_all[name][1] += int(np.sum(gm))
            gmi = gm & in_r
            cls_in[name][0] += int(np.sum(pred & gmi))
            cls_in[name][1] += int(np.sum(gmi))

        vk = _pack_world_voxels(pw, 0.2)
        s_all_v.update(np.unique(vk[is_sta]).tolist())
        s_kept_v.update(np.unique(vk[is_sta & (~pred)]).tolist())
        d_all_v.update(np.unique(vk[is_dyn]).tolist())
        d_res_v.update(np.unique(vk[is_dyn & (~pred)]).tolist())
        s_in_v.update(np.unique(vk[is_sta & in_r]).tolist())
        s_in_kept_v.update(np.unique(vk[is_sta & in_r & (~pred)]).tolist())
        d_in_v.update(np.unique(vk[is_dyn & in_r]).tolist())
        d_in_res_v.update(np.unique(vk[is_dyn & in_r & (~pred)]).tolist())

    def _fmt_cls(d: dict[str, list[int]]) -> dict[str, dict[str, float | int]]:
        return {k: {"pred_dyn": v[0], "total": v[1], "rate": round(v[0] / v[1], 4) if v[1] else 0.0} for k, v in d.items()}

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    return {
        "arm": arm_name, "config": spec, "frames": len(frames), "point_stride": point_stride,
        "total_points_eval": total_pts, "max_tracks": max_tracks,
        "support_pts": sup_pts, "free_cls_pts": free_pts, "occ_cls_pts": occ_pts,
        "in_range": _binary_metrics(*cnt_in), "all_points": _binary_metrics(*cnt_all),
        "voxel_02m_in_range": _voxel_summary(s_in_v, s_in_kept_v, d_in_v, d_in_res_v),
        "voxel_02m_all_points": _voxel_summary(s_all_v, s_kept_v, d_all_v, d_res_v),
        "class_rates_in_range": _fmt_cls(cls_in), "class_rates_all_points": _fmt_cls(cls_all),
        "latency_ms": {
            "avg": round(avg_ms, 2), "p95": round(p95_ms, 2),
            "max": round(float(np.max(latencies)), 2) if latencies else 0.0,
            "avg_x100ms": round(avg_ms / 100.0, 2), "p95_x100ms": round(p95_ms / 100.0, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="在 DynamicMap_Benchmark_00 (KITTI-00) 上评测 Wave 2A")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="含 pcd/ 目录的序列根目录")
    parser.add_argument("--arms", nargs="+", default=list(_ARM_SPECS.keys()), choices=list(_ARM_SPECS.keys()))
    parser.add_argument("--point-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    pcds = sorted((args.dataset_dir / "pcd").glob("*.pcd"))
    if not pcds:
        raise FileNotFoundError(f"未找到 PCD 文件: {args.dataset_dir / 'pcd'}")
    results = [_run_arm(a, pcds, args.point_stride, args.max_frames) for a in args.arms]
    payload = {"dataset": args.dataset_dir.name, "available_frames": len(pcds), "arms": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
