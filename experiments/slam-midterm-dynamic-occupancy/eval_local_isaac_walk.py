"""本机 livo-isaac-walk 真实移动序列 Wave 2A（2A-1 vs 2A-1+2A-2）离线对照评测脚本。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig,
    DynamicTrackerConfig,
    MidtermDynamicOccupancyEngine,
    MidtermDynamicTracker,
    MidtermSpatialMap,
    PointDynamicClass,
    RawRayFrame,
)

_POINT_DTYPE = np.dtype([("xyz", "<f4", 3), ("ns", "<u4"), ("ch", "<u2")])
_HEADER = struct.Struct("<qI")


def _load_tum_trajectory(traj_path: Path) -> tuple[np.ndarray, np.ndarray, Slerp]:
    """加载 TUM 位姿轨迹（t_s x y z qx qy qz qw）并构建 SLERP 旋转插值器。"""
    data = np.loadtxt(traj_path, dtype=np.float64)
    if data.ndim == 1:
        data = data[None, :]
    order = np.argsort(data[:, 0])
    data = data[order]
    t_ns = np.round(data[:, 0] * 1e9).astype(np.int64)
    pos = data[:, 1:4]
    rot = Rotation.from_quat(data[:, 4:8])
    return t_ns, pos, Slerp(t_ns.astype(np.float64), rot)


def _interpolate_pose(stamp_ns: int, t_ns: np.ndarray, pos: np.ndarray, slerp: Slerp) -> np.ndarray:
    """在轨迹时间范围内线性插值位置、球面插值姿态并返回 4x4 变换矩阵。"""
    t = float(stamp_ns)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = slerp(t).as_matrix()
    for axis in range(3):
        T[axis, 3] = float(np.interp(t, t_ns.astype(np.float64), pos[:, axis]))
    return T


def _iter_labeled_scans(dataset_dir: Path, max_frames: int | None):
    """流式读取 cloud.bin 与仅供离线打分的 person.i8（严格分离输入与评估标签）。"""
    cloud_path = dataset_dir / "cloud.bin"
    label_path = dataset_dir / "person.i8"
    count = 0
    with cloud_path.open("rb") as cf, label_path.open("rb") as lf:
        while header := cf.read(_HEADER.size):
            stamp_ns, n_pts = _HEADER.unpack(header)
            pts = np.fromfile(cf, dtype=_POINT_DTYPE, count=n_pts)
            labels = np.fromfile(lf, dtype="i1", count=n_pts)
            if pts.shape[0] != n_pts or labels.shape[0] != n_pts:
                raise EOFError(f"扫描数据或标签截断: stamp_ns={stamp_ns}")
            yield int(stamp_ns), pts, labels
            count += 1
            if max_frames is not None and count >= max_frames:
                break


def _run_arm(
    dataset_dir: Path,
    t_ns: np.ndarray,
    pos: np.ndarray,
    slerp: Slerp,
    *,
    use_tracker: bool,
    max_range: float,
    max_frames: int | None,
    point_stride: int,
    ever_free_min_count: int,
    depth_jump_thresh: float,
    az_bins: int,
    el_bins: int,
    support_cell_size: float,
    support_plane_tol_m: float,
    cluster_eps_m: float,
    min_cluster_points: int,
) -> dict[str, object]:
    """运行单臂（无 Track 或含 Track），标签仅在算法返回后参与 SA/DA/AA 离线统计。"""
    cfg = DynamicOccupancyConfig(
        max_range=max_range,
        ever_free_min_count=ever_free_min_count,
        depth_jump_thresh=depth_jump_thresh,
        az_bins=az_bins,
        el_bins=el_bins,
        support_cell_size=support_cell_size,
        support_plane_tol_m=support_plane_tol_m,
    )
    map_store = MidtermSpatialMap(voxel_size=0.5)
    map_store.register_submap("s0")
    engine = MidtermDynamicOccupancyEngine(map_store, cfg)
    tracker = (
        MidtermDynamicTracker(
            DynamicTrackerConfig(
                enabled=True,
                cluster_eps_m=cluster_eps_m,
                min_cluster_points=min_cluster_points,
                confirm_hits=2,
            )
        )
        if use_tracker
        else None
    )

    tp = fn = tn = fp = 0
    tp_all = fn_all = tn_all = fp_all = 0
    latencies_ms: list[float] = []
    frames_eval = 0
    frames_with_person = 0
    max_tracks = 0
    person_frame_da_sum = 0.0
    total_free_cls = 0
    total_occ_cls = 0
    t_lo, t_hi = int(t_ns[0]), int(t_ns[-1])

    for idx, (stamp_ns, raw_pts, raw_labels) in enumerate(_iter_labeled_scans(dataset_dir, max_frames)):
        if stamp_ns < t_lo or stamp_ns > t_hi:
            continue
        xyz = raw_pts["xyz"][::point_stride]
        offsets = raw_pts["ns"][::point_stride].astype(np.int64)
        # 算法输入严格不包含 raw_labels（person.i8）。
        T_ob = _interpolate_pose(stamp_ns, t_ns, pos, slerp)
        frame = RawRayFrame(
            frame_id=idx,
            stamp_ns=stamp_ns,
            submap_id="s0",
            T_odom_body=T_ob,
            T_body_lidar=np.eye(4, dtype=np.float64),
            points_lidar=xyz,
            ray_origins_lidar=np.zeros(3, dtype=np.float32),
            point_time_offsets_ns=offsets,
        )
        t0 = time.perf_counter()
        res = engine.process_frame(frame, tracker=tracker)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # 算法完成后才切片离线真值标签执行 SA/DA/AA 打分。
        labels = raw_labels[::point_stride]
        valid_lbl = (labels == 0) | (labels == 1)
        is_dyn_gt = labels == 1
        is_sta_gt = labels == 0
        pred_dyn = res.dynamic_mask

        ranges = np.linalg.norm(xyz.astype(np.float64), axis=1)
        in_range = valid_lbl & np.isfinite(ranges) & (ranges > 0.0) & (ranges <= max_range)

        tp += int(np.sum(pred_dyn & is_dyn_gt & in_range))
        fn += int(np.sum((~pred_dyn) & is_dyn_gt & in_range))
        tn += int(np.sum((~pred_dyn) & is_sta_gt & in_range))
        fp += int(np.sum(pred_dyn & is_sta_gt & in_range))

        tp_all += int(np.sum(pred_dyn & is_dyn_gt & valid_lbl))
        fn_all += int(np.sum((~pred_dyn) & is_dyn_gt & valid_lbl))
        tn_all += int(np.sum((~pred_dyn) & is_sta_gt & valid_lbl))
        fp_all += int(np.sum(pred_dyn & is_sta_gt & valid_lbl))

        p_in = int(np.sum(is_dyn_gt & in_range))
        if p_in > 0:
            frames_with_person += 1
            person_frame_da_sum += float(np.sum(pred_dyn & is_dyn_gt & in_range)) / float(p_in)

        total_free_cls += int(np.sum(res.point_classes == PointDynamicClass.DYNAMIC_FREE_SPACE))
        total_occ_cls += int(np.sum(res.point_classes == PointDynamicClass.DYNAMIC_OCCLUSION))
        max_tracks = max(max_tracks, len(res.track_snapshots))
        frames_eval += 1

    sa = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    da = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    aa = 0.5 * (sa + da)
    sa_all = (tn_all / (tn_all + fp_all)) if (tn_all + fp_all) > 0 else 0.0
    da_all = (tp_all / (tp_all + fn_all)) if (tp_all + fn_all) > 0 else 0.0
    return {
        "arm": "2A-1+2A-2" if use_tracker else "2A-1",
        "frames": frames_eval,
        "frames_with_person": frames_with_person,
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "SA": round(sa, 4),
        "DA": round(da, 4),
        "AA": round(aa, 4),
        "SA_all_range": round(sa_all, 4),
        "DA_all_range": round(da_all, 4),
        "mean_frame_DA": round(person_frame_da_sum / frames_with_person, 4) if frames_with_person else 0.0,
        "avg_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "max_tracks": max_tracks,
        "free_cls_pts": total_free_cls,
        "occ_cls_pts": total_occ_cls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="评测 Wave 2A 在 livo-isaac-walk 真实序列上的 SA/DA/AA 与耗时")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="单段输入目录（含 cloud.bin 与 person.i8）")
    parser.add_argument("--traj-file", type=Path, required=True, help="TUM 轨迹文件（如 post_vio_odometry.tum）")
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--point-stride", type=int, default=1)
    parser.add_argument("--ever-free-min-count", type=int, default=2)
    parser.add_argument("--depth-jump-thresh", type=float, default=0.45)
    parser.add_argument("--az-bins", type=int, default=180)
    parser.add_argument("--el-bins", type=int, default=32)
    parser.add_argument("--support-cell-size", type=float, default=0.8)
    parser.add_argument("--support-plane-tol-m", type=float, default=0.08)
    parser.add_argument("--cluster-eps-m", type=float, default=0.45)
    parser.add_argument("--min-cluster-points", type=int, default=6)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    t_ns, pos, slerp = _load_tum_trajectory(args.traj_file)
    results = [
        _run_arm(
            args.dataset_dir, t_ns, pos, slerp,
            use_tracker=use_tracker,
            max_range=args.max_range, max_frames=args.max_frames, point_stride=args.point_stride,
            ever_free_min_count=args.ever_free_min_count, depth_jump_thresh=args.depth_jump_thresh,
            az_bins=args.az_bins, el_bins=args.el_bins,
            support_cell_size=args.support_cell_size, support_plane_tol_m=args.support_plane_tol_m,
            cluster_eps_m=args.cluster_eps_m, min_cluster_points=args.min_cluster_points,
        )
        for use_tracker in (False, True)
    ]

    payload = {
        "sequence": args.dataset_dir.name,
        "traj_name": args.traj_file.name,
        "point_stride": args.point_stride,
        "max_range": args.max_range,
        "arms": results,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
