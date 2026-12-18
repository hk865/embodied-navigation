"""在相同的留出扫描上独立检查后端历史修订对地图的影响。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import evaluation
from .keyframes import voxel_downsample
from ...common.geometry import transform_points


def eligible_scan(stamp_ns: int, key_stamps_ns: np.ndarray) -> bool:
    """保留整段旋转离已录关键帧足够远的扫描，覆盖最迟发射时刻。"""
    return bool(np.all((key_stamps_ns <= stamp_ns - 300_000_000)
                       | (key_stamps_ns >= stamp_ns + 110_000_000 + 300_000_000)))


def sample_scans(source: Path, dataset: Path, output: Path) -> None:
    """仅供评分。读取 Isaac 的原生逐点时间，用独立机体真值还原扫描。"""
    import rosbag2_py as bag
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points

    manifest = json.loads((source / "map/map.json").read_text())
    stamps = np.array([row["stamp_ns"] for row in manifest["keyframes"]])
    truth = evaluation.load_truth_stream(source / "capture/truth_scoring_stream.jsonl")
    mounting = evaluation.load_imu_in_base_from_preflight(source / "observer/preflight.json")
    gt = np.loadtxt(dataset / "gt.tum")
    sampled_truth = truth.interpolate(gt[:, 0])
    # 防止拿不同录包的缓存真值，时间域和仿真序列须能对上。
    np.testing.assert_allclose(sampled_truth[:, :3, 3], gt[:, 1:4], rtol=0, atol=1e-6)
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(dataset / "sensors_lio_mcap"), storage_id="mcap"),
                bag.ConverterOptions("", ""))
    reader.set_filter(bag.StorageFilter(topics=["/dynanav/lidar_rtx"]))
    rng = np.random.default_rng(17)
    scan_count, candidate_count = 0, 0
    xyz, firing, start = [], [], []
    while reader.has_next():
        _, raw, _ = reader.read_next()
        scan_count += 1
        if (scan_count - 1) % 120:
            continue
        candidate_count += 1
        cloud = deserialize_message(raw, PointCloud2)
        if cloud.header.frame_id != "go2_imu":
            raise ValueError(f"unexpected point frame {cloud.header.frame_id}")
        stamp = cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec
        if not eligible_scan(stamp, stamps):
            continue
        rows = read_points(cloud)
        if rows["t"].max() > 110_000_000:
            raise ValueError("unexpected firing offset")
        valid = np.flatnonzero((rows["range"] >= 500) & (rows["range"] <= 12000))
        group = rows[rng.choice(valid, size=min(len(valid), 1024), replace=False)]
        start.append(stamp)
        firing.append(stamp + group["t"].astype(np.int64))
        xyz.append(np.column_stack([group[n] for n in "xyz"]) + mounting)
    times = np.concatenate(firing)
    poses = truth.interpolate(times * 1e-9)
    query = np.einsum("nij,nj->ni", poses[:, :3, :3], np.concatenate(xyz)) + poses[:, :3, 3]
    np.savez(output, query=query, start_ns=start, firing_ns=times, scan_count=scan_count,
             candidate_count=candidate_count, truth_rows=len(gt))


def finite_planes(points: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """查询相邻的有限平面，拒绝缺失、细线、厚层或过远的支撑点。"""
    distance, index = cKDTree(points).query(query, k=12)
    residual = np.full(len(query), np.nan)
    valid = np.flatnonzero(distance[:, -1] <= 0.35)
    groups = points[index[valid]]
    mean = groups.mean(axis=1)
    centered = groups - mean[:, None, :]
    values, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / groups.shape[1])
    keep = (values[:, 0] <= 0.025**2) & (values[:, 1] >= 0.02**2)
    residual[valid[keep]] = np.einsum("ij,ij->i", axes[keep, :, 0], query[valid[keep]] - mean[keep])
    return distance[:, 0], residual


def reconstruct(keyframes, poses_base: np.ndarray, imu_in_base: np.ndarray) -> np.ndarray:
    """关键帧几何在 IMU 系下，按修订后的机体姿态恢复到世界系。"""
    return np.vstack([transform_points(pose, frame.points_body() + imu_in_base)
                      for frame, pose in zip(keyframes, poses_base)])


def score(source: Path, work: Path, aligned: str, *, uniform: bool = False) -> None:
    """以相同查询集、关键帧、机体杆臂与对齐方式比较每条轨迹。"""
    held = np.load(work / "held.npz")
    frames = evaluation.load_map_keyframes(source / "map")
    arms = work / "arms"
    reference = np.load(arms / "graph/metrics.npz")
    stamps = np.array([f.stamp_ns for f in frames], dtype=np.float64) / 1e9
    np.testing.assert_allclose(stamps, reference["stamps_s"], rtol=0, atol=1e-8)
    trajectories = {"truth": reference["truth_poses"]}
    for arm in ("graph", "loop", "ba", "both"):
        with np.load(arms / arm / "metrics.npz") as data:
            for field in ("stamps_s", "imu_in_base_xyz", "frontend_aligned_init_poses", "truth_poses", "A_init"):
                np.testing.assert_array_equal(data[field], reference[field])
            for stage in ("frontend", "online_adopted", "final"):
                if stage == "frontend" and arm != "graph":
                    continue
                key = "frontend" if stage == "frontend" else arm + "_" + stage
                raw = data[stage + "_aligned_init_poses"]
                transform = (np.eye(4) if aligned == "initial" else
                             evaluation.compute_umeyama_se3_alignment(raw, trajectories["truth"]))
                trajectories[key] = evaluation.apply_left_transform(transform, raw)
    results, residuals = {}, {}
    for name, poses in trajectories.items():
        points = reconstruct(frames, poses, reference["imu_in_base_xyz"])
        if uniform:
            points = voxel_downsample(points, 0.05)
        distance, residual = finite_planes(points, held["query"])
        residuals[name] = residual
        results[name] = dict(map_points=len(points), plane_support=float(np.isfinite(residual).mean()),
                             nn_10cm=float((distance <= 0.10).mean()),
                             plane_valid_rmse_mm=float(1000 * np.sqrt(np.nanmean(residual**2))))
        if uniform:
            results[name]["nn_median_mm"] = float(1000 * np.median(distance))
            results[name]["nn_p95_mm"] = float(1000 * np.quantile(distance, 0.95))
        print(name, results[name], flush=True)
        del points
    # 把里程计也加入交集会优先选择漂移较小的局部，单列各自支持集和完整交集。
    for group, names in (("all", list(residuals)), ("backend", list(residuals)[2:])):
        common = np.isfinite(np.stack([residuals[k] for k in names])).all(axis=0)
        for name in names:
            results[name][group + "_n"] = int(common.sum())
            results[name][group + "_rmse_mm"] = float(1000 * np.sqrt(np.mean(residuals[name][common]**2)))
    if uniform:
        aligned += "-uniform"
    np.savez(work / f"residuals-{aligned}.npz", **residuals)
    (work / f"geometry-{aligned}.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
