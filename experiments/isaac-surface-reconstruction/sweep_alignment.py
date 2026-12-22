"""每次从原始回波重算整圈内的运动，一并发布射线原点、点序与时间。"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.pose_buffer import interpolate_pose
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map.ray_alignment import deskew_sensor_frame
from embodied_navigation.localization_mapping.midterm_map.types import RawRayFrame
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory
from observations import Training, optical_axes


def sweep_path(poses, times_ns, i, start, exposure, local_window):
    """局部三次曲线只估计扫内相对运动，绝对位姿仍由后端求解。

    窗口由已解出的离线轨迹提供。在首尾使用单边拟合，不把回环假设强加给运动。
    低阶拟合降低逐帧位置差分的噪声放大，迭代重加权降低起步与末帧的个别偏移。
    """
    if i == 0:
        return [(start, poses[0]), (exposure, poses[0])]
    if not local_window:
        # 前一整扫被隔离时，两次曝光间隔超过扫描周期，只补偿本扫描实际覆盖的时间。
        prev = poses[i-1]
        if start-times_ns[i-1] > 1:
            alpha = (start-times_ns[i-1])/(exposure-times_ns[i-1])
            prev = interpolate_pose(prev, poses[i], alpha)
        return [(start, prev), (exposure, poses[i])]
    first = max(0, min(i-local_window//2, len(poses)-local_window))
    part = slice(first, first+local_window)
    samples = poses[part]
    ref = poses[i, :3, :3]
    velocities = Rotation.from_matrix(ref.T @ samples[:, :3, :3]).as_rotvec()
    data = np.column_stack([samples[:, :3, 3], velocities])
    center = (start+exposure)//2
    basis = np.polynomial.polynomial.polyvander((times_ns[part]-center)*1.e-9, 3)
    weight = np.ones((len(data), 1))
    for _ in range(5):
        coef = np.linalg.lstsq(weight * basis, weight * data, rcond=None)[0]
        diff = (basis @ coef - data)*np.array([1., 1., 1., 2., 2., 2.])
        norm = np.linalg.norm(diff, axis=1, keepdims=True)
        scale = max(.002, 2.*np.median(norm))
        weight = 1./np.sqrt(1. + (norm/scale)**2)
    span = np.linspace(0, exposure-start, 7).round().astype(np.int64) + start
    y = np.polynomial.polynomial.polyvander((span-center)*1.e-9, 3) @ coef
    transforms = np.repeat(np.eye(4)[None], len(y), axis=0)
    transforms[:, :3, 3] = y[:, :3]
    transforms[:, :3, :3] = ref @ Rotation.from_rotvec(y[:, 3:]).as_matrix()
    return list(zip(span.tolist(), transforms))


def align_packet(key, packet, exposure, sweep, path):
    """把传感器数据变到本次曝光时刻。首帧为静止起步，其余从上个曝光插值。"""
    if "ray_source" in packet:
        raise ValueError("运动估计的输入必须是原始扫描，不能反复补偿")
    start, count = sweep
    camera_lidar = np.eye(4)
    camera_lidar[:3, :3] = optical_axes(np.eye(3)).T
    dt = packet["offset"].astype(np.int64) + (start - exposure)
    raw = RawRayFrame(frame_id=int(key), stamp_ns=exposure, submap_id="survey",
                      T_odom_body=path[-1][1], T_body_lidar=camera_lidar, points_lidar=packet["xyz"],
                      ray_origins_lidar=packet["origins"] if "origins" in packet else np.zeros(3),
                      point_time_offsets_ns=dt,
                      exposure_stamp_ns=exposure, source_indices=packet["raw_index"], source_count=count)
    poses = Se3Trajectory([(t / 1.e9, p) for t, p in path])
    return deskew_sensor_frame(raw, poses)


def compensate(source, pose_file, out, window):
    """数据子集只链接彩色与深度。每个扫描都从原始观测重建，保留上一轮位姿的摘要。"""
    train = Training.open(source)
    poses = train.poses(pose_file)
    stamps = load_json(source / "stamps.json")
    sweeps = load_json(source / "sweeps.json")
    times = np.array([stamps[key][1] for key in train.keys])
    if window and (window < 5 or len(times) < window):
        raise ValueError("三次拟合和异常值抑制至少需要五个位姿，且窗口不能超过轨迹长度")
    out.mkdir(exist_ok=False, parents=True)
    (out / "laser").mkdir()
    for name in ("rgb", "depth"):
        if not (source / name).is_dir():
            continue
        (out / name).symlink_to(os.path.relpath(source / name, out), target_is_directory=True)
    for name in ("stamps", "training", "sweeps"):
        shutil.copyfile(source / (name+".json"), out / (name+".json"))
    baselines, files = [], {}
    for i, key in enumerate(train.keys):
        camera = stamps[key][1]
        file = key + ".npz"
        with np.load(source / "laser" / file) as packet:
            path = sweep_path(poses, times, i, sweeps[key][0], camera, window)
            result = align_packet(key, packet, camera, sweeps[key], path)
            np.savez_compressed(out / "laser" / file, xyz=result.points_lidar,
                                origins=result.ray_origins_lidar, ray_source=result.ray_source,
                                offset=packet["offset"], channel=packet["channel"], raw_index=packet["raw_index"],
                                dt_ns=result.point_time_offsets_ns, source_count=result.source_count)
        files[key] = [sha256_file(root / "laser" / file) for root in (source, out)]
        baselines.append(float(np.max(np.linalg.norm(result.ray_origins_lidar, axis=1))))
    summary = dict(window=window, max_baseline_m=max(baselines), poses=sha256_file(pose_file))
    print(summary, flush=True)
    atomic_write_json(out / "alignment.json", dict(files=files, **summary), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "poses", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--window", type=int, default=0)
    args = parser.parse_args()
    compensate(args.source, args.poses, args.out, args.window)
