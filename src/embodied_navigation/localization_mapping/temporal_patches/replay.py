"""在冻结的 LIVO 轨迹上复核关联同一实测时刻的深度和原始纹理。"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera, transform_points
from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.localization_mapping.backend.visual import decode_image
from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages
from embodied_navigation.localization_mapping.semantic_mapping.slam_reconstruction import odometry_pose

from .synthetic import synthetic_report
from .window import PatchWindow, depth_evidence, make_frame

_LIO = "/aft_mapped_to_init"
_VIO = "/post_vio_odometry"
_CLOUD = "/cloud_registered_full"


def _parameters(capture):
    import yaml

    def load(name):
        return yaml.safe_load((capture / name).read_text())["/**"]["ros__parameters"]

    optics = load("camera.yaml")
    params = load("frontend.yaml")
    # 原始畸变图像或非零时偏需要单独校正，不能直接复用此处的静态重投影。
    if (optics["cam_model"] != "Pinhole" or optics["scale"] != 1.
            or any(optics[f"cam_d{i}"] for i in range(4))
            or params["time_offset"]["img_time_offset"] != 0.):
        raise ValueError("需要已矫正、原始分辨率、无图像时偏的针孔相机")
    camera = PinholeCamera(*(optics["cam_" + key] for key in ("fx", "fy", "cx", "cy")))
    calibration = params["extrin_calib"]

    def extrinsic(rotation, position):
        T = np.eye(4)
        T[:3, :3] = np.reshape(calibration[rotation], (3, 3))
        T[:3, 3] = calibration[position]
        return T

    T_camera_imu = extrinsic("Rcl", "Pcl") @ inverse_transform(extrinsic("extrinsic_R", "extrinsic_T"))
    return params, camera, (optics["cam_height"], optics["cam_width"]), T_camera_imu


def _frames(capture, images, counts):
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points_numpy

    params, camera, shape, T_camera_imu = _parameters(capture)
    bag = capture / "output"
    publish = params["publish"]
    poses = {_LIO: {}, _VIO: {}}
    for topic, stamp, msg in read_messages(bag, {_LIO: Odometry, _VIO: Odometry}):
        pose = odometry_pose(msg, map_frame=publish["odom_frame"], sensor_frame=publish["child_frame"])
        if pose.error or stamp in poses[topic]:
            raise ValueError(pose.error or "duplicate_pose_stamp")
        poses[topic][stamp] = pose.transform
    counts.update({topic: len(values) for topic, values in poses.items()})
    image_iter = read_messages(images, {params["common"]["img_topic"]: Image})
    current = next(image_iter, None)
    last_cloud_ns = -1
    for _, stamp, msg in read_messages(bag, {_CLOUD: PointCloud2}):
        counts["clouds"] += 1
        if msg.header.frame_id != publish["odom_frame"] or stamp <= last_cloud_ns:
            raise ValueError("点云位姿系不一致或回放时间不递增")
        last_cloud_ns = stamp
        if stamp not in poses[_LIO] or stamp not in poses[_VIO]:
            counts["unpaired_pose"] += 1
            continue
        # 秒制浮点时间转回整数纳秒会引入舍入，只容许一微秒以内的差异。
        while current and current[1] < stamp - 1000:
            current = next(image_iter, None)
        if not current or abs(stamp - current[1]) > 1000:
            counts["unpaired_image"] += 1
            continue
        counts["max_time_delta_ns"] = max(counts["max_time_delta_ns"], abs(stamp - current[1]))
        gray = decode_image(current[2])
        if gray.shape != shape:
            raise ValueError("传感器图像与内参分辨率不同")
        current = next(image_iter, None)
        xyz = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
        # 传入点云采用视觉修正前的激光位姿，先逆变换回同刻 IMU，再挂到视觉后验上。
        T_world_imu = poses[_VIO][stamp]
        corrected = transform_points(T_world_imu @ inverse_transform(poses[_LIO][stamp]), xyz)
        counts["paired"] += 1
        yield make_frame(stamp, gray, camera, T_camera_imu @ inverse_transform(T_world_imu), corrected)


class HeldOutDepth:
    """仅在评测阶段统计中心帧之后第 4 至 10 帧的几何复核，绝不修改已决结果。"""

    def __init__(self):
        self.pending = []
        self.counts = Counter()

    def observe(self, frame, row):
        if row is None:
            self.pending.clear()
            return
        for old, hits, far in self.pending:
            _, hit, clear, _ = depth_evidence(old.points_world, frame)
            hits += hit
            far += clear
        if len(self.pending) == 7:
            old, hits, far = self.pending.pop(0)
            status = np.full(len(hits), 'unknown', dtype='<U8')
            status[(hits >= 2) & (far == 0)] = 'support'
            status[far >= 2] = 'anomaly'
            self.counts.update(f"{d}/{v}/{s}" for d, v, s in zip(old.geometry, old.texture, status))
        self.pending.append((row, np.zeros(len(row.geometry), int), np.zeros(len(row.geometry), int)))


def evaluate(output: Path, capture: Path | None = None, images: Path | None = None):
    """运行固定合成样例，有外部输入时同时输出逐帧逐体素证据。"""
    output.mkdir(parents=True, exist_ok=False)
    result = {"synthetic": synthetic_report()}
    if capture is not None:
        counts, joint = Counter(), Counter()
        queue = PatchWindow()
        holdout = HeldOutDepth()
        delays = []
        with (output / "observations.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("stamp_ns", "available_ns", "vx", "vy", "vz", "x", "y", "z",
                             "depth", "texture", "occluded_count", "missing_count"))
            for frame in _frames(capture, images, counts):
                row = queue.push(frame)
                holdout.observe(frame, row)
                if row is None:
                    continue
                counts["center_frames"] += 1
                delays.append((row.available_ns - row.stamp_ns) * 1e-6)
                counts["anchors"] += len(row.points_world)
                counts["occluded_views"] += int(row.occluded.sum())
                counts["missing_views"] += int(row.missing.sum())
                for p, depth, patch, occ, miss in zip(row.points_world, row.geometry,
                                                      row.texture, row.occluded, row.missing):
                    joint[f"{depth}/{patch}"] += 1
                    writer.writerow((row.stamp_ns, row.available_ns, *np.floor(p / 0.5).astype(int),
                                     *np.round(p, 6), depth, patch, occ, miss))
        if not delays:
            raise ValueError("没有连续七帧同戳的图像、位姿与点云，无法评测")
        result["replay"] = dict(counts=counts, depth_texture=joint, held_out=holdout.counts,
                                delay_ms_p50_p95=np.percentile(delays, [50, 95]).tolist())
    (output / "patches.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
