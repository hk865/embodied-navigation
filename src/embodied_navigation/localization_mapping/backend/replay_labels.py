"""把首遍窗口的动态候选恢复为去畸变后的采样点，在离线第二遍按局部几何匹配。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry import transform_points
from embodied_navigation.common.geometry.rigid import as_transform, inverse_transform
from embodied_navigation.localization_mapping.semantic_mapping.slam_reconstruction import odometry_pose

from .visibility_replay import read_messages, window_centers


def lidar_labels(points_world, world_imu, imu_lidar):
    """使用生成首遍点的同一时刻 LIO 锚，排除视觉后验带来的非刚性错位。"""
    return transform_points(inverse_transform(world_imu @ imu_lidar), points_world)


def export_replay_labels(capture: Path, output: Path):
    """只导出动态候选，保持每帧独立，不携带首遍位姿、地图或真值。"""
    import yaml
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points_numpy

    params = yaml.safe_load((capture / "frontend.yaml").read_text())["/**"]["ros__parameters"]
    publish = params["publish"]
    calib = params["extrin_calib"]
    imu_lidar = np.eye(4)
    imu_lidar[:3, :3] = np.reshape(calib["extrinsic_R"], (3, 3))
    imu_lidar[:3, 3] = calib["extrinsic_T"]
    imu_lidar = as_transform(imu_lidar)
    lio, vio = "/aft_mapped_to_init", "/post_vio_odometry"
    poses = {}
    last_vio = None
    for topic, stamp, msg in read_messages(capture / "output", {lio: Odometry, vio: Odometry}):
        if topic == vio:
            last_vio = stamp
            continue
        pose = odometry_pose(msg, map_frame=publish["odom_frame"], sensor_frame=publish["child_frame"])
        if pose.error:
            raise ValueError(pose.error)
        poses[stamp] = pose.transform
    lidar = list(poses)
    if not lidar or not last_vio:
        raise ValueError("首遍缺失激光或视觉里程计")
    centers = window_centers(lidar if lidar[-1] == last_vio else lidar[:-1])
    labels = {}
    for _, stamp, msg in read_messages(capture / "output", {"/dynanav/slam/window_dynamic": PointCloud2}):
        if stamp not in poses or msg.header.frame_id != publish["odom_frame"]:
            raise ValueError("动态点云与首遍激光位姿不匹配")
        points = read_points_numpy(msg, field_names=["x", "y", "z"])
        if not np.isfinite(points).all():
            raise ValueError("动态候选点坐标无效")
        labels[stamp] = lidar_labels(points, poses[stamp], imu_lidar)
    if not labels or list(labels) != centers:
        raise ValueError("首遍动态标签中心帧不完整")
    count = sum(map(len, labels.values()))
    with output.open("x") as f:
        f.write(f"LIDAR_LOCAL_METERS {len(labels)} {count}\n")
        for stamp, points in labels.items():
            f.write(f"{stamp} {len(points)}\n")
            np.savetxt(f, points, fmt="%.9g")
    return dict(frames=len(labels), labels=count, first_ns=centers[0], last_ns=centers[-1])
