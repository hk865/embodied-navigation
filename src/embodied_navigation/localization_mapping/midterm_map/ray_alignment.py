"""将原始激光束的起点和回波同步变换到统一参考时刻的雷达系。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory

from .types import RawRayFrame


def deskew_sensor_frame(frame: RawRayFrame, trajectory: Se3Trajectory) -> RawRayFrame:
    """将各自在采样时刻雷达系中的射线对齐到 frame.stamp_ns。

    帧位姿是参考时刻的机体位姿，束时是相对它的有符号纳秒偏移。
    配对图像时以曝光时刻为参考，图像消息原戳只用于溯源。
    保留原始点序、无效回波和量程掩码对应关系，不做体素合并或运动分类。
    """
    if frame.ray_source != "sensor":
        raise ValueError("仅原始传感器射线允许去畸变")
    offsets = frame.point_time_offsets_ns
    if offsets is None or np.any(offsets > 0):
        raise ValueError("原始射线必须有逐束时间，且不能晚于参考时刻")

    # 在整数域判断未来束。轨迹两端不允许用最近位姿冒充缺失的采样。
    prefix = trajectory.causal_view(frame.stamp_ns / 1e9)
    prefix.max_boundary_pad_s = 0.0
    beam_poses = prefix.poses_at((frame.stamp_ns + offsets) / 1e9)
    body_lidar = frame.T_body_lidar
    lidar_odom = inverse_transform(frame.T_odom_body @ body_lidar)
    rotation = beam_poses[:, :3, :3]
    # 雷达安装杆臂随机体旋转。先求每束采样时刻的雷达中心，
    # 再把射线起点与回波分别从该时刻雷达系转到里程计系。
    centers = np.einsum("nij,j->ni", rotation, body_lidar[:3, 3]) + beam_poses[:, :3, 3]

    def align(xyz: np.ndarray) -> np.ndarray:
        """对公共起点、逐束起点和回波使用同一组刚体变换。"""
        rotated = xyz @ body_lidar[:3, :3].T
        world = centers + np.einsum("nij,nj->ni", rotation, np.broadcast_to(rotated, centers.shape))
        return transform_points(lidar_odom, world)

    return replace(
        frame, points_lidar=align(frame.points_lidar),
        ray_origins_lidar=align(frame.ray_origins_lidar), ray_source="deskewed",
    )
