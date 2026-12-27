"""把社区传感器解码到机身系，按实测地面构造三态占据切片。"""

from dataclasses import dataclass

import numpy as np

from embodied_navigation.localization_mapping.backend.floor_plane import detect_floor_plane
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import (
    map_points_to_base, message_stamp_ns, rotation_from_quaternion_xyzw, verify_same_stage_pair,
)
from embodied_navigation.simulation.dynanav.waypoint_client import (
    OccupancyGrid, _decode_native_deskewed_cloud, cloud_to_xyz,
)


GRID_SIDE = 192


@dataclass(frozen=True)
class StreetMeasurement:
    """同步观测。点已变到本体前左上系，向上初值来自测量或定位器。"""

    stamp_ns: int
    rgb8: np.ndarray
    xyz_m: np.ndarray
    up_body: np.ndarray


def _color(rgb, frame):
    if rgb.encoding != "rgb8" or rgb.header.frame_id != frame or rgb.step != rgb.width * 3:
        raise ValueError("相机必须发布约定光学坐标系下的紧排彩色图")
    return np.frombuffer(rgb.data, dtype=np.uint8).reshape(rgb.height, rgb.width, 3)


def lio_measurement(rgb, cloud, odometry, imu_mount_xyz):
    """只使用原生去畸变点与同戳同阶段位姿。外参为标定值，绝不再用导航位姿变换一次。"""
    stamp = message_stamp_ns(rgb)
    if stamp != message_stamp_ns(cloud):
        raise ValueError("相机与去畸变测量不同步")
    verify_same_stage_pair(cloud_frame=cloud.header.frame_id, pose_frame=odometry.header.frame_id,
                           child_frame=odometry.child_frame_id, cloud_stamp_ns=stamp,
                           pose_stamp_ns=message_stamp_ns(odometry), expected_map_frame="dynanav_lio_map",
                           expected_child_frame="go2_imu", stage="LIO")
    # 原生解码器按小端紧排浮点解析，阻止外部包通过偏移重叠或行填充混入未声明字段。
    offsets = [(f.name, f.offset, f.datatype, f.count) for f in cloud.fields]
    layout = zip(("x", "y", "z", "normal_x", "normal_y", "normal_z", "intensity", "curvature"),
                 (0, 4, 8, 16, 20, 24, 32, 36))
    if (offsets != [(name, off, 7, 1) for name, off in layout] or cloud.is_bigendian
            or cloud.height != 1 or cloud.row_step != cloud.width * cloud.point_step
            or cloud.point_step < 40 or cloud.row_step != len(cloud.data)):
        raise ValueError("原生去畸变点布局不符")
    xyz, _, _ = _decode_native_deskewed_cloud(cloud)
    p, q = odometry.pose.pose.position, odometry.pose.pose.orientation
    quat = [q.x, q.y, q.z, q.w]
    body = map_points_to_base(xyz, [p.x, p.y, p.z], quat, imu_mount_xyz)
    up = rotation_from_quaternion_xyzw(quat)[2]
    return StreetMeasurement(stamp, _color(rgb, "go2_camera_optical"), body, up)


def street_measurement(rgb, lidar, imu):
    """仅取白名单原始消息，不接受实例分割、语义点云、相机外部位姿等特权字段。"""
    stamp = message_stamp_ns(rgb)
    if not (message_stamp_ns(lidar) == message_stamp_ns(imu) == stamp):
        raise ValueError("同一观测的时间戳不一致")
    if lidar.header.frame_id != "street_rig" or imu.header.frame_id != "street_rig":
        raise ValueError("街区传感器坐标系或图像格式不符")
    layout = [(f.name, f.offset, f.datatype, f.count) for f in lidar.fields]
    if (layout != [(key, i * 4, 7, 1) for i, key in enumerate(("x", "y", "z", "intensity"))]
            or lidar.height != 1 or lidar.is_bigendian or lidar.point_step != 16
            or len(lidar.data) != lidar.width * 16):
        raise ValueError("预期紧排彩色图和单行小端非语义点云")
    color = _color(rgb, "street_camera_optical")
    a = imu.linear_acceleration
    return StreetMeasurement(stamp, color, cloud_to_xyz(lidar), np.array([a.x, a.y, a.z]))


def _level(up):
    """向前轴在估计地面上的投影决定航向，不依赖世界航向。"""
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or norm == 0:
        return None
    z = up / norm
    y = np.cross(z, [1.0, 0.0, 0.0])
    if np.linalg.norm(y) < 1e-6:
        return None
    y /= np.linalg.norm(y)
    return np.stack((np.cross(y, z), y, z))


def local_slice(xyz_m, up_body, resolution_m=0.10):
    """未知为负一，地面回波为零，障碍回波为一。不沿射线填空，不生成通行许可。"""
    points = np.asarray(xyz_m)
    up = np.asarray(up_body, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or up.shape != (3,):
        raise ValueError("只接受三维坐标和三维竖直初值")
    points = points[np.isfinite(points).all(axis=1)]
    side = GRID_SIDE
    cells = np.full((side, side), -1, dtype=np.int8)
    hint = _level(up)
    if hint is None:
        return cells
    # 允许驻足抬头读店招。需要雷达平面独立通过跨度、倾角与残差筛选。
    floor = detect_floor_plane(points, hint, max_body_tilt_deg=35, max_radius_m=side * resolution_m / 2)
    if floor is None:
        return cells
    grid = OccupancyGrid(resolution_m=resolution_m, max_range_m=side * resolution_m / 2,
                         pose_floor_tolerance_m=0.055, min_obstacle_height_m=0.08)
    grid.add_points(points @ _level(floor.normal_body).T, [0, 0, -floor.height_below_body_m], 0)
    for (ix, iy), value in grid.cells.items():
        row, col = side // 2 - 1 - ix, side // 2 - 1 - iy
        if 0 <= row < side and 0 <= col < side:
            cells[row, col] = value
    return cells
