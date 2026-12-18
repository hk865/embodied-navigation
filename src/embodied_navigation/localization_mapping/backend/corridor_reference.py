"""在原始记录两端用 ArUco、对齐深度及激光核验相对位姿约定。"""

from __future__ import annotations

import struct

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from embodied_navigation.perception.m3dgr_stream import timed_points
from .registration import icp_point_to_plane
from .trajectory_metrics import fit_umeyama


_COLOR = "/camera/color/image_raw/compressed"
_DEPTH = "/camera/aligned_depth_to_color/image_raw/compressedDepth"
_LASERS = ("/livox/avia/lidar", "/livox/mid360/lidar")


def board_corners(ratio):
    """按原包 0 至 11 号标记的四角顺序建板，坐标单位为中心距。"""
    ids = np.arange(12)
    centers = np.column_stack((ids % 3 - 1., ids // 3 - 1.5, np.zeros(12)))
    offsets = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
    return (centers[:, None] + offsets * ratio / 2).reshape(-1, 3)


def _observations(reader, interval):
    """保留同头时刻且完整可见的 12 枚标记，在中心贴片取非零深度中位数。"""
    import cv2
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS1_NOETIC)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
    settings = cv2.aruco.DetectorParameters_create()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    channels = [c for c in reader.connections if c.topic in (_COLOR, _DEPTH)]
    rgb, depth = {}, {}
    total = 0
    for c, _, data in reader.messages(connections=channels, **interval):
        msg = store.deserialize_ros1(data, c.msgtype)
        timestamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if c.topic == _DEPTH:
            if msg.format != "16UC1; compressedDepth":
                raise ValueError("unexpected aligned depth format")
            depth[timestamp] = cv2.imdecode(msg.data[12:], cv2.IMREAD_UNCHANGED)
        else:
            total += 1
            gray = cv2.imdecode(msg.data, cv2.IMREAD_GRAYSCALE)
            corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary, parameters=settings)
            if ids is not None and sorted(ids.ravel()) == list(range(12)):
                rgb[timestamp] = np.asarray(corners, float).reshape(-1, 4, 2)[np.argsort(ids.ravel())]
    samples = sorted(set(rgb) & set(depth))
    if not samples:
        raise ValueError("no complete time-paired marker board")
    views = np.asarray([rgb[stamp] for stamp in samples])
    uv = np.median(views, axis=0)
    zs = []
    for x, y in np.rint(uv.mean(axis=1)).astype(int):
        patches = np.asarray([depth[t][y-7:y+8, x-7:x+8] for t in samples])
        if not patches.any():
            raise ValueError("missing aligned depth at marker center")
        zs.append(float(np.median(patches[patches > 0])) / 1000.)
    stats = dict(start_ns=samples[0], end_ns=samples[-1], paired=len(samples),
                 total_rgb=total, max_corner_std_px=float(views.std(axis=0).max()), center_z_m=zs)
    return uv.reshape(-1, 2), np.asarray(zs), stats


def _pnp(uv, intrinsics, ratio):
    """拟合板到相机的变换并保留二维残差。"""
    import cv2

    corners = board_corners(ratio)
    ok, rotation, translation = cv2.solvePnP(corners, uv, intrinsics, None)
    if not ok:
        raise ValueError("marker solvePnP failed")
    pixels = cv2.projectPoints(corners, rotation, translation, intrinsics, None)[0].reshape(-1, 2)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(rotation)[0]
    transform[:3, 3] = translation.ravel()
    return transform, (pixels - uv).ravel()


def _camera_result(views, intrinsics):
    def residual(ratio):
        return np.concatenate([_pnp(uv, intrinsics, ratio[0])[1] for uv, _, _ in views])

    fit = least_squares(residual, [0.78], bounds=(0., 1.))
    if not fit.success:
        raise ValueError("board ratio optimization failed")
    ratio = float(fit.x[0])
    poses, centers, pitches = [], [], []
    world = board_corners(ratio).reshape(12, 4, 3).mean(axis=1)
    for uv, z, stats in views:
        pose, errors = _pnp(uv, intrinsics, ratio)
        pitch = float(np.median(z / (world @ pose[2, :3] + pose[2, 3])))
        stats.update(pitch_m=pitch, per_coordinate_rmse_px=float(np.mean(errors**2)**0.5))
        center = np.column_stack((uv.reshape(12, 4, 2).mean(axis=1), np.ones(12)))
        centers.append((center @ np.linalg.inv(intrinsics).T) * z[:, None])
        poses.append(pose)
        pitches.append(pitch)
    for pose in poses:
        pose[:3, 3] *= np.median(pitches)
    _, rot, trans = fit_umeyama(*centers, with_scale=False)
    from_depth = np.eye(4)
    from_depth[:3, :3], from_depth[:3, 3] = rot, trans
    return poses[1] @ np.linalg.inv(poses[0]), from_depth, ratio


def _cloud(reader, channel, interval):
    """仅取起终各一秒的近中距点，核验可用重叠，不用估计轨迹。"""
    parts = []
    for _, _, data in reader.messages(connections=[channel], **interval):
        points, _ = timed_points(data, 16 + struct.unpack_from("<I", data, 12)[0])
        xyz = np.column_stack([points[axis] for axis in "xyz"])
        distance = np.linalg.norm(xyz, axis=1)
        parts.append(xyz[(distance > 0.5) & (distance < 30.)])
    return np.vstack(parts)


def _icp(reader, intervals, initial, laser_to_camera):
    """用相机 PnP 初始化，根据收敛状态报告各雷达的辅助检查。"""
    out = {}
    for topic, extrinsics in zip(_LASERS, laser_to_camera):
        channel = next(c for c in reader.connections if c.topic == topic)
        clouds = [_cloud(reader, channel, interval) for interval in intervals]
        inverse = np.linalg.inv(extrinsics)
        trial = inverse @ initial @ extrinsics
        steps = []
        for distance, voxel in [(0.18, 0.10), (0.08, 0.05), (0.05, 0.03)]:
            registration = icp_point_to_plane(*clouds, trial, voxel_m=voxel,
                                              max_correspondence_m=distance, use_cpp=False)
            steps.append(dict(max_distance_m=distance, voxel_size_m=voxel,
                              fitness=float(registration.fitness), converged=bool(registration.converged),
                              rmse_m=float(registration.rmse_m) if np.isfinite(registration.rmse_m) else None))
            if not registration.converged:
                break
            trial = registration.T_target_source
        sensor = dict(points=list(map(len, clouds)), steps=steps)
        if steps[-1]["converged"]:
            sensor["T_Cend_Cstart"] = (extrinsics @ trial @ inverse).tolist()
        out[topic] = sensor
    return out


def error(measured, reference):
    """同时列平移距离、旋转矩阵差的范数和 SO(3) 旋转角。"""
    rotation = measured[:3, :3].T @ reference[:3, :3]
    return dict(distance_m=float(np.linalg.norm(measured[:3, 3] - reference[:3, 3])),
                frobenius=float(np.linalg.norm(measured[:3, :3] - reference[:3, :3])),
                angle_deg=float(np.degrees(Rotation.from_matrix(rotation).magnitude())))


def _calibration(path):
    """只读官方标定里的两条激光到相机变换与彩色相机内参。"""
    import json
    import re

    text = path.read_text()
    params = {key: float(value) for key, value in re.findall(r"^\s+(fx|fy|cx|cy): ([.0-9]+)", text, re.M)}
    intrinsics = np.array([[params["fx"], 0., params["cx"]], [0., params["fy"], params["cy"]], [0., 0., 1.]])
    mounts = []
    for name in ("avia", "mid360"):
        row = next(v for v in text.splitlines() if v.startswith(f"| `{name}` → `camera` |"))
        translation, rotation = [json.loads(item.strip().strip("`")) for item in row.split("|")[2:4]]
        mount = np.eye(4)
        mount[:3, :3] = Rotation.from_matrix(np.array(rotation).reshape(3, 3)).as_matrix()
        mount[:3, 3] = translation
        mounts.append(mount)
    return intrinsics, mounts


def audit_endpoint(bag, calibration, reference):
    """先解几何，再读发布的相对变换。未读取前端轨迹。"""
    import cv2
    from rosbags.rosbag1 import Reader

    cv2.setNumThreads(1)
    intrinsics, mounts = _calibration(calibration)
    with Reader(bag) as reader:
        intervals = [{"stop": reader.start_time + 10**9}, {"start": reader.end_time - 10**9}]
        views = [_observations(reader, times) for times in intervals]
        pose, depth, ratio = _camera_result(views, intrinsics)
        lidar = _icp(reader, intervals, pose, mounts)
    lines = [s.strip() for s in reference.read_text().splitlines() if s.strip()]
    published = np.eye(4)
    published[:3, :3] = np.loadtxt(lines[:3])
    published[:3, 3] = np.loadtxt(lines[3:6])
    return dict(sensor="camera_color_optical_frame", observation_only=True,
                views=[stats for _, _, stats in views], marker_side_over_pitch=ratio,
                T_Cend_Cstart=pose.tolist(), T_Cstart_Cend=np.linalg.inv(pose).tolist(),
                center_depth_T_Cend_Cstart=depth.tolist(), center_depth_minus_pnp=error(depth, pose),
                lidar=lidar, published=published.tolist(), duration=lines[6],
                published_minus_T_Cend_Cstart=error(published, pose),
                published_minus_T_Cstart_Cend=error(published, np.linalg.inv(pose)))
