"""移动八段的传感器输入、首发轨迹截点和逐束时空配对。

扫描格式与截点规则移植自 08b4814 的 livo-isaac-walk/motion/dataset.py
和 livo-motion-segmentation/infer.py。估计输入只使用雷达、实际相机时刻、
标定和激光首发轨迹。后者可能已包含此前图像的影响。
"""

from __future__ import annotations

from collections.abc import Iterator
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np

from embodied_navigation.common.geometry.rigid import (
    as_transform,
    inverse_transform,
    pose_transform,
    transform_points,
    validate_rotation,
)
from embodied_navigation.localization_mapping.backend.baseline_benchmark import load_tum_trajectory
from embodied_navigation.localization_mapping.midterm_map import RawRayFrame
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory


_HEADER = struct.Struct("<qI")
_POINT = np.dtype([("xyz", "<f4", 3), ("ns", "<u4"), ("ch", "<u2")])
_SWEEP_NS = 100_000_000
_START_NS = 1_000_000_000
_SCANS = 130


@dataclass(frozen=True)
class PairedScan:
    """点与射线起点在拍照时刻的雷达系，点号及距离掩码沿用扫描原序。"""

    meta: dict
    frame: RawRayFrame
    valid: np.ndarray
    T_cam_odom: np.ndarray
    image_path: Path


def scans(root: Path) -> Iterator[tuple[int, np.ndarray]]:
    """顺序读取原始整扫，拒绝缺包、截断、错误线号和越界束时。"""
    with (root / "cloud.bin").open("rb") as stream:
        for index in range(_SCANS):
            header = stream.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise EOFError(f"扫描头缺失或截断，帧 {index}")
            start, count = _HEADER.unpack(header)
            if start != _START_NS + index * _SWEEP_NS or not 0 < count <= 32 * 1024:
                raise ValueError(f"扫描时间或点数与录制格式不符，帧 {index}")
            cloud = np.fromfile(stream, dtype=_POINT, count=count)
            if len(cloud) != count:
                raise EOFError(f"扫描点截断，帧 {index}")
            times = cloud["ns"]
            if (times[-1] >= _SWEEP_NS or np.any(times[1:] < times[:-1])
                    or np.any(cloud["ch"] >= 32)):
                raise ValueError(f"扫描内束时或线号错误，帧 {index}")
            yield start, cloud
        if stream.read(1):
            raise ValueError("扫描文件尾部有额外数据")


def _images(root: Path) -> list[tuple[int, str]]:
    with (root / "images.csv").open(newline="", encoding="utf-8") as stream:
        images = [(int(row["stamp_ns"]), row["path"]) for row in csv.DictReader(stream)]
    if len(images) != _SCANS:
        raise ValueError("图像索引未覆盖全部扫描")
    for index, (actual, path) in enumerate(images):
        # 文件名保留扫末名义时刻。走廊有一张图像实际晚一个 60 Hz 渲染步。
        nominal = _START_NS + (index + 1) * _SWEEP_NS
        if path != f"images/{nominal}.jpg" or actual - nominal not in (0, round(1e9 / 60)):
            raise ValueError(f"图像与扫描错位，帧 {index}")
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    return images


def _trajectory(path: Path, images: list[tuple[int, str]]) -> tuple[Se3Trajectory, np.ndarray]:
    # 公共读取器会排序去重，先从源文件确认没有乱序、重复或退化四元数。
    raw = np.loadtxt(path, ndmin=2)
    if (raw.shape != (_SCANS - 4, 8) or not np.isfinite(raw).all()
            or np.any(np.linalg.norm(raw[:, 4:], axis=1) < 1e-12)):
        raise ValueError("激光首发轨迹缺行或位姿损坏")
    times_ns = np.rint(raw[:, 0] * 1e9).astype(np.int64)
    if not np.array_equal(times_ns, [stamp for stamp, _ in images[3:-1]]):
        raise ValueError("激光首发时间与实际拍摄时刻不一致")
    times, positions, xyzw = load_tum_trajectory(path)
    poses = [(t, pose_transform(p, q[[3, 0, 1, 2]])) for t, p, q in zip(times, positions, xyzw)]
    return Se3Trajectory(poses, max_boundary_pad_s=0.0), times_ns


def _extrinsics(root: Path) -> tuple[np.ndarray, np.ndarray]:
    calib = json.loads((root / "calib.json").read_text(encoding="utf-8"))
    body_lidar = as_transform(np.asarray(calib["imu_T_lidar"]).reshape(4, 4), "imu_T_lidar")
    validate_rotation(body_lidar[:3, :3], "imu_T_lidar")
    cam_lidar = np.eye(4)
    cam_lidar[:3, :3] = validate_rotation(np.asarray(calib["Rcl"]).reshape(3, 3), "Rcl")
    cam_lidar[:3, 3] = np.asarray(calib["Pcl"]).reshape(3)
    return body_lidar, as_transform(cam_lidar, "T_cam_lidar")


def iter_paired(source: Path, name: str) -> Iterator[PairedScan]:
    """将整扫变换至真实图像时刻，只用当时及之前首发位姿，按下一整包边界模拟释放。"""
    root = (source / "input" / name).resolve()
    images = _images(root)
    trajectory, pose_ns = _trajectory(source / "results" / name / "ref" / "aft_mapped_to_init.tum", images)
    body_lidar, cam_lidar = _extrinsics(root)
    offset = 0
    for frame_id, (start, cloud) in enumerate(scans(root)):
        begin, offset = offset, offset + len(cloud)
        end = start + _SWEEP_NS
        release = end + _SWEEP_NS
        index = np.searchsorted(pose_ns, end)
        if start < pose_ns[0] or index == len(pose_ns):
            continue
        image_ns, path = images[frame_id]
        cutoff = int(pose_ns[index])
        if cutoff != image_ns or cutoff >= release:
            raise ValueError(f"整扫、图像与首发姿态不能因果配对，帧 {frame_id}")
        prefix = trajectory.causal_view(cutoff / 1e9)
        odom_body = prefix.pose_at(image_ns / 1e9)
        lidar_odom = inverse_transform(odom_body @ body_lidar)
        beam_ns = start + cloud["ns"].astype(np.int64)
        beam_poses = prefix.poses_at(beam_ns / 1e9)
        # 保留每束采样时的射线起点。刚性外参的平移会随机体旋转。
        rotation = beam_poses[:, :3, :3]
        origins = np.einsum("nij,j->ni", rotation, body_lidar[:3, 3]) + beam_poses[:, :3, 3]
        xyz = cloud["xyz"].astype(np.float64)
        ranges = np.linalg.norm(xyz, axis=1)
        valid = np.isfinite(ranges) & (ranges > 0.0) & (ranges <= 30.0)
        xyz[~np.isfinite(ranges) | (ranges == 0.0)] = np.nan
        points = origins + np.einsum("nij,nj->ni", rotation, xyz @ body_lidar[:3, :3].T)
        frame = RawRayFrame(
            frame_id=frame_id, stamp_ns=image_ns, submap_id="s0",
            T_odom_body=odom_body, T_body_lidar=body_lidar,
            points_lidar=transform_points(lidar_odom, points),
            ray_origins_lidar=transform_points(lidar_odom, origins),
            point_time_offsets_ns=beam_ns - image_ns, image_ref=path,
        )
        meta = dict(frame_id=frame_id, offset=begin, count=len(cloud), start_ns=start, end_ns=end,
                    image_ns=image_ns, pose_ns=cutoff, release_ns=release, image_path=path)
        yield PairedScan(meta, frame, valid, cam_lidar @ lidar_odom, root / path)
