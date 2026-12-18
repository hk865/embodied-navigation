"""静态重访的解析走廊、留出视角和真实点云输入，评分标签仅向评测器提供。"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.perception.dynamic_slam_ablation import (
    ray_aabb_intersect, ray_static_scene_dist, make_pose,
)


@dataclass
class Sequence:
    case: str
    seed: int
    scans: list
    timestamps: np.ndarray
    position: np.ndarray
    rotation: np.ndarray | None = None
    dynamic: list | None = None
    validation: np.ndarray | None = None
    cdr_hash: str | None = None

    @property
    def digest(self):
        digest = sha256(self.timestamps.tobytes())
        for cloud in self.scans:
            digest.update(np.int64(len(cloud)).tobytes())
            digest.update(cloud.tobytes())
        return digest.hexdigest()


CASES = ("still", "motion", "wall", "cross", "large", "weak", "column")
SEEDS = (31, 53, 79)
STARTS = (0, 700)


def _rays(width):
    az, el = np.meshgrid(np.linspace(-1.34, 1.34, width), np.linspace(-0.55, 0.48, width // 3))
    return np.column_stack([(np.cos(el) * np.cos(az)).ravel(),
                            (np.cos(el) * np.sin(az)).ravel(), np.sin(el).ravel()])


def _actor(case, t):
    # 大刚体在首帧已入场，专门检验错误速度锁定。
    if case == "large":
        return np.array([1.9 + 0.66*t, 0, 1.2]), np.array([0.25, 1.4, 1.2])
    if case == "cross":
        return np.array([2.4, -2.53 + 2.1*t, 0.91]), np.array([0.22, 0.28, 0.91])
    if case == "wall":
        return np.array([1.8 + 0.12*t, 2.58, 0.9]), np.array([0.26, 0.16, 0.9])
    return None


def _render(pose, rays, corridor, actor=None, rng=None):
    directions = rays @ pose[:3, :3].T
    origins = np.broadcast_to(pose[:3, 3], directions.shape)
    if corridor == "weak":
        # 无端墙的长走廊，沿 x 几乎不可观测。
        side = np.abs(directions[:, 1])
        depth = np.minimum(2.8 / np.maximum(side, 1e-9), 1.2 / np.maximum(np.abs(directions[:, 2]), 1e-9))
    else:
        depth = ray_static_scene_dist(origins, directions)
        if corridor == "column":
            column = ray_aabb_intersect(origins, directions, np.array([2.1, 0.7, 0]),
                                        np.array([2.38, 0.92, 1.9]))
            depth = np.minimum(depth, column)
    moving = np.zeros(len(depth), bool)
    if actor:
        center, extent = actor
        distance = ray_aabb_intersect(origins, directions, center - extent, center + extent)
        moving = distance < depth
        depth = np.minimum(depth, distance)
    ok = depth < 18
    ranges = depth[ok]
    if rng is not None:
        ranges += rng.normal(0, 0.008, len(ranges))
    return rays[ok] * ranges[:, None], moving[ok]


def synthetic(case, seed):
    times = np.arange(24) / 10
    rays = _rays(84)
    rng = np.random.default_rng(seed)
    scans, labels, poses, validation = [], [], [], []
    weak = case == "weak"
    for t in times:
        progress = max(t - 0.6, 0) if case == "still" else t
        yaw = 0 if weak else 0.04 * np.sin(progress)
        pose = make_pose((0.36 * progress, 0, 1.2), yaw)
        pts, moving = _render(pose, rays, case, _actor(case, t), rng)
        poses.append(pose)
        scans.append(pts)
        labels.append(moving)
    origin = inverse_transform(poses[0])
    relative = origin @ np.array(poses)
    for x in np.linspace(0.075, 0.795, 5):
        pose = make_pose((x, 0.0 if weak else 0.065, 1.2), -0.025)
        pts, _ = _render(pose, _rays(246), case)
        validation.append(transform_points(origin @ pose, pts))
    return Sequence(case, seed, scans, times, relative[:, :3, 3], relative[:, :3, :3],
                    labels, np.concatenate(validation))


def dynamic03(root, start):
    """按序号读取原始雷达帧，统一保留每帧至多 2200 点。"""
    import rosbag2_py as rb
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points_numpy

    bag = root / "sensors_livo_10hz_mcap"
    reader = rb.SequentialReader()
    reader.open(rb.StorageOptions(uri=str(bag), storage_id="mcap"), rb.ConverterOptions("", ""))
    reader.set_filter(rb.StorageFilter(topics=["/livox/mid360/points"]))
    digest = sha256()
    scans, times = [], []
    for index in range(start + 60):
        _, payload, _ = reader.read_next()
        if index < start:
            continue
        digest.update(payload)
        msg = deserialize_message(payload, PointCloud2)
        t = msg.header.stamp
        times.append(t.sec + t.nanosec * 1e-9)
        xyz = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
        radius = np.linalg.norm(xyz, axis=1)
        valid = xyz[(radius > 0.7) & (radius < 25)]
        scans.append(valid[np.linspace(0, len(valid)-1, min(2200, len(valid)), dtype=int)].astype(float))
    gt = np.loadtxt(root / "gt.tum")
    idx = np.searchsorted(gt[:, 0], times).clip(1, len(gt)-1)
    mask = (gt[idx, 0] - gt[idx-1, 0] <= 0.25) & (gt[idx-1, 0] <= times) & (times <= gt[idx, 0])
    position = np.column_stack([np.interp(times, gt[:, 0], column) for column in gt[:, 1:4].T])
    position[~mask] = np.nan
    return Sequence(f"Dynamic03_{start}", 0, scans, np.array(times), position, cdr_hash=digest.hexdigest())
