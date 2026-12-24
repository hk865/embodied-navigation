"""用相互独立的扫描检查平面优化后的残余错位，首帧固定。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.registration import (
    MIN_POINTS, estimate_normals, plane_correspondences, voxel_downsample,
)
from map_localization import equations, plane_rows
from observations import Training, inside, read_laser


def align_to_map(points, initial, target, normals, tree, pitch):
    """小尺度局部更新。用点面稳健核抑制边缘与错层，原有位置和姿态限制无约束方向。"""
    pose = initial.copy()
    local = voxel_downsample(points, pitch)
    prior = np.diag(1./np.square([.006]*3+[.002]*3))
    offset = np.zeros(6)
    for _ in range(6):
        moved = transform_points(pose, local)
        p, residual, n = plane_correspondences(moved, target, normals, tree, pitch*1.6)
        if len(p) < MIN_POINTS:
            raise ValueError("跨扫配准的支持不足")
        jac = plane_rows(p-pose[:3, 3], n)
        lhs, rhs, _ = equations(jac, residual, .003)
        step = -np.linalg.solve(lhs+prior, rhs+prior@offset)
        pose[:3, 3] += step[:3]
        pose[:3, :3] = se3_exp(step)[:3, :3] @ pose[:3, :3]
        offset += step
        if np.linalg.norm(step) < 2.e-6:
            break
    return pose, len(p), float(np.median(np.abs(residual)))


def cross(training, poses, pitch):
    """奇偶交替的扫描组成两个子图，在对侧的冻结表面中分别配准。"""
    n = len(poses)
    clouds = [read_laser(training.root, key).astype(float) for key in training.keys]
    refined = poses.copy()
    rows = {}
    for group in (0, 1):
        maps = []
        for j in range(1-group, n, 2):
            world = transform_points(poses[j], clouds[j])
            maps.append(world[inside(world, training.region)])
        target = voxel_downsample(np.concatenate(maps), pitch)
        tree = cKDTree(target)
        normals = estimate_normals(target, tree)
        for j in range(group, n, 2):
            pose, count, median = align_to_map(clouds[j], poses[j], target, normals, tree, pitch)
            refined[j] = pose
            rows[training.keys[j]] = dict(n=count, median_mm=median*1000.)
    gauge = poses[0] @ np.linalg.inv(refined[0])
    return gauge @ refined, dict(gauge=gauge.tolist(), matches=rows)


def run(capture, poses, dest, pitch):
    """使用独立扫描测量平面精化后的残余错位。"""
    training = Training.open(capture)
    result, report = cross(training, training.poses(poses), pitch)
    atomic_write_json(dest, {k: p.tolist() for k, p in zip(training.keys, result)})
    atomic_write_json(dest.with_suffix(".receipt.json"), dict(pitch=pitch, source=sha256_file(poses), **report), indent=2)
    print(dest.name, np.median([m["median_mm"] for m in report["matches"].values()]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "poses", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pitch", type=float, default=.046)
    run(**vars(cli.parse_args()))
