"""无共同起点的回访。图像检索只给候选，用多对独立激光配准检验整条轨迹变换。"""

from __future__ import annotations

import argparse
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.registration import icp_point_to_plane
from embodied_navigation.localization_mapping.backend.visual_retrieval import (
    VisualIndex, VisualRetrievalConfig, image_descriptor,
)
from observations import Training
from pose_loop import nearby_returns, visual_features, match, register, consistent, summarize


def sample(train, poses, stride, epoch):
    """按指定间隔提取带有趟次标识的图像与激光检索特征。"""
    stamps = load_json(train.root/"stamps.json")
    for i in range(0, len(poses), stride):
        cloud = nearby_returns(train, train.keys[i]).astype(float)
        yield i, visual_features(train, i, stamps, poses[i], cloud, epoch=epoch)


def consensus(rows):
    """按不同回访帧计票，兼顾不同旧帧的支持，防止一幅图的近重复候选刷票。"""
    if not rows:
        return []
    estimates = np.array([row["map_from_local"] for row in rows])
    p = estimates[:, :3, 3]
    q = Rotation.from_matrix(estimates[:, :3, :3]).as_quat()
    distance = np.linalg.norm(p[:, None]-p, axis=2)
    compatible = (distance <= .15) & (np.abs(q @ q.T) >= np.cos(.04/2))
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["fitness"], rows[i]["rms"]))
    votes = []
    for neighbors in compatible:
        seen_a, seen_b, keep = set(), set(), []
        for j in order:
            a, b = rows[j]["a"], rows[j]["b"]
            if neighbors[j] and a not in seen_a and b not in seen_b:
                seen_a.add(a)
                seen_b.add(b)
                keep.append(j)
        votes.append(keep)
    best = max(votes, key=len)
    if len(best) < 3:
        return []
    if any(len(g) >= len(best) and not set(best).intersection(g) for g in votes):
        return []
    return best


def mean_transform(rows, ids):
    """对选定的一致变换求平均位姿。"""
    values = np.array([rows[i]["map_from_local"] for i in ids])
    pose = np.eye(4)
    pose[:3, 3] = np.median(values[:, :3, 3], axis=0)
    pose[:3, :3] = Rotation.from_matrix(values[:, :3, :3]).mean().as_matrix()
    return pose


def align(primary, secondary, target, local, stride):
    """用图像提议与多对激光配准共同确定跨趟变换。"""
    config = VisualRetrievalConfig(feature_type="sift", max_features=1250, lidar_px_radius=8., candidates=8)
    index = VisualIndex(config)
    old = dict(sample(primary, target, stride, 0))
    for frame, desc in old.values():
        index.add(frame, precomputed=(image_descriptor(frame, config, features=desc), desc))
    status, accepted = Counter(), []
    for b, current in sample(secondary, local, stride, 1):
        frame, desc = current
        query = image_descriptor(frame, config, features=desc)
        if query is None:
            status["no_descriptor"] += 1
            continue
        for (_, a), score in index.query(frame, precomputed_desc=query):
            verification = match(old[a], current)
            status[verification.status] += 1
            prediction = verification.T_target_source
            if prediction is None:
                continue
            result = register(frame.points_lidar, old[a][0].points_lidar, prediction, True)
            if not consistent(prediction, result):
                continue
            t = target[a] @ result.T_target_source @ inverse_transform(local[b])
            accepted.append(dict(**summarize(result, a, b), distance=score, inliers=verification.inliers,
                                 map_from_local=t.tolist()))
    keep = consensus(accepted)
    return dict(proposals=dict(status), verified=accepted, votes=keep, target_frames=len(old),
                stride=stride, candidates=config.candidates)


def cloud(train, poses, start=0):
    """每四帧抽一帧，四组采样之间没有共用的原始扫描。"""
    return np.vstack([transform_points(poses[i], nearby_returns(train, train.keys[i]))
                      for i in range(start, len(poses), 4)])


def descriptors(train, poses, group, pitch):
    """在指定网格间距下为选中点云计算配准描述子。"""
    import open3d as o3d

    points = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(cloud(train, poses, group)))
    down = points.voxel_down_sample(pitch)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=pitch*2.5, max_nn=40))
    down.orient_normals_towards_camera_location(np.median(poses[group::4, :3, 3], axis=0))
    values = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=pitch*5, max_nn=100))
    return down, values


def geometry_only(primary, secondary, target, local):
    """不使用相机检索。各组独立进行局部几何描述子匹配、刚体假设和点面验证。"""
    import open3d as o3d

    pitch = .095
    limit = pitch*1.5
    reg = o3d.pipelines.registration
    reports, accepted = [], []
    for group in range(4):
        ref, ft = descriptors(primary, target, group, pitch)
        src, fs = descriptors(secondary, local, group, pitch)
        o3d.utility.random.seed(67+group)
        estimation = reg.TransformationEstimationPointToPoint(False)
        checks = [reg.CorrespondenceCheckerBasedOnEdgeLength(.9), reg.CorrespondenceCheckerBasedOnDistance(limit)]
        coarse = reg.registration_ransac_based_on_feature_matching(
            src, ref, fs, ft, True, limit, estimation, 3, checks, reg.RANSACConvergenceCriteria(100000, .999))
        result = icp_point_to_plane(np.asarray(src.points), np.asarray(ref.points), coarse.transformation,
                                    max_correspondence_m=limit, voxel_m=pitch, iterations=20)
        row = dict(**summarize(result, group, group), coarse=coarse.transformation.tolist(), score=coarse.fitness)
        reports.append(row)
        if result.fitness > .47 and result.rmse_m < .055:
            accepted.append(dict(**row, map_from_local=row["T"]))
        print("子地图", group, len(ref.points), len(src.points), result.fitness, result.rmse_m, flush=True)
    return dict(proposals=len(reports), steps=reports, step=pitch, verified=accepted, votes=consensus(accepted))


def launch(args):
    """执行无共同起点的复访配准并保存检验记录。"""
    ref = Training.open(args.primary)
    other = Training.open(args.secondary)
    poses = ref.poses(args.reference)
    local = other.poses(args.local)
    if not np.allclose([other.anchor, local[0]], np.eye(4), atol=1.e-8, rtol=0.):
        raise ValueError("回访轨迹必须从自己的局部坐标系起步")
    if args.method == "fpfh":
        result = geometry_only(ref, other, poses, local)
    else:
        result = align(ref, other, poses, local, args.stride)
    result["method"] = args.method
    args.out.mkdir(parents=True, exist_ok=False)
    result["inputs"] = [sha256_file(file) for file in (args.reference, args.local)]
    rows, winners = result["verified"], result["votes"]
    print(result["proposals"], "通过几何检验", len(rows), "互异帧", len(winners), flush=True)

    def save(name, estimate):
        atomic_write_json(args.out/(name+".json"), {k: v.tolist() for k, v in zip(other.keys, estimate @ local)})

    if args.method == "sift" and rows:
        best = max(rows, key=lambda r: r["inliers"])
        save("single", np.array(best["map_from_local"]))
    if winners:
        initial = mean_transform(rows, winners)
        save("consensus", initial)
        update = icp_point_to_plane(cloud(other, local), cloud(ref, poses), initial,
                                    max_correspondence_m=.065, iterations=12, voxel_m=.048)
        result["update"] = summarize(update, 0, 1)
        save("refined", update.T_target_source)
    atomic_write_json(args.out/"registration.json", result, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for spec in ("primary", "secondary", "reference", "local", "out"):
        parser.add_argument(spec, type=Path)
    parser.add_argument("--method", choices=("sift", "fpfh"), default="sift")
    parser.add_argument("--stride", type=int, default=5)
    cv2.setNumThreads(3)
    launch(parser.parse_args())
