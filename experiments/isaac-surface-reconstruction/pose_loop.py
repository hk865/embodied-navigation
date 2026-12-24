"""使用顺序原生雷达做里程计，再以图像互检和点面配准验证回访边。"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import time

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, pose_difference
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.pose_graph import PoseGraph
from embodied_navigation.localization_mapping.backend.registration import icp_point_to_plane
from embodied_navigation.localization_mapping.backend.visual import VisualObservation, extract_visual_features, verify_visual

from observations import Training, read_laser, read_rgb


def register(source, target, prediction, coarse):
    """保持上一帧增量预测。首帧跨距大或回访时先作粗对准。"""
    if coarse:
        rough = icp_point_to_plane(source, target, prediction, voxel_m=.17,
                                   max_correspondence_m=.60, iterations=24)
        prediction = rough.T_target_source
    return icp_point_to_plane(source, target, prediction, voxel_m=.070,
                              max_correspondence_m=.14, iterations=16)


def summarize(result, a, b):
    """记录配准两端帧号、变换、重合率与残差。"""
    return dict(a=a, b=b, fitness=float(result.fitness), rms=float(result.rmse_m),
                converged=bool(result.converged), T=result.T_target_source.tolist())


def make_graph(initial, chain, extra):
    """用顺序里程计和额外回访边构造位姿图。"""
    graph = PoseGraph(cauchy_scale=6.)
    for i, pose in enumerate(initial):
        graph.add_node(i, pose)
    info = np.diag(1. / np.square([.006]*3+[.002]*3))
    for edge in chain + extra:
        a, b = edge["a"], edge["b"]
        graph.add_edge(a, b, np.asarray(edge["T"]), info, robust=b-a > 1)
    return graph


def nearby_returns(train, key):
    """里程计和重定位使用同一量程内的原生回波。"""
    points = read_laser(train.root, key)
    return points[np.linalg.norm(points, axis=1) < 16.]


def visual_features(train, idx, stamps, estimate, points, epoch=0):
    """相同的单帧特征用于本圈闭合和独立轨迹重定位。"""
    key = train.keys[idx]
    end, camera = stamps[key]
    gray = cv2.cvtColor(read_rgb(train.root, key), cv2.COLOR_RGB2GRAY)
    record = VisualObservation(gray, train.rig.K, np.eye(4), camera)
    frame = Keyframe((epoch, idx), end, estimate, np.eye(4), points, record)
    features = extract_visual_features(frame, feature_type="sift", max_features=1250, lidar_px_radius=8.)
    return frame, features


def match(first, second):
    """双向图像匹配后，使用绑定的激光支撑点做刚体检验。"""
    return verify_visual(second[0], first[0], feature_type="sift", source_features=second[1],
                         target_features=first[1], min_inliers=8, inlier_m=.10, ratio_threshold=.78)


def consistent(prediction, result):
    """按配准质量与相对预测的位姿偏差复核候选边。"""
    distance, angle = pose_difference(prediction, result.T_target_source)
    return result.fitness > .47 and result.rmse_m < .055 and distance < .15 and angle < .09


def solve(train, out):
    """计算顺序里程计，复核回访边并输出各阶段轨迹。"""
    def dump(name, sequence):
        atomic_write_json(out / (name+".json"), {k: p.tolist() for k, p in zip(train.keys, sequence)})

    stamps = load_json(train.root / "stamps.json")
    clouds = [nearby_returns(train, key).astype(float) for key in train.keys]
    online = [train.anchor]
    chain = []
    delta = np.eye(4)
    for i in range(1, len(clouds)):
        result = register(clouds[i], clouds[i-1], delta, i == 1)
        delta = result.T_target_source
        chain.append(summarize(result, i-1, i))
        online.append(online[-1] @ delta)
        if i % 20 == 0:
            print("顺序配准", i, np.round(online[-1][:3, 3], 3), round(result.fitness, 3), flush=True)
    dump("online", online)
    atomic_write_json(out / "chain.json", chain)

    @lru_cache(maxsize=32)
    def visual(idx):
        return visual_features(train, idx, stamps, online[idx], clouds[idx])

    revisits, local, proposals = [], [], []
    for b in range(24, len(online)):
        candidates = []
        for a in range(b-23):
            dist, angle = pose_difference(online[a], online[b])
            if dist < 1.25 and angle < .65:
                candidates.append((dist + angle, a))
        if not candidates:
            continue
        _, a = min(candidates)
        verification = match(visual(a), visual(b))
        trace = dict(a=a, b=b, matches=verification.matches, inliers=verification.inliers,
                     status=verification.status, accepted=False)
        proposals.append(trace)
        if verification.T_target_source is None:
            continue
        result = register(clouds[b], clouds[a], verification.T_target_source, True)
        if consistent(verification.T_target_source, result):
            revisits.append(summarize(result, a, b))
            trace["accepted"] = True
    atomic_write_json(out / "proposals.json", proposals)
    atomic_write_json(out / "revisits.json", revisits)

    def optimize(extra, name):
        graph = make_graph(online, chain, extra)
        stats = graph.optimize(iterations=24)
        dump(name, graph.poses)
        return stats

    closed = optimize(revisits, "closed")
    print("回访候选、通过", len(proposals), len(revisits), flush=True)
    for b in range(3, len(online)):
        a = b - 3
        relative = inverse_transform(online[a]) @ online[b]
        result = register(clouds[b], clouds[a], relative, False)
        if result.fitness > .4 and result.rmse_m < .055:
            local.append(summarize(result, a, b))
    atomic_write_json(out / "local.json", local)
    short = optimize(local, "short")
    combined = optimize(local + revisits, "combined")
    return dict(n=len(clouds), num_loop=len(revisits), num_local=len(local),
                closed=closed, short=short, combined=combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    args.out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    report = solve(Training.open(args.capture), args.out)
    report["elapsed_s"] = time.perf_counter()-start
    atomic_write_json(args.out/"graph.json", report, indent=2)
    print(report)
