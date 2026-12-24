"""独立的物件划分对照。只在几何完成后读取通用掩码，不回写轨迹或几何。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import (
    ObjectMeshConfig, cluster_foreground_objects, separate_foreground_objects,
)
from observations import Training
from surface_mesh import FirstReturn, load
from surface_adjust import unit


def components(points, labels, scale):
    """只在同类候选内做体素连通，比较组输入同一片前景的单一类别。"""
    cfg = ObjectMeshConfig(cluster_voxel_m=scale, min_cluster_points=12, min_object_height_m=.006,
                           min_object_span_m=.035, max_object_span_m=7.)
    result = np.zeros(len(points), dtype=np.int32)
    names = ["unknown"]
    for cls in np.unique(labels):
        if not cls:
            continue
        ids = np.flatnonzero(labels == cls)
        for group in cluster_foreground_objects(points[ids], cfg):
            result[ids[group]] = len(names)
            names.append(str(cls))
    return result, names


def pool_masks(train, poses, root, mesh, step, evidence=None):
    """每个可见面在一个视角只记一次，防止近景像素数垄断投票。"""
    source = load_json(root/"predictions.json")
    if source["training"] != sha256_file(train.root/"training.json"):
        raise ValueError("实例预测与建模输入不一致")
    rays = train.rig.rays(step)
    bvh = FirstReturn(mesh)
    classes = sorted(source["classes"])
    pool = np.zeros((len(classes), mesh.num_faces), dtype=np.float32)
    views = np.zeros(mesh.num_faces, dtype=np.int32)
    for key, pose in zip(train.keys, poses):
        if key not in source["predictions"]:
            continue
        prediction = source["predictions"][key]
        with np.load(root/(key+".npz")) as arrays:
            masks = np.unpackbits(arrays["masks"], axis=2, count=train.rig.width)
        face = bvh.cast(pose, rays)[1]
        valid = face >= 0
        visible = np.unique(face[valid])
        views[visible] += 1
        vote = np.zeros(len(valid), dtype=np.float32)
        winner = np.zeros(len(valid), dtype=np.int32)
        # 掩码交叠时按检测置信度竞争，避免同一像素同时归入桌子和杯子。
        projected = []
        for mask, name, score in zip(masks, prediction["labels"], prediction["scores"]):
            selection = mask[::step, ::step].ravel().astype(bool)
            support = valid & selection
            if support.sum() < .20*selection.sum():
                continue
            if evidence is not None:
                projected.append((name, score, np.unique(face[support])))
            idx = support & (vote < score)
            winner[idx] = classes.index(name)
            vote[idx] = score
        if evidence is not None:
            evidence.append((visible, projected))
        selected = valid & (vote > 0.)
        combined = winner[selected]*mesh.num_faces + face[selected]
        ids, inv = np.unique(combined, return_inverse=True)
        best = np.zeros(len(ids), np.float32)
        np.maximum.at(best, inv, vote[selected])
        pool.reshape(-1)[ids] += best
    return classes, pool, views


def classify(classes, votes, views, fg):
    """空白墙面或未识别任何类别时只保留几何，不凭空为未知面指定名称。"""
    if not classes:
        return np.full(len(fg), ""), np.zeros(len(fg))
    rank = votes.argmax(0)
    score = votes.max(0)
    confidence = score/np.maximum(views, 1)
    strong = fg & (score >= 1.25) & (confidence >= .18)
    return np.where(strong, np.asarray(classes)[rank], ""), confidence


def group(args):
    """在几何冻结后用预测掩码划分物件，保持几何和轨迹不变。"""
    cv2.setNumThreads(2)
    train = Training.open(args.capture)
    mesh = load(args.mesh)
    out = args.out
    out.mkdir(exist_ok=False)
    xyz = mesh.vertices[mesh.faces]
    centers = xyz.mean(1)
    a, b, c = xyz.transpose(1, 0, 2)
    normals = unit(np.cross(b-a, c-a))
    cfg = ObjectMeshConfig(floor_strip_above_m=.035, ceiling_strip_below_m=.10,
                           wall_plane_tol_m=.025, wall_min_height_m=1.8)
    fg, floor, stats = separate_foreground_objects(centers.astype(float), normals, cfg)
    geometric, labels_geom = components(centers, np.where(fg, "object", ""), args.scale)
    classes, votes, views = pool_masks(train, train.poses(args.poses), args.predictions, mesh, args.step)
    guesses, confidence = classify(classes, votes, views, fg)
    instances, labels = components(centers, guesses, args.scale)
    known = np.flatnonzero(instances)
    if len(known):
        missing = np.flatnonzero(fg & (instances == 0))
        dist, near = cKDTree(centers[known]).query(centers[missing], distance_upper_bound=.025)
        close = np.isfinite(dist)
        instances[missing[close]] = instances[known[near[close]]]
    np.savez_compressed(out/"assignment.npz", geometry=geometric, semantic=instances,
                        confidence=confidence.astype(np.float32), views=views, foreground=fg)
    summary = dict(mesh=sha256_file(args.mesh), track=sha256_file(args.poses), scale=args.scale,
                   classes=classes, foreground=stats, geometry=labels_geom, semantic=labels)
    atomic_write_json(out/"components.json", summary, indent=2)
    print(stats, Counter(labels).most_common(12), len(labels_geom)-1)
    for i in np.argsort(np.bincount(instances))[::-1][:16]:
        if not i:
            continue
        pts = centers[instances == i]
        print(i, labels[i], len(pts), np.round(pts.mean(0), 2), np.round(np.ptp(pts, axis=0), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scale", default=.055, type=float)
    parser.add_argument("--step", default=2, type=int)
    group(parser.parse_args())
