"""从多视角对极误差估计共用焦距。仅打开建图图像、标定初值和激光估计位姿。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from embodied_navigation.common.geometry.lie import hat
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.visual import create_cv_detector, descriptor_indices
from observations import Training, read_rgb
from repeat_parallax import disjoint_peers


def broad_peers(poses):
    """相机方向变化时焦距更可观。各段只取同一半程中有重叠的较远候选。"""
    for half, ids in enumerate(np.array_split(np.arange(len(poses)), 2)):
        for i in ids:
            v = poses[ids, :3, 3]-poses[i, :3, 3]
            length = np.linalg.norm(v, axis=1)
            turn = np.linalg.norm(poses[ids, :3, 2]-poses[i, :3, 2], axis=1)
            valid = (length >= 1.2) & (length < 3.6)
            peers = ids[valid][np.argsort(-turn[valid])[:4]]
            yield half, i, peers


def correspondences(train, poses, broad=False):
    """保留跨帧互选的 SIFT 中心，转到以图像中点为原点的像素坐标。"""
    detector = create_cv_detector("sift", 1000)
    center = .5*np.array([train.rig.width, train.rig.height])
    features = []
    for key in train.keys:
        gray = cv2.cvtColor(read_rgb(train.root, key), cv2.COLOR_RGB2GRAY)
        points, desc = detector.detectAndCompute(gray, None)
        uv = np.asarray([p.pt for p in points]).reshape(-1, 2)+.5-center
        features.append((uv, desc))
    seen = set()
    pairs = [[], []]
    for half, i, peers in (broad_peers if broad else disjoint_peers)(poses):
        a, da = features[i]
        for j in peers:
            pair = tuple(sorted((i, j)))
            if pair in seen:
                continue
            seen.add(pair)
            b, db = features[j]
            if min(len(a), len(b)) < 2:
                continue
            u, v = descriptor_indices(da, db, False, .76)
            if len(u):
                pairs[half].append(np.c_[np.full(len(u), i), np.full(len(u), j), a[u], b[v]])
    return [np.vstack(rows) if rows else np.empty((0, 6)) for rows in pairs]


def constraint(poses, matches):
    """把同一组相机位姿下的极线约束整理成关于焦距的二次式。"""
    ij, index = np.unique(matches[:, :2].astype(int), axis=0, return_inverse=True)
    a, b = poses[ij[:, 0]], poses[ij[:, 1]]
    rotate = b[:, :3, :3].transpose(0, 2, 1)
    shift = np.einsum("nij,nj->ni", rotate, a[:, :3, 3]-b[:, :3, 3])
    essentials = np.stack([hat(s) for s in shift]) @ rotate @ a[:, :3, :3]
    e = essentials[index]
    x, y = matches[:, 2:4], matches[:, 4:6]
    ex = np.einsum("nij,nj->ni", e[:, :, :2], x)
    ty = np.einsum("nij,ni->nj", e[:, :2, :], y)
    const = np.sum(y*ex[:, :2], axis=1)
    linear = ex[:, 2]+ty[:, 2]
    ax = np.column_stack([ex[:, :2], ty[:, :2]])
    az = np.column_stack([e[:, :2, 2], e[:, 2, :2]])
    d0, d1, d2 = (np.sum(u*v, axis=1) for u, v in ((ax, ax), (ax, az), (az, az)))

    def residual(f):
        denom = np.sqrt(np.maximum(1.e-12, d0+2*f*d1+f*f*d2))
        return (const+f*linear+f*f*e[:, 2, 2])/denom

    return residual


def recover(poses, pairs, seed):
    """从给定初值和多视角匹配的对极误差恢复共用焦距。"""
    if any(len(part) == 0 for part in pairs):
        return dict(seed=seed, status="unobservable")
    costs = [constraint(poses, m) for m in pairs]
    # 平行光轴纯侧移时归一化极线距离与焦距无关，不能让初值冒充拟合结果。
    if any(np.allclose(fn(seed), fn(seed*1.05), atol=1.e-10, rtol=1.e-9) for fn in costs):
        return dict(seed=seed, status="unobservable")

    def fit(fn):
        return float(least_squares(fn, [seed], loss="cauchy", f_scale=.5, bounds=(seed*.9, seed*1.1)).x[0])

    fitted = [fit(f) for f in costs]
    full = fit(lambda q: np.concatenate([f(q) for f in costs]))

    def penalty(r):
        return float(np.mean(np.log1p((r/.5)**2)))

    before = [penalty(cost(seed)) for cost in costs]
    after = [penalty(cost(f)) for cost, f in zip(costs, reversed(fitted))]
    return dict(seed=seed, pairs=[len(p) for p in pairs], parts=fitted, combined=full,
                initial=before, cross=after, cross_improves=bool(np.all(np.array(after) < before)),
                half_disagreement=abs(fitted[0]-fitted[1])/full)


def estimate(root, out, broad):
    """汇集建图视角匹配并封存共用焦距估计。"""
    cv2.setNumThreads(1)
    train = Training.open(root)
    poses = train.poses(root/"photo.json")
    pairs = correspondences(train, poses, broad)
    result = recover(poses, pairs, train.rig.focal)
    result.update(broad=broad, input=sha256_file(root/"photo.json"), camera=sha256_file(root/"training.json"))
    atomic_write_json(out, result, indent=2)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--broad", action="store_true")
    estimate(**vars(parser.parse_args()))
