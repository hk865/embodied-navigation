"""从已建激光支撑面投影多个视角，在贴面物件上检验强度边界与局部高度。"""

from __future__ import annotations

import warnings

import cv2
import numpy as np
from observations import read_rgb
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry.rigid import (
    inverse_transform,
    transform_points,
)

PITCH = 0.002
PATCH = 251


def support_height(mesh):
    """估计投影面积最大的水平带，实验范围须事先排除地板。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    centre = (a + b + c) / 3.0
    bins = np.rint(centre[:, 2] * 1000).astype(int)
    lo = bins.min()
    area = np.bincount(bins - lo, weights=0.5 * np.abs(n[:, 2]))
    # 用九毫米带宽累加支持，只有一层面的输入也保持原高度坐标。
    bands = np.convolve(area, np.ones(9), mode="full")[4 : 4 + len(area)]
    peak = np.argmax(np.where(bands == bands.max(), area, -1.0))
    return (peak + lo) * 0.001


def seeds(boxes, rig, table, views, query, minimum):
    """将检测框中心反投影到支撑面。按空间聚集，每帧最多贡献一个分数。"""
    records = []
    for key, items in boxes.items():
        p = views[key]
        if p[2, 3] - table < 0.12:
            continue
        for q in items:
            if q["label"] != query or q["score"] < minimum:
                continue
            x, y, x2, y2 = q["box_xyxy"]
            if x2 - x < 6 or y2 - y < 4:
                continue
            ray = rig.camera.backproject((x + x2) / 2, (y + y2) / 2, 1.0) @ p[:3, :3].T
            if ray[2] > -0.09:
                continue
            depth = (table - p[2, 3]) / ray[2]
            if depth > 6.0:
                continue
            point = p[:3, 3] + depth * ray
            records.append((key, point, q["score"], q["box_xyxy"]))
    if not records:
        return []
    xyz = np.array([a[1] for a in records])
    graph = cKDTree(xyz)
    remaining = np.ones(len(xyz), bool)
    neighborhoods = graph.query_ball_point(xyz, 0.095)

    def consensus(ids):
        candidates = {}
        for i in ids:
            if not remaining[i]:
                continue
            k = records[i][0]
            if k not in candidates or records[candidates[k]][2] < records[i][2]:
                candidates[k] = i
        return list(candidates.values())

    tracks = []
    while remaining.any():
        # 不让一两个高分误检阻止其他地方的低分多视角共识。
        candidates = (consensus(neighborhoods[i]) for i in np.flatnonzero(remaining))
        votes = max(
            (ids for ids in candidates if len(ids) >= 3),
            key=lambda v: sum(records[j][2] for j in v),
            default=[],
        )
        if not votes:
            break
        centre = np.median(xyz[votes], 0)
        votes = consensus(graph.query_ball_point(centre, 0.095))
        remaining[graph.query_ball_point(centre, 0.17)] = False
        if len(votes) >= 3:
            tracks.append(
                {
                    "center": centre.tolist(),
                    "frames": [records[j][0] for j in votes],
                    "boxes": [records[j][3] for j in votes],
                    "scores": [records[j][2] for j in votes],
                }
            )
    return tracks


def projected_boxes(track, rig, poses):
    """对照组只拟合多个视角的框边界，矩形与世界水平轴对齐。"""
    centre = np.array(track["center"])
    inv = np.stack([inverse_transform(poses[k]) for k in track["frames"]])
    boxes = np.asarray(track["boxes"])
    size = np.maximum(boxes[:, 2:] - boxes[:, :2], 10.0)
    corner = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])

    def residual(theta):
        x, y, h, w = theta
        points = centre + np.column_stack((corner * [h, w] + [x, y], np.zeros(4)))
        proj = rig.camera.project(points @ inv[:, :3, :3].transpose(0, 2, 1) + inv[:, None, :3, 3])
        bounds = np.hstack((proj.min(1), proj.max(1)))
        return ((bounds - boxes) / np.tile(size, (1, 2))).ravel()

    opt = least_squares(
        residual,
        [0.0, 0.0, 0.1, 0.1],
        loss="soft_l1",
        f_scale=0.2,
        bounds=([-0.09, -0.09, 0.02, 0.02], [0.09, 0.09, 0.26, 0.26]),
    )
    return [centre[0] + opt.x[0], centre[1] + opt.x[1], *opt.x[2:]]


def reproject(track, train, views, cache, bvh):
    """按入射角和距离选视角。投影后核实首交深度，排除遮挡和未测区域。"""
    pitch, size = PITCH, PATCH
    mid = (size - 1) * 0.5
    coord = (np.arange(size) - mid) * pitch
    a, b = np.meshgrid(coord, coord)
    x, y, z = track["center"]
    world = np.column_stack((a.ravel() + x, b.ravel() + y, np.full(a.size, z)))
    best = []
    for k, p in views.items():
        if p[2, 3] < z + 0.12:
            continue
        eye = transform_points(inverse_transform(p), world[:: size + 1])
        if eye[:, 2].min() < 0.15:
            continue
        d = eye[len(eye) // 2, 2]
        if d > 4.8:
            continue
        box = train.rig.camera.project(eye)
        if not (
            (box[:, 0] > 2)
            & (box[:, 0] < train.rig.width - 2)
            & (box[:, 1] > 2)
            & (box[:, 1] < train.rig.height - 2)
        ).all():
            continue
        s = (p[2, 3] - z) / d
        if s < 0.14:
            continue
        best.append((s / (d * d), k))
    photos = []
    used = []
    for _, k in sorted(best, reverse=True):
        p = views[k]
        points = transform_points(inverse_transform(p), world)
        rays = points / points[:, 2, None]
        projected = train.rig.camera.project(points)
        valid = ((projected >= 0.5) & (projected < np.array([train.rig.width, train.rig.height]) - 0.5)).all(
            1
        )
        depth = bvh.cast(p, rays)[0]
        valid &= abs(points[:, 2] - depth) < 0.042
        if valid.reshape(a.shape)[60:-60, 60:-60].mean() < 0.5:
            continue
        if k not in cache:
            cache[k] = cv2.cvtColor(read_rgb(train.root, k), cv2.COLOR_RGB2GRAY)
        uv = projected.reshape(size, size, 2).astype("f") - 0.5
        image = cv2.remap(cache[k], uv, None, cv2.INTER_LINEAR).astype("f")
        image.reshape(-1)[~valid] = np.nan
        used.append(k)
        photos.append(image)
        if len(used) == 12:
            break
    return used, np.array(photos, dtype="f")


def rectangle(stack, center):
    """先汇总亮度，再在旋转的局部坐标系中找四条长边，允许某一边受到遮挡。"""
    if not len(stack):
        return None
    # 局部格点可能在所有照片中都被遮挡，保留空值，后续不计票。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        image = np.nanmedian(stack, axis=0)
    valid = np.isfinite(image) & (np.isfinite(stack).sum(0) >= min(2, len(stack)))
    tone = np.log1p(np.nan_to_num(image))
    n = len(image)
    m = n // 2
    best = None
    # 2 毫米格点。两边相距 14 到 35 厘米，中心允许偏离锚点。
    extent = np.arange(20, 101)
    valid_pair = (extent[:, None] + extent[None, :] >= 70) & (extent[:, None] + extent[None, :] <= 175)

    def profile(arr, ok):
        diff = arr[:, 12:] - arr[:, :-12]
        delta = np.zeros_like(arr)
        delta[:, 6:-6] = np.where(ok[:, 12:] & ok[:, :-12], np.clip(diff / 0.65, -1.0, 1.0), 0.0)
        return delta

    def score(section):
        return 0.5 * (np.abs(section).mean(0) + np.abs(section.mean(0)))

    def pick(matrix):
        grad = score(matrix[m - 29 : m + 30])
        energy = (
            grad[m - extent, None]
            + grad[None, m + extent]
            - 0.001 * np.abs(extent[:, None] - extent[None, :])
        )
        i, j = np.unravel_index(np.where(valid_pair, energy, -np.inf).argmax(), energy.shape)
        return m - extent[i], m + extent[j]

    for deg in range(-45, 45, 3):
        rot = cv2.getRotationMatrix2D((m, m), deg, 1.0)
        x = cv2.warpAffine(tone, rot, (n, n))
        ok = cv2.warpAffine(valid.astype("f"), rot, (n, n)) > 0.999
        dx, dy = profile(x, ok), profile(x.T, ok.T)
        a, b = pick(dx)
        c, d = pick(dy)
        s = np.array([*score(dx[c + 4 : d - 3, [a, b]]), *score(dy[a + 4 : b - 3, [c, d]])])
        quality = 0.7 * s.mean() + 0.3 * s.min()
        if best is None or quality > best["quality"]:
            world = cv2.invertAffineTransform(rot) @ np.array([0.5 * (a + b), 0.5 * (c + d), 1.0])
            xy = np.array(center[:2]) + (world - m) * PITCH
            best = {
                "rect": [*xy, (b - a) * PITCH / 2, (d - c) * PITCH / 2, deg],
                "strength": s.tolist(),
                "quality": float(quality),
            }
    return best


def sides(images, point, rect):
    """重新回到每个观测角度验证同一条边的内外亮度变化。"""
    x, y, a, b, d = rect
    cs, sn = np.cos(np.deg2rad(d)), np.sin(np.deg2rad(d))
    grid = np.linspace(-0.79, 0.79, 41)
    uv = []
    for delta in [-0.012, 0.012]:
        uv.append(
            np.array(
                [[(a + delta) * p, b * t] for p in [-1, 1] for t in grid]
                + [[a * t, (b + delta) * p] for p in [-1, 1] for t in grid]
            )
        )
    sample = (
        np.asarray(uv) @ np.array([[cs, sn], [-sn, cs]]) + np.array([x, y]) - point[:2]
    ) / PITCH + PATCH // 2
    coords = sample.astype("f")
    scores = []
    for im in images:
        left, right = cv2.remap(
            im, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan")
        )
        signal = (np.log1p(left) - np.log1p(right)).reshape(4, -1)
        evidence = np.maximum((signal > 0.2).mean(1), (signal < -0.2).mean(1))
        scores.append(evidence)
    return np.array(scores)


def relief(bvh, location):
    """检查候选附近是否真有凸出支撑面的物件，剔除纯色贴纸等误认。"""
    axis = np.arange(-0.06, 0.061, 0.003)
    x, y = np.meshgrid(axis, axis)
    p = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 0.10)])
    src = p + location
    k = np.zeros_like(src)
    k[:, 2] = -1
    dz = 0.1 - bvh.trace(src, k)[0]
    return float(((dz > 0.008) & (dz < 0.06)).mean())
