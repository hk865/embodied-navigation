"""按原树背景见证、视角去重和剔除前支撑探针做只读扩展对照。"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .visibility import free_endpoints, radius


def perspectives(centers, origins, active):
    """最大视差和按时间贪心保留的 3 度去重票数分开报告。"""
    directions = centers[:, None] - origins[None, :]
    directions /= np.maximum(np.linalg.norm(directions, axis=2, keepdims=True), 1e-12)
    accepted = np.zeros_like(active)
    closest = np.ones(len(centers))
    for j in range(active.shape[1]):
        accepted[:, j] = active[:, j]
        if not j:
            continue
        cosine = np.einsum("ni,nji->nj", directions[:, j], directions[:, :j])
        prev = active[:, :j] & active[:, j:j+1]
        closest = np.minimum(closest, np.where(prev, cosine, 1.).min(axis=1))
        too_close = (cosine > np.cos(np.deg2rad(3.))) & accepted[:, :j]
        accepted[:, j] &= ~too_close.any(axis=1)
    return np.rad2deg(np.arccos(np.clip(closest, -1., 1.))), accepted.sum(axis=1)


def witness(tree, background, centers, origins, endpoints):
    """只查询实际远回波终点所属叶，核对历史中心方向上的有限支撑交点。"""
    result = np.zeros(len(centers), dtype=bool)
    if not len(background):
        return result
    ranges = np.linalg.norm(endpoints - origins, axis=1)
    # 叶盒中心的无穷范数球是立方体，只在可能属于该叶时做精确求交。
    neighborhoods = tree.query_ball_point(endpoints, float(background[:, 9].max()) + 1e-6, p=np.inf)
    counts = np.fromiter(map(len, neighborhoods), dtype=int)
    if not counts.any():
        return result
    obs = np.repeat(np.arange(len(centers)), counts)
    leaves = background[np.concatenate(neighborhoods).astype(int)]
    inside = np.all(np.abs(endpoints[obs] - leaves[:, 6:9]) <= leaves[:, 9:10] + 1e-6, axis=1)
    obs, leaves = obs[inside], leaves[inside]
    delta = centers[obs] - origins[obs]
    dist = np.linalg.norm(delta, axis=1)
    ray = delta / dist[:, None]
    normal = leaves[:, 3:6]
    num = np.sum((leaves[:, :3] - origins[obs]) * normal, axis=1)
    den = np.sum(ray * normal, axis=1)
    depth = np.divide(num, den, where=np.abs(den) > 1e-10, out=np.zeros_like(den))
    points = origins[obs] + ray * depth[:, None]
    ok = ((depth > dist + 0.18) & (depth <= 6) & (np.abs(depth - ranges[obs]) <= 0.10)
          & np.all(np.abs(points - leaves[:, 6:9]) <= leaves[:, 9:10] + 1e-6, axis=1)
          & (np.linalg.norm(points - leaves[:, :3], axis=1) <= 3 * leaves[:, 10]))
    result[obs[ok]] = True
    return result


def guard(render, size, background, planes, active, origins):
    """首、中、末三个视点，每个视点探查中心和圆盘上四个偏移点。"""
    n = len(planes)
    normal = planes[:, 3:6]
    tangents = np.cross(normal, [0., 0., 1.])
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    second = np.cross(normal, tangents)
    axes = np.stack([np.zeros_like(tangents), tangents, -tangents, second, -second], axis=1)
    sites = planes[:, None, :3] + axes * 0.7 * radius(planes)[:, None, None]
    counts = active.sum(axis=1)
    cumulative = active.cumsum(axis=1)
    select = np.column_stack([np.ones(n, int), (counts + 1) // 2, counts])
    views = origins[np.argmax(cumulative[:, :, None] >= select[:, None], axis=1)]
    rays = sites[:, None] - views[:, :, None]
    depth = np.linalg.norm(rays, axis=3)
    rays /= np.maximum(depth[:, :, :, None], 1e-12)
    source = np.broadcast_to(views[:, :, None], rays.shape)
    pred = render(background, size, source.reshape(-1, 3), rays.reshape(-1, 3))
    return (pred > depth.ravel() + 0.18).reshape(n, 15).sum(axis=1)


def check_background(planes, history, scans, background, render, size):
    """传入 D 的子集，返回各守卫的接受标志及原始统计量。"""
    recent = history.times > history.stamp - 3
    valid = history.cleared & recent
    centers = planes[:, :3]
    view_span, distinct = perspectives(centers, history.origins, valid)
    i, t = np.nonzero(valid)
    endpoints = np.empty((len(i), 3))
    for j in np.unique(t):
        use = t == j
        scan = scans[j]
        endpoints[use] = free_endpoints(scan, planes[i[use]], history.stamp - scan.stamp)
    tree = cKDTree(background[:, 6:9])
    hits = np.zeros_like(valid)
    hits[i, t] = witness(tree, background, centers[i], history.origins[t], endpoints)
    count = hits.sum(axis=1)
    spread, _ = perspectives(centers, history.origins, hits)
    length = (history.times[-1 - np.argmax(hits[:, ::-1], axis=1)]
              - history.times[np.argmax(hits, axis=1)])
    verified = (count >= 3) & (length >= 0.50)
    probes = guard(render, size, background, planes, valid, history.origins)
    return dict(
        view_span=view_span, distinct=distinct, witnesses=count, probes=probes,
        parallax=view_span >= 3, diverse=distinct >= 3,
        single=count > 0, pair=count >= 2, verified=verified,
        verified_wide=verified & (spread >= 3),
        backed=probes >= 12, complete=probes == 15,
    )
