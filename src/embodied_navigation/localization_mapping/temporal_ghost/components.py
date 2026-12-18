"""分别比较先分割、先反证，再以腾空的时间梯度检验弱证据。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .visibility import FREE, HIT, Ledger


def adjacency(planes):
    """先找空间邻域，再限制面元尺度、法向差与双向法向间隙。"""
    xyz = planes[:, :3]
    normal = planes[:, 3:6]
    pairs = cKDTree(xyz).query_pairs(0.45, output_type="ndarray")
    a, b = pairs.T
    step = xyz[a] - xyz[b]
    gap = np.maximum(np.abs(np.sum(step * normal[a], axis=1)),
                     np.abs(np.sum(step * normal[b], axis=1)))
    size = planes[a, 9] + planes[b, 9]
    keep = ((np.linalg.norm(step, axis=1) <= 0.10 + 1.2 * size)
            & (np.abs(np.sum(normal[a] * normal[b], axis=1)) >= 0.65)
            & (gap <= np.minimum(0.12, 0.045 + 0.15 * size)))
    return pairs, pairs[keep]


def labels(n, edges):
    """孤立面也保留编号，避免悄悄改变分母。"""
    graph = coo_matrix((np.ones(len(edges), np.uint8), edges.T), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def cluster_first(edges, strong, weak):
    """整簇投票，只能带出有独立弱证据的成员。"""
    group = labels(len(strong), edges)
    size = np.bincount(group)
    support = np.bincount(group, weights=strong)
    active = (size >= 5) & (support >= 0.60 * size)
    return weak & active[group]


def evidence_first(edges, strong, weak, ledger):
    """种子图禁止邻面近期意见相斥，并仅向外扩展一跳。"""
    a, b = edges.T
    recent = ledger.times > ledger.stamp - 3
    common = (ledger.cleared[a] & ledger.cleared[b] & recent).any(axis=1)
    free, hit = ledger.votes == FREE, ledger.votes == HIT
    opposed = (((free[a] & hit[b]) | (free[b] & hit[a])) & recent).any(axis=1)
    ok = common & ~opposed
    group = labels(len(strong), edges[ok & strong[a] & strong[b]])
    core = strong & (np.bincount(group)[group] >= 5)
    out = core.copy()
    out[a[ok & core[b] & weak[a]]] = True
    out[b[ok & core[a] & weak[b]]] = True
    return core, out, group


@dataclass(frozen=True)
class Gradient:
    """在时间箱质心上回归运动轨迹。末次命中仅是出现时刻的下界。"""

    fitted: np.ndarray
    constant_speed_r2: float
    r2: float
    speed: float
    length: float
    piecewise: bool
    accepted: bool


def fit_gradient(times, centers):
    """按三维残差和模型复杂度在匀速与连续折线间选择，短段不强行拟合拐点。"""
    t = times - times[0]
    n = len(t)
    base = np.column_stack([np.ones(n), t])
    flat = np.sum((centers - centers.mean(axis=0)) ** 2)

    def model(x, parameters):
        y = x @ np.linalg.lstsq(x, centers, rcond=None)[0]
        loss = float(np.sum((y - centers) ** 2))
        # 三维观测共用同一拐点，以厘米级噪声下界抑制纯数值过拟合。
        bic = 3 * n * np.log(max(0.01 ** 2, loss / (3 * n))) + parameters * np.log(3 * n)
        return bic, y, (1 - loss / float(flat) if flat > 1e-12 else 0.)

    bic, fitted, linear = model(base, 6)
    r2, piecewise = linear, False
    if n >= 6:
        for pivot in t[2:-2]:
            candidate = model(np.column_stack([base, np.maximum(t - pivot, 0)]), 10)
            if candidate[0] < bic:
                bic, fitted, r2 = candidate
                piecewise = True
    path = np.linalg.norm(np.diff(fitted, axis=0), axis=1)
    length = float(path.sum())
    speed = float(length / t[-1])
    accepted = (n >= 4 and t[-1] >= 0.75 and length >= 0.12
                and 0.05 <= speed <= 2.5 and r2 >= 0.65)
    return Gradient(fitted, linear, r2, speed, length, piecewise, bool(accepted))


def motion(planes, edges, strong, filtered, ledger: Ledger):
    """连通的腾空带可以先后穿空，无需每个时刻同时为空。缺命中者不参与拟合。"""
    transition = ((ledger.first_free - ledger.last_hit <= 0.75)
                  & (ledger.last_free > ledger.stamp - 3))
    a, b = edges.T
    group = labels(len(strong), edges[transition[a] & transition[b]])
    eligible = np.bincount(group, weights=(strong & transition)) > 0
    out = filtered.copy()
    diagnostics = []
    rng = np.random.default_rng(417)
    for key in np.flatnonzero(eligible & (np.bincount(group) >= 5)):
        indices = np.flatnonzero(group == key)
        times, bucket = np.unique(ledger.last_hit[indices], return_inverse=True)
        if len(times) < 4 or times[-1] - times[0] < 0.75:
            continue
        xyz = planes[indices, :3]
        centers = np.zeros((len(times), 3))
        np.add.at(centers, bucket, xyz)
        centers /= np.bincount(bucket)[:, None]
        fit = fit_gradient(times, centers)
        null = [fit_gradient(times, rng.permutation(centers)).accepted for _ in range(32)]
        added = 0
        if fit.accepted:
            # 扫掠检验只补充自身有腾空证据且靠近预测位置的面，保留纵向分布。
            distance = np.linalg.norm(xyz[:, :2] - fit.fitted[bucket, :2], axis=1)
            keep = indices[distance <= 0.45]
            added = int((~out[keep]).sum())
            out[keep] = True
        diagnostics.append(dict(
            bins=len(times), n=len(indices), length=fit.length, speed=fit.speed,
            r2=fit.r2, linear_r2=fit.constant_speed_r2, piecewise=fit.piecewise,
            accepted=fit.accepted, permuted=float(np.mean(null)), added=added,
            times=times.tolist(), centers=centers.tolist(), fitted=fit.fitted.tolist(),
            indices=indices.tolist(),
        ))
    return out, diagnostics


def compare(planes, ledger: Ledger):
    """D、E、F 和 G 使用同一面元和同一证据矩阵。"""
    d, no_view, count, spread = ledger.test()
    long_window = ledger.test(6.0)[0]
    weak = count >= 2
    nearby, edges = adjacency(planes)
    e = cluster_first(edges, d, weak)
    core, f, group = evidence_first(edges, d, weak, ledger)
    g, diagnostics = motion(planes, edges, d, f, ledger)
    short_count = (ledger.cleared & (ledger.times > ledger.stamp - 0.50)).sum(axis=1)
    controls = dict(
        no_view=no_view, short=short_count >= 2, long=long_window,
        spatial_e=cluster_first(nearby, d, weak),
        spatial_f=evidence_first(nearby, d, weak, ledger)[1],
        core=core, group=group, spread=spread, free_count=count,
    )
    return dict(d=d, e=e, f=f, g=g, **controls), diagnostics
