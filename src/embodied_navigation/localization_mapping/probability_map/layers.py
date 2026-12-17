"""按可辨几何增加第二个面，保留未分配来源和原单面回退。"""
from dataclasses import replace

import numpy as np

from .geometry import Planes, fit_planes


def _propose(points, frames, step, min_points, gap, views):
    cells = np.floor(points / step).astype(np.int64)
    order = np.lexsort(cells.T)
    boundaries = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
    labels = np.full(len(order), -1, dtype=int)
    for group in np.split(order, boundaries):
        if len(group) < 2*min_points:
            continue
        values = np.sort(points[group], axis=0)
        gaps = np.diff(values, axis=0)[min_points-1:len(group)-min_points]
        if gaps.max() < gap:
            continue
        row, axis = np.unravel_index(gaps.argmax(), gaps.shape)
        right = points[group, axis] > values[row+min_points-1, axis]
        if min(len(np.unique(frames[group[side]])) for side in (right, ~right)) >= views:
            labels[group] = right
    return labels


def layered_planes(points, frames, *, voxel_m=.5, min_points=8, gap=.10, views=3):
    """用两侧的完整点集复核；未被接受的候选保持原始拟合及归属。"""
    labels = _propose(points, frames, voxel_m, min_points, gap, views)
    proposed = fit_planes(points, voxel_m, min_points, labels=labels)
    same = np.all(np.diff(proposed.cells, axis=0) == 0, axis=1)
    left = np.flatnonzero(same)
    normal = proposed.normal
    delta = proposed.center[left+1] - proposed.center[left]
    tilt = np.abs((normal[left] * normal[left+1]).sum(axis=1))
    separation = np.minimum(*(np.abs((delta * normal[left+i]).sum(axis=1)) for i in (0, 1)))
    good = left[(tilt < np.cos(np.pi/6)) | (separation >= gap)]
    allow = np.zeros(len(proposed)+1, dtype=bool)
    allow[good] = allow[good+1] = True
    final = np.where(allow[proposed.assignment], labels, 0)
    planes = fit_planes(points, voxel_m, min_points, labels=final)
    return planes, len(good)


def limit_faces(planes, count):
    """优先保留测量较多的面，行号并列时保持原序，被限流点重新成为待定点。"""
    if count >= len(planes):
        return planes
    rows = planes.assignment
    size = np.bincount(rows[rows >= 0], minlength=len(planes))
    keep = np.sort(np.argsort(-size, kind="stable")[:count])
    new = np.full(len(planes)+1, -1)
    new[keep] = np.arange(len(keep))
    fields = ("center", "normal", "u", "v", "half", "scatter", "cells", "rms")
    return replace(planes, **{key: getattr(planes, key)[keep] for key in fields}, assignment=new[rows])


def associate(planes: Planes, hits, unit, measured, mode):
    """给同一候选集应用两种判据，返回选中交点的行号和歧义数。"""
    n = planes.normal[hits.plane]
    cos = np.einsum("ij,ij->i", n, unit[hits.ray])
    residual = (measured[hits.ray] - hits.depth)*cos
    # 2 cm 独立项与局部厚度仅作受控比较，不推断法向参数后验。
    score = residual**2/(.02**2 + planes.rms[hits.plane]**2)
    if not len(hits):
        return np.empty(0, dtype=int), 0
    if mode == "first":
        idx = np.r_[0, np.flatnonzero(np.diff(hits.ray))+1]
        return idx[score[idx] <= 25], 0
    if mode != "residual":
        raise ValueError("未定义的关联规则")
    eligible = np.flatnonzero(score <= 25)
    if not len(eligible):
        return eligible, 0
    order = eligible[np.lexsort((score[eligible], hits.ray[eligible]))]
    start = np.r_[0, np.flatnonzero(np.diff(hits.ray[order]))+1]
    multi = np.diff(np.r_[start, len(order)]) > 1
    first = order[start]
    a, b = first[multi], order[start[multi]+1]
    nearly = np.abs(np.einsum("ij,ij->i", n[a], n[b])) > np.cos(np.pi/6)
    reject = np.zeros(len(first), dtype=bool)
    reject[multi] = score[b]-score[a] < np.where(nearly, 4., 2.)
    return first[~reject], int(reject.sum())


def translation_step(planes, hits, selected, endpoints):
    """固定方向，最小化点到面的残差。近乎奇异的观测返回缺秩标记。"""
    rows = hits.plane[selected]
    n = planes.normal[rows]
    h = n.T @ n
    eigen = np.linalg.eigvalsh(h)
    if eigen[0] <= max(1.e-8, eigen[-1]*1.e-5):
        return None, 0.
    r = np.einsum("ij,ij->i", n, endpoints[hits.ray[selected]] - planes.center[rows])
    return np.linalg.solve(h, -n.T @ r), float(eigen[0]/eigen[-1])


def validate_split(points, coarse, fine, validation, cost=1.):
    """固定两组面，对每一候选格统计前景变化造成的全射线命中净增。"""
    from .geometry import intersect
    double = np.flatnonzero(np.all(fine.cells[1:] == fine.cells[:-1], axis=1))
    cells = {tuple(fine.cells[k]): i for i, k in enumerate(double)}
    credit = np.zeros(len(double))
    prior = set(map(tuple, coarse.cells))
    extra = np.array([2-int(cell in prior) for cell in cells])
    for origin, directions, z in validation:
        winners = []
        for model in (coarse, fine):
            h = intersect(model, origin, directions)
            rays, first = np.unique(h.ray, return_index=True)
            correct = np.zeros(len(z), int)
            correct[rays] = abs(h.depth[first]-z[rays]) <= .10
            keys = np.array([cells.get(tuple(c), -1) for c in model.cells], int)
            owners = np.full(len(z), -1)
            owners[rays] = keys[h.plane[first]]
            winners.append((correct, owners))
        (old, a), (new, b) = winners
        different = (a >= 0) & (b >= 0) & (a != b)
        for k in (a, b):
            use = k >= 0
            np.add.at(credit, k[use], ((new-old)*np.where(different | ((a == b) & (a >= 0)), .5, 1.))[use])
    active = double[credit > extra*cost]
    second = np.zeros(len(fine)+1, dtype=int)
    second[active+1] = 1
    model = fit_planes(points, labels=second[fine.assignment])
    return model, len(active)
