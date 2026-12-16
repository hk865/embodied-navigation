"""分组拟合有限平面，并对逐束光心和方向返回全部交点。"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Planes:
    """每行是独立矩形。assignment 与输入点等长，-1 表示未入图。"""
    center: np.ndarray
    normal: np.ndarray
    u: np.ndarray
    v: np.ndarray
    half: np.ndarray
    scatter: np.ndarray
    cells: np.ndarray
    rms: np.ndarray
    assignment: np.ndarray
    fit_config: tuple = (0.5, 8, 0.035)

    def __len__(self):
        return len(self.center)


@dataclass(frozen=True)
class Hits:
    """斜距递增。plane 仅是本批次行号，不是物理身份。"""
    ray: np.ndarray
    plane: np.ndarray
    depth: np.ndarray
    uv: np.ndarray

    def __len__(self):
        return len(self.ray)


def _xyz(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("需要有限的 N×3 坐标")
    return a


def _fit(points, voxel_m, min_points, max_rms, labels, fixed):
    if (not np.isfinite(voxel_m) or voxel_m <= 0 or not isinstance(min_points, (int, np.integer))
            or min_points < 3 or not np.isfinite(max_rms) or max_rms < 0):
        raise ValueError("格宽需为正，拟合至少需要三点，厚度上限不能为负")
    assignment = np.full(len(points), -1, dtype=np.intp)
    # 固定归属重投影允许同组测量移入多个格，不能按新位置拆开。
    cells = np.zeros(points.shape, dtype=np.int64) if fixed else np.floor(points / voxel_m).astype(np.int64)
    if labels is None:
        labels = np.zeros(len(points), dtype=np.intp)
    labels = np.asarray(labels)
    if labels.shape != (len(points),) or labels.dtype.kind not in "iu":
        raise ValueError("分面标签必须为逐点整数")
    order = np.lexsort((labels, *cells.T[::-1]))
    order = order[labels[order] >= 0]
    change = np.any(np.diff(cells[order], axis=0) != 0, axis=1)
    start = np.r_[0, np.flatnonzero(change | (np.diff(labels[order]) != 0)) + 1]
    counts = np.diff(np.r_[start, len(order)])
    enough = counts >= min_points
    order = order[np.repeat(enough, counts)]
    counts = counts[enough]
    if not len(counts):
        xyz = np.empty((0, 3))
        return Planes(xyz, xyz, xyz, xyz, np.empty((0, 2)), np.empty((0, 3, 3)),
                      cells[:0], np.empty(0), assignment, (voxel_m, min_points, max_rms))
    start = np.cumsum(counts) - counts
    group = np.repeat(np.arange(len(start)), counts)
    mean = np.add.reduceat(points[order], start, axis=0) / counts[:, None]
    delta = points[order] - mean[group]
    outer = delta[:, :, None] * delta[:, None, :]
    scatter = np.add.reduceat(outer, start, axis=0) / counts[:, None, None]
    eigen, axes = np.linalg.eigh(scatter)
    # 第二主方向与厚度相近时，法向在噪声下不稳定。
    rms = np.sqrt(np.maximum(eigen[:, 0], 0.))
    valid = (rms <= max_rms) & (eigen[:, 1] >= (0.05 * voxel_m)**2) & (eigen[:, 1] > 2 * eigen[:, 0])
    indices = np.flatnonzero(valid)
    local_ids = np.cumsum(valid) - 1
    keep = valid[group]
    assignment[order[keep]] = local_ids[group[keep]]
    # 规范法向符号，切轴从与法向最正交的坐标轴投影得到，避免切向重根下任意旋转。
    normal = axes[:, :, 0]
    rows = np.arange(len(mean))
    normal *= np.sign(normal[rows, np.argmax(abs(normal), axis=1)])[:, None]
    primary = np.eye(3)[np.argmin(abs(normal), axis=1)]
    v = np.cross(normal, primary)
    v /= np.linalg.norm(v, axis=1)[:, None]
    u = np.cross(v, normal)
    uv = np.column_stack((_dot(delta, u[group]), _dot(delta, v[group])))
    lo = np.minimum.reduceat(uv, start, axis=0)
    hi = np.maximum.reduceat(uv, start, axis=0)
    mid = (hi + lo) / 2
    center = mean + u * mid[:, :1] + v * mid[:, 1:]
    keys = np.floor(center / voxel_m).astype(np.int64) if fixed else cells[order[start]]
    return Planes(*(x[indices] for x in (center, normal, u, v, (hi-lo)/2, scatter, keys, rms)), assignment,
                  (voxel_m, min_points, max_rms))


def fit_planes(points, voxel_m=0.5, min_points=8, max_rms=0.035, *, labels=None):
    """按格和可选标签分组拟合，每个非负标签各一面。"""
    return _fit(_xyz(points), voxel_m, min_points, max_rms, labels, False)


def refit_plane(points, voxel_m=0.5, min_points=8, max_rms=0.035):
    """已有一组固定关联的点，跨格仍共同拟合，返回零或一个面。"""
    return _fit(_xyz(points), voxel_m, min_points, max_rms, None, True)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _candidates(planes, origins, directions, near, far):
    """矩形外接球半径加光心移动上界，得到保守方向锥。"""
    radius = np.linalg.norm(np.asarray(planes.half, dtype=float), axis=1)
    for start in range(0, len(origins), 2048):
        batch = slice(start, start + 2048)
        center = origins[batch].mean(axis=0)
        shift = np.linalg.norm(origins[batch] - center, axis=1).max()
        xyz = planes.center - center
        length = np.linalg.norm(xyz, axis=1)
        bound = radius + shift + 1e-9
        ids = np.flatnonzero((length >= near-bound) & (length <= far+bound))
        tree = cKDTree(directions[batch])
        for j in range(0, len(ids), 512):
            p = ids[j:j+512]
            distance = length[p]
            # 光心在包络内时保留整个方向球，否则由 sin(theta) 换算弦长。
            chord = np.full(len(p), 2.)
            outside = distance > bound[p]
            sine = bound[p[outside]] / distance[outside]
            chord[outside] = sine * np.sqrt(2 / (1 + np.sqrt(1 - sine**2)))
            axis = xyz[p] / np.where(distance > 0, distance, 1)[:, None]
            found = tree.query_ball_point(axis, chord + 1e-12, return_sorted=False)
            counts = np.fromiter(map(len, found), dtype=np.intp, count=len(p))
            if counts.sum():
                rays = np.concatenate(found).astype(np.intp, copy=False)
                yield rays + start, np.repeat(p, counts)


def intersect(planes, origins, directions, *, min_range=0.5, max_range=12., min_cos=0.2):
    """在指定距离和入射范围内求有限矩形的所有相交层，按束号、斜距和面号排序。"""
    unit = _xyz(directions)
    origin = np.asarray(origins, dtype=float)
    if origin.shape == (3,):
        origin = np.broadcast_to(origin, unit.shape)
    origin = _xyz(origin)
    norm = np.linalg.norm(unit, axis=1)
    if len(origin) != len(unit) or np.any(norm == 0):
        raise ValueError("每束需要一个光心和非零方向")
    if not (0 <= min_cos <= 1 and 0 <= min_range <= max_range):
        raise ValueError("入射角或量程范围无效")
    unit = unit / norm[:, None]
    hits = []
    for ray, plane in _candidates(planes, origin, unit, min_range, max_range):
        direction = unit[ray]
        delta = planes.center[plane] - origin[ray]
        normal = planes.normal[plane]
        cosine = _dot(normal, direction)
        valid = (abs(cosine) >= min_cos) & (cosine != 0)
        depth = np.divide(_dot(normal, delta), cosine, where=valid, out=np.zeros_like(cosine))
        valid &= (depth > 0) & (depth >= min_range) & (depth <= max_range)
        ray, plane, depth = ray[valid], plane[valid], depth[valid]
        local = direction[valid] * depth[:, None] - delta[valid]
        uv = np.column_stack((_dot(local, planes.u[plane]), _dot(local, planes.v[plane])))
        inside = np.all(np.abs(uv) <= planes.half[plane] + 1e-10, axis=1)
        if np.any(inside):
            hits.append((ray[inside], plane[inside], depth[inside], uv[inside]))
    if not hits:
        index = np.empty(0, dtype=np.intp)
        return Hits(index, index, np.empty(0), np.empty((0, 2)))
    ray, plane, depth, uv = (np.concatenate(x) for x in zip(*hits))
    order = np.lexsort((plane, depth, ray))
    return Hits(ray[order], plane[order], depth[order], uv[order])
