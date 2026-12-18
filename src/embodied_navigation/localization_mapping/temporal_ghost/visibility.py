"""按观测方向找候选，在实际叶盒和有限圆盘内计算光束相交及逐帧证据。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import cKDTree

UNKNOWN, HIT, FREE, OCCLUDED = range(4)


@dataclass(frozen=True)
class Scan:
    """一帧更新点，以去畸变参考时刻的雷达位置近似共同发射原点。"""

    stamp: float
    origin: np.ndarray
    points: np.ndarray

    @cached_property
    def index(self):
        delta = self.points - self.origin
        depth = np.linalg.norm(delta, axis=1)
        ok = np.isfinite(depth) & (depth > 0)
        return cKDTree(delta[ok] / depth[ok, None]), depth[ok]


def normalize(raw):
    """保留行号与叶几何，其余运算使用双精度单位法向。"""
    planes = raw.astype(float)
    length = np.linalg.norm(planes[:, 3:6], axis=1)
    if (not np.isfinite(planes).all() or (length == 0).any()
            or (planes[:, 9:12] <= 0).any()):
        raise ValueError("invalid leaf geometry")
    planes[:, 3:6] /= length[:, None]
    return planes


def radius(planes):
    """有效支撑半径，避免把薄边邻面的测量误计为穿空。"""
    return np.minimum(np.minimum(1.6 * planes[:, 10], 0.95 * planes[:, 9]), 0.16)


def _reduce(error, valid, hit, free):
    """同帧只投一票，边缘混合时支持优先，纯前后景相斥则不表态。"""
    support = (valid & (np.abs(error) <= hit)).any(axis=1)
    through = (valid & (error > free)).any(axis=1)
    front = (valid & (error < -hit)).any(axis=1)
    return np.select(
        [support, through & ~front, front & ~through],
        [HIT, FREE, OCCLUDED], default=UNKNOWN,
    ).astype(np.uint8)


def _trace(scan: Scan, planes, neighbors, age):
    """返回有限面内的残差、阈值和实际回波，保持方向距离的排序。"""
    tree, depth = scan.index
    k = min(neighbors, len(depth))
    if not k:
        return None

    delta = planes[:, :3] - scan.origin
    dist = np.linalg.norm(delta, axis=1)
    bearing = delta / np.maximum(dist[:, None], 1e-12)
    _, indices = tree.query(bearing, k=list(range(1, k + 1)))
    rays = tree.data[indices]
    normals = planes[:, 3:6]
    cos = np.einsum("ik,ijk->ij", normals, rays)
    offset = np.einsum("ik,ik->i", normals, delta)[:, None]
    valid = np.abs(cos) >= 0.30
    pred = np.divide(offset, cos, where=valid, out=np.zeros_like(cos))
    diff = rays * pred[:, :, None] - delta[:, None, :]
    box = diff + (planes[:, :3] - planes[:, 6:9])[:, None, :]
    valid &= (pred > 0) & (np.max(np.abs(box), axis=2) <= planes[:, 9:10] + 0.01)
    valid &= np.einsum("ijk,ijk->ij", diff, diff) <= radius(planes)[:, None] ** 2
    error = depth[indices] - pred
    if age is None:
        return error, valid, None, None, None

    # 历史快照未保存协方差，以位姿和束向扰动代理传播斜入射的不确定度。
    transverse = pred ** 2 * np.maximum(1 - cos ** 2, 0)
    sigma2 = (0.015 + 0.003 * np.sqrt(age)) ** 2
    sigma2 += (0.015 + 0.04 / np.sqrt(planes[:, 11:12])) ** 2
    sigma2 = sigma2 + transverse * (0.0025 ** 2 + 0.003 ** 2)
    sigma = np.sqrt(0.02 ** 2 + sigma2 / np.maximum(cos ** 2, 0.09))
    return error, valid, np.maximum(0.06, 2 * sigma), 0.18 + 3 * sigma, indices


def intersect(scan: Scan, planes, neighbors=8, age=None):
    """同时返回固定阈值和可选的自适应票。年龄只供因果窗口使用。"""
    data = _trace(scan, planes, neighbors, age)
    if data is None:
        missing = np.zeros(len(planes), dtype=np.uint8)
        return missing, missing if age is not None else None
    error, valid, hit, free, _ = data
    fixed = _reduce(error, valid, 0.10, 0.30)
    return fixed, _reduce(error, valid, hit, free) if age is not None else None


def free_endpoints(scan, selected, age):
    """仅对已判为穿空的面元取方向最接近的有效远回波。"""
    error, valid, _, free, ids = _trace(scan, selected, 8, age)
    pick = np.argmax(valid & (error > free), axis=1)
    chosen = ids[np.arange(len(pick)), pick]
    tree, depth = scan.index
    return scan.origin + tree.data[chosen] * depth[chosen, None]


@dataclass(frozen=True)
class Ledger:
    """面元×时间的证据矩阵和本窗口内的采样时刻、原点。"""

    stamp: float
    votes: np.ndarray
    times: np.ndarray
    origins: np.ndarray

    @cached_property
    def first_hit(self):
        return self._time(self.votes == HIT)

    @cached_property
    def last_hit(self):
        return self._time(self.votes == HIT, last=True)

    @cached_property
    def cleared(self):
        return ((self.votes == FREE)
                & (np.isnan(self.last_hit[:, None]) | (self.times > self.last_hit[:, None])))

    @cached_property
    def first_free(self):
        return self._time(self.cleared)

    @cached_property
    def last_free(self):
        return self._time(self.cleared, last=True)

    def _time(self, mask, last=False):
        idx = (len(self.times) - 1 - np.argmax(mask[:, ::-1], axis=1)
               if last else np.argmax(mask, axis=1))
        return np.where(mask.any(axis=1), self.times[idx], np.nan)

    def test(self, seconds=3.0):
        """统计最后命中后的有效穿空，视角基线以本段首个反证原点为参考。"""
        active = self.cleared & (self.times > self.stamp - seconds)
        i = np.argmax(active, axis=1)
        baseline = np.linalg.norm(self.origins[:, None] - self.origins[None, :], axis=2)
        spread = np.where(active, baseline[i], 0.0).max(axis=1)
        count = active.sum(axis=1)
        wide = (count >= 3) & (self.last_free - self.times[i] >= 0.50)
        return wide & (spread >= 0.10), wide, count, spread


def measure(scans, planes, stamp, neighbors=8, historical=True):
    """评分和识别单独调用，历史模式拒绝时间越界。"""
    times = np.array([scan.stamp for scan in scans])
    if (np.diff(times) <= 0).any() or ((times <= stamp) != historical).any():
        raise ValueError("scan outside time split")
    origins = np.array([scan.origin for scan in scans])
    fixed = np.empty((len(planes), len(scans)), dtype=np.uint8)
    adaptive = np.empty_like(fixed)
    for index, scan in enumerate(scans):
        age = stamp - scan.stamp if historical else None
        fixed[:, index], vote = intersect(scan, planes, neighbors, age)
        if historical:
            adaptive[:, index] = vote
    return (Ledger(stamp, fixed, times, origins),
            Ledger(stamp, adaptive, times, origins) if historical else None)
