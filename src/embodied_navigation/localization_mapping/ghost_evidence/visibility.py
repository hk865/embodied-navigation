"""从过去、未来和隔开的一段留出扫描复核可见性。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .records import OFFSETS, nearest

UNKNOWN, FREE, HIT, OCCLUDED = range(4)
VOTES = ("unknown", "free", "hit", "occluded")
STATUS = ("insufficient", "free", "hit", "occluded", "mixed")


def classify(residual, margin=.30):
    """米制有符号余量，缺测与迟滞区维持未知。"""
    return np.select((residual > margin, np.abs(residual) <= .10, residual < -.10),
                     (FREE, HIT, OCCLUDED), UNKNOWN).astype("u1")


def consensus(votes):
    """每行一个六帧窗口。未知和更近的前景均不投穿空票。"""
    free = (votes == FREE).sum(axis=1)
    hit = (votes == HIT).sum(axis=1)
    occ = (votes == OCCLUDED).sum(axis=1)
    return np.select(((free >= 3) & (hit == 0), hit >= 3, occ >= 3,
                      free+hit+occ >= 3), (FREE, HIT, OCCLUDED, 4), UNKNOWN).astype("u1")


def clusters(centers, mask):
    """返回局部簇标识、每面所属簇大小。非矛盾面为 −1、0。"""
    subset = centers[mask]
    labels = np.full(len(centers), -1, dtype="i4")
    size = np.zeros(len(centers), dtype="i4")
    if len(subset):
        rows, cols = cKDTree(subset).query_pairs(.45, output_type="ndarray").T
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(subset),)*2)
        _, component = connected_components(graph, directed=False)
        labels[mask] = component
        size[mask] = np.bincount(component)[component]
    return labels, size


def directions(points):
    distance = np.linalg.norm(points, axis=1)
    return np.divide(points, distance[:, None], where=distance[:, None] > 0,
                     out=np.zeros_like(points, dtype=float)), distance


def angular_radius(degrees):
    return 2*np.sin(np.deg2rad(degrees)/2)


def distinct_views(votes, centers, origins):
    """按时间顺序保留彼此相距至少三度的穿空票。"""
    out = votes.copy()
    for start in range(0, votes.shape[1], 6):
        view = centers[:, None, :] - origins[None, start:start+6]
        view /= np.maximum(np.linalg.norm(view, axis=2, keepdims=True), 1.e-12)
        for i in range(1, view.shape[1]):
            dot = np.einsum("ij,ikj->ik", view[:, i], view[:, :i])
            repeat = ((out[:, start:start+i] == FREE) & (dot > np.cos(np.deg2rad(3)))).any(axis=1)
            out[repeat & (votes[:, start+i] == FREE), start+i] = UNKNOWN
    return out


def conservative(rows, residual, count):
    """支持优先，其余邻域全票才记穿空或遮挡。"""
    n = np.bincount(rows, minlength=count)
    votes = classify(residual)
    free, hit, occ = [np.bincount(rows[votes == v], minlength=count)
                      for v in (FREE, HIT, OCCLUDED)]
    return np.select((hit > 0, (n > 0) & (free == n), (n > 0) & (occ == n)),
                     (HIT, FREE, OCCLUDED), UNKNOWN).astype("u1")


def finite_surface(planes, origin, rays):
    """只用非掠射且同时落在叶盒与有限盘内的交点。"""
    delta = planes[:, :3]-origin
    normal = planes[:, 3:6]
    den = np.einsum("ij,ij->i", normal, rays)
    num = np.einsum("ij,ij->i", normal, delta)
    depth = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) >= .25)
    hit = origin + rays*depth[:, None]
    in_box = (np.abs(hit-planes[:, 6:9]) <= planes[:, 9:10]+1.e-6).all(axis=1)
    in_disk = np.linalg.norm(hit-planes[:, :3], axis=1) <= 3*planes[:, 10]
    return (depth > 0) & in_box & in_disk, depth


class ScanIndex:
    """只缓存相邻查询复用的球面方向树。"""

    def __init__(self, replay):
        self.replay = replay
        self.cloud = lru_cache(maxsize=24)(self._cloud)

    def _cloud(self, scan, use_imu):
        replay = self.replay
        origin = replay.imu[scan] if use_imu else replay.lidar[scan]
        world = replay.scans[scan]["xyz"]
        unit, ranges = directions(world-origin)
        valid = np.isfinite(world).all(axis=1) & (ranges > 0)
        return cKDTree(unit[valid]), ranges[valid], origin

    def evidence(self, planes, time, full=False, use_imu=False):
        """主近邻与一因子敏感性共用原始射线，不按写图标志筛选。"""
        target = time+OFFSETS
        stamps = self.replay.scans.time
        indices = nearest(stamps, target)
        valid = np.abs(stamps[indices]-target) <= .08
        angles = np.full((len(planes), len(target)), np.inf)
        error = np.full(angles.shape, np.nan)
        origins = np.full((len(target), 3), np.nan)
        cone = np.zeros(angles.shape, "u1")
        support = np.zeros_like(cone)
        for j in np.flatnonzero(valid):
            tree, z, origin = self.cloud(int(indices[j]), use_imu)
            origins[j] = origin
            unit, depth = directions(planes[:, :3]-origin)
            dist, col = tree.query(unit, distance_upper_bound=angular_radius(1.5))
            ok = (col < len(z)) & (depth > 0)
            angles[ok, j] = dist[ok]
            error[ok, j] = z[col[ok]]-depth[ok]
            if full:
                pairs = cKDTree(unit).sparse_distance_matrix(
                    tree, angular_radius(1), output_type="ndarray")
                rows, cols = pairs["i"], pairs["j"]
                cone[:, j] = conservative(rows, z[cols]-depth[rows], len(planes))
                keep, d = finite_surface(planes[rows], origin, tree.data[cols])
                support[:, j] = conservative(rows[keep], z[cols[keep]]-d[keep], len(planes))
        votes = classify(np.where(angles <= angular_radius(1), error, np.nan))
        variants = dict(primary=votes)
        if full:
            variants.update(narrow=classify(np.where(angles <= angular_radius(.5), error, np.nan)),
                            wide=classify(error),
                            cone=cone, finite=support, views=distinct_views(votes, planes[:, :3], origins))
            for key, margin in (("short", .20), ("long", .45)):
                variants[key] = classify(np.where(angles <= angular_radius(1), error, np.nan), margin)
        return variants, np.where(valid, stamps[indices], np.nan), origins
