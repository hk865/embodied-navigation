"""固定关键帧容量的保留与重索引对照，所有判定只依赖当前仍在场的历史。"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree


POLICIES = ("fifo", "reservoir", "mixed", "cover", "support")


@dataclass
class Slot:
    """保存帧编号、原始中心与独立重访证据。点云负载由调用方按编号读取。"""

    index: int
    center: np.ndarray
    priority: float
    evidence_s: float
    hits: int = 0


class History:
    """共同的插入、淘汰和快照接口，冷区的策略各自独立。"""

    def __init__(self, policy, size=32, hot=8, seed=17):
        if policy not in POLICIES or not 0 <= hot < size:
            raise ValueError("invalid history configuration")
        self.policy, self.size, self.hot = policy, size, hot
        self.rng = np.random.default_rng(seed)
        self.slots = []

    def insert(self, index, stamp_s, center):
        if self.policy == "support":
            for slot in self.slots:
                if stamp_s - slot.evidence_s >= 20 and np.linalg.norm(center - slot.center) <= 1.5:
                    slot.hits = min(slot.hits + 1, 3)
                    slot.evidence_s = stamp_s
        self.slots.append(Slot(index, center.copy(), self.rng.random(), stamp_s))
        if len(self.slots) <= self.size:
            return
        if self.policy == "fifo":
            evict = 0
        elif self.policy in ("reservoir", "mixed"):
            pool = self.slots if self.policy == "reservoir" else self.slots[:len(self.slots)-self.hot]
            evict = min(range(len(pool)), key=lambda j: pool[j].priority)
        else:
            # 最近距离并列时保留更新者，已获得独立重访支持的锚点更难淘汰。
            cold = self.slots[:len(self.slots)-self.hot]
            xyz = np.array([s.center for s in self.slots])
            d = cdist(xyz[:len(cold)], xyz)
            np.fill_diagonal(d, np.inf)
            bonus = np.array([s.hits for s in cold]) * 0.25 if self.policy == "support" else 0
            evict = int(np.argmin(d.min(axis=1) * (1 + bonus)))
        self.slots.pop(evict)

    def ids(self):
        return np.array([s.index for s in self.slots], dtype=np.int32)


def snapshots(policy, t, centers, seed):
    """测试夹具按查询时刻保存编号，算法只持有活跃槽。"""
    h = History(policy, seed=seed)
    seq = []
    for i, stamp in enumerate(t):
        h.insert(i, stamp, centers[i])
        seq.append(h.ids())
    return seq


def retrieve(pool, centers, query, k=4):
    """所有索引使用同一位姿版本。修订只替换坐标快照，不改历史保留集合。"""
    dsq = ((centers[pool] - query) ** 2).sum(axis=1)
    return pool[np.argsort(dsq, kind="stable")[:k]]


def balanced_retrieve(pool, centers, query, times, stamp, reserve):
    """给满足距离门的长期候选预留名额，剩余名额依次回填。"""
    ordered = retrieve(pool, centers, query, len(pool))
    near = np.linalg.norm(centers[ordered] - query, axis=1) <= 1.5
    favored = ordered[(times[ordered] <= stamp - 120.) & near][:reserve]
    others = ordered[~np.isin(ordered, favored)]
    return np.r_[favored, others[:4-len(favored)]]


def match(points, query):
    """对同一查询报告无条件最近邻距离和有限支撑的面元残差。"""
    tree = cKDTree(points)
    distances, idx = tree.query(query, k=10)
    residual = np.full(len(query), np.nan)
    supported = np.flatnonzero(distances[:, -1] <= 0.4)
    if supported.size:
        neighbors = points[idx[supported]]
        centers = neighbors.mean(axis=1)
        centered = neighbors - centers[:, None]
        values, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered / 10)
        # 切向跨度不足和混合面只计入最近邻距离，不判作零误差。
        ok = (values[:, 1] >= .02**2) & (values[:, 0] <= .025**2)
        residual[supported[ok]] = np.sum((query[supported[ok]] - centers[ok]) * vectors[ok, :, 0], axis=1)
    return distances[:, 0], residual


def classify_ray(old, observed, margin=.05):
    """同一方向已知深度上的旧点分类。仅供解析失效对照，缺测与遮挡都不构成穿空。"""
    labels = np.full(len(old), "unknown", dtype="U8")
    valid = np.isfinite(observed) & (observed > 0)
    labels[valid & (np.abs(old - observed) <= margin)] = "support"
    labels[valid & (old + margin < observed)] = "cleared"
    labels[valid & (old - margin > observed)] = "occluded"
    return labels
