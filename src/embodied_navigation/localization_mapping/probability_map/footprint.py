"""同代平面内比较回波与穿空落点，以稀疏掩码改变深度预测。"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .geometry import Planes


@dataclass(frozen=True)
class FootprintModel:
    width: float = .1
    same: float = .02
    support: float = .1
    clearance: float = .3
    translation: float = .01
    angular: float = .002
    packets: int = 2


def cells(planes, index, uv, width):
    """矩形右边界归入最后一个格，避免单点边界产生额外支撑。"""
    half = planes.half[index]
    local = np.floor((uv + half) / width).astype(int)
    return np.minimum(np.maximum(0, local), np.ceil(2*half / width).astype(int)-1)


@dataclass(frozen=True)
class FootprintEvidence:
    """行号与同一批平面对象绑定。只记录含穿空的面内区域。"""
    planes: Planes
    width: float
    counts: dict
    rows: tuple

    def classify(self, scale=1.):
        """近同位优先，足迹包络触碰或本格存在命中均按难分处理。"""
        result = dict(same=0, separated=0, unresolved=0, insufficient=0)
        selected = set()
        for key, vote, ratio in self.rows:
            if vote == "candidate":
                vote = "separated" if ratio > scale else "unresolved"
            result[vote] += 1
            if vote == "separated":
                selected.add(key)
        result["planes_affected"] = len(set(k[0] for k in selected))
        return result, frozenset(selected)


def _measure(uv, radius, clear, supported):
    """逐对比较，按行分块限制临时矩阵规模，保留最小间距和最小尺度比。"""
    gap = ratio = np.inf
    for start in range(0, len(clear), 32):
        block = clear[start:start+32]
        distance = cdist(uv[block], uv[supported])
        gap = min(gap, distance.min())
        bound = radius[block, None] + radius[supported]
        ratio = min(ratio, (distance/bound).min())
    return gap, ratio


def diagnose(planes, hits, directions, measured, packet, model=FootprintModel()):
    """给定可见性查询及回波，统计固定代号上的同位、异位与拒判。"""
    first = np.unique(hits.ray, return_index=True)[1]
    ids, ray, depth = hits.plane[first], hits.ray[first], hits.depth[first]
    uv = hits.uv[first]
    unit = directions[ray]
    cosine = np.abs(np.einsum('ij,ij->i', unit, planes.normal[ids])) / np.linalg.norm(unit, axis=1)
    residual = measured[ray] - depth
    good = np.isfinite(residual) & (measured[ray] > 0)
    support = good & (abs(residual) <= model.support)
    clear = good & (residual >= np.maximum(model.clearance, 3*planes.rms[ids]/cosine))
    blocked = good & (residual < -model.support)
    counts = dict(observed=len(measured), missed=len(measured)-len(first), hit=int(support.sum()),
                  passed=int(clear.sum()), blocked=int(blocked.sum()),
                  uncertain=int((~(support | clear | blocked)).sum()))
    radius = (model.translation + model.angular*depth) / cosine
    footprint = cells(planes, ids, uv, model.width)
    order = np.argsort(ids, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(ids[order]))+1)
    rows = []
    mixed = 0
    for group in groups:
        through = group[clear[group]]
        if not len(through):
            continue
        successful = group[support[group]]
        mixed += int(len(successful) > 0)
        verified = np.unique(packet[ray[successful]]).size >= model.packets
        unique, inverse = np.unique(footprint[through], axis=0, return_inverse=True)
        for i, cell in enumerate(unique):
            indices = through[inverse.reshape(-1) == i]
            key = (int(ids[group[0]]), int(cell[0]), int(cell[1]))
            if not verified or np.unique(packet[ray[indices]]).size < model.packets:
                rows.append((key, "insufficient", 0.))
                continue
            gap, ratio = _measure(uv, radius, indices, successful)
            if gap <= model.same:
                vote = "same"
            elif np.any(np.all(footprint[successful] == cell, axis=1)):
                vote = "unresolved"
            else:
                vote = "candidate"
            rows.append((key, vote, float(ratio)))
    counts["mixed_planes"] = mixed
    return FootprintEvidence(planes, model.width, counts, tuple(rows))


def predict(planes, hits, n, evidence, scale=1.):
    """固定同一批支撑与同一束候选。跳过局部首交后查找下一未屏蔽面。"""
    if planes is not evidence.planes:
        raise ValueError("需在当前地图版本上重算足迹")
    _, selected = evidence.classify(scale)
    whole = np.isin(hits.plane, [k[0] for k in selected])
    local = whole.copy()
    cell = cells(planes, hits.plane[whole], hits.uv[whole], evidence.width)
    local[whole] = [(p, a, b) in selected for p, (a, b) in zip(hits.plane[whole], cell)]

    def first_of(keep):
        values = np.full(n, np.nan)
        ray, index = np.unique(hits.ray[keep], return_index=True)
        values[ray] = hits.depth[keep][index]
        return values

    base = first_of(slice(None))
    masked = first_of(~local)
    alternative = np.isfinite(masked) & (masked > base)
    return dict(base=base, whole=first_of(~whole), local=masked,
                backed=np.where(alternative, masked, base))
