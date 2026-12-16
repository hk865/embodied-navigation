"""有限面首回波的条件预测、事后归属与按包归并的重访证据。"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, ndtr

from .geometry import intersect
from .records import ObsKey, PatchRef

NEAR, FAR = .5, 12.
MATCH, PASS = .10, .30
DETECTION = .96
PRESENT_HIT, ABSENT_HIT = .95, .10
PRIOR = .9


@dataclass(frozen=True)
class Forecast:
    """每条有交点的射线一行预测，所有层及其混合质量保留逐交点数组。"""
    session: str
    packet: int
    source: np.ndarray
    ray: np.ndarray
    target: np.ndarray
    depth: np.ndarray
    score: np.ndarray
    layer: np.ndarray
    plane: np.ndarray
    distance: np.ndarray
    mass: np.ndarray
    unknown: np.ndarray
    sigma: np.ndarray
    normalizer: np.ndarray
    llr_shift: np.ndarray


@dataclass(frozen=True)
class Result:
    """label 只对首面命中、穿空取值，归属概率则保留其他深度层和未建模来源。"""
    forecast: Forecast
    label: np.ndarray
    occluded: np.ndarray
    association: np.ndarray
    unknown: np.ndarray
    groups: int


def _mixture(mass, unknown, layer, value, fallback):
    return np.bincount(layer, weights=mass*value, minlength=len(unknown)) + unknown*fallback


class Revisit:
    """一次实例只处理一个冻结几何窗。每包先全体预测再统一提交。"""
    def __init__(self, planes, session="fixture"):
        self.session = session
        self.planes = planes
        self.votes = np.zeros(len(planes))
        self.discrete = np.full(len(planes), logit(PRIOR))
        self.continuous = self.discrete.copy()
        self.last = -1
        self.pending = None

    def predict(self, packet, sample, origins, unit):
        """仅接收光心、方向和帧内唯一采样号，不接收本次测距。"""
        if self.pending is not None or packet <= self.last:
            raise ValueError("每包只可按序预测并提交一次")
        if len(np.unique(sample)) != len(sample) or len(sample) != len(unit):
            raise ValueError("同源样本重复或缺失")
        hits = intersect(self.planes, origins, unit, min_range=NEAR, max_range=FAR)
        ray, start, layer = np.unique(hits.ray, return_index=True, return_inverse=True)
        layer = layer.ravel()
        j, d = hits.plane, hits.depth
        target, t = j[start], d[start]
        # 每束第一层概率乘以前层全部未触发的概率。保留最后的未知来源。
        a = DETECTION * expit(self.continuous[j])
        before = np.r_[0., np.cumsum(np.log1p(-a))]
        mass = a * np.exp(before[:-1] - before[start][layer])
        unknown = np.exp(np.add.reduceat(np.log1p(-a), start))
        cosine = np.abs(np.einsum("ij,ij->i", unit[hits.ray], self.planes.normal[j]))
        sigma = np.hypot(.03, self.planes.rms[j]/cosine)
        norm = ndtr((FAR-d)/sigma) - ndtr((NEAR-d)/sigma)

        def integral(lo, hi):
            lo = np.clip(lo, NEAR, FAR)
            hi = np.clip(hi, NEAR, FAR)
            value = (ndtr((hi[layer]-d)/sigma)-ndtr((lo[layer]-d)/sigma))/norm
            return _mixture(mass, unknown, layer, value, (hi-lo)/(FAR-NEAR)), value[start]

        hit, first_hit = integral(t-MATCH, t+MATCH)
        free, first_free = integral(t+PASS, np.full_like(t, FAR))
        # 用同一有效机会条件校正存在与缺席模型的似然比。
        first_valid = first_hit + first_free
        bg_valid = (hit + free - mass[start]*first_valid)/(1.-mass[start])
        bg_valid = np.maximum(bg_valid, 1e-12)
        shift = np.log(bg_valid/(DETECTION*first_valid + (1-DETECTION)*bg_valid))
        discrete = ABSENT_HIT + (PRESENT_HIT-ABSENT_HIT)*expit(self.discrete[target])
        score = np.column_stack((self.votes[target], logit(discrete),
                                 logit(np.clip(hit/(hit+free), 1e-6, 1-1e-6))))
        self.pending = Forecast(self.session, packet, sample[ray], ray, target, t, score, layer, j,
                                d, mass, unknown, sigma, norm, shift)
        return self.pending

    def observe(self, forecast, measured):
        """独立记录首面的穿空与后层责任，近景和不确定带不更新首面。"""
        if forecast is not self.pending:
            raise ValueError("预测过期或已重复提交")
        f = forecast
        z = measured[f.ray]
        valid = np.isfinite(z) & (z >= NEAR) & (z <= FAR)
        hit = valid & (z >= f.depth-MATCH) & (z <= f.depth+MATCH)
        free = valid & (z > f.depth+PASS)
        occluded = valid & (z < f.depth-MATCH)
        label = np.where(hit, 1., np.where(free, 0., np.nan))

        # 归属仅对有效测距定义，缺测显式返回未知。
        diff = (z[f.layer]-f.distance)/f.sigma
        density = np.exp(-.5*diff**2)/(np.sqrt(2*np.pi)*f.sigma*f.normalizer)
        fallback = 1./(FAR-NEAR)
        total = _mixture(f.mass, f.unknown, f.layer, density, fallback)
        association = np.where(valid[f.layer], f.mass*density/total[f.layer], np.nan)
        unknown = np.where(valid, f.unknown*fallback/total, np.nan)
        first = np.flatnonzero(np.diff(f.layer, prepend=-1))
        absent = (total-f.mass[first]*density[first])/(1-f.mass[first])
        absent = np.maximum(absent, 1e-12)
        present = DETECTION*density[first] + (1-DETECTION)*absent
        ratio = np.log(present/absent) + f.llr_shift

        # 同一束的终点和沿途反证共享来源。一次扫描一个面最多贡献一个平均增量。
        active = hit | free
        ids, groups, counts = np.unique(f.target[active], return_inverse=True, return_counts=True)
        frac = np.bincount(groups, weights=label[active])/counts
        self.votes[ids] = np.clip(self.votes[ids] + np.sign(frac-.5), -3, 3)
        self.discrete[ids] += (frac*np.log(PRESENT_HIT/ABSENT_HIT) +
                               (1-frac)*np.log((1-PRESENT_HIT)/(1-ABSENT_HIT)))
        self.continuous[ids] += np.bincount(groups, weights=ratio[active])/counts
        self.pending = None
        self.last = f.packet
        return Result(f, label, occluded, association, unknown, len(ids))


def patch_check(reference, observed, valid, patch: PatchRef, result: Result, plane):
    """合成共视验证。深度来自同一束，只作可见性筛选，不向概率更新器增加一票。"""
    forecast = result.forecast
    if not patch.valid or len(patch.depth_sources) != 1:
        return None
    source, = patch.depth_sources
    if source != ObsKey((forecast.session, forecast.packet), "lidar", source.sample):
        return None
    ids = np.flatnonzero(forecast.source == source.sample)
    if not len(ids):
        return None
    ray, = ids
    matches = np.flatnonzero((forecast.layer == ray) & (forecast.plane == plane))
    if not len(matches) or not (result.association[matches[0]] > .5):
        return None
    x, y = np.asarray(reference)[valid], np.asarray(observed)[valid]
    if len(x) < 4:
        return None
    x, y = x-x.mean(), y-y.mean()
    denom = np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/denom) if denom > 0 else None
