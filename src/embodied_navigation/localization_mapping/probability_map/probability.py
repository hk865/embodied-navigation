"""按有效重访机会更新固定假设，提供同分母的概率和几何评分。"""
from dataclasses import replace
from math import fsum

import numpy as np
from scipy.special import expit, logit, xlogy

from .records import Belief


def posterior(prior: Belief, groups):
    """仅对预先按条件去相关的静态事件求和。状态转移或模型改变需重算似然。"""
    valid = [g for g in groups if g.opportunity and g.outcome in ("hit", "pass")]

    def update(p, field):
        ratios = [getattr(g, field) for g in valid if getattr(g, field) is not None]
        if p is None or not ratios:
            return p
        return float(expit(logit(p) + fsum(ratios)))

    return replace(prior, existence=update(prior.existence, "existence_llr"),
                   stability=update(prior.stability, "stability_llr"))


def binary_scores(predicted, observed):
    """未知标签及拒判以 NaN 输入。概率为零的错判保留无限对数损失。"""
    p, y = np.asarray(predicted, float), np.asarray(observed, float)
    known = np.isfinite(y)
    if p.shape != y.shape or not np.isin(y[known], (0, 1)).all():
        raise ValueError("需要同形二元事件及概率")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("概率越界")
    selected = known & np.isfinite(p)
    p, y = p[selected], y[selected]
    return dict(total=int(known.size), valid=int(known.sum()), scored=int(p.size),
                coverage=float(p.size / known.sum()) if known.any() else None,
                brier=float(np.mean((p-y)**2)) if p.size else None,
                nll=float(-np.mean(xlogy(y, p)+xlogy(1-y, 1-p))) if p.size else None)


def depth_scores(predicted, observed, tolerance=0.10):
    """对全部有效目标报告覆盖与命中，另报可预测子集误差。"""
    p, y = np.asarray(predicted, float), np.asarray(observed, float)
    if p.shape != y.shape:
        raise ValueError("距离数组形状不同")
    valid = np.isfinite(y) & (y > 0)
    selected = valid & np.isfinite(p) & (p > 0)
    err = np.abs(p[selected] - y[selected])
    n = int(valid.sum())
    return dict(valid=n, predicted=int(err.size), hits=int((err <= tolerance).sum()),
                coverage=float(err.size / n) if n else None,
                hit_rate=float((err <= tolerance).sum()/n) if n else None,
                median=float(np.median(err)) if err.size else None,
                p90=float(np.percentile(err, 90)) if err.size else None)
