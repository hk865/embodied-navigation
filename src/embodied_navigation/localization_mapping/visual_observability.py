"""固定块预算的视觉可观测性试验。切空间按平移在前、旋转在后排列。"""

import numpy as np


def supported(depth, history, tolerance=0.10):
    """历史射线已投到同一视角。零表示缺测或遮挡，不作独立支持。"""
    return np.sum((history > 0) & (np.abs(history - depth[:, None]) < tolerance), axis=1) >= 2


def photo_rows(points, gradient, camera):
    """计算左扰动 exp(ξ) p 的光度雅可比，保留每块所有行。"""
    x, y, z = np.moveaxis(points, -1, 0)
    dx = gradient[..., 0] * camera.fx / z
    dy = gradient[..., 1] * camera.fy / z
    d = np.stack((dx, dy, -(dx * x + dy * y) / z), axis=-1)
    return np.concatenate((d, np.cross(points, d)), axis=-1)


def blocks(jacobian, sigma, shared_sigma):
    """块内共享误差的协方差为 σ²I+τ²11ᵀ，最后一列是所有块共用的亮度偏移。"""
    n = jacobian.shape[1]
    cov = np.eye(n) * sigma**2 + shared_sigma**2
    h = np.concatenate((jacobian, np.ones_like(jacobian[..., :1])), axis=-1)
    return np.linalg.inv(np.linalg.cholesky(cov)) @ h


def _distributed(order, cell, budget):
    """每轮取各非空网格最高梯度的一块，直至耗尽预算。"""
    count = {}
    rounds = []
    for i in order:
        c = cell[i]
        n = count.get(c, 0)
        rounds.append(n)
        count[c] = n + 1
    return order[np.argsort(rounds, kind="stable")[:budget]]


def select(rule, mask, gradient, cell, rows, base, weak, budget):
    """返回整块编号，向量 weak 在量纲归一的六维坐标系内。无残差或真值输入。"""
    ids = np.flatnonzero(mask)
    if len(ids) < budget:
        return ids[:0]
    j = rows[ids, :, :6]
    if rule == "grid":
        score = np.sum(gradient[ids]**2, axis=(1, 2))
        return _distributed(ids[np.argsort(-score, kind="stable")], cell, budget)
    if rule == "norm":
        score = np.sum(j*j, axis=(1, 2))
    elif rule == "weak":
        score = np.sum((j @ weak)**2, axis=1)
    elif rule == "conditional":
        # 一维弱向的边际信息等于方差的倒数，逐步更新全状态避免重复占用。
        result = []
        u = np.r_[weak, 0.]
        h = base.copy()
        for _ in range(budget):
            candidates = rows[ids]
            updated = h + candidates.swapaxes(1, 2) @ candidates
            variance = (np.linalg.inv(updated) @ u) @ u
            winner = np.argmin(variance)
            result.append(ids[winner])
            h = updated[winner]
            ids = np.delete(ids, winner)
        return np.asarray(result)
    else:
        raise ValueError(rule)
    return ids[np.argsort(-score, kind="stable")[:budget]]


def solve(selected, base, rhs, rows, measurements):
    """对所有选中块作相同的七变量联合最小二乘，未选时退回几何先验。"""
    a = rows[selected].reshape(-1, 7)
    b = measurements[selected].ravel()
    return np.linalg.solve(base + a.T @ a, rhs + a.T @ b)
