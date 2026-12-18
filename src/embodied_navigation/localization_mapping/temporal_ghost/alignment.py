"""用独立拟合的局部面与稳定锚点检验公共位姿解释，输出只影响离线候选。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .visibility import FREE, HIT, Ledger


@dataclass(frozen=True)
class LocalPlanes:
    """当前点重新估计的局部几何。valid 限制采样密度和曲率。"""

    centers: np.ndarray
    normals: np.ndarray
    valid: np.ndarray


def refit(centers, points):
    """仅依据测量点求局部均值、法向和曲率，不将旧树点混入协方差。"""
    tree = cKDTree(points)
    dist, indices = tree.query(centers, k=24, distance_upper_bound=0.35)
    present = np.isfinite(dist)
    sample = np.vstack([points, np.zeros(3)])[indices]
    count = present.sum(axis=1)
    mean = sample.sum(axis=1) / np.maximum(count[:, None], 1)
    centered = (sample - mean[:, None]) * present[:, :, None]
    cov = np.einsum("nij,nik->njk", centered, centered) / np.maximum(count[:, None, None], 1)
    values, vectors = np.linalg.eigh(cov)
    valid = ((count >= 8) & (values[:, 1] > 0.0002)
             & (values[:, 0] <= 0.10 * values[:, 1]))
    return LocalPlanes(mean, vectors[:, :, 0], valid)


def fit_common(points, normals, residual, origin, train, test):
    """以平衡旋转力臂的 Huber 迭代求解刚体扰动；独立格子上验证。"""
    cross = np.cross(points - origin, normals)
    jac = np.column_stack([cross, normals])
    scale = np.array([3., 3., 3., 1., 1., 1.])
    j = jac[train] / scale
    rhs = residual[train]
    spectrum = np.linalg.eigvalsh(j.T @ j)
    rank = int(np.sum(spectrum > max(float(spectrum[-1]) * 1e-3, 1e-8)))
    ready = rank == 6 and train.sum() >= 24 and test.sum() >= 12
    delta = np.zeros(6)
    if ready:
        for _ in range(8):
            r = rhs + j @ delta
            w = np.minimum(1, 0.035 / np.maximum(np.abs(r), 1e-12))
            matrix = j.T * w
            delta = np.linalg.solve(matrix @ j + 0.05 * np.eye(6), -matrix @ rhs)
        delta /= scale
    rot = Rotation.from_rotvec(delta[:3]).as_matrix()
    shift = (points - origin) @ (rot.T - np.eye(3)) + delta[3:]
    after = residual + np.sum(shift * normals, axis=1)

    def loss(x):
        if not test.any():
            return None
        return float(np.sqrt(np.mean(np.minimum(np.abs(x[test]), 0.15) ** 2)))

    before_loss, after_loss = loss(residual), loss(after)
    accepted = (ready and before_loss > 0.005 and after_loss <= 0.8 * before_loss
                and np.linalg.norm(delta[3:]) <= 0.25
                and np.linalg.norm(delta[:3]) <= 0.10)
    stats = dict(
        train=int(train.sum()), test=int(test.sum()), rank=rank, spectrum=spectrum.tolist(),
        ready=bool(ready), accepted=bool(accepted), before=before_loss, after=after_loss,
        correction=delta.tolist(),
    )
    return stats, after, shift


def verify(planes, ledger: Ledger, candidate, local: LocalPlanes, origin):
    """按历史窗筛稳定锚点。检验集固定，不让待消失表面参与训练或验证。"""
    normal = planes[:, 3:6]
    centers = planes[:, :3]
    offset = local.centers - centers
    residual = np.sum(normal * offset, axis=1)
    near = (local.valid & (np.abs(np.sum(local.normals * normal, axis=1)) >= 0.85)
            & (np.abs(residual) <= 0.25))
    # 局部同面支持还要求质心不能只在切平面上远处出现。
    support = near & (np.abs(residual) <= 0.075) & (np.linalg.norm(offset, axis=1) <= 0.20)
    past = ledger.votes[:, ledger.times <= ledger.stamp - 0.50]
    stable = ((past == HIT).sum(axis=1) >= 3) & ~(past == FREE).any(axis=1)
    anchor = near & stable & ~candidate
    cells = np.floor(centers / 0.75).astype(int)
    train = (cells.sum(axis=1) % 2) == 0
    stats, after, shift = fit_common(
        local.centers, normal, residual, origin, anchor & train, anchor & ~train,
    )
    corrected = (near & stats["accepted"] & (np.abs(after) <= 0.075)
                 & (np.abs(residual) > 0.075)
                 & (np.linalg.norm(offset + shift, axis=1) <= 0.20))
    clear = candidate & stats["ready"] & ~support & ~corrected
    return dict(i=clear, local_support=support, local_valid=local.valid,
                corrected=corrected, anchor=anchor), stats
