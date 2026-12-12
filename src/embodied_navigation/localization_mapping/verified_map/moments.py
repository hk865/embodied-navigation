"""锚点局部点簇的十标量充分统计量与有向平面拟合。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


# 先排对称二阶矩，再排一阶矩，最后是总测量权。
_ROWS = (0, 0, 0, 1, 1, 2, 0, 1, 2, 3)
_COLS = (0, 1, 2, 1, 2, 2, 3, 3, 3, 3)


def _pack(matrix):
    return tuple(map(float, matrix[_ROWS, _COLS]))


def _matrix(moment10):
    matrix = np.empty((4, 4), dtype=np.float64)
    matrix[_ROWS, _COLS] = matrix[_COLS, _ROWS] = moment10
    return matrix


def accumulate_moments(points, weights=None) -> Tuple[float, ...]:
    """累加冻结测量权的齐次外积，输入可以是单精度传感器点。"""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("成员点须为有限的三维坐标")
    homogeneous = np.ones((len(points), 4), dtype=np.float64)
    homogeneous[:, :3] = points
    if weights is None:
        return _pack(homogeneous.T @ homogeneous)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(points),) or not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise ValueError("每个成员须对应一个有限非负权重")
    return _pack(homogeneous.T @ (homogeneous * weights[:, None]))


def transform_moments(moment10, T_W_K) -> Tuple[float, ...]:
    """固定成员集的合同变换，计算量与成员数无关。"""
    transform = np.asarray(T_W_K, dtype=np.float64)
    return _pack(transform @ _matrix(moment10) @ transform.T)


@dataclass(frozen=True)
class PlaneFit:
    """平面法向指向观测侧，特征值是点散布而非估计协方差。"""

    center: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    offset: float
    eigenvalues: Tuple[float, float, float]


def fit_oriented_plane(
    moment10, direction_W, *, min_spread_m=1e-5, max_rmse_m=0.025, max_thickness_ratio=0.10
) -> Optional[PlaneFit]:
    """按厚度及谱间隔筛选平面，再用观测侧方向消除特征向量符号歧义。"""
    if direction_W is None or moment10[-1] <= 0.0:
        return None
    matrix = _matrix(moment10) / moment10[-1]
    center = matrix[:3, 3]
    scatter = matrix[:3, :3] - np.outer(center, center)
    eigen, vectors = np.linalg.eigh(scatter)
    eigen = np.maximum(eigen, 0.0)
    if (eigen[1] <= min_spread_m**2 or eigen[0] > max_rmse_m**2
            or eigen[0] > max_thickness_ratio * eigen[1]):
        return None
    direction = np.asarray(direction_W, dtype=np.float64)
    normal = vectors[:, 0]
    projection = float(normal @ direction)
    if abs(projection) <= 1e-6 * np.linalg.norm(direction):
        return None
    if projection < 0.0:
        normal = -normal
    return PlaneFit(tuple(map(float, center)), tuple(map(float, normal)),
                    -float(normal @ center), tuple(map(float, eigen)))
