"""位姿图的因子输入与有向平面约束联合求解。"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import sparse

from ..proprio_observer.contract import ProprioMotionPrior
from .pose_graph import PoseGraph


class GraphFactor(Protocol):
    """把一项测量加入图中，测量值和残差均使用米与弧度。"""
    def attach(self, graph: "FactorGraph") -> None: ...


@dataclass(frozen=True)
class RelativeSE3:
    source: object
    target: object
    transform: np.ndarray
    information: np.ndarray
    robust: bool = False

    def attach(self, graph: "FactorGraph") -> None:
        graph.add_edge(self.source, self.target, self.transform, self.information, robust=self.robust)


@dataclass(frozen=True)
class GravityPrior:
    key: object
    up_body: np.ndarray
    sigma_rad: float
    robust: bool = False

    def attach(self, graph: "FactorGraph") -> None:
        graph.add_gravity_prior(self.key, self.up_body, self.sigma_rad, robust=self.robust)


@dataclass(frozen=True)
class ProprioPreint:
    """本体估计器在两个已对齐关键帧之间给出的机体系增量。"""
    source: object
    target: object
    prior: ProprioMotionPrior
    robust: bool = False

    def attach(self, graph: "FactorGraph") -> None:
        if not self.prior.valid:
            raise ValueError("无效的本体增量不能加入位姿图")
        information = np.linalg.solve(self.prior.delta_covariance, np.eye(6))
        graph.add_edge(self.source, self.target, self.prior.delta_t_body, information, robust=self.robust)


@dataclass(frozen=True)
class OrientedPlaneCluster:
    """已关联机体系点簇与固定参考平面，平面以世界系一点和单位法向表示。"""
    key: object
    points_body: np.ndarray
    center_world: np.ndarray
    normal_world: np.ndarray
    sigma_m: float

    def attach(self, graph: "FactorGraph") -> None:
        index = graph.index[self.key]
        points = np.asarray(self.points_body, dtype=float)
        center = np.asarray(self.center_world, dtype=float)
        normal = np.asarray(self.normal_world, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("有向平面因子需要有限的三维实测点簇")
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("平面中心需要有限的三维坐标")
        if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
            raise ValueError("参考平面法向需要有限的非零三维向量")
        if not np.isfinite(self.sigma_m) or self.sigma_m <= 0:
            raise ValueError("点到平面残差的标准差必须为正")
        graph.plane_clusters.append((index, points.copy(), center.copy(), normal / np.linalg.norm(normal), self.sigma_m))


class FactorGraph(PoseGraph):
    """沿用稀疏位姿图的锚点与鲁棒核，并为实测平面簇累加右扰动雅可比。"""
    def add_factor(self, factor: GraphFactor) -> None:
        factor.attach(self)

    def optimize(self, iterations: int = 20, *, use_cpp: bool = True) -> dict:
        return super().optimize(iterations, use_cpp=use_cpp and not self.plane_clusters)

    def _plane_blocks(self, poses):
        for index, points, center, normal, sigma in self.plane_clusters:
            pose = poses[index]
            direction = pose[:3, :3].T @ normal
            residual = (points @ direction + (pose[:3, 3] - center) @ normal) / sigma
            yield index, residual, direction, points, sigma

    def _cost(self, poses):
        cost = super()._cost(poses)
        for _, residual, _, _, _ in self._plane_blocks(poses):
            cost += float(residual @ residual)
        return cost

    def _normal_equations(self, poses):
        hessian, gradient = super()._normal_equations(poses)
        if not self.plane_clusters:
            return hessian, gradient
        diagonal = np.zeros((len(poses) - 1, 6, 6))
        for index, residual, direction, points, sigma in self._plane_blocks(poses):
            if index == 0:
                continue
            jacobian = np.column_stack((np.broadcast_to(direction, points.shape), np.cross(points, direction))) / sigma
            slot = index - 1
            diagonal[slot] += jacobian.T @ jacobian
            gradient[6 * slot:6 * slot + 6] += jacobian.T @ residual
        return hessian + sparse.block_diag(diagonal, format="csr"), gradient
