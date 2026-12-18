"""冻结雷达历史，按方位交叉留出，分离点面定位权重和写图资格。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from embodied_navigation.common.geometry.lie import se3_exp, se3_log, se3_right_jacobian_inv
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from .backend.registration import estimate_normals, MIN_POINTS


@dataclass(frozen=True)
class Treatment:
    robust: bool = True
    anchors: bool = False
    retest: bool = False
    filter_map: bool = False
    expand: bool = False
    selection: str = "static"
    retain: bool = False


ARMS = {
    "balance": Treatment(anchors=True, selection="balance"),
    "history": Treatment(anchors=True, selection="history"),
    "shuffled": Treatment(anchors=True, selection="shuffled"),
    "retain": Treatment(anchors=True, retest=True, expand=True, filter_map=True, retain=True),
    "square": Treatment(robust=False),
    "robust": Treatment(),
    "static": Treatment(anchors=True),
    "rays": Treatment(retest=True),
    "static_rays": Treatment(anchors=True, retest=True),
    "map": Treatment(filter_map=True),
    "component": Treatment(anchors=True, retest=True, expand=True),
    "component_map": Treatment(anchors=True, retest=True, expand=True, filter_map=True),
    "both": Treatment(anchors=True, retest=True, filter_map=True),
}


class Evidence(IntEnum):
    UNKNOWN = 0
    SUPPORT = 1
    FOREGROUND = 2
    CLEARED = 3


@dataclass
class Registration:
    pose: np.ndarray
    weight: np.ndarray
    evidence: np.ndarray
    excluded: np.ndarray
    insert: np.ndarray
    success: bool
    fallback: int


class DepthScan:
    """已接受的雷达射线。即使几何点未入图，原始射线仍有遮挡意义。"""

    def __init__(self, pose, points):
        self.sensor = inverse_transform(pose)
        self.depth = np.linalg.norm(points, axis=1)
        self.tree = cKDTree(points / self.depth[:, None])

    def compare(self, world):
        local = transform_points(self.sensor, world)
        distance = np.linalg.norm(local, axis=1)
        unit = local / np.maximum(distance[:, None], 1e-9)
        angle, index = self.tree.query(unit, k=3)
        # 弦长约等于小角弧度。近邻射线覆盖不足时，不跨越遮挡边缘解释变化。
        error = self.depth[index] - distance[:, None]
        margin = 0.045 + distance * 0.012
        seen = angle[:, 0] < 0.026
        filled = seen & (angle[:, 2] < 0.045)
        labels = np.zeros(len(world), dtype=np.int8)
        labels[seen & (np.abs(error[:, 0]) <= margin)] = Evidence.SUPPORT
        labels[filled & (error.min(axis=1) > margin)] = Evidence.FOREGROUND
        labels[filled & (error.max(axis=1) < -margin)] = Evidence.CLEARED
        return labels


def classify(history, world):
    """每个历史时刻投一票，复核旧前景腾空时保护其后新显露的背景。"""
    votes = np.stack([history[-lag].compare(world) for lag in (1, 3, 6, 12) if len(history) >= lag])
    labels = np.zeros(len(world), dtype=np.int8)
    near = (votes == Evidence.FOREGROUND).sum(axis=0)
    hits = (votes == Evidence.SUPPORT).sum(axis=0)
    labels[(votes == Evidence.CLEARED).sum(axis=0) >= 2] = Evidence.CLEARED
    labels[(hits >= 2) & (near == 0)] = Evidence.SUPPORT
    labels[(near >= 2) & (hits < 2)] = Evidence.FOREGROUND
    return labels


class SurfaceView:
    """以最近一次成功提交的几何点构成不可变配准目标。"""

    def __init__(self, points, stable, selection="static"):
        self.points = points
        self.tree = cKDTree(points)
        self.normals = estimate_normals(points, self.tree)
        self.stable = stable
        self.balance = selection != "history"
        if selection == "balance":
            self.stable = np.ones(len(points), bool)
        if selection == "shuffled":
            self.stable = np.random.default_rng(101).permutation(stable)

    def rows(self, pose, points, anchors, robust):
        world = transform_points(pose, points)
        distance, link = self.tree.query(world)
        normal = self.normals[link]
        residual = np.einsum("ij,ij->i", normal, world - self.points[link])
        # 右扰动，先平移后旋转。q 和法向都在当前雷达坐标系。
        n = normal @ pose[:3, :3]
        jac = np.column_stack((n, np.cross(points, n)))
        weight = (distance < 0.38).astype(float)
        if anchors:
            weight *= self.stable[link]
        if anchors and self.balance:
            # 限制单扇区影响，防止近处大平面凭密度支配试定位。
            sector = _sectors(points)
            count = np.bincount(sector, weights=weight)
            weight *= 80.0 / np.maximum(count[sector], 80.0)
        if robust:
            weight /= 1 + (residual / 0.045) ** 2
        return jac, residual, weight

    def solve(self, prior, points, anchors, robust):
        """每次仅使用一份运动先验。锚点不足时显式退回全体稳健配准。"""
        pose = prior
        fallback = 0
        precision = (0.035 / np.array([0.055] * 3 + [0.016] * 3)) ** 2
        for _ in range(6):
            jac, residual, weight = self.rows(pose, points, anchors, robust)
            if np.count_nonzero(weight) < MIN_POINTS:
                if anchors:
                    return (*self.solve(prior, points, False, robust)[:2], 1)
                return prior, np.zeros(len(points)), fallback
            error = se3_log(inverse_transform(prior) @ pose)
            jp = se3_right_jacobian_inv(error)
            jt = jac.T * weight
            hessian = jt @ jac + (jp.T * precision) @ jp
            delta = np.linalg.solve(hessian, -jt @ residual - jp.T @ (precision * error))
            pose = pose @ se3_exp(delta)
            if np.linalg.norm(delta) < 1e-5:
                break
        return pose, self.rows(pose, points, anchors, robust)[2], fallback


def _sectors(points):
    return np.floor(np.arctan2(points[:, 1], points[:, 0]) * 12 / np.pi).astype(int) % 24


def folds(points):
    """交替分配约十五度扇区。任一留出点不能影响它自己的试定位。"""
    return _sectors(points) % 2 == 0


def expand_components(points, seeds):
    """仅在有种子时扩展紧凑前景。假定当前传感器的 z 轴大致向上。"""
    excluded = seeds.copy()
    near_floor = points[:, 2] < -0.45
    valid = np.ones(len(points), dtype=bool)
    if np.any(near_floor):
        bins, counts = np.unique(np.rint(points[near_floor, 2] / 0.08), return_counts=True)
        best = np.argmax(counts)
        if counts[best] >= 0.05 * len(points):
            valid &= points[:, 2] > bins[best] * 0.08 + 0.12
    if np.count_nonzero(seeds & valid) < 2:
        return excluded
    indices = np.flatnonzero(valid)
    pairs = cKDTree(points[valid]).query_pairs(0.115, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(indices), len(indices)))
    _, labels = connected_components(graph, directed=False)
    for component, count in zip(*np.unique(labels[seeds[valid]], return_counts=True)):
        if count < 2:
            continue
        members = indices[labels == component]
        extent = np.ptp(points[members], axis=0)
        if 0.35 < extent[2] < 2.4 and np.linalg.norm(extent[:2]) < 1.4:
            excluded[members] = True
    return excluded


class StaticConsensus:
    """按传入顺序处理互异扫描，输入点必须已去除无效距离。"""

    def __init__(self, arm):
        self.arm = ARMS[arm]
        self.history = deque(maxlen=12)
        self.view = None

    def probe(self, prior, points):
        evidence = np.zeros(len(points), dtype=np.int8)
        fallback = 0
        partition = folds(points)
        for held in (partition, ~partition):
            pose, weight, retried = self.view.solve(prior, points[~held], self.arm.anchors, True)
            fallback += retried
            if np.count_nonzero(weight) >= MIN_POINTS:
                evidence[held] = classify(self.history, transform_points(pose, points[held]))
        return evidence, fallback

    def update(self, prior, points):
        """试算与终算共享一个图版本，仅在终算成功后刷新历史。"""
        weight = np.zeros(len(points))
        evidence = np.zeros(len(points), dtype=np.int8)
        fallback = 0
        excluded = np.zeros(len(points), dtype=bool)
        if self.view is None:
            pose = prior
            success = len(points) >= MIN_POINTS
        else:
            evidence, fallback = self.probe(prior, points)
            excluded = evidence == Evidence.FOREGROUND
            if self.arm.expand:
                excluded = expand_components(points, excluded)
            valid = ~excluded if self.arm.retest else np.ones(len(points), bool)
            # 双阶段终算可取回非历史锚点，再剔除留出证据支持的新前景。
            pose, local_weight, retried = self.view.solve(
                prior, points[valid], self.arm.anchors and (not self.arm.retest or self.arm.retain), self.arm.robust)
            weight[valid] = local_weight
            fallback += retried
            success = np.count_nonzero(weight) >= MIN_POINTS
        insert = np.full(len(points), success)
        if self.arm.filter_map:
            insert &= ~excluded
        if success and np.count_nonzero(insert) >= MIN_POINTS:
            view = SurfaceView(transform_points(pose, points[insert]), evidence[insert] == Evidence.SUPPORT,
                               self.arm.selection)
            self.history.append(DepthScan(pose, points))
            self.view = view
        else:
            insert[:] = False
        return Registration(pose if success else prior, weight if success else np.zeros(len(points)),
                            evidence, excluded, insert, success, fallback)
