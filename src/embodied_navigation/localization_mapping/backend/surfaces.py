"""重力对齐坐标系下的实测局部平面建模与回环表面一致性门控。

调用方必须提供重力对齐坐标系（机体 z 轴不能直接当作地面法向）。
稀疏、弯曲、跨边缘或斜坡点保持未知，不做插值填洞；本模块仅做回环准入门控，
不引入独立地面高度因子，也不推断语义楼层或可通行性。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy.spatial import cKDTree


def _positive(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须为有限正数，当前收到 {value!r}")
    return float(value)


def _count(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} 必须为正整数，当前收到 {value!r}")
    return value


@dataclass(frozen=True)
class SurfaceConfig:
    """局部平面提取与覆盖一致性门控参数。"""

    cell_m: float = 0.3
    min_points: int = 6
    max_plane_rmse_m: float = 0.025
    min_spread_m: float = 0.025
    normal_tolerance_rad: float = 0.2
    merge_distance_m: float = 0.04
    correspondence_m: float = 0.3
    max_residual_m: float = 0.06
    min_coverage: float = 0.6
    min_patches: int = 1
    normal_cos_min: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "cell_m",
            "max_plane_rmse_m",
            "min_spread_m",
            "normal_tolerance_rad",
            "merge_distance_m",
            "correspondence_m",
            "max_residual_m",
        ):
            _positive(f"surface.{name}", getattr(self, name))
        _count("surface.min_points", self.min_points)
        if self.min_points < 3:
            raise ValueError(f"surface.min_points 至少为 3 才能拟合平面，当前收到 {self.min_points!r}")
        if self.normal_tolerance_rad >= np.pi / 4.0:
            raise ValueError(
                f"surface.normal_tolerance_rad 必须小于 pi/4 以避免水平与竖直面分类重叠，当前收到 {self.normal_tolerance_rad!r}"
            )
        _count("surface.min_patches", self.min_patches)
        cov = _positive("surface.min_coverage", self.min_coverage)
        if cov > 1.0:
            raise ValueError(f"surface.min_coverage 必须在 (0, 1] 内，当前收到 {self.min_coverage!r}")
        if self.normal_cos_min is not None:
            cos_min = _positive("surface.normal_cos_min", self.normal_cos_min)
            if cos_min > 1.0:
                raise ValueError(f"surface.normal_cos_min 必须在 (0, 1] 内，当前收到 {self.normal_cos_min!r}")


@dataclass(frozen=True)
class SurfacePatch:
    """单个连通实测平面片（水平面或竖直面）。"""

    kind: str
    centroid: np.ndarray
    normal: np.ndarray
    points: np.ndarray
    source_keys: tuple
    height_m: float | None

    @property
    def support_count(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class SurfaceModel:
    """一组观测点云提取出的全部实测平面片与未归类点数。"""

    patches: tuple[SurfacePatch, ...]
    unknown_points: int
    observed_points: int


@dataclass(frozen=True)
class SurfaceComparison:
    """查询侧与目标侧局部平面的几何覆盖一致性结果。"""

    accepted: bool
    reason: str
    matched_patches: int
    compared_patches: int
    rmse_m: float
    coverage_by_kind: dict[str, float] = field(default_factory=dict)


def model_surfaces(points_world, source_keys=None, config: SurfaceConfig | None = None) -> SurfaceModel:
    """按体素格拟合局部平面并做六邻域连通合并；绝不填补未观测空洞。"""
    c = config or SurfaceConfig()
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("surface 点云必须为有限 Nx3 数组")
    if source_keys is not None and len(source_keys) != len(points):
        raise ValueError("surface source_keys 长度必须与点云一致")
    cells: dict[tuple[int, int, int], list[int]] = {}
    for i, cell in enumerate(np.floor(points / c.cell_m).astype(np.int64)):
        cells.setdefault(tuple(cell), []).append(i)
    planar = {}
    for cell, indices in cells.items():
        group = points[indices]
        if len(group) < c.min_points:
            continue
        center = group.mean(axis=0)
        centered = group - center
        eigen, vectors = np.linalg.eigh(centered.T @ centered / len(group))
        # 最小特征值对应平面厚度方差，次小特征值保证平面有足够展布而非共线点。
        if eigen[1] < c.min_spread_m**2 or eigen[0] > c.max_plane_rmse_m**2:
            continue
        normal = vectors[:, 0]
        z = abs(normal[2])
        kind = (
            "horizontal"
            if z >= np.cos(c.normal_tolerance_rad)
            else "vertical"
            if z <= np.sin(c.normal_tolerance_rad)
            else None
        )
        if kind is not None:
            if normal[np.argmax(np.abs(normal))] < 0:
                normal = -normal
            planar[cell] = (indices, center, normal, kind)
    patches = []
    remaining = set(planar)
    # 预先按体素索引排序一次，保持确定性合并顺序同时避免每轮 min(remaining) 的平方复杂度。
    for first in sorted(planar):
        if first not in remaining:
            continue
        remaining.remove(first)
        indices, center, normal, kind = planar[first]
        members = list(indices)
        frontier = [first]
        while frontier:
            cell = frontier.pop()
            for axis in range(3):
                for direction in (-1, 1):
                    neighbor = list(cell)
                    neighbor[axis] += direction
                    neighbor = tuple(neighbor)
                    if neighbor not in remaining:
                        continue
                    other_indices, other_center, other_normal, other_kind = planar[neighbor]
                    if (
                        other_kind == kind
                        and abs(normal @ other_normal) >= np.cos(c.normal_tolerance_rad)
                        and abs((other_center - center) @ normal) <= c.merge_distance_m
                    ):
                        remaining.remove(neighbor)
                        frontier.append(neighbor)
                        members.extend(other_indices)
        observed = points[members].copy()
        centroid = observed.mean(axis=0)
        keys = () if source_keys is None else tuple(dict.fromkeys(source_keys[i] for i in members))
        patches.append(
            SurfacePatch(
                kind=kind,
                centroid=centroid,
                normal=normal,
                points=observed,
                source_keys=keys,
                height_m=float(centroid[2]) if kind == "horizontal" else None,
            )
        )
    support = sum(p.support_count for p in patches)
    return SurfaceModel(tuple(patches), len(points) - support, len(points))


def compare_surfaces(query: SurfaceModel, target: SurfaceModel, config: SurfaceConfig | None = None) -> SurfaceComparison:
    """校验查询侧各方向实测平面在目标子图中的覆盖率与法向残差。"""
    c = config or SurfaceConfig()
    if len(query.patches) < c.min_patches or len(target.patches) < c.min_patches:
        return SurfaceComparison(False, "insufficient_surface_observations", 0, len(query.patches), float("inf"))
    cos_tol = float(c.normal_cos_min) if c.normal_cos_min is not None else float(np.cos(c.normal_tolerance_rad))
    matched, errors, coverage = 0, [], {}
    for kind in ("horizontal", "vertical"):
        query_patches = [p for p in query.patches if p.kind == kind]
        if not query_patches:
            continue
        target_patches = [p for p in target.patches if p.kind == kind]
        total = sum(p.support_count for p in query_patches)
        accepted = 0
        if target_patches:
            target_points = np.vstack([p.points for p in target_patches])
            normals = np.vstack([np.tile(p.normal, (p.support_count, 1)) for p in target_patches])
            tree = cKDTree(target_points)
            for patch in query_patches:
                distance, index = tree.query(patch.points)
                residual = np.abs(np.einsum("ij,ij->i", patch.points - target_points[index], normals[index]))
                normal_ok = np.abs(normals[index] @ patch.normal) >= cos_tol
                consistent = (distance <= c.correspondence_m) & (residual <= c.max_residual_m) & normal_ok
                # 墙角/平面交界处最近点可能落在另一正交墙面上：仅对半径内未命中的点补查半径内兼容法向点。
                corner_retry = np.flatnonzero((distance <= c.correspondence_m) & (~consistent))
                if len(corner_retry) > 0:
                    neighbors_list = tree.query_ball_point(patch.points[corner_retry], r=c.correspondence_m)
                    for idx_local, nbrs in zip(corner_retry, neighbors_list):
                        if not nbrs:
                            continue
                        nbr_arr = np.asarray(nbrs, dtype=np.intp)
                        nbr_norm_ok = np.abs(normals[nbr_arr] @ patch.normal) >= cos_tol
                        if not np.any(nbr_norm_ok):
                            continue
                        cand = nbr_arr[nbr_norm_ok]
                        cand_res = np.abs(np.einsum("ij,ij->i", patch.points[idx_local] - target_points[cand], normals[cand]))
                        min_res = float(cand_res.min())
                        if min_res <= c.max_residual_m:
                            consistent[idx_local] = True
                            residual[idx_local] = min_res
                count = int(consistent.sum())
                accepted += count
                errors.extend(residual[consistent])
                matched += int(count / patch.support_count >= c.min_coverage)
        coverage[kind] = accepted / total
    rmse = float(np.sqrt(np.mean(np.square(errors)))) if errors else float("inf")
    ok = matched >= c.min_patches and all(v >= c.min_coverage for v in coverage.values())
    return SurfaceComparison(ok, "consistent" if ok else "surface_mismatch", int(matched), len(query.patches), rmse, coverage)


def within_face(points_W, surface, anchors):
    """在锚点局部平面测试外环与孔，缺环时沿用已测包围盒。"""
    if not surface.local_polygon:
        return np.ones(len(points_W), dtype=bool)
    anchor = np.asarray(anchors[surface.anchor_id])
    local = (points_W - anchor[:3, 3]) @ anchor[:3, :3]
    axes = np.arange(3) != np.argmax(np.abs(anchor[:3, :3].T @ surface.normal_W))
    xy = local[:, axes]

    def inside(ring):
        vertices = np.asarray(ring)[:, axes]
        mask = np.zeros(len(xy), dtype=bool)
        for a, b in zip(vertices, np.roll(vertices, 1, axis=0)):
            if a[1] == b[1]:
                continue
            crosses = (xy[:, 1] < a[1]) != (xy[:, 1] < b[1])
            mask ^= crosses & (xy[:, 0] < a[0] + (xy[:, 1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        return mask

    mask = inside(surface.local_polygon)
    for hole in surface.holes:
        mask &= ~inside(hole)
    return mask


def historical_plane_covariance(surface, snapshot, range_sigma_m):
    """在固定的已发布锚位姿下估计共享面协方差，并保留跨锚拟合分歧。

    每个来源锚最多贡献一票；测距方差给出单捕获下限。缺少独立锚
    或组内横向展布时返回未知，不能把散布特征值当作面参数协方差。
    """
    if surface.plane_cov is not None:
        return np.asarray(surface.plane_cov, dtype=float).reshape(3, 3)
    from .observability import moment_matrix, plane_tangent

    normal = np.asarray(surface.normal_W)
    tangent = plane_tangent(normal)
    center = np.asarray(surface.center_W)
    anchors = {}
    seen = set()
    capture_hosts = {}
    for part in surface.contributions:
        capture = part.evidence.capture_id
        if capture_hosts.setdefault(capture, part.anchor_id) != part.anchor_id:
            continue
        if part.contribution_id in seen:
            continue
        seen.add(part.contribution_id)
        transform = np.array(snapshot.anchors[part.anchor_id], dtype=float, copy=True)
        transform[:3, 3] -= center
        local = anchors.setdefault(part.anchor_id, np.zeros((4, 4)))
        local += transform @ moment_matrix(part.moment10) @ transform.T
    basis = np.zeros((4, 3))
    basis[:3, :2] = tangent
    basis[3, 2] = -1.
    estimates, precisions = [], []
    for moment in anchors.values():
        avg = moment / moment[3, 3]
        scatter = avg[:3, :3] - np.outer(avg[:3, 3], avg[:3, 3])
        eig, vec = np.linalg.eigh(scatter)
        if eig[1] <= np.finfo(float).eps or eig[1] <= 4. * eig[0]:
            continue
        n = vec[:, 0]
        n = n if n @ normal >= 0. else -n
        estimates.append(np.r_[tangent.T @ n, n @ avg[:3, 3]])
        precisions.append(basis.T @ avg @ basis / (range_sigma_m**2 + max(0., eig[0])))
    if len(estimates) < 2:
        return None
    measurement = np.linalg.solve(sum(precisions), np.eye(3))
    return measurement + np.cov(np.asarray(estimates).T)
