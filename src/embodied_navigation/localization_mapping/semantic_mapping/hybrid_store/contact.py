"""混合记忆存储的有限表面距离计算与实测接触足迹校验。"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree


def _triangle_distances(point, triangles):
    """返回点到封闭三角形的最短距离（含退化边情况）。"""
    start = triangles
    edges = np.roll(triangles, -1, axis=1) - start
    offsets = point - start
    length2 = np.einsum("ijk,ijk->ij", edges, edges)
    dot = np.einsum("ijk,ijk->ij", offsets, edges)
    frac = np.clip(np.divide(dot, length2, out=np.zeros_like(dot), where=length2 > 0), 0, 1)
    distance = np.linalg.norm(offsets - frac[:, :, None] * edges, axis=2).min(axis=1)
    normal = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(normal, axis=1)
    inside = (np.einsum("ijk,ik->ij", np.cross(edges, offsets), normal) >= 0).all(axis=1)
    interior = inside & (length > 0)
    distance[interior] = np.abs(np.einsum(
        "ij,ij->i", offsets[interior, 0], normal[interior]
    )) / length[interior]
    return distance


def surface_residuals(points, vertices, faces, tolerance):
    """利用顶点距离上界与三角形外接球剪枝以加速精确表面距离查询。"""
    triangles = vertices[faces]
    if len(triangles) <= 4:
        distances = np.empty(len(points), dtype=float)
        for start in range(0, len(points), 16384):
            batch = points[start:start + 16384, None, :]
            per_face = [
                _triangle_distances(batch, np.broadcast_to(tri, (len(batch), 3, 3)))
                for tri in triangles
            ]
            distances[start:start + len(batch)] = np.min(per_face, axis=0)
        selected = np.flatnonzero(distances > tolerance)
        return selected, distances[selected]
    upper = cKDTree(vertices[np.unique(faces)]).query(points)[0]
    centers = triangles.mean(axis=1)
    radius = np.linalg.norm(triangles - centers[:, None], axis=2).max()
    tree = cKDTree(centers)
    selected = []
    distances = []
    for index in np.flatnonzero(upper > tolerance):
        ids = tree.query_ball_point(points[index], np.nextafter(upper[index] + radius, np.inf))
        distance = _triangle_distances(points[index], triangles[ids]).min()
        if distance > tolerance:
            selected.append(index)
            distances.append(distance)
    return np.asarray(selected, dtype=int), np.asarray(distances)


def horizontal_hull(points, height):
    """在给定接触高度上提取实测点云的有序 XY 凸包轮廓。"""
    if len(points) < 3:
        return np.empty((0, 3))
    try:
        xy = points[ConvexHull(points[:, :2]).vertices, :2]
    except QhullError:
        return np.empty((0, 3))
    return np.column_stack((xy, np.full(len(xy), height)))


def polygon_rows(points):
    return tuple(tuple(float(x) for x in point) for point in points)


def _signed_area(points):
    return 0.5 * (points[:, 0] @ np.roll(points[:, 1], -1)
                  - points[:, 1] @ np.roll(points[:, 0], -1))


def contact_supported(surface, bottom, normal):
    """检查底面投影到支撑平面后的带符号间距与重叠覆盖度。"""
    if len(surface) < 3 or len(bottom) < 3:
        return False
    offsets = bottom - surface[0]
    gaps = offsets @ normal
    # 粗粒度几何支撑关联的带符号间隙容差。
    if np.min(gaps) < -0.08 or np.max(gaps) > 0.18:
        return False
    u = surface[1] - surface[0]
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    clip = (surface - surface[0]) @ basis
    polygon = offsets @ basis
    area = abs(_signed_area(polygon))
    if area < 1e-10:
        return False
    if _signed_area(clip) < 0:
        clip = clip[::-1]
    # 使用 Sutherland-Hodgman 算法裁剪凸接触多边形。
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        edge = b - a
        side = (polygon - a) @ np.array([-edge[1], edge[0]])
        clipped = []
        for i, point in enumerate(polygon):
            j = i - 1
            if (side[i] >= 0) != (side[j] >= 0):
                t = side[j] / (side[j] - side[i])
                clipped.append(polygon[j] + t * (point - polygon[j]))
            if side[i] >= 0:
                clipped.append(point)
        if len(clipped) < 3:
            return False
        polygon = np.asarray(clipped)
    return abs(_signed_area(polygon)) >= 0.5 * area


def uncovered_samples(points, meshes, residual_clouds, tolerance):
    """返回距离所有已存几何表达均超出容差的原始采样点。"""
    missing = np.ones(len(points), dtype=bool)
    for cloud in residual_clouds:
        indices = np.flatnonzero(missing)
        if not len(indices):
            break
        nearest = cKDTree(cloud).query(points[indices])[0]
        missing[indices[nearest <= tolerance]] = False
    for vertices, faces in meshes:
        indices = np.flatnonzero(missing)
        if not len(indices):
            break
        lo, hi = vertices.min(axis=0) - tolerance, vertices.max(axis=0) + tolerance
        local = points[indices]
        candidates = indices[((local >= lo) & (local <= hi)).all(axis=1)]
        if len(candidates):
            far, _ = surface_residuals(points[candidates], vertices, faces, tolerance)
            missing[candidates] = False
            missing[candidates[far]] = True
    return points[missing]
