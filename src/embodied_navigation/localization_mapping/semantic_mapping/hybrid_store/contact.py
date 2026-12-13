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


def signed_area(points):
    return 0.5 * (points[:, 0] @ np.roll(points[:, 1], -1)
                  - points[:, 1] @ np.roll(points[:, 0], -1))


def convex_clip(subject, clip):
    """按凸框裁切有序多边形，保留面积积分所需的有向边。"""
    polygon = np.asarray(subject, dtype=float)
    clip = np.asarray(clip, dtype=float)
    if len(polygon) < 3 or len(clip) < 3:
        return ()
    if signed_area(clip) < 0:
        clip = clip[::-1]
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
            return ()
        polygon = np.asarray(clipped)
    return polygon


def convex_clip_area(subject, clip):
    polygon = convex_clip(subject, clip)
    return abs(signed_area(polygon)) if len(polygon) >= 3 else 0.0


def contact_measurement(surface, bottom, normal, holes=()):
    """计算底面各点的有符号间距区间及有限支撑面扣除内孔后的覆盖率。"""
    if len(surface) < 3 or len(bottom) < 3:
        return None
    surface = np.asarray(surface, dtype=float)
    normal = np.asarray(normal, dtype=float)
    offsets = np.asarray(bottom, dtype=float) - surface[0]
    edges = np.roll(surface, -1, axis=0) - surface
    u = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    length = np.linalg.norm(u)
    if length < 1e-10:
        return None
    u = u / length
    basis = np.column_stack((u, np.cross(normal, u)))
    clip = offsets @ basis
    area = abs(signed_area(clip))
    if area < 1e-10:
        return None
    outer = (surface - surface[0]) @ basis
    overlap = convex_clip_area(outer, clip)
    for hole in holes:
        overlap -= convex_clip_area((np.asarray(hole) - surface[0]) @ basis, clip)
    gaps = offsets @ normal
    return float(gaps.min()), float(gaps.max()), float(np.clip(overlap / area, 0, 1))


def contact_supported(surface, bottom, normal):
    """按旧存储的接触容差校验实测底面，保留历史支撑边语义。"""
    measurement = contact_measurement(surface, bottom, normal)
    if measurement is None:
        return False
    lower, upper, ratio = measurement
    return lower >= -0.08 and upper <= 0.18 and ratio >= 0.5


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
