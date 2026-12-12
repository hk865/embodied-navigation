"""有限足迹、带孔多边形与锚点局部边界的公共运算。"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..hybrid_store.contact import signed_area, convex_clip_area


def ring_area(ring):
    """返回米制环的绝对面积。"""
    return abs(float(signed_area(np.asarray(ring, dtype=float)[:, :2]))) if len(ring) >= 3 else 0.0


def _inside(point, ring):
    """用奇偶射线判定内部，计入外环边界。"""
    x, y = point
    inside = False
    for i, a in enumerate(ring):
        b = ring[(i + 1) % len(ring)]
        ax, ay = a[:2]
        bx, by = b[:2]
        dx, dy = bx - ax, by - ay
        if (abs(dx * (y - ay) - dy * (x - ax)) <= 1e-9
                and min(ax, bx) - 1e-9 <= x <= max(ax, bx) + 1e-9
                and min(ay, by) - 1e-9 <= y <= max(ay, by) + 1e-9):
            return True
        if (ay > y) != (by > y) and x < ax + (y - ay) * dx / dy:
            inside = not inside
    return inside


def point_in_polygon(xy, outer, holes=()):
    return _inside(xy, outer) and not any(_inside(xy, h) for h in holes)


def point_in_room(xy, room):
    return point_in_polygon(xy, room.outer_xy, room.holes_xy)


def footprint_overlap(footprint_xy, outer_xy, holes_xy=()):
    """按凸足迹裁切房间外环与各内孔，凹外环裁成多个连通片也保留有向面积。"""
    area = convex_clip_area(outer_xy, footprint_xy)
    return max(0.0, area - sum(convex_clip_area(h, footprint_xy) for h in holes_xy))


def anchor_poses(snapshot):
    """从同一提交前缀读取锚点姿态，支持只读索引与键值对序列。"""
    return dict(snapshot.anchors)


def records(index):
    """接受按标识索引或有序投影序列。"""
    return index.values() if isinstance(index, Mapping) else index


def segments_cross(a, b, c, d):
    """判断两有限线段是否相交，包含共线重叠。"""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    for i in (0, 1):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0


def nearest_footprints(a, b):
    """返回两个凸足迹的最短距离及两端见证点。"""
    av, bv = np.asarray(a), np.asarray(b)
    for p in a:
        if _inside(p, b):
            return 0.0, p, p
    for p in b:
        if _inside(p, a):
            return 0.0, p, p
    for p, q in zip(a, a[1:] + a[:1]):
        for r, s in zip(b, b[1:] + b[:1]):
            if segments_cross(p, q, r, s):
                return 0.0, p, r
    best = (float("inf"), None, None)
    for vertices, other, reverse in ((av, bv, False), (bv, av, True)):
        edges = np.roll(other, -1, axis=0) - other
        squares = (edges * edges).sum(axis=1)
        for p in vertices:
            dots = ((p - other) * edges).sum(axis=1)
            frac = np.divide(dots, squares, out=np.zeros_like(dots, dtype=float), where=squares > 0)
            nearest = other + np.clip(frac, 0, 1)[:, None] * edges
            lengths = np.linalg.norm(nearest - p, axis=1)
            i = np.argmin(lengths)
            if lengths[i] < best[0]:
                pair = (tuple(nearest[i]), tuple(p)) if reverse else (tuple(p), tuple(nearest[i]))
                best = float(lengths[i]), *pair
    return best


def crosses_doorway(start, end, segment, near_anchor, far_anchor):
    """检验动作的水平线段是否沿指定方向穿过两门垛之间的有限截面。"""
    a, b = np.asarray(segment, dtype=float)[:, :2]
    tangent = b - a
    width = np.linalg.norm(tangent)
    if width <= 1e-9:
        return False
    tangent /= width
    normal = np.array((-tangent[1], tangent[0]))
    near, far = (np.asarray(p)[:2] for p in (near_anchor, far_anchor))
    if (far - near) @ normal < 0:
        normal = -normal
    eps = 1e-8
    if (near - a) @ normal >= -eps or (far - a) @ normal <= eps:
        return False
    p, q = (np.asarray(v)[:2] for v in (start, end))
    s, e = (p - a) @ normal, (q - a) @ normal
    if s > eps or e < -eps or e - s <= eps or (-eps <= s and e <= eps):
        return False
    crossing = p + np.clip(-s / (e - s), 0., 1.) * (q - p)
    meters_along = (crossing - a) @ tangent
    return bool(eps < meters_along < width - eps)
