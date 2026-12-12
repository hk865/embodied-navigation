"""在物体底面的坐标系中精确计算多个实测支撑片的联合覆盖。"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..hybrid_store.contact import convex_clip
from .geometry import ring_area


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def combined_contact_coverage(bottom_xyz, faces):
    bottom = np.asarray(bottom_xyz)
    origin = bottom[0]
    u = bottom[1] - origin
    normal = np.cross(u, bottom[-1] - origin)
    normal /= np.linalg.norm(normal)
    u /= np.linalg.norm(u)
    basis = np.column_stack((u, np.cross(normal, u)))
    clip = (bottom - origin) @ basis
    denominator = ring_area(clip)
    groups, segments, xs = [], [], set()
    for face in faces:
        rings = []
        for ring in (face.outer_xyz, *face.holes_xyz):
            points = convex_clip((np.asarray(ring) - origin) @ basis, clip)
            if len(points) < 3:
                continue
            xs.update(float(p[0]) for p in points)
            edges = [(a, b) for a, b in zip(points, np.roll(points, -1, axis=0)) if abs(a[0]-b[0]) > 1e-10]
            rings.extend(edges)
            segments.extend(edges)
        if rings:
            groups.append(rings)
    # 边交点之间所有截线端点均是线性的，中点积分在该段精确。
    for (a,b),(c,d) in combinations(segments, 2):
        da, db = b-a, d-c
        determinant = _cross(da, db)
        if abs(determinant) <= 1e-12:
            continue
        t, s = _cross(c-a, db) / determinant, _cross(c-a, da) / determinant
        if 0. < t < 1. and 0. < s < 1.:
            xs.add(float(a[0] + t*da[0]))
    area = 0.
    xx = sorted(xs)
    for lo, hi in zip(xx, xx[1:]):
        x = (lo+hi) / 2
        intervals = []
        for edges in groups:
            ys = sorted(a[1] + (x-a[0])*(b[1]-a[1])/(b[0]-a[0])
                        for a, b in edges if min(a[0], b[0]) < x < max(a[0], b[0]))
            intervals.extend(zip(ys[::2], ys[1::2]))
        right = -np.inf
        for low, high in sorted(intervals):
            area += (hi-lo) * max(0., high - max(low, right))
            right = max(right, high)
    return min(1., area / denominator)
