"""在子图系下按实际束原点截取已确认的光学边界，不把远层端点写成近障。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..surface_trust import SurfaceTrust
from .types import SurfaceElement


@dataclass(frozen=True)
class OpticalHits:
    """逐束首交点、可信状态和回波超出边界的距离。未交行保留未知。"""

    points: np.ndarray
    trust: np.ndarray
    excess: np.ndarray


def optical_hits(
    surfaces: tuple[SurfaceElement, ...], origins: np.ndarray, endpoints: np.ndarray,
) -> OpticalHits:
    """裁剪同一子图内的有限线段，近处遮挡、面片外和仅有疑点的回波均不造交点。"""
    end = np.asarray(endpoints, dtype=np.float64)
    start = np.broadcast_to(np.asarray(origins, dtype=np.float64), end.shape)
    rays = end - start
    fraction = np.full(len(rays), np.inf)
    points = np.full_like(rays, np.nan)
    trust = np.full(len(rays), SurfaceTrust.UNKNOWN, dtype=object)
    # 按面逐批裁剪，内存只随本帧束数增长。同深度冲突仍阻断穿空，但不授予透射。
    for surface in surfaces:
        if not surface.active or not surface.trust.optical_barrier:
            continue
        den = rays @ surface.normal
        num = (surface.center - start) @ surface.normal
        t = np.divide(num, den, out=np.full_like(den, np.inf), where=den != 0)
        rows = np.flatnonzero((0 < t) & (t <= 1) & (t <= fraction))
        if not len(rows):
            continue
        x = start[rows] + t[rows, None] * rays[rows]
        inside = np.linalg.norm(x - surface.center, axis=1) <= surface.radius
        rows = rows[inside]
        equal = t[rows] == fraction[rows]
        keep_mirror = equal & (trust[rows] == SurfaceTrust.SPECULAR_MIRROR)
        rows = rows[~keep_mirror]
        fraction[rows] = t[rows]
        points[rows] = x[inside][~keep_mirror]
        trust[rows] = surface.trust
    hit = np.isfinite(fraction)
    excess = np.full(len(rays), -np.inf)
    excess[hit] = (1 - fraction[hit]) * np.linalg.norm(rays[hit], axis=1)
    for field in (points, trust, excess):
        field.setflags(write=False)
    return OpticalHits(points, trust, excess)
