"""有限支撑多边形、按高度分列的支撑点及楼梯有向边。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points


Vec3 = Tuple[float, float, float]
GridXY = Tuple[int, int]
NodeId = Tuple[int, int, str]
Ring = Tuple[Tuple[float, float], ...]
WALK_ROLES = frozenset(("floor", "stair_tread"))


@dataclass(frozen=True)
class RobotProfile:
    profile_id: str = "default"
    radius_m: float = 0.19
    height_m: float = 0.50
    max_step_up_m: float = 0.20
    max_step_down_m: float = 0.22
    min_tread_m: float = 0.15
    max_slope_deg: float = 25.0
    speed_m_s: float = 0.4
    max_approach_m: float = 1.0
    track_costs: Tuple[Tuple[str, float, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "track_costs", tuple(tuple(policy) for policy in self.track_costs))
        values = (self.radius_m, self.height_m, self.max_step_up_m,
                  self.max_step_down_m, self.min_tread_m, self.speed_m_s, self.max_approach_m)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("invalid robot dimensions")
        if self.height_m == 0 or self.speed_m_s == 0 or not 0 <= self.max_slope_deg < 90:
            raise ValueError("invalid robot profile")


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def _in_ring(point, ring):
    x, y = point
    inside = False
    for (ax, ay), (bx, by) in _edges(ring):
        delta = _cross((bx - ax, by - ay), (x - ax, y - ay))
        if (abs(delta) < 1e-10 and min(ax, bx)-1e-10 <= x <= max(ax, bx)+1e-10
                and min(ay, by)-1e-10 <= y <= max(ay, by)+1e-10):
            return True
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            inside = not inside
    return inside


def _segment_cuts(p, q, ring):
    dx, dy = q[0] - p[0], q[1] - p[1]
    for a, b in _edges(ring):
        ex, ey = b[0] - a[0], b[1] - a[1]
        ap = (a[0] - p[0], a[1] - p[1])
        det = _cross((dx, dy), (ex, ey))
        if abs(det) > 1e-14:
            t = _cross(ap, (ex, ey)) / det
            s = _cross(ap, (dx, dy)) / det
            if 0 <= t <= 1 and 0 <= s <= 1:
                yield t
        elif abs(_cross(ap, (dx, dy))) < 1e-11:
            length2 = dx*dx + dy*dy
            if length2:
                for x, y in (a, b):
                    t = ((x - p[0])*dx + (y - p[1])*dy) / length2
                    if 0 <= t <= 1:
                        yield t


@dataclass(frozen=True)
class Footprint:
    outer: Ring
    holes: Tuple[Ring, ...]

    clip: Ring = ()

    @property
    def rings(self):
        return (self.outer,) + self.holes + ((self.clip,) if self.clip else ())

    def contains(self, p):
        if self.clip and not _in_ring(p, self.clip):
            return False
        return _in_ring(p, self.outer) and not any(_in_ring(p, hole) for hole in self.holes)

    def cuts(self, p, q):
        for ring in self.rings:
            yield from _segment_cuts(p, q, ring)

    def intersects_cell(self, x, y, resolution):
        corners = ((x, y), (x+resolution, y), (x+resolution, y+resolution), (x, y+resolution))
        if any(self.contains(p) for p in corners):
            return True
        if any(x <= a <= x+resolution and y <= b <= y+resolution for a, b in self.outer):
            return True
        return any(any(True for _ in self.cuts(a, b)) for a, b in _edges(corners))


def covered_segment(p, q, footprints):
    cuts = {0., 1.}
    for shape in footprints:
        cuts.update(shape.cuts(p, q))
    cuts = sorted(cuts)
    for lo, hi in zip(cuts, cuts[1:]):
        t = (lo + hi) / 2
        sample = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
        if not any(shape.contains(sample) for shape in footprints):
            return False
    return True


def _point_segment_dist(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]
    length2 = dx*dx + dy*dy
    if length2 == 0:
        return math.dist(p, a)
    t = min(1., max(0., ((p[0]-a[0])*dx + (p[1]-a[1])*dy)/length2))
    return math.hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


def _near_sweep(a, b, p, q, radius):
    if min(_point_segment_dist(p,a,b), _point_segment_dist(q,a,b),
           _point_segment_dist(a,p,q), _point_segment_dist(b,p,q)) < radius - 1e-9:
        return True
    return bool(list(_segment_cuts(p, q, (a,b))))


def covered_sweep(p, q, radius, shapes):
    """按连续胶囊扫掠足迹，逐段识别多边形并集外缘、孔边和两支撑间的缺口。"""
    if not covered_segment(p, q, shapes):
        return False
    if radius == 0:
        return True
    for shape in shapes:
        for ring in shape.rings:
            for a, b in _edges(ring):
                if not _near_sweep(a, b, p, q, radius):
                    continue
                if len(shapes) == 1 and not shape.clip:
                    return False
                # 多个邻接踏面共享的边处于并集内部，不应被误判为悬空边。
                ts = sorted({0., 1.}.union(*(other.cuts(a, b) for other in shapes)))
                dx, dy = b[0]-a[0], b[1]-a[1]
                length = math.hypot(dx, dy)
                if length < 1e-10:
                    continue
                nx, ny = -dy/length*1e-8, dx/length*1e-8
                for lo, hi in zip(ts, ts[1:]):
                    if hi-lo < 1e-10:
                        continue
                    m = (lo+hi)/2
                    x, y = a[0]+dx*m, a[1]+dy*m
                    if not _near_sweep((a[0]+lo*dx, a[1]+lo*dy), (a[0]+hi*dx, a[1]+hi*dy), p, q, radius):
                        continue
                    left = any(other.contains((x+nx,y+ny)) for other in shapes)
                    right = any(other.contains((x-nx,y-ny)) for other in shapes)
                    if left != right:
                        return False
    return True


def _rings_valid(rings):
    for ring in rings:
        if len(ring) < 3 or len(set(ring)) != len(ring):
            return False
        if abs(sum(_cross(a, b) for a, b in _edges(ring))) <= 1e-10:
            return False
        edges = list(_edges(ring))
        for i, (p, q) in enumerate(edges):
            for j in range(i+2, len(edges)):
                if (i,j) != (0,len(edges)-1) and list(_segment_cuts(p, q, edges[j])):
                    return False
    for i, hole in enumerate(rings[1:], start=1):
        if not _in_ring(hole[0], rings[0]):
            return False
        for j, other in enumerate(rings[:i]):
            if j and (_in_ring(hole[0], other) or _in_ring(other[0], hole)):
                return False
            if any(list(_segment_cuts(a, b, other)) for a,b in _edges(hole)):
                return False
    return True


def project_surface(surface, anchor, resolution_m):
    """选取主投影轴，保留凹边界与孔洞；未实测有限边界时只容许障碍外包盒。"""
    outer = np.asarray(surface.local_polygon, dtype=float)
    if anchor is None or outer.ndim != 2 or outer.shape[1:] != (3,) or len(outer) < 3:
        return None
    normal = np.asarray(surface.normal_W, dtype=float)
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
        return None
    rings = [transform_points(np.asarray(anchor), np.asarray(ring, dtype=float))
             for ring in (surface.local_polygon,) + tuple(surface.holes)]
    if any(len(r) < 3 or not np.isfinite(r).all() for r in rings):
        return None
    if any(np.max(np.abs(r @ normal + surface.offset_W)) > np.linalg.norm(normal)*resolution_m/2 for r in rings):
        return None
    axis = int(np.argmax(np.abs(normal)))
    axes = [d for d in range(3) if d != axis]
    projected = [tuple(map(tuple, ring[:, axes])) for ring in rings]
    projected = [r[:-1] if r[0] == r[-1] else r for r in projected]
    if not _rings_valid(projected):
        return None
    lo, hi = np.asarray(surface.support_bounds_W)
    minimum, maximum = rings[0].min(axis=0), rings[0].max(axis=0)
    # 同一大面在上游可能分成独立核验的桶；未获该桶观测的区域不能借邻桶投票开放。
    clip = ()
    i, j = axes
    if any(lo[d] > minimum[d]+1e-8 or hi[d] < maximum[d]-1e-8 for d in axes):
        clip = ((lo[i],lo[j]), (hi[i],lo[j]), (hi[i],hi[j]), (lo[i],hi[j]))
    return axis, axes, Footprint(projected[0], tuple(projected[1:]), clip), rings[0]


@dataclass(frozen=True)
class SupportPoint:
    xyz: Vec3
    surface_id: str
    anchor_id: str
    role: str
    footprint: Footprint
    plane: Tuple[float, float, float, float]

    def height_at(self, xy):
        nx, ny, nz, offset = self.plane
        return -(nx*xy[0] + ny*xy[1] + offset) / nz


def continuous_seam(a, b):
    """在有限实测边界处比较坡面高度，两侧格心本身可有坡度高差。"""
    p, q = a.xyz[:2], b.xyz[:2]
    for t in sorted({0., .5, 1., *a.footprint.cuts(p,q), *b.footprint.cuts(p,q)}):
        seam = tuple(v+t*(w-v) for v,w in zip(p,q))
        if a.footprint.contains(seam) and b.footprint.contains(seam):
            if abs(a.height_at(seam) - b.height_at(seam)) <= 1e-5:
                return True
    return False


@dataclass(frozen=True)
class SupportNode(SupportPoint):
    observed_support: bool
    known_free: bool
    overhead_known: bool
    signed_distance_m: float
    clearance_m: float
    traversable: bool
    reason: str


def allowed_transition(view, a, b, step):
    """平地需连续实测支撑；跨高踏面需立面、着足进深、扫宽及两端净空。"""
    p, q = a.xyz[:2], b.xyz[:2]
    if not a.traversable or not b.traversable:
        return False
    if view.sweep_reason(a.xyz, b.xyz, a, b):
        return False
    if a.surface_id == b.surface_id:
        return True
    profile = view.profile
    dh = b.xyz[2] - a.xyz[2]
    if continuous_seam(a, b):
        return True
    if step[0] * step[1] or "stair_tread" not in {a.role, b.role}:
        return False
    if not -profile.max_step_down_m-1e-9 <= dh <= profile.max_step_up_m+1e-9:
        return False
    # 用踏面边界求交位置，在此处查验立面和两侧落足矩形。
    cuts = sorted(a.footprint.cuts(p, q))
    if not cuts:
        return False
    t = cuts[-1]
    x, y = p[0] + (q[0]-p[0])*t, p[1] + (q[1]-p[1])*t
    if not view.has_riser(x, y, min(a.xyz[2], b.xyz[2]), max(a.xyz[2], b.xyz[2])):
        return False
    dx, dy = step
    for sign, shape in ((-1, a.footprint), (1, b.footprint)):
        ends = []
        for width in (-profile.radius_m, 0., profile.radius_m):
            edge = (x - dy*width + sign*dx*1e-8, y + dx*width + sign*dy*1e-8)
            foot = (edge[0] + sign*dx*(profile.min_tread_m-1e-8),
                    edge[1] + sign*dy*(profile.min_tread_m-1e-8))
            if not shape.contains(edge) or not shape.contains(foot) or not covered_segment(edge, foot, (shape,)):
                return False
            ends.append(foot)
        if not covered_segment(ends[0], ends[-1], (shape,)):
            return False
    return True
