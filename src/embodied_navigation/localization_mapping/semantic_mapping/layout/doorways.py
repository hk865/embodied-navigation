"""从骨架收缩截面和单侧观测的共线墙端提取门垛。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree

from .geometry import records
from .skeleton import segment_cells


@dataclass(frozen=True)
class Opening:
    endpoints: tuple
    normal: tuple
    jamb_ids: tuple
    refs: tuple

    @property
    def center(self):
        return np.mean(self.endpoints, axis=0)

    @property
    def width(self):
        return np.linalg.norm(np.subtract(*self.endpoints))


def _real_jamb(wall, z):
    return (wall.z_min_m <= z + 0.15 and wall.z_max_m >= z + 1.6
            and (wall.face is None or wall.face.boundary_source == 'measured'))


def _free_trace(c, t, width, layer, rays, voxel_hits, global_origin, voxel_m):
    """门槛处需要有低处穿透证据；同捕获的连续自由体素也能证明穿透。"""
    normal = np.array((-t[1], t[0]))
    for ray in rays:
        a, b = np.asarray(ray.origin), np.asarray(ray.endpoint)
        near = (a[:2] - c) @ normal
        far = (b[:2] - c) @ normal
        if near * far >= 0 or min(abs(near), abs(far)) < 0.16:
            continue
        p = a + near / (near - far) * (b - a)
        if abs((p[:2] - c) @ t) < width / 2 - 0.03 and layer.z_m + 0.03 <= p[2] <= layer.z_m + 0.65:
            return normal * -np.sign(near), (ray.ref,) if ray.ref else ()
    # 冻结射线索引可能只存来源引用，因此从低层实测自由体素查同捕获的连续横截。
    if voxel_hits:
        for shift in np.arange(-0.30 * width, 0.30 * width + 1e-6, voxel_m):
            common = None
            for d in np.linspace(-0.22, 0.22, max(3, int(np.ceil(0.60 / voxel_m)))):
                cell = tuple(np.floor((c + shift * t + d * normal - global_origin[:2]) / voxel_m).astype(int))
                refs = voxel_hits.get(cell, set())
                common = refs.copy() if common is None else common & refs
                if not common:
                    break
            if common:
                return normal, tuple(sorted(common))
    return None


def _interior_clear(a, b, layer):
    # 两端的实墙落格误差只影响门垛本身；截面中部的半墙或窗台必须保留。
    cells = segment_cells(layer.grid, 0.8 * a + 0.2 * b, 0.2 * a + 0.8 * b)
    return len(cells) and not np.any(layer.wall[cells[:, 1], cells[:, 0]])


def _low_voxels(snapshot, layer):
    by_cell = {}
    origin = np.asarray(snapshot.grid_origin_W)
    for v in records(snapshot.voxels):
        height = origin[2] + (v.cell[2] + 0.5) * snapshot.voxel_m - layer.z_m
        if v.occupancy == 'free' and 0.03 <= height <= 0.65:
            last_hit = getattr(v, 'last_hit_ns', None)
            refs = {ref.capture_id for ref in v.evidence if ref.source_kind != 'lio_deskewed_map'
                    and (last_hit is None or ref.observed_ns > last_hit)}
            by_cell.setdefault(tuple(v.cell[:2]), set()).update(refs)
    return by_cell


def _one_sided(layer, walls, rays, snapshot):
    endpoints = [(w, np.asarray(p)) for w in walls if _real_jamb(w, layer.z_m) for p in (w.start_xy, w.end_xy)]
    openings = []
    if not endpoints:
        return openings
    voxels = _low_voxels(snapshot, layer)
    tree = cKDTree([p for _, p in endpoints])
    for i, j in sorted(tree.query_pairs(1.50)):
        first, a = endpoints[i]
        second, b = endpoints[j]
        span = b - a
        width = np.linalg.norm(span)
        if first is second or width < 0.55:
            continue
        tangent = span / width
        # 两墙均在空隙外侧延伸，避免把平行墙的侧向间距当成门。
        da = (np.asarray(first.start_xy) + first.end_xy) / 2 - a
        db = (np.asarray(second.start_xy) + second.end_xy) / 2 - b
        if da @ tangent > -0.97 * np.linalg.norm(da) or db @ tangent < 0.97 * np.linalg.norm(db):
            continue
        if not _interior_clear(a, b, layer):
            continue
        trace = _free_trace((a + b) / 2, tangent, width, layer, rays, voxels,
                            np.asarray(snapshot.grid_origin_W), snapshot.voxel_m)
        if trace is None:
            continue
        normal, refs = trace
        openings.append(Opening((tuple(a), tuple(b)), tuple(normal), tuple(sorted((first.wall_id, second.wall_id))),
                                tuple(dict.fromkeys(first.evidence_refs + second.evidence_refs + refs))))
    return openings


def _wall_point(wall, center):
    a, b = np.asarray(wall.start_xy), np.asarray(wall.end_xy)
    tangent = b - a
    u = np.clip((center - a) @ tangent / (tangent @ tangent), 0, 1)
    return a + u * tangent


def _gvd_openings(layer, walls):
    """只有瓶颈前后均带支撑、自由证据且净空向两侧增大才采用骨架截面。"""
    candidates = []
    for y, x in zip(*np.nonzero(layer.ridge & (layer.clearance_m < 0.85))):
        labels = np.unique(layer.nearest_wall[max(0, y-1):y+2, max(0, x-1):x+2])
        center = layer.grid.centers((x, y))
        for first, second in combinations((walls[i - 1] for i in labels if i), 2):
            if not _real_jamb(first, layer.z_m) or not _real_jamb(second, layer.z_m):
                continue
            a, b = (_wall_point(w, center) for w in (first, second))
            width = np.linalg.norm(b - a)
            if not 0.55 <= width <= 1.50:
                continue
            t = (b - a) / width
            mid = (a + b) / 2
            if np.linalg.norm(mid - center) > layer.grid.step * 1.75:
                continue
            n = np.array((-t[1], t[0]))
            ends = layer.grid.indices((mid - 0.65 * n, mid + 0.65 * n))
            if not all(layer.grid.in_bounds(ends)):
                continue
            if not all(layer.walkable[ends[:, 1], ends[:, 0]]):
                continue
            sides = layer.clearance_m[ends[:, 1], ends[:, 0]]
            if np.min(sides) <= width / 2 + 0.12 or not _interior_clear(a, b, layer):
                continue
            candidates.append(Opening((tuple(a), tuple(b)), tuple(n), tuple(sorted((first.wall_id, second.wall_id))),
                                      tuple(dict.fromkeys(first.evidence_refs + second.evidence_refs))))
    return sorted(candidates, key=lambda d: d.width)


def _occluded_openings(layer, walls, previous):
    """已认出的门在短时遮挡下保留；仍需在当前切片找到两门垛与实测门宽。"""
    lookup = {w.wall_id: w for w in walls if _real_jamb(w, layer.z_m)}
    retained = []
    for prior in previous:
        if len(prior.jamb_ids) != 2 or not all(wid in lookup for wid in prior.jamb_ids):
            continue
        first, second = (lookup[wid] for wid in prior.jamb_ids)
        ends = [(np.asarray(a), np.asarray(b)) for a in (first.start_xy, first.end_xy)
                for b in (second.start_xy, second.end_xy)]
        a, b = min(ends, key=lambda e: np.linalg.norm(e[0] - e[1]))
        span = b - a
        width = np.linalg.norm(span)
        if abs(width - prior.width_m) > 0.15 or not _interior_clear(a, b, layer):
            continue
        cells = segment_cells(layer.grid, a, b)
        if not np.any(layer.blocked[cells[:, 1], cells[:, 0]]):
            continue
        normal = np.array((-span[1], span[0])) / width
        if normal @ prior.normal_xy < 0:
            normal *= -1
        refs = tuple(dict.fromkeys(prior.evidence_refs + first.evidence_refs + second.evidence_refs))
        retained.append(Opening((tuple(a), tuple(b)), tuple(normal), prior.jamb_ids, refs))
    return retained


def find_openings(layer, walls, rays, snapshot, previous=()):
    unique = []
    observed = _one_sided(layer, walls, rays, snapshot) + _gvd_openings(layer, walls)
    for door in observed + _occluded_openings(layer, walls, previous):
        if not any(door.jamb_ids == old.jamb_ids or np.linalg.norm(door.center - old.center) < 0.42 for old in unique):
            unique.append(door)
    return unique
