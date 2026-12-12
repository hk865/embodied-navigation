"""按定向物理面组拼合跨体素墙片，并在实测门窗轮廓处保留缺口。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .geometry import point_in_polygon
from .models import Wall


def _levels(rings, x):
    """按竖线奇偶交点取得带内孔面片在当前截面的全部竖向区间。"""
    intersections = []
    for ring in rings:
        a = ring
        b = np.roll(ring, -1, axis=0)
        hit = (a[:, 0] > x) != (b[:, 0] > x)
        if np.any(hit):
            u, v = a[hit], b[hit]
            intersections.extend(u[:, 1] + (v[:, 1] - u[:, 1]) * (x - u[:, 0]) / (v[:, 0] - u[:, 0]))
    intersections.sort()
    return list(zip(intersections[::2], intersections[1::2]))


def _union(intervals):
    result = []
    for lower, upper in sorted(intervals):
        if result and lower <= result[-1][1] + 1e-7:
            result[-1][1] = max(result[-1][1], upper)
        else:
            result.append([lower, upper])
    return result


def _sections(faces, floor, ceilings):
    first = faces[0]
    n = np.asarray(first.normal_W[:2])
    n = n / np.linalg.norm(n)
    tangent = np.array([-n[1], n[0]])
    distance = np.asarray(first.outer_xyz)[:, :2].mean(axis=0) @ n
    def project(ring):
        xyz = np.asarray(ring)
        return np.column_stack((xyz[:, :2] @ tangent, xyz[:, 2]))
    projected = [tuple(project(r) for r in (f.outer_xyz, *f.holes_xyz)) for f in faces]
    bounds = [(rings[0][:, 0].min(), rings[0][:, 0].max()) for rings in projected]
    xs = sorted({round(float(x), 8) for rings in projected for ring in rings for x in ring[:, 0]})
    sections = []
    for lo, hi in zip(xs, xs[1:]):
        mid = (lo + hi) * 0.5
        by_face = [(i, _levels(rings, mid)) for i, (rings, (a, b)) in enumerate(zip(projected, bounds))
                   if a < mid < b]
        intervals = _union([span for _, spans in by_face for span in spans])
        if not intervals:
            continue
        z0, z1 = intervals[0][0], intervals[-1][1]
        # 整条过梁在头高以上，只保留在原始面片中，不抹去下方实测门洞。
        if floor and z0 > floor.z_m + 1.65:
            continue
        floor_join = floor is not None and z0 <= floor.z_m + 0.15
        head_join = z1 >= z0 + 1.60
        complete = len(intervals) == 1
        category = floor_join, head_join, complete
        ids = {i for i, spans in by_face if spans}
        if sections and abs(sections[-1][1] - lo) <= 1e-7 and sections[-1][5] == category:
            last = sections[-1]
            last[1] = hi
            last[2] = min(last[2], z0)
            last[3] = max(last[3], z1)
            last[4].update(ids)
        else:
            sections.append([lo, hi, z0, z1, ids, category])
    out = []
    for lo, hi, z0, z1, ids, category in sections:
        if hi - lo < 0.6 - 1e-7:
            continue
        start, end = tuple(n*distance + tangent*lo), tuple(n*distance + tangent*hi)
        mid = (np.asarray(start) + end) * 0.5
        patches = tuple(faces[i] for i in sorted(ids))
        kind = "high_top_unknown" if z1 - z0 >= 1.8 else "partial"
        if category[0] and category[2] and all(f.boundary_source == "measured" for f in patches):
            if any(abs(z1 - z) <= 0.15 and point_in_polygon(mid, f.outer_xyz, f.holes_xyz) for z, f in ceilings):
                kind = "full_height"
        wid = first.physical_group_id or first.surface_id
        if len(sections) > 1:
            wid = f"{wid}:{len(out)+1}"
        refs = tuple(sorted({r for f in patches for r in f.evidence_refs}))
        out.append(Wall(wid, floor.floor_id if floor else "", start, end, tuple(n), float(z0),
                        float(z1), kind, refs, patches[0], patches))
    return out


def build_walls(rows, ceilings):
    groups = defaultdict(list)
    for face, floor in rows:
        key = (face.physical_group_id or face.surface_id, floor.floor_id if floor else "")
        n = np.asarray(face.normal_W)
        c = np.mean(face.outer_xyz, axis=0)
        for group, _ in groups[key]:
            other = group[0]
            if (n @ other.normal_W > 0.985 and abs((c - other.outer_xyz[0]) @ other.normal_W) <= 0.08):
                group.append(face)
                break
        else:
            groups[key].append(([face], floor))
    walls = []
    used = set()
    for key in sorted(groups):
        for group, floor in groups[key]:
            for wall in _sections(group, floor, ceilings):
                if wall.wall_id in used:
                    wall = replace(wall, wall_id=wall.wall_id + ":" + wall.face.surface_id)
                walls.append(wall)
                used.add(wall.wall_id)
    return tuple(walls)
