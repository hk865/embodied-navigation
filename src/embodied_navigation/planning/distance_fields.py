"""同一切片上按机器人高度带投影的有符号净空与三态体素。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .support_layers import SupportNode, covered_sweep, _near_sweep


Cell = Tuple[int, int, int]
TILE = 12
UNKNOWN, FREE, OCCUPIED = -1, 0, 1


def grid_index(value, origin, pitch):
    return math.floor((value - origin) / pitch + 1e-10)


@dataclass(frozen=True)
class VoxelField:
    grid_origin_W: tuple
    voxel_m: float
    labels: Mapping[Cell, str]
    materials: Mapping[Cell, frozenset]
    tiles: Mapping[tuple, Mapping]
    contacts: Mapping[tuple, tuple]

    def contact_band(self, xy, base_z, floor_k, climb_k):
        # 同一体素也可能有两个踏面；保留米制高度以区分真实顶碰与当前接触面。
        rows = self.contacts.get(xy, ())
        if not rows:
            return floor_k, math.inf
        index = min(range(len(rows)), key=lambda i: abs(rows[i][0]-base_z))
        z, lo, hi = rows[index]
        top = hi if hi >= floor_k and lo <= climb_k else floor_k
        ceiling = next((h for h, _, _ in rows[index+1:] if h > z+1e-6), math.inf)
        return top, ceiling

    def cell(self, xyz):
        return tuple(grid_index(v, o, self.voxel_m) for v, o in zip(xyz, self.grid_origin_W))

    def label(self, cell):
        return self.labels.get(tuple(cell), "unknown")

    def body_obstacle(self, cell, support_z, profile):
        """判断体素在指定支撑高度带内是否构成物理阻挡，排除接触平面本身。"""
        origin_z = self.grid_origin_W[2]
        iz = cell[2]
        bottom = origin_z + iz*self.voxel_m
        if bottom+self.voxel_m <= support_z or bottom >= support_z+profile.height_m:
            return False
        k0 = grid_index(support_z, origin_z, self.voxel_m)
        rise = max(profile.max_step_up_m, profile.max_step_down_m)
        climb_k = grid_index(support_z + rise, origin_z, self.voxel_m)
        contact, _ = self.contact_band(cell[:2], support_z, k0, climb_k)
        return _blocking(self.materials.get(cell), iz, k0, contact)

    def visible_to_object(self, eye, boundary, identity):
        """检查视线跨过的全部正长度体素段，目标包围体自身可与终点体素重合。"""
        a, b = np.asarray(eye), np.asarray(boundary)
        direction = b - a
        first, last = self.cell(a), self.cell(b)
        cuts = {0., 1.}
        for d in range(3):
            if abs(direction[d]) < 1e-12:
                continue
            low, high = sorted((first[d], last[d]))
            for idx in range(low+1, high+1):
                t = (self.grid_origin_W[d] + idx*self.voxel_m - a[d]) / direction[d]
                if 0. < t < 1.:
                    cuts.add(t)
        cuts = sorted(cuts)
        cells = [self.cell(a + (lo+hi)/2 * direction) for lo, hi in zip(cuts, cuts[1:])]
        cells.append(last)
        allowed = {identity, "free"}
        return (identity in self.materials.get(last, ())
                and all(self.materials.get(c) and self.materials[c] <= allowed for c in cells))

    def block(self, lo_cell, hi_cell):
        """按 xyz 顺序提取半开窗口，保留未观测格的未知标签。"""
        shape = tuple(b-a for a, b in zip(lo_cell, hi_cell))
        result = np.full(shape, UNKNOWN, dtype=np.int8)
        x0, y0, z0 = lo_cell
        x1, y1, z1 = hi_cell
        for tx in range(x0//TILE, (x1-1)//TILE+1):
            for ty in range(y0//TILE, (y1-1)//TILE+1):
                for (x,y,z), label in self.tiles.get((tx,ty), {}).items():
                    if x0 <= x < x1 and y0 <= y < y1 and z0 <= z < z1:
                        result[x-x0, y-y0, z-z0] = OCCUPIED if label == "occupied" else FREE
        return result

    def occupied_points(self, center_xyz=None, radius_m=None):
        """提取已观测占据体素的中心坐标，可选按水平半径窗口裁剪。"""
        ox, oy, oz = self.grid_origin_W
        pitch = float(self.voxel_m)
        if center_xyz is not None and radius_m is not None:
            cx, cy = float(center_xyz[0]), float(center_xyz[1])
            r = max(0.0, float(radius_m))
            tx0 = grid_index(cx - r, ox, pitch) // TILE
            tx1 = grid_index(cx + r, ox, pitch) // TILE
            ty0 = grid_index(cy - r, oy, pitch) // TILE
            ty1 = grid_index(cy + r, oy, pitch) // TILE
            coords = [
                (ox + (x + 0.5) * pitch, oy + (y + 0.5) * pitch, oz + (z + 0.5) * pitch)
                for tx in range(tx0, tx1 + 1)
                for ty in range(ty0, ty1 + 1)
                for (x, y, z), label in self.tiles.get((tx, ty), {}).items()
                if label == "occupied"
                and abs(ox + (x + 0.5) * pitch - cx) <= r
                and abs(oy + (y + 0.5) * pitch - cy) <= r
            ]
        else:
            coords = [
                (ox + (x + 0.5) * pitch, oy + (y + 0.5) * pitch, oz + (z + 0.5) * pitch)
                for (x, y, z), label in self.labels.items()
                if label == "occupied"
            ]
        if not coords:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(coords, dtype=np.float64)


def combine_voxels(materials):
    """同格允许多源并存。任一有效命中优先于自由，撤销后可恢复其余来源。"""
    tags = frozenset(materials)
    if not tags:
        return None, tags
    return ("free" if tags == {"free"} else "occupied"), tags


def immutable_map(values):
    return MappingProxyType(values)


def _blocking(tags, k, floor_k, contact_top):
    if not tags or tags == {"free"}:
        return False
    if k == floor_k:
        return bool(tags & {"obstacle", "immediate", "measured"} or any(isinstance(tag, tuple) for tag in tags))
    if k <= contact_top and tags <= {"ground", "stair", "riser", "free"}:
        return False
    return True


def swept_volume_reason(field, profile, p, q, *, sparse_treads=False):
    """逐格求连续动作覆盖的高度带；只将胶囊扫过的已知自由体积计为净空。"""
    radius, pitch = profile.radius_m, field.voxel_m
    ox, oy, oz = field.grid_origin_W
    min_x, max_x = sorted((p[0],q[0]))
    min_y, max_y = sorted((p[1],q[1]))
    unsupported = False
    for ix in range(grid_index(min_x-radius, ox, pitch), grid_index(max_x+radius, ox, pitch)+1):
        for iy in range(grid_index(min_y-radius, oy, pitch), grid_index(max_y+radius, oy, pitch)+1):
            x, y = ox+ix*pitch, oy+iy*pitch
            corners = ((x,y),(x+pitch,y),(x+pitch,y+pitch),(x,y+pitch))
            inside = any(x <= v[0] <= x+pitch and y <= v[1] <= y+pitch for v in (p,q))
            if not inside and not any(_near_sweep(a,b,p[:2],q[:2],radius)
                                      for a,b in zip(corners, corners[1:]+corners[:1])):
                continue
            # 用外包矩形求抵达区间，圆角处只会保守地多检查一小段高度。
            enter, leave = 0., 1.
            for axis, low in ((0,x),(1,y)):
                delta = q[axis]-p[axis]
                if abs(delta) > 1e-12:
                    ta, tb = sorted(((low-radius-p[axis])/delta, (low+pitch+radius-p[axis])/delta))
                    enter, leave = max(enter,ta), min(leave,tb)
            lo, hi = sorted((p[2]+(q[2]-p[2])*enter, p[2]+(q[2]-p[2])*leave))
            floor_k = grid_index(lo, oz, pitch)
            top_k = max(floor_k+1, math.ceil((hi+profile.height_m-oz)/pitch-1e-10)-1)
            climb_k = grid_index(lo+max(profile.max_step_up_m, profile.max_step_down_m), oz, pitch)
            contact, ceiling = field.contact_band((ix,iy), lo, floor_k, climb_k)
            if ceiling < hi + profile.height_m:
                return "static_obstacle"
            if sparse_treads:
                # 稀疏雷达只可在有实测踏面的列上补足射束间隙，不能将整片未知区解释为可通行。
                floor_tags = field.materials.get((ix, iy, floor_k), ())
                if not (set(floor_tags) & {"ground", "stair", "measured", "immediate"}):
                    unsupported = True
                if any(isinstance(tag, tuple) or tag == "obstacle" for tag in floor_tags):
                    return "static_obstacle"
            for iz in range(floor_k, top_k+1):
                tags = field.materials.get((ix,iy,iz))
                if sparse_treads and (iz == floor_k or not tags):
                    continue
                if _blocking(tags, iz, floor_k, contact):
                    return "static_obstacle"
                if iz > floor_k and not tags:
                    return "unknown_overhead" if iz == top_k else "unknown_free_space"
    return "unobserved_support" if unsupported else None


def _height_projection(field, xy0, size, floor_k, top_k, climb_k, base_z, body_height):
    blocked = np.zeros((size, size), bool)
    body = np.ones((size, size), bool)
    overhead = np.ones((size, size), bool)
    for i, j in np.ndindex(size, size):
        x, y = xy0[0] + i, xy0[1] + j
        contact, ceiling = field.contact_band((x,y), base_z, floor_k, climb_k)
        if ceiling < base_z + body_height:
            blocked[i, j] = True
        for z in range(floor_k, top_k + 1):
            cell = (x, y, z)
            tags = field.materials.get(cell)
            if _blocking(tags, z, floor_k, contact):
                blocked[i, j] = True
            if z > floor_k and not tags:
                if z == top_k:
                    overhead[i, j] = False
                else:
                    body[i, j] = False
    return blocked, body, overhead


def derive_tile(tile, columns, field, profile, truncation_m, support_footprints):
    pitch = field.voxel_m
    radius = profile.radius_m
    halo = math.ceil((truncation_m + radius) / pitch) + 2
    x0, y0 = tile[0]*TILE - halo, tile[1]*TILE - halo
    size = TILE + 2*halo
    floor_origin = field.grid_origin_W[2]
    bands = {}
    nodes = {}
    for xy, points in columns.items():
        for point in points:
            z = point.xyz[2]
            floor_k = grid_index(z, floor_origin, pitch)
            top_k = max(floor_k+1, math.ceil((z+profile.height_m-floor_origin)/pitch-1e-10)-1)
            climb = max(profile.max_step_up_m, profile.max_step_down_m)
            climb_k = grid_index(z+climb, floor_origin, pitch)
            band = floor_k, top_k, climb_k, round(z, 9)
            if band not in bands:
                mask, free, head = _height_projection(field, (x0, y0), size, *band, profile.height_m)
                # 距离场以格心为采样点，碰撞余量额外计入障碍格半对角线。
                if mask.any():
                    positive = distance_transform_edt(~mask)*pitch
                    negative = distance_transform_edt(mask)*pitch if (~mask).any() else truncation_m
                    signed = np.clip(positive-negative, -truncation_m, truncation_m)
                else:
                    signed = np.full(mask.shape, truncation_m)
                bands[band] = signed, free, head
            signed, free, head = bands[band]
            i, j = xy[0]-x0, xy[1]-y0
            distance = float(signed[i, j])
            clearance = distance - radius - pitch/math.sqrt(2.)
            extent = math.ceil(radius/pitch + 0.5) - 1
            dxdy = ((dx, dy) for dx in range(-extent, extent+1) for dy in range(-extent, extent+1)
                    if math.hypot(max(abs(dx)-.5, 0), max(abs(dy)-.5, 0))*pitch < radius)
            footprint = [(i, j)] + [(i+dx, j+dy) for dx, dy in dxdy if dx or dy]
            known_free = all(free[a, b] for a, b in footprint) and distance > 0
            overhead_known = all(head[a, b] for a, b in footprint)
            if point.role == "support_surface":
                reason = "non_walking_surface"
            elif clearance < 0:
                reason = "static_obstacle"
            elif not known_free:
                reason = "unknown_free_space"
            elif not overhead_known:
                reason = "unknown_overhead"
            elif not covered_sweep(point.xyz[:2], point.xyz[:2], radius, support_footprints(point, point)):
                reason = "unsupported_footprint"
            else:
                reason = "clear"
            nodes[xy + (point.surface_id,)] = SupportNode(
                point.xyz, point.surface_id, point.anchor_id, point.role, point.footprint, point.plane,
                True, known_free, overhead_known, distance, clearance, reason == "clear", reason,
            )
    return nodes
