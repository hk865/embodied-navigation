"""中端局部时空地图的 3 类高频核心查找接口。"""

from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np

from .store import MidtermSpatialMap
from .types import (
    CrossLeafHit,
    RaySurfaceVerdict,
    RayTraceOutcome,
    RayVerdict,
    SurfaceElement,
)


def _normalize_dir(direction: np.ndarray) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("射线方向必须是有限的非零向量")
    return d / norm


def _box_overshoot(point: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """计算点到轴对齐包围盒的欧氏越界距离；盒内返回 0。"""
    delta = np.maximum(np.maximum(lo - point, 0.0), point - hi)
    return float(np.linalg.norm(delta))


def _ray_traverse_cells(
    origin: np.ndarray,
    direction: np.ndarray,
    voxel_size: float,
    max_range: float,
) -> list[tuple[int, int, int]]:
    """三维 DDA 沿射线遍历 [0, max_range] 内经过的体素单元。"""
    if max_range <= 0.0:
        return []
    inv_v = 1.0 / voxel_size
    o = origin * inv_v
    ix, iy, iz = int(math.floor(o[0])), int(math.floor(o[1])), int(math.floor(o[2]))
    step = [1 if direction[a] > 0 else (-1 if direction[a] < 0 else 0) for a in range(3)]
    t_delta = [
        voxel_size / abs(float(direction[a])) if abs(float(direction[a])) > 1e-12 else math.inf
        for a in range(3)
    ]
    t_max = []
    for a, idx in enumerate((ix, iy, iz)):
        if step[a] > 0:
            next_b = (idx + 1) * voxel_size
            t_max.append((next_b - float(origin[a])) / float(direction[a]))
        elif step[a] < 0:
            next_b = idx * voxel_size
            t_max.append((next_b - float(origin[a])) / float(direction[a]))
        else:
            t_max.append(math.inf)

    cells: list[tuple[int, int, int]] = [(ix, iy, iz)]
    t = 0.0
    max_steps = int(math.ceil(max_range * inv_v) * 4) + 8
    for _ in range(max_steps):
        if t_max[0] <= t_max[1] and t_max[0] <= t_max[2]:
            t = t_max[0]
            t_max[0] += t_delta[0]
            ix += step[0]
        elif t_max[1] <= t_max[2]:
            t = t_max[1]
            t_max[1] += t_delta[1]
            iy += step[1]
        else:
            t = t_max[2]
            t_max[2] += t_delta[2]
            iz += step[2]
        if t > max_range:
            break
        cells.append((ix, iy, iz))
    return cells


def _neighbor_cells(key: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    """返回 26 邻域体素键。"""
    cx, cy, cz = key
    return [
        (cx + dx, cy + dy, cz + dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]


def _has_coplanar_neighbor(
    map_store: MidtermSpatialMap,
    surface: SurfaceElement,
    primary_key: tuple[int, int, int],
    hit_point: np.ndarray,
    cross_leaf_margin: float,
    min_normal_cos: float,
    max_plane_offset: float,
) -> int | None:
    """检查邻叶是否存在与当前表面共面且支撑连续的有效邻居。

    严格拒绝门洞间隙或前后两层分离表面（要求法向接近且法向偏移小）。
    """
    for nkey in _neighbor_cells(primary_key):
        for cand in map_store.surfaces_in_cell(nkey):
            if cand.surface_id == surface.surface_id or cand.submap_id != surface.submap_id:
                continue
            if abs(float(np.dot(surface.normal, cand.normal))) < min_normal_cos:
                continue
            plane_offset = abs(float(np.dot(cand.normal, hit_point - cand.center)))
            if plane_offset > max_plane_offset:
                continue
            nlo, nhi = map_store.cell_bounds(nkey)
            near_box = _box_overshoot(hit_point, nlo, nhi) <= cross_leaf_margin
            near_support = float(np.linalg.norm(hit_point - cand.center)) <= cand.radius + cross_leaf_margin
            if near_box or near_support:
                return cand.surface_id
    return None


def query_cross_leaf_support(
    map_store: MidtermSpatialMap,
    origin: np.ndarray,
    direction: np.ndarray,
    *,
    max_range: float = 30.0,
    cross_leaf_margin: float = 0.08,
    min_normal_cos: float = 0.92,
    max_plane_offset: float = 0.06,
    min_incidence_cos: float = 0.15,
) -> CrossLeafHit | None:
    """查法 1：沿射线执行空间邻域与跨叶连续支撑查询，消除单叶盒边界空洞。"""
    o = np.asarray(origin, dtype=np.float64)
    d = _normalize_dir(direction)
    candidate_ids: set[int] = set()
    for ckey in _ray_traverse_cells(o, d, map_store.voxel_size, max_range):
        for surf in map_store.surfaces_in_cell(ckey):
            candidate_ids.add(surf.surface_id)
        # 一并纳入邻叶候选，确保越过单叶边界的射线能检索到原始宿主面。
        for nkey in _neighbor_cells(ckey):
            for surf in map_store.surfaces_in_cell(nkey):
                candidate_ids.add(surf.surface_id)

    best: CrossLeafHit | None = None
    for sid in sorted(candidate_ids):
        surf = map_store.get_surface(sid)
        if surf is None or not surf.active:
            continue
        denom = float(np.dot(surf.normal, d))
        if abs(denom) < min_incidence_cos:
            continue
        t = float(np.dot(surf.normal, surf.center - o)) / denom
        if t <= 0.0 or t > max_range:
            continue
        hit_pt = o + t * d
        ckey = map_store.cell_key(surf.center)
        lo, hi = map_store.cell_bounds(ckey)
        overshoot = _box_overshoot(hit_pt, lo, hi)
        radial_dist = float(np.linalg.norm(hit_pt - surf.center))

        if overshoot == 0.0 and radial_dist <= surf.radius:
            hit = CrossLeafHit(
                surface_id=surf.surface_id,
                depth=t,
                point=hit_pt,
                normal=surf.normal,
                used_cross_leaf=False,
                neighbor_surface_id=None,
            )
        elif overshoot <= cross_leaf_margin and radial_dist <= surf.radius + cross_leaf_margin:
            neighbor_id = _has_coplanar_neighbor(
                map_store,
                surf,
                ckey,
                hit_pt,
                cross_leaf_margin,
                min_normal_cos,
                max_plane_offset,
            )
            if neighbor_id is None:
                continue
            hit = CrossLeafHit(
                surface_id=surf.surface_id,
                depth=t,
                point=hit_pt,
                normal=surf.normal,
                used_cross_leaf=True,
                neighbor_surface_id=neighbor_id,
            )
        else:
            continue

        if best is None or hit.depth < best.depth:
            best = hit
    return best


def trace_ordered_rays(
    map_store: MidtermSpatialMap,
    origins: np.ndarray,
    directions: np.ndarray,
    observed_ranges: np.ndarray,
    *,
    sigma_r: float = 0.02,
    sigma_pose: float = 0.015,
    k_hit: float = 3.0,
    k_free: float = 3.0,
    free_margin: float = 0.15,
    min_incidence_cos: float = 0.20,
    max_range: float = 30.0,
) -> tuple[RayTraceOutcome, ...]:
    """查法 2：在过滤前执行有序射线遍历，基于物理误差死区输出 HIT/FREE/OCCLUDED/UNKNOWN。"""
    dirs = np.asarray(directions, dtype=np.float64)
    ranges = np.asarray(observed_ranges, dtype=np.float64)
    origs = np.asarray(origins, dtype=np.float64)
    if dirs.ndim != 2 or dirs.shape[1] != 3:
        raise ValueError("directions 形状必须为 (N, 3)")
    n_rays = dirs.shape[0]
    if ranges.shape != (n_rays,):
        raise ValueError("observed_ranges 长度必须与 directions 一致")
    if origs.shape == (3,):
        origs = np.broadcast_to(origs, (n_rays, 3))
    elif origs.shape != (n_rays, 3):
        raise ValueError("origins 形状必须为 (3,) 或 (N, 3)")

    base_sigma = math.hypot(sigma_r, sigma_pose)
    outcomes: list[RayTraceOutcome] = []
    for i in range(n_rays):
        o = origs[i]
        d = _normalize_dir(dirs[i])
        obs_r = float(ranges[i])
        valid_obs = math.isfinite(obs_r) and 0.0 < obs_r <= max_range
        # 追踪上限保留到 max_range，以便识别略在回波后的 HIT 和被近障挡住的 OCCLUDED 历史表面。
        trace_limit = max_range
        # 默认安全自由空间段仅对有效回波计算，避免无回波误造自由空间。
        safe_free_end = (
            max(0.0, obs_r - (k_free * base_sigma + free_margin)) if valid_obs else 0.0
        )

        seen: set[int] = set()
        hits: list[RaySurfaceVerdict] = []
        for ckey in _ray_traverse_cells(o, d, map_store.voxel_size, trace_limit):
            for surf in map_store.surfaces_in_cell(ckey):
                if surf.surface_id in seen:
                    continue
                seen.add(surf.surface_id)
                inc_cos = abs(float(np.dot(surf.normal, d)))
                if inc_cos < 1e-6:
                    continue
                t_s = float(np.dot(surf.normal, surf.center - o)) / float(np.dot(surf.normal, d))
                if t_s <= 0.0 or t_s > trace_limit:
                    continue
                hit_pt = o + t_s * d
                if float(np.linalg.norm(hit_pt - surf.center)) > surf.radius:
                    continue
                sigma_e = base_sigma / max(inc_cos, min_incidence_cos)
                if not valid_obs or inc_cos < min_incidence_cos:
                    hits.append(
                        RaySurfaceVerdict(
                            surface_id=surf.surface_id,
                            depth=t_s,
                            residual=math.nan if not valid_obs else obs_r - t_s,
                            sigma_e=sigma_e,
                            incidence_cos=inc_cos,
                            verdict=RayVerdict.UNKNOWN,
                        )
                    )
                    continue
                residual = obs_r - t_s
                free_thresh = k_free * sigma_e + free_margin
                hit_thresh = k_hit * sigma_e
                if abs(residual) <= hit_thresh:
                    verdict = RayVerdict.HIT
                elif residual > free_thresh:
                    verdict = RayVerdict.FREE
                elif residual < -hit_thresh:
                    verdict = RayVerdict.OCCLUDED
                else:
                    verdict = RayVerdict.UNKNOWN
                hits.append(
                    RaySurfaceVerdict(
                        surface_id=surf.surface_id,
                        depth=t_s,
                        residual=residual,
                        sigma_e=sigma_e,
                        incidence_cos=inc_cos,
                        verdict=verdict,
                    )
                )
        hits.sort(key=lambda item: (item.depth, item.surface_id))
        outcomes.append(
            RayTraceOutcome(
                ray_index=i,
                observed_range=obs_r,
                safe_free_end=safe_free_end,
                verdicts=tuple(hits),
            )
        )
    return tuple(outcomes)


def query_covisible_keyframes(
    map_store: MidtermSpatialMap,
    visible_surface_ids: Iterable[int],
    max_frames: int,
    *,
    pinned_frame_ids: Iterable[int] = (),
) -> tuple[int, ...]:
    """查法 3：按空间共视表面反查历史关键帧，优先钉住锚点帧再贪心最大化新覆盖。"""
    if max_frames <= 0:
        return ()
    vis_set = {int(sid) for sid in visible_surface_ids}
    coverage: dict[int, set[int]] = {}
    for sid in sorted(vis_set):
        surf = map_store.get_surface(sid)
        if surf is None or not surf.active:
            continue
        for fid in surf.source_frames:
            coverage.setdefault(int(fid), set()).add(sid)

    chosen: list[int] = []
    covered: set[int] = set()
    # 先钉住退化走廊入口等不可被挤出的良态锚点帧。
    for fid in dict.fromkeys(int(x) for x in pinned_frame_ids):
        if len(chosen) >= max_frames:
            break
        if map_store.get_frame(fid) is not None or fid in coverage:
            chosen.append(fid)
            covered.update(coverage.get(fid, ()))

    remaining = [fid for fid in coverage if fid not in chosen]
    while remaining and len(chosen) < max_frames:
        best_fid = max(
            remaining,
            key=lambda fid: (
                len(coverage[fid] - covered),
                map_store.get_frame(fid).stamp_ns if map_store.get_frame(fid) is not None else -1,
                fid,
            ),
        )
        gain = len(coverage[best_fid] - covered)
        if gain == 0 and not covered:
            break
        chosen.append(best_fid)
        covered.update(coverage[best_fid])
        remaining.remove(best_fid)
    return tuple(chosen)
