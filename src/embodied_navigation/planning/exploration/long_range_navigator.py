"""零真值实测点云滚动前沿选点与百米级连续实时导航控制器。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Sequence

import numpy as np
from scipy.ndimage import label

from embodied_navigation.planning.exploration.waypoint_mailbox import (
    mailbox_for,
    read_observation,
    submit,
    tail_receipts,
    write_heartbeat,
)
from embodied_navigation.planning.map_view import PlannerMapView, snapshot_from_dict
from embodied_navigation.planning.pct.incremental_cloud import IncrementalVoxelPointCloud
from embodied_navigation.planning.pct.measured_tomogram import MeasuredPctPlanner
from embodied_navigation.planning.scan_handoff import MapSliceCursor


def _xy_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _is_blacklisted(
    x: float,
    y: float,
    blacklist: Sequence[tuple[float, float]],
    radius_m: float = 1.5,
) -> bool:
    r2 = radius_m * radius_m
    for bx, by in blacklist:
        dx = x - bx
        dy = y - by
        if dx * dx + dy * dy <= r2:
            return True
    return False


def connected_clear_floor_candidates(
    pts: np.ndarray,
    robot_xyz: Sequence[float],
    body_support_offset_m: float,
    start_blind_radius_m: float,
    clearance_m: float,
    roi_radius_m: float,
    cell_m: float = 0.22,
) -> tuple[np.ndarray, set[tuple[int, int]]]:
    """提取与机器人 8 连通且周围无障碍的实测地面候选坐标 (M, 3) 及其栅格索引。"""
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64), set()
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    floor_z = rz - float(body_support_offset_m)
    floor_mask = np.abs(pts[:, 2] - floor_z) <= 0.28
    floor_pts = pts[floor_mask]
    if len(floor_pts) == 0:
        return np.empty((0, 3), dtype=np.float64), set()

    half_cells = int(math.ceil(roi_radius_m / cell_m)) + 2
    grid_n = 2 * half_cells + 1
    origin_x = rx - (half_cells + 0.5) * cell_m
    origin_y = ry - (half_cells + 0.5) * cell_m

    def _to_ij(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ix = np.floor((xy[:, 0] - origin_x) / cell_m).astype(np.int64)
        iy = np.floor((xy[:, 1] - origin_y) / cell_m).astype(np.int64)
        valid = (ix >= 0) & (ix < grid_n) & (iy >= 0) & (iy < grid_n)
        return ix[valid], iy[valid], valid

    fix, fiy, fvalid = _to_ij(floor_pts)
    if len(fix) == 0:
        return np.empty((0, 3), dtype=np.float64), set()

    floor_occ = np.zeros((grid_n, grid_n), dtype=bool)
    floor_occ[fix, fiy] = True

    obs_mask = (pts[:, 2] >= floor_z + 0.15) & (pts[:, 2] <= floor_z + 1.05)
    obs_pts = pts[obs_mask]
    # 排除机器人自身立脚核心区（r <= 0.38 m）的瞬态/自车误检点，避免将当前起点格孤立为 0 连通岛。
    if len(obs_pts) > 0:
        d2_self = (obs_pts[:, 0] - rx) ** 2 + (obs_pts[:, 1] - ry) ** 2
        obs_pts = obs_pts[d2_self > (0.38 * 0.38)]
    dilated_obs = np.zeros((grid_n, grid_n), dtype=bool)
    if len(obs_pts) > 0 and clearance_m > 0.0:
        oix, oiy, _ = _to_ij(obs_pts)
        if len(oix) > 0:
            raw_obs = np.zeros((grid_n, grid_n), dtype=bool)
            raw_obs[oix, oiy] = True
            r_cells = max(1, int(math.ceil(clearance_m / cell_m)))
            dilated_obs = raw_obs.copy()
            for dx in range(-r_cells, r_cells + 1):
                for dy in range(-r_cells, r_cells + 1):
                    if dx * dx + dy * dy > r_cells * r_cells or (dx == 0 and dy == 0):
                        continue
                    sx0, sx1 = max(0, -dx), grid_n - max(0, dx)
                    sy0, sy1 = max(0, -dy), grid_n - max(0, dy)
                    tx0, tx1 = max(0, dx), grid_n - max(0, -dx)
                    ty0, ty1 = max(0, dy), grid_n - max(0, -dy)
                    dilated_obs[tx0:tx1, ty0:ty1] |= raw_obs[sx0:sx1, sy0:sy1]

    rcx, rcy = half_cells, half_cells
    gx_idx, gy_idx = np.ogrid[:grid_n, :grid_n]
    dist2_cells = (gx_idx - rcx) ** 2 + (gy_idx - rcy) ** 2
    core_cells = max(1, int(math.ceil(0.30 / cell_m)))
    dilated_obs[dist2_cells <= (core_cells * core_cells)] = False

    measured_clear = floor_occ & (~dilated_obs)

    # 起点盲区圆盘（扣除障碍膨胀区）仅作连通性种子，不作为非实测目标返回。
    blind_disk = np.zeros((grid_n, grid_n), dtype=bool)
    blind_r = max(1, int(math.ceil(max(0.3, float(start_blind_radius_m)) / cell_m)))
    blind_disk[dist2_cells <= (blind_r * blind_r)] = True
    conn_mask = measured_clear | (blind_disk & (~dilated_obs))
    conn_mask[rcx, rcy] = True

    labels, _ = label(conn_mask, structure=np.ones((3, 3), dtype=int))
    robot_label = int(labels[rcx, rcy])
    if robot_label <= 0:
        return np.empty((0, 3), dtype=np.float64), set()

    reachable_measured = measured_clear & (labels == robot_label)
    ri, rj = np.nonzero(reachable_measured)
    if len(ri) == 0:
        return np.empty((0, 3), dtype=np.float64), set()

    cx = origin_x + (ri + 0.5) * cell_m
    cy = origin_y + (rj + 0.5) * cell_m
    cz = np.full_like(cx, floor_z, dtype=np.float64)
    cands = np.column_stack([cx, cy, cz])
    cell_set = {(int(a), int(b)) for a, b in zip(ri, rj)}
    return cands, cell_set


_connected_clear_floor_candidates = connected_clear_floor_candidates


def _rank_nms(
    band: np.ndarray,
    robot_xyz: Sequence[float],
    robot_yaw: float,
    mission_goal_xyz: Sequence[float],
    blacklist: Sequence[tuple[float, float]],
    *,
    nms_radius_m: float,
    limit: int,
    step_bonus: float = 0.0,
    min_fwd_cos: float | None = None,
    max_lateral_m: float | None = None,
) -> list[tuple[float, float]]:
    if len(band) == 0:
        return []
    rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
    gx, gy = float(mission_goal_xyz[0]), float(mission_goal_xyz[1])
    seg_dx, seg_dy = gx - rx, gy - ry
    seg_norm = max(1e-6, math.hypot(seg_dx, seg_dy))
    ux, uy = seg_dx / seg_norm, seg_dy / seg_norm
    hx, hy = math.cos(float(robot_yaw)), math.sin(float(robot_yaw))

    rel_x = band[:, 0] - rx
    rel_y = band[:, 1] - ry
    step_d = np.hypot(rel_x, rel_y)
    cos_fwd = (rel_x * ux + rel_y * uy) / np.maximum(step_d, 1e-6)
    lateral = np.abs(rel_x * (-uy) + rel_y * ux)
    if min_fwd_cos is not None:
        # 走廊阶段严格限制前向投影锥角，避免越墙横跳至相邻房间。
        mask = cos_fwd >= float(min_fwd_cos)
        if max_lateral_m is not None:
            mask = mask & (lateral <= float(max_lateral_m))
        if not np.any(mask):
            return []
        band = band[mask]
        rel_x = band[:, 0] - rx
        rel_y = band[:, 1] - ry
        step_d = np.hypot(rel_x, rel_y)
        lateral = lateral[mask]
    else:
        # 宽域兜底保留前向投影优先，仅在无前向点时才放宽。
        fwd_proj = cos_fwd > 0.15
        if np.any(fwd_proj):
            band = band[fwd_proj]
            rel_x = band[:, 0] - rx
            rel_y = band[:, 1] - ry
            step_d = np.hypot(rel_x, rel_y)
            lateral = lateral[fwd_proj]
    d_goal = np.hypot(band[:, 0] - gx, band[:, 1] - gy)
    heading_cos = (rel_x * hx + rel_y * hy) / np.maximum(step_d, 1e-6)
    scores = -d_goal - 0.45 * lateral + 0.35 * heading_cos + step_bonus * step_d

    order = np.argsort(-scores)
    nms_r2 = nms_radius_m * nms_radius_m
    selected: list[tuple[float, float]] = []
    for idx in order:
        cx, cy = float(band[idx, 0]), float(band[idx, 1])
        if _is_blacklisted(cx, cy, blacklist, radius_m=1.5):
            continue
        if any((cx - sx) ** 2 + (cy - sy) ** 2 < nms_r2 for sx, sy in selected):
            continue
        selected.append((cx, cy))
        if len(selected) >= limit:
            break
    return selected


def _plan_corridor_frontier(
    planner,
    cands: np.ndarray,
    cell_set: set[tuple[int, int]],
    origin_x: float,
    origin_y: float,
    cell_m: float,
    robot_xyz: Sequence[float],
    robot_yaw: float,
    mission_goal_xyz: Sequence[float],
    blacklist: Sequence[tuple[float, float]],
    min_step_m: float,
    max_step_m: float,
    inner_floor_m: float,
    t0: float,
    extra_meta: dict,
) -> tuple[list[float] | None, dict]:
    """在已验证连通候选中按直行优先走廊锥区筛选可达子目标。"""
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    gx, gy, gz = float(mission_goal_xyz[0]), float(mission_goal_xyz[1]), float(mission_goal_xyz[2])
    pct_ms = 0.0
    tested = 0
    dist_to_mission = math.hypot(gx - rx, gy - ry)
    if dist_to_mission <= max_step_m + 4.0 and not _is_blacklisted(gx, gy, blacklist, radius_m=1.2):
        gix = int(math.floor((gx - origin_x) / cell_m))
        giy = int(math.floor((gy - origin_y) / cell_m))
        if (gix, giy) in cell_set:
            tested += 1
            t_p = time.perf_counter()
            direct = planner.plan([rx, ry, rz], [gx, gy, rz])
            pct_ms += (time.perf_counter() - t_p) * 1000.0
            if direct.get("found"):
                return [gx, gy, rz], {
                    "mode": "direct_mission_goal",
                    "candidates_tested": tested,
                    "select_ms": (time.perf_counter() - t0) * 1000.0,
                    "pct_plan_ms": pct_ms,
                    "path_len": len(direct.get("body_path_xyz", [])),
                    "connected_cells": len(cands),
                    **extra_meta,
                }

    d_robot = np.hypot(cands[:, 0] - rx, cands[:, 1] - ry)
    outer_band = cands[(d_robot >= min_step_m) & (d_robot <= max_step_m)]
    inner_band = cands[(d_robot >= inner_floor_m) & (d_robot < min_step_m)]

    # 按“外圈直行走廊 -> 内圈直行走廊 -> 外圈宽域 -> 内圈宽域”四级顺序选取子目标，防止过早横跳进侧室。
    passes = (
        (
            "outer_corridor",
            _rank_nms(
                outer_band,
                [rx, ry, rz],
                robot_yaw,
                [gx, gy, gz],
                blacklist,
                nms_radius_m=0.8,
                limit=6,
                step_bonus=0.05,
                min_fwd_cos=0.55,
                max_lateral_m=2.8,
            ),
        ),
        (
            "inner_corridor",
            _rank_nms(
                inner_band,
                [rx, ry, rz],
                robot_yaw,
                [gx, gy, gz],
                blacklist,
                nms_radius_m=0.6,
                limit=8,
                step_bonus=0.25,
                min_fwd_cos=0.50,
                max_lateral_m=2.5,
            ),
        ),
        (
            "outer_wide",
            _rank_nms(
                outer_band,
                [rx, ry, rz],
                robot_yaw,
                [gx, gy, gz],
                blacklist,
                nms_radius_m=0.8,
                limit=4,
                step_bonus=0.05,
                min_fwd_cos=0.15,
                max_lateral_m=None,
            ),
        ),
        (
            "inner_wide",
            _rank_nms(
                inner_band,
                [rx, ry, rz],
                robot_yaw,
                [gx, gy, gz],
                blacklist,
                nms_radius_m=0.6,
                limit=6,
                step_bonus=0.25,
                min_fwd_cos=None,
                max_lateral_m=None,
            ),
        ),
    )

    for band_name, queue in passes:
        for cx, cy in queue:
            tested += 1
            t_p = time.perf_counter()
            res = planner.plan([rx, ry, rz], [cx, cy, rz])
            pct_ms += (time.perf_counter() - t_p) * 1000.0
            if res.get("found"):
                return [cx, cy, rz], {
                    "mode": "frontier_subgoal",
                    "band": band_name,
                    "candidates_tested": tested,
                    "select_ms": (time.perf_counter() - t0) * 1000.0,
                    "pct_plan_ms": pct_ms,
                    "path_len": len(res.get("body_path_xyz", [])),
                    "step_m": math.hypot(cx - rx, cy - ry),
                    "connected_cells": len(cands),
                    **extra_meta,
                }

    return None, {
        "reason": "no_reachable_frontier_candidate",
        "candidates_tested": tested,
        "connected_cells": len(cands),
        "select_ms": (time.perf_counter() - t0) * 1000.0,
        "pct_plan_ms": pct_ms,
        **extra_meta,
    }


def select_frontier_subgoal(
    cloud_points: np.ndarray,
    robot_xyz: Sequence[float],
    robot_yaw: float,
    mission_goal_xyz: Sequence[float],
    *,
    body_support_offset_m: float,
    start_blind_radius_m: float = 1.5,
    blacklist: Sequence[tuple[float, float]] = (),
    min_step_m: float = 3.5,
    max_step_m: float = 16.0,
    clearance_m: float = 0.45,
) -> tuple[list[float] | None, dict]:
    """基于实测点云（零真值）经 8 连通分量过滤向长期目标挑选下一个可达子目标。"""
    t0 = time.perf_counter()
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])

    pts = np.asarray(cloud_points, dtype=np.float64).reshape(-1, 3) if len(cloud_points) else np.empty((0, 3))
    if len(pts) == 0:
        return None, {
            "reason": "empty_cloud",
            "map_source": "startup_incremental_fallback",
            "select_ms": (time.perf_counter() - t0) * 1000.0,
            "pct_plan_ms": 0.0,
        }

    floor_z = rz - float(body_support_offset_m)
    roi_r = max(max_step_m + 4.0, 20.0)
    mask = (
        (np.abs(pts[:, 0] - rx) <= roi_r)
        & (np.abs(pts[:, 1] - ry) <= roi_r)
        & (pts[:, 2] >= floor_z - 0.6)
        & (pts[:, 2] <= floor_z + 1.6)
    )
    local_pts = pts[mask]
    if len(local_pts) > 150_000:
        stride = max(1, (len(local_pts) + 150_000 - 1) // 150_000)
        local_pts = local_pts[::stride][:150_000]

    cell_m = 0.22
    cands, cell_set = _connected_clear_floor_candidates(
        local_pts,
        [rx, ry, rz],
        body_support_offset_m,
        start_blind_radius_m,
        clearance_m,
        roi_r,
        cell_m=cell_m,
    )
    if len(cands) == 0 and clearance_m > 0.25:
        cands, cell_set = _connected_clear_floor_candidates(
            local_pts,
            [rx, ry, rz],
            body_support_offset_m,
            start_blind_radius_m,
            0.25,
            roi_r,
            cell_m=cell_m,
        )
    if len(cands) == 0:
        return None, {
            "reason": "no_connected_clear_floor",
            "map_source": "startup_incremental_fallback",
            "select_ms": (time.perf_counter() - t0) * 1000.0,
            "pct_plan_ms": 0.0,
        }

    planner = MeasuredPctPlanner(
        local_pts,
        body_support_offset_m=body_support_offset_m,
        start_blind_radius_m=start_blind_radius_m,
    )
    half_cells = int(math.ceil(roi_r / cell_m)) + 2
    origin_x = rx - (half_cells + 0.5) * cell_m
    origin_y = ry - (half_cells + 0.5) * cell_m
    return _plan_corridor_frontier(
        planner,
        cands,
        cell_set,
        origin_x,
        origin_y,
        cell_m,
        robot_xyz,
        robot_yaw,
        mission_goal_xyz,
        blacklist,
        min_step_m,
        max_step_m,
        1.6,
        t0,
        {"map_source": "startup_incremental_fallback"},
    )


def select_frontier_subgoal_from_slice(
    planner_slice,
    robot_xyz: Sequence[float],
    robot_yaw: float,
    mission_goal_xyz: Sequence[float],
    *,
    body_support_offset_m: float,
    blacklist: Sequence[tuple[float, float]] = (),
    min_step_m: float = 3.5,
    max_step_m: float = 16.0,
) -> tuple[list[float] | None, dict]:
    """直接基于统一地图切片（VerifiedMapCore -> PlannerSlice）挑选 8 连通可达子目标。"""
    t0 = time.perf_counter()
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    floor_z = rz - float(body_support_offset_m)
    roi_r = max(max_step_m + 6.0, 24.0)
    cell_m = float(planner_slice.resolution_m)
    end_offset = int(getattr(planner_slice.key, "end_offset", 0))
    extra_base = {"map_source": "verified_map_core", "snapshot_end_offset": end_offset}

    # 提取当前所在地面层且在局部搜索半径内的可通行支撑格心。
    trav_cells: dict[tuple[int, int], tuple[float, float, float]] = {}
    for xy, col in planner_slice.columns.items():
        for node in col:
            if not node.traversable:
                continue
            nx, ny, nz = float(node.xyz[0]), float(node.xyz[1]), float(node.xyz[2])
            if abs(nz - floor_z) <= 0.35 and abs(nx - rx) <= roi_r and abs(ny - ry) <= roi_r:
                trav_cells[xy] = (nx, ny, nz)
                break

    # 当表面尚未形成带通行的立柱时，直接消费统一体素层占据点选择走廊前沿。
    def _fallback_voxels():
        if not getattr(planner_slice.voxels, "labels", None):
            return None
        voxel_pts = planner_slice.voxels.occupied_points(
            [rx, ry, rz], radius_m=max(max_step_m + 4.0, 24.0)
        )
        if len(voxel_pts) == 0:
            return None
        goal, meta = select_frontier_subgoal(
            voxel_pts,
            robot_xyz,
            robot_yaw,
            mission_goal_xyz,
            body_support_offset_m=body_support_offset_m,
            blacklist=blacklist,
            min_step_m=min_step_m,
            max_step_m=max_step_m,
        )
        meta["map_source"] = "verified_map_core"
        meta["snapshot_end_offset"] = end_offset
        meta["verified_support_nodes"] = len(voxel_pts)
        return goal, meta

    if not trav_cells:
        fallback = _fallback_voxels()
        if fallback is not None:
            return fallback
        return None, {
            "reason": "no_connected_clear_floor",
            "verified_support_nodes": 0,
            "select_ms": (time.perf_counter() - t0) * 1000.0,
            "pct_plan_ms": 0.0,
            **extra_base,
        }

    xs = [xy[0] for xy in trav_cells]
    ys = [xy[1] for xy in trav_cells]
    min_ix, max_ix = min(xs), max(xs)
    min_iy, max_iy = min(ys), max(ys)
    rix, riy = planner_slice.cell_xy(rx, ry)
    min_ix = min(min_ix, rix)
    max_ix = max(max_ix, rix)
    min_iy = min(min_iy, riy)
    max_iy = max(max_iy, riy)
    w = max_ix - min_ix + 1
    h = max_iy - min_iy + 1
    grid = np.zeros((w, h), dtype=bool)
    for ix, iy in trav_cells:
        grid[ix - min_ix, iy - min_iy] = True

    seed = (rix, riy)
    if seed not in trav_cells:
        best_d2 = 0.60 * 0.60
        nearest = None
        for xy, pt in trav_cells.items():
            d2 = (pt[0] - rx) ** 2 + (pt[1] - ry) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                nearest = xy
        if nearest is not None:
            seed = nearest
    labels, _ = label(grid, structure=np.ones((3, 3), dtype=int))
    seed_label = int(labels[seed[0] - min_ix, seed[1] - min_iy])

    cands_list = []
    cell_set: set[tuple[int, int]] = set()
    if seed_label > 0:
        for (ix, iy), pt in trav_cells.items():
            if int(labels[ix - min_ix, iy - min_iy]) == seed_label:
                cell_set.add((ix, iy))
                cands_list.append(pt)
    if not cands_list:
        fallback = _fallback_voxels()
        if fallback is not None:
            return fallback
        return None, {
            "reason": "no_connected_clear_floor",
            "verified_support_nodes": len(trav_cells),
            "select_ms": (time.perf_counter() - t0) * 1000.0,
            "pct_plan_ms": 0.0,
            **extra_base,
        }

    cands = np.asarray(cands_list, dtype=np.float64)
    planner = MeasuredPctPlanner.from_slice(planner_slice, body_support_offset_m=body_support_offset_m)
    origin_x, origin_y = float(planner_slice.grid_origin_W[0]), float(planner_slice.grid_origin_W[1])
    extra_base["verified_support_nodes"] = len(cands)
    return _plan_corridor_frontier(
        planner,
        cands,
        cell_set,
        origin_x,
        origin_y,
        cell_m,
        robot_xyz,
        robot_yaw,
        mission_goal_xyz,
        blacklist,
        min_step_m,
        max_step_m,
        1.0,
        t0,
        extra_base,
    )


@dataclass
class NavigatorConfig:
    """长程实测自主导航运行参数。"""

    run_dir: Path
    mission_goals_xyz: list[list[float]]
    pose_source: str = "backend_corrected"
    body_support_offset_m: float = 0.3148910446837544
    start_blind_radius_m: float = 1.5
    target_travel_m: float = 105.0
    timeout_s: float = 260.0
    preempt_trigger_dist_m: float = 2.8
    mission_reach_radius_m: float = 2.0
    min_step_m: float = 3.5
    max_step_m: float = 16.0
    stall_window_s: float = 9.0
    stall_min_progress_m: float = 0.25
    cloud_topic: str = "/dynanav/rtx_livo/cloud_registered_full"
    subgoal_ttl_s: float = 45.0


class LongRangeNavigator:
    """在百米场景下按实测点云滚动抢占规划并维持平滑连续行进的零真值调度器。"""

    def __init__(self, config: NavigatorConfig) -> None:
        self.config = config
        self.mailbox = mailbox_for(config.run_dir)
        self.cloud_cache = IncrementalVoxelPointCloud(
            voxel_m=0.15, max_voxels=120_000, local_radius_m=24.0, local_window_s=60.0
        )
        self.blacklist: list[tuple[float, float]] = []
        self.last_insert_ms = 0.0
        self._latest_robot_xyz: list[float] | None = None
        self._T_world_odom = np.eye(4, dtype=np.float64)
        self._metrics_path = Path(config.run_dir).parent / "long_range_nav_metrics.jsonl"
        self._slice_cursor = MapSliceCursor(self.mailbox)
        self._slice_view = PlannerMapView()
        self._unified_slice = None
        self._unified_key = None
        self._using_unified_map = False

    def _refresh_unified_slice(self) -> None:
        """读取最新统一地图切片；可用后立即清空启动兜底点云，消除重复内存体素。"""
        key, payload = self._slice_cursor.read()
        if not key or not payload:
            return
        if key == self._unified_key and self._unified_slice is not None:
            return
        snapshot = snapshot_from_dict(payload)
        self._unified_slice = self._slice_view.update(snapshot)
        self._unified_key = key
        if self._unified_slice.columns or self._unified_slice.voxels.labels:
            self._using_unified_map = True
            self.cloud_cache.clear()

    def _refresh_T_world_odom(self) -> None:
        status_file = Path(self.config.run_dir).parent / "backend_status.json"
        if not status_file.is_file():
            return
        try:
            st = json.loads(status_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        mat = st.get("T_world_odom")
        if isinstance(mat, list) and len(mat) == 4:
            arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
            if np.isfinite(arr).all():
                delta = arr @ np.linalg.inv(self._T_world_odom)
                if float(np.linalg.norm(delta[:3, 3])) > 0.05:
                    self.cloud_cache.apply_delta_transform(delta)
                self._T_world_odom = arr

    def _append_metric(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def run(self) -> dict:
        """执行滚动选点与抢占航点闭环，直至达成目标里程、完成全路线或仿真结束。"""
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from sensor_msgs_py import point_cloud2

        start_wall = time.monotonic()
        obs = None
        while time.monotonic() - start_wall < min(45.0, self.config.timeout_s):
            cand = read_observation(self.mailbox)
            if cand and (cand.get("pose") or {}).get("fresh") and float(cand.get("sim_s", 0.0)) > 1.0:
                obs = cand
                break
            time.sleep(0.3)
        if obs is None:
            return {"ok": False, "reason": "observation_not_ready"}

        rclpy.init()
        node = rclpy.create_node("dynanav_long_range_navigator")

        def cloud_cb(msg: PointCloud2) -> None:
            if self._using_unified_map:
                self.last_insert_ms = 0.0
                return
            t0 = time.perf_counter()
            raw = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
            if raw.size:
                pts = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
                if msg.header.frame_id != "map":
                    pts = (pts @ self._T_world_odom[:3, :3].T) + self._T_world_odom[:3, 3]
                stamp_s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                self.cloud_cache.insert(pts, stamp_s=stamp_s, robot_xyz=self._latest_robot_xyz)
            self.last_insert_ms = (time.perf_counter() - t0) * 1000.0

        sub = node.create_subscription(PointCloud2, self.config.cloud_topic, cloud_cb, qos_profile_sensor_data)
        del sub

        warm_end = time.monotonic() + 1.5
        while time.monotonic() < warm_end:
            self._refresh_T_world_odom()
            rclpy.spin_once(node, timeout_sec=0.05)

        action_epoch = 0
        mission_idx = 0
        active_subgoal: list[float] | None = None
        active_subgoal_start_xy: tuple[float, float] | None = None
        active_subgoal_init_dist = 0.0
        active_seq: int | None = None
        est_travel_m = 0.0
        prev_pose_xy: tuple[float, float] | None = None
        progress_ref: tuple[float, tuple[float, float]] | None = None
        bad_status_since: float | None = None
        last_submit_wall = 0.0
        subgoal_count = 0
        replan_count = 0

        try:
            while time.monotonic() - start_wall < self.config.timeout_s:
                self._refresh_T_world_odom()
                for _ in range(5):
                    rclpy.spin_once(node, timeout_sec=0.04)
                write_heartbeat(self.mailbox)
                obs = read_observation(self.mailbox)
                if not obs:
                    time.sleep(0.1)
                    continue
                if obs.get("status") == "terminal" or obs.get("terminal_reason"):
                    return {
                        "ok": est_travel_m >= self.config.target_travel_m,
                        "reason": obs.get("terminal_reason") or obs.get("reason") or "terminal",
                        "est_travel_m": est_travel_m,
                        "subgoal_count": subgoal_count,
                        "replan_count": replan_count,
                        "mission_idx": mission_idx,
                    }

                pose_info = obs.get("pose") or {}
                if not pose_info.get("fresh") or not pose_info.get("position_xyz_m"):
                    time.sleep(0.1)
                    continue
                px, py, pz = map(float, pose_info["position_xyz_m"])
                self._latest_robot_xyz = [px, py, pz]
                yaw = float(pose_info.get("yaw_rad", 0.0))
                sim_s = float(obs.get("sim_s", 0.0))

                if prev_pose_xy is not None:
                    step = math.hypot(px - prev_pose_xy[0], py - prev_pose_xy[1])
                    if 0.001 < step < 3.0:
                        est_travel_m += step
                prev_pose_xy = (px, py)

                now_w = time.monotonic()
                if progress_ref is None:
                    progress_ref = (sim_s, (px, py))
                elif math.hypot(px - progress_ref[1][0], py - progress_ref[1][1]) >= self.config.stall_min_progress_m:
                    progress_ref = (sim_s, (px, py))

                while mission_idx < len(self.config.mission_goals_xyz):
                    mg = self.config.mission_goals_xyz[mission_idx]
                    if _xy_dist([px, py], mg) <= self.config.mission_reach_radius_m:
                        mission_idx += 1
                    else:
                        break
                if mission_idx >= len(self.config.mission_goals_xyz):
                    if est_travel_m < self.config.target_travel_m and len(self.config.mission_goals_xyz) > 1:
                        mission_idx = 0
                    else:
                        return {
                            "ok": True,
                            "reason": "mission_completed",
                            "est_travel_m": est_travel_m,
                            "subgoal_count": subgoal_count,
                            "replan_count": replan_count,
                            "mission_idx": mission_idx,
                        }

                mission_goal = self.config.mission_goals_xyz[mission_idx]
                status = str(obs.get("status") or "")
                if status in ("failed", "hold") and sim_s > 8.0:
                    if bad_status_since is None:
                        bad_status_since = sim_s
                else:
                    bad_status_since = None

                # 若当前活动子目标回执已失败，立即切回重规划并拉黑，无需等待停滞超时。
                active_failed = False
                if active_seq is not None:
                    rec = tail_receipts(self.mailbox, 5)
                    active_failed = any(
                        r.get("seq") == active_seq and r.get("event") in ("waypoint_failed", "waypoint_rejected")
                        for r in rec
                    )

                stalled = (sim_s - progress_ref[0]) >= self.config.stall_window_s and sim_s > 10.0
                failed_too_long = bad_status_since is not None and (sim_s - bad_status_since) >= 3.0
                rolling_ready = False
                if active_subgoal is not None and active_subgoal_start_xy is not None:
                    dist_active = _xy_dist([px, py], active_subgoal)
                    moved_from_start = _xy_dist([px, py], active_subgoal_start_xy)
                    min_moved = max(0.6, 0.35 * active_subgoal_init_dist)
                    preempt_dist = min(self.config.preempt_trigger_dist_m, max(0.65, 0.40 * active_subgoal_init_dist))
                    rolling_ready = (moved_from_start >= min_moved) and (dist_active <= preempt_dist)

                need_handoff = (
                    active_subgoal is None
                    or active_failed
                    or rolling_ready
                    or stalled
                    or failed_too_long
                )

                if need_handoff and (now_w - last_submit_wall) >= 1.0:
                    if (active_failed or stalled or failed_too_long) and active_subgoal is not None:
                        self.blacklist.append((active_subgoal[0], active_subgoal[1]))
                        replan_count += 1
                        progress_ref = (sim_s, (px, py))
                        bad_status_since = None

                    self._refresh_unified_slice()
                    if self._using_unified_map and self._unified_slice is not None:
                        cand, meta = select_frontier_subgoal_from_slice(
                            self._unified_slice,
                            [px, py, pz],
                            yaw,
                            mission_goal,
                            body_support_offset_m=self.config.body_support_offset_m,
                            blacklist=self.blacklist,
                            min_step_m=self.config.min_step_m,
                            max_step_m=self.config.max_step_m,
                        )
                        if cand is None and len(self.blacklist) > 0:
                            self.blacklist.clear()
                            cand, meta = select_frontier_subgoal_from_slice(
                                self._unified_slice,
                                [px, py, pz],
                                yaw,
                                mission_goal,
                                body_support_offset_m=self.config.body_support_offset_m,
                                blacklist=(),
                                min_step_m=1.5,
                                max_step_m=self.config.max_step_m,
                            )
                    else:
                        cand, meta = select_frontier_subgoal(
                            self.cloud_cache.points_array(),
                            [px, py, pz],
                            yaw,
                            mission_goal,
                            body_support_offset_m=self.config.body_support_offset_m,
                            start_blind_radius_m=self.config.start_blind_radius_m,
                            blacklist=self.blacklist,
                            min_step_m=self.config.min_step_m,
                            max_step_m=self.config.max_step_m,
                        )
                        if cand is None and len(self.blacklist) > 0:
                            self.blacklist.clear()
                            cand, meta = select_frontier_subgoal(
                                self.cloud_cache.points_array(),
                                [px, py, pz],
                                yaw,
                                mission_goal,
                                body_support_offset_m=self.config.body_support_offset_m,
                                start_blind_radius_m=self.config.start_blind_radius_m,
                                blacklist=(),
                                min_step_m=2.0,
                                max_step_m=self.config.max_step_m,
                            )

                    if cand is not None:
                        action_epoch += 1
                        extra = {"reverse": False, "action_epoch": action_epoch}
                        if active_subgoal is not None:
                            extra["preempt"] = True
                        payload = submit(
                            self.mailbox,
                            action="goto",
                            goal=cand,
                            ttl_s=self.config.subgoal_ttl_s,
                            pose_source=self.config.pose_source,
                            extra=extra,
                        )
                        active_subgoal = cand
                        active_subgoal_start_xy = (px, py)
                        active_subgoal_init_dist = _xy_dist([px, py], cand)
                        progress_ref = (sim_s, (px, py))
                        active_seq = payload["seq"]
                        subgoal_count += 1
                        last_submit_wall = now_w
                        self._append_metric({
                            "event": "subgoal_submitted",
                            "sim_s": round(sim_s, 3),
                            "wall_s": round(now_w - start_wall, 3),
                            "subgoal_seq": active_seq,
                            "action_epoch": action_epoch,
                            "mission_idx": mission_idx,
                            "band": meta.get("band", meta.get("mode")),
                            "goal_xyz_m": [round(v, 3) for v in cand],
                            "pose_xyz_m": [round(px, 3), round(py, 3), round(pz, 3)],
                            "est_travel_m": round(est_travel_m, 3),
                            "voxels": len(self.cloud_cache),
                            "cloud_insert_ms": round(self.last_insert_ms, 3),
                            "select_ms": round(meta.get("select_ms", 0.0), 3),
                            "pct_plan_ms": round(meta.get("pct_plan_ms", 0.0), 3),
                            "candidates_tested": meta.get("candidates_tested", 0),
                            "map_source": meta.get("map_source", "startup_incremental_fallback"),
                            "snapshot_end_offset": meta.get("snapshot_end_offset"),
                            "verified_support_nodes": meta.get("verified_support_nodes", 0),
                            "replan_count": replan_count,
                        })
                    else:
                        self._append_metric({
                            "event": "subgoal_unselected",
                            "sim_s": round(sim_s, 3),
                            "wall_s": round(now_w - start_wall, 3),
                            "mission_idx": mission_idx,
                            "pose_xyz_m": [round(px, 3), round(py, 3), round(pz, 3)],
                            "est_travel_m": round(est_travel_m, 3),
                            "voxels": len(self.cloud_cache),
                            "cloud_insert_ms": round(self.last_insert_ms, 3),
                            "select_ms": round(meta.get("select_ms", 0.0), 3),
                            "connected_cells": meta.get("connected_cells", 0),
                            "map_source": meta.get("map_source", "startup_incremental_fallback"),
                            "snapshot_end_offset": meta.get("snapshot_end_offset"),
                            "verified_support_nodes": meta.get("verified_support_nodes", 0),
                            "reason": meta.get("reason"),
                        })
                        last_submit_wall = now_w

                time.sleep(0.08)
        finally:
            node.destroy_node()
            rclpy.shutdown()

        return {
            "ok": est_travel_m >= self.config.target_travel_m,
            "reason": "timeout",
            "est_travel_m": est_travel_m,
            "subgoal_count": subgoal_count,
            "replan_count": replan_count,
            "mission_idx": mission_idx,
        }
