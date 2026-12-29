"""360° 自车居中（Heading-Up）Ego-BEV 局部地图渲染、扇区净空与轻量动态簇跟踪。

纯 NumPy + Pillow 模块（零 ROS / Isaac 依赖），用于为 Layer 1 快选脑提供
`[左: 前视 RGB | 右: 360° 静态 SLAM + 动态速度箭头 BEV]` 双联图与精准机体系遥测。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from embodied_navigation.agent.contracts.fast_harness import (
    DIRECTION_ANGLES_DEG,
    LEGACY_PLAYBOOK_TO_DIRECTION,
    PACE_PROFILES,
)


@dataclass(frozen=True)
class EgoDynamicOverlay:
    """叠加在 360° Ego-BEV 上的单个动态目标世界坐标状态。"""

    track_id: str
    xyz_m: tuple[float, float, float]
    vel_xyz_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_m: float = 0.30
    label: str = "dynamic"
    history_xyz: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class StaticFloorGrid:
    """单层静态稀疏栅格切片（0=空地，1=障碍，-1=未知）。"""

    ix: np.ndarray
    iy: np.ndarray
    code: np.ndarray
    resolution_m: float
    level_z_m: float
    source: str = "operator_grid"
    mtime_wall_s: float | None = None
    floor_z_m: float | None = None


@dataclass(frozen=True)
class EgoBevObservation:
    """单帧 360° Ego-BEV 渲染产物与机体系净空/动态汇总。"""

    bev_image_path: Path
    composite_image_path: Path | None
    sector_clearance_m: dict[str, float | None]
    min_static_clearance_m: float | None
    dynamic_tracks_body: list[dict[str, Any]]
    render_ms: float
    sector8_clearance_m: dict[str, float | None] = field(default_factory=dict)
    action_feasibility: dict[str, dict[str, Any]] = field(default_factory=dict)


def _atomic_save_jpeg(image: Image.Image, dst_path: Path, *, quality: int = 82) -> Path:
    """原子写出 JPEG 文件，避免异步读图看到半截文件。"""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.stem}.tmp.{dst_path.suffix.lstrip('.')}")
    image.save(tmp, format="JPEG", quality=quality)
    tmp.replace(dst_path)
    return dst_path


def _load_chart_npz(npz_path: Path, *, source: str) -> StaticFloorGrid | None:
    """读取包含 `ix/iy/code` 的稀疏高度层占据栅格与伴生 `.json` 元数据。"""
    if not npz_path.is_file():
        return None
    meta_path = npz_path.with_suffix(".json")
    resolution_m = 0.05
    level_z_m = 0.0
    floor_z_m: float | None = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            resolution_m = float(meta.get("resolution_m", 0.05))
            level_z_m = float(meta.get("level_z_m", 0.0))
            raw_fz = meta.get("classification_floor_z_m")
            if raw_fz is not None:
                fz_val = float(raw_fz)
                if math.isfinite(fz_val):
                    floor_z_m = fz_val
        except (OSError, ValueError, TypeError):
            pass
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        resolution_m = 0.05
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if not {"ix", "iy", "code"}.issubset(data.files):
                return None
            ix = np.asarray(data["ix"], dtype=np.int32)
            iy = np.asarray(data["iy"], dtype=np.int32)
            code = np.asarray(data["code"], dtype=np.int32)
    except Exception:
        return None
    if ix.size == 0 or ix.shape != iy.shape or ix.shape != code.shape:
        return None
    mtime_wall_s: float | None = None
    try:
        mtime_wall_s = float(npz_path.stat().st_mtime)
    except OSError:
        mtime_wall_s = None
    return StaticFloorGrid(
        ix=ix,
        iy=iy,
        code=code,
        resolution_m=resolution_m,
        level_z_m=level_z_m,
        source=source,
        mtime_wall_s=mtime_wall_s,
        floor_z_m=floor_z_m,
    )


def _rasterize_measured_points(
    points_xyz: np.ndarray,
    robot_z: float,
    *,
    resolution_m: float = 0.10,
) -> StaticFloorGrid | None:
    """当尚无 `operator_grid` 栅格时，用实测点云按离地高度切片构建简易静态占据栅格。"""
    if points_xyz.ndim != 2 or points_xyz.shape[0] == 0 or points_xyz.shape[1] < 3:
        return None
    z_lo = float(robot_z) + 0.15
    z_hi = float(robot_z) + 1.60
    mask = (
        np.isfinite(points_xyz[:, 0])
        & np.isfinite(points_xyz[:, 1])
        & np.isfinite(points_xyz[:, 2])
        & (points_xyz[:, 2] >= z_lo)
        & (points_xyz[:, 2] <= z_hi)
    )
    pts = points_xyz[mask]
    if pts.shape[0] == 0:
        return None
    ix = np.floor(pts[:, 0] / resolution_m).astype(np.int32)
    iy = np.floor(pts[:, 1] / resolution_m).astype(np.int32)
    packed = np.unique(np.column_stack((ix, iy)), axis=0)
    return StaticFloorGrid(
        ix=packed[:, 0].astype(np.int32),
        iy=packed[:, 1].astype(np.int32),
        code=np.ones(packed.shape[0], dtype=np.int32),
        resolution_m=resolution_m,
        level_z_m=float(robot_z),
        source="measured_points_fallback",
    )


def load_static_grid_for_floor(
    run_dir: str | Path,
    robot_z: float,
    *,
    active_chart_npz: str | Path | None = None,
) -> StaticFloorGrid | None:
    """按优先级加载当前楼层静态栅格：活跃高度层快照 -> `operator_grid` -> 实测点云。"""
    root = Path(run_dir)
    if active_chart_npz is not None:
        grid = _load_chart_npz(Path(active_chart_npz), source="active_height_chart")
        if grid is not None:
            return grid

    op_dir = root / "operator_grid"
    if op_dir.is_dir():
        candidates: list[tuple[int, float, float, int, Path]] = []
        for npz_path in op_dir.glob("level_*_operator_map_partial.npz"):
            meta_path = npz_path.with_suffix(".json")
            level_z = None
            cell_count = 0
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    level_z = float(meta.get("level_z_m"))
                    counts = meta.get("counts") or {}
                    cell_count = int(counts.get("free", 0)) + int(counts.get("occupied", 0))
                except (OSError, ValueError, TypeError):
                    level_z = None
            if level_z is None:
                stem = npz_path.stem.replace("level_", "").replace("_operator_map_partial", "")
                try:
                    level_z = float(stem.replace("+", ""))
                except ValueError:
                    continue
            if not math.isfinite(level_z) or cell_count <= 0:
                continue
            dz = abs(level_z - float(robot_z))
            try:
                mtime = float(npz_path.stat().st_mtime)
            except OSError:
                mtime = 0.0
            # 同楼层（|dz| <= 0.25m）优先最新 mtime，避免误选陈旧大地图。
            if dz <= 0.25:
                candidates.append((0, -mtime, dz, -cell_count, npz_path))
            else:
                candidates.append((1, dz, -mtime, -cell_count, npz_path))
        if candidates:
            candidates.sort()
            for _tier, _k1, _k2, _neg_cnt, npz_path in candidates:
                grid = _load_chart_npz(npz_path, source="operator_grid")
                if grid is not None:
                    return grid

    measured_path = root / "capture" / "interactive" / "planner_measured_map.npz"
    if measured_path.is_file():
        try:
            with np.load(measured_path, allow_pickle=False) as data:
                if "points_xyz_m" in data.files:
                    return _rasterize_measured_points(
                        np.asarray(data["points_xyz_m"], dtype=np.float64), robot_z
                    )
        except Exception:
            return None
    return None


def load_measured_map_points_and_stamps(
    run_dir: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    """读取 `planner_measured_map.npz` 中的全部实测点云与纳秒时间戳。"""
    measured_path = Path(run_dir) / "capture" / "interactive" / "planner_measured_map.npz"
    empty_pts = np.zeros((0, 3), dtype=np.float64)
    empty_stamps = np.zeros(0, dtype=np.int64)
    if not measured_path.is_file():
        return empty_pts, empty_stamps
    try:
        with np.load(measured_path, allow_pickle=False) as data:
            if "points_xyz_m" not in data.files or "point_source_stamp_ns" not in data.files:
                return empty_pts, empty_stamps
            pts = np.asarray(data["points_xyz_m"], dtype=np.float64)
            stamps = np.asarray(data["point_source_stamp_ns"], dtype=np.int64)
    except Exception:
        return empty_pts, empty_stamps
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] == 0 or pts.shape[0] != stamps.shape[0]:
        return empty_pts, empty_stamps
    return pts, stamps


def load_recent_measured_points(
    run_dir: str | Path,
    *,
    window_s: float = 0.60,
) -> tuple[np.ndarray, int | None]:
    """读取 `planner_measured_map.npz` 中最新 `window_s` 秒内的实测点云。"""
    pts, stamps = load_measured_map_points_and_stamps(run_dir)
    if pts.shape[0] == 0 or stamps.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), None
    max_stamp = int(np.max(stamps))
    cutoff = max_stamp - int(round(max(0.1, float(window_s)) * 1e9))
    keep = stamps >= cutoff
    return pts[keep], max_stamp


def sanitize_static_grid_with_live_points(
    grid: StaticFloorGrid | None,
    points_xyz: np.ndarray,
    stamps_ns: np.ndarray,
    *,
    robot_xyz: Sequence[float],
    recent_window_s: float = 1.8,
    max_scrub_radius_m: float = 6.0,
    near_blind_radius_m: float = 1.65,
) -> StaticFloorGrid | None:
    """仅用最新纯地面射线清除动态鬼影占据并补全近场盲区，不动原始 `operator_map`。"""
    if (
        grid is None
        or points_xyz.ndim != 2
        or points_xyz.shape[1] < 3
        or points_xyz.shape[0] == 0
        or points_xyz.shape[0] != stamps_ns.shape[0]
        or not math.isfinite(float(grid.resolution_m))
        or float(grid.resolution_m) <= 0.0
    ):
        return grid
    max_stamp = int(np.max(stamps_ns))
    eff_window_s = min(max(0.2, float(recent_window_s)), 0.8)
    cutoff = max_stamp - int(round(eff_window_s * 1e9))
    rec_mask = (stamps_ns >= cutoff) & np.isfinite(points_xyz[:, :3]).all(axis=1)
    rec = points_xyz[rec_mask, :3]
    if rec.shape[0] == 0:
        return grid

    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    floor_z: float | None = None
    if grid.floor_z_m is not None and math.isfinite(float(grid.floor_z_m)):
        floor_z = float(grid.floor_z_m)
    else:
        d_xy = np.hypot(rec[:, 0] - rx, rec[:, 1] - ry)
        z_cand = rec[
            (d_xy >= 0.5) & (d_xy <= 4.5) & (rec[:, 2] >= rz - 0.60) & (rec[:, 2] <= rz - 0.18),
            2,
        ]
        if z_cand.size >= 20:
            floor_z = float(np.median(z_cand))
    if floor_z is None:
        return grid

    res = float(grid.resolution_m)
    h_rec = rec[:, 2] - floor_z
    obs_rec = rec[(h_rec >= 0.15) & (h_rec <= 1.80)]
    obs_guard: set[tuple[int, int]] = set()
    if obs_rec.shape[0] > 0:
        oix = np.floor(obs_rec[:, 0] / res).astype(np.int64)
        oiy = np.floor(obs_rec[:, 1] / res).astype(np.int64)
        for cx, cy in set(zip(oix.tolist(), oiy.tolist())):
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    obs_guard.add((cx + ox, cy + oy))

    # 仅追踪纯地面回波（-0.15 <= h < 0.15），防止高空树冠射线误擦除低矮静态物体。
    floor_pts = rec[(h_rec >= -0.15) & (h_rec < 0.15)]
    cleared_by_ray: set[tuple[int, int]] = set()
    if floor_pts.shape[0] > 0:
        f_cells = np.floor(floor_pts[:, :2] / res).astype(np.int64)
        _, uniq_idx = np.unique(f_cells, axis=0, return_index=True)
        half_res = 0.5 * res
        max_scrub = float(max_scrub_radius_m)
        for pt in floor_pts[uniq_idx]:
            dx = float(pt[0]) - rx
            dy = float(pt[1]) - ry
            dist = math.hypot(dx, dy)
            if dist < 0.35 or dist > 8.0:
                continue
            usable = min(dist, max_scrub)
            steps = int(usable / half_res)
            inv_dist = 1.0 / dist
            for s in range(1, steps + 1):
                d = s * half_res
                cx = int(math.floor((rx + dx * d * inv_dist) / res))
                cy = int(math.floor((ry + dy * d * inv_dist) / res))
                cell = (cx, cy)
                if cell not in obs_guard:
                    cleared_by_ray.add(cell)

    grid_map: dict[tuple[int, int], int] = {
        (int(x), int(y)): int(c)
        for x, y, c in zip(grid.ix.tolist(), grid.iy.tolist(), grid.code.tolist())
    }
    # 保护连通格数 >= 12 的静态墙体簇，仅允许擦除孤立小簇的动态鬼影残影。
    occ_cells = {cell for cell, val in grid_map.items() if val == 1}
    protected_wall_cells: set[tuple[int, int]] = set()
    visited_occ: set[tuple[int, int]] = set()
    for start in occ_cells:
        if start in visited_occ:
            continue
        stack = [start]
        visited_occ.add(start)
        comp: list[tuple[int, int]] = []
        while stack:
            cx, cy = stack.pop()
            comp.append((cx, cy))
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    if ox == 0 and oy == 0:
                        continue
                    nb = (cx + ox, cy + oy)
                    if nb in occ_cells and nb not in visited_occ:
                        visited_occ.add(nb)
                        stack.append(nb)
        if len(comp) >= 12:
            protected_wall_cells.update(comp)
    max_scrub = float(max_scrub_radius_m)
    near_blind = float(near_blind_radius_m)
    for cell in cleared_by_ray:
        cur = grid_map.get(cell, -1)
        d_rob = math.hypot((cell[0] + 0.5) * res - rx, (cell[1] + 0.5) * res - ry)
        if cur == 1 and d_rob <= max_scrub and cell not in protected_wall_cells:
            grid_map[cell] = 0
        elif cur == -1 and d_rob <= near_blind:
            grid_map[cell] = 0

    # 仅在当前自车足迹内（r <= 0.36m）且无近期障碍保护时补齐未观测地面。
    gx_lo = int(math.floor((rx - 0.40) / res))
    gx_hi = int(math.floor((rx + 0.40) / res))
    gy_lo = int(math.floor((ry - 0.40) / res))
    gy_hi = int(math.floor((ry + 0.40) / res))
    for gx in range(gx_lo, gx_hi + 1):
        for gy in range(gy_lo, gy_hi + 1):
            cell = (gx, gy)
            if cell in obs_guard:
                continue
            if math.hypot((gx + 0.5) * res - rx, (gy + 0.5) * res - ry) <= 0.36:
                if grid_map.get(cell, -1) == -1:
                    grid_map[cell] = 0

    if not grid_map:
        return grid
    items = list(grid_map.items())
    new_ix = np.fromiter((k[0] for k, _ in items), dtype=np.int32, count=len(items))
    new_iy = np.fromiter((k[1] for k, _ in items), dtype=np.int32, count=len(items))
    new_code = np.fromiter((v for _, v in items), dtype=np.int32, count=len(items))
    return StaticFloorGrid(
        ix=new_ix,
        iy=new_iy,
        code=new_code,
        resolution_m=res,
        level_z_m=float(grid.level_z_m),
        source=f"{grid.source}+live_scrubbed",
        mtime_wall_s=grid.mtime_wall_s,
        floor_z_m=floor_z,
    )


def _world_to_body_xy(dx: np.ndarray | float, dy: np.ndarray | float, yaw_rad: float):
    """将世界系相对偏移 `(dx, dy)` 旋转为车头朝上机体系 `(fwd, left)`。"""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    fwd = c * dx + s * dy
    left = -s * dx + c * dy
    return fwd, left


class LiveDynamicClusterTracker:
    """轻量 360° 瞬时动态簇跟踪器（在实时 ROS 影子轨尚未接通时作在线兜底）。

    筛选落在已知静态空地（`code == 0`）且高于地面的最新点云，按 0.5 m 网格聚类，
    并用最近邻做跨帧关联以估计速度矢量与历史尾迹。
    """

    def __init__(
        self,
        *,
        cell_m: float = 0.50,
        min_points: int = 4,
        assoc_dist_m: float = 0.90,
        max_history: int = 6,
        max_age_s: float = 2.50,
    ) -> None:
        self.cell_m = float(cell_m)
        self.min_points = int(min_points)
        self.assoc_dist_m = float(assoc_dist_m)
        self.max_history = max(2, int(max_history))
        self.max_age_s = float(max_age_s)
        self._next_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}

    def update(
        self,
        recent_points: np.ndarray,
        grid: StaticFloorGrid | None,
        *,
        robot_xyz: Sequence[float],
        stamp_s: float,
    ) -> list[EgoDynamicOverlay]:
        """消费最新局部点云与静态空地栅格，返回当前活跃动态目标覆盖层。"""
        now_s = float(stamp_s)
        for tid in [k for k, v in self._tracks.items() if (now_s - v["last_s"]) > self.max_age_s]:
            self._tracks.pop(tid, None)

        clusters: list[tuple[np.ndarray, float, bool]] = []
        if grid is not None and recent_points.shape[0] > 0:
            free_mask = grid.code == 0
            if np.any(free_mask):
                free_keys = set(
                    zip(grid.ix[free_mask].tolist(), grid.iy[free_mask].tolist())
                )
                occ_mask = grid.code == 1
                occ_keys = set(
                    zip(grid.ix[occ_mask].tolist(), grid.iy[occ_mask].tolist())
                ) if np.any(occ_mask) else set()
                rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
                if grid.floor_z_m is not None and math.isfinite(float(grid.floor_z_m)):
                    z_lo = float(grid.floor_z_m) + 0.20
                    z_hi = float(grid.floor_z_m) + 1.90
                else:
                    z_lo = rz + 0.20
                    z_hi = rz + 1.65
                dx = recent_points[:, 0] - rx
                dy = recent_points[:, 1] - ry
                dist = np.hypot(dx, dy)
                keep = (
                    np.isfinite(recent_points).all(axis=1)
                    & (dist >= 0.35)
                    & (dist <= 5.5)
                    & (recent_points[:, 2] >= z_lo)
                    & (recent_points[:, 2] <= z_hi)
                )
                pts = recent_points[keep]
                if pts.shape[0] >= self.min_points:
                    bins: dict[tuple[int, int], list[np.ndarray]] = {}
                    for pt in pts:
                        key = (
                            int(math.floor(float(pt[0]) / self.cell_m)),
                            int(math.floor(float(pt[1]) / self.cell_m)),
                        )
                        bins.setdefault(key, []).append(pt)
                    # 按 8 邻域合并相邻网格单元，避免行人恰好站在 0.5m 边界上被拆散漏检。
                    visited: set[tuple[int, int]] = set()
                    for start_key in bins:
                        if start_key in visited:
                            continue
                        stack = [start_key]
                        visited.add(start_key)
                        group: list[np.ndarray] = []
                        comp_bins: list[tuple[int, int]] = []
                        while stack:
                            cx_i, cy_i = stack.pop()
                            comp_bins.append((cx_i, cy_i))
                            group.extend(bins[(cx_i, cy_i)])
                            for ox in (-1, 0, 1):
                                for oy in (-1, 0, 1):
                                    nk = (cx_i + ox, cy_i + oy)
                                    if nk in bins and nk not in visited:
                                        visited.add(nk)
                                        stack.append(nk)
                        if len(group) < self.min_points:
                            continue
                        arr = np.asarray(group, dtype=np.float64)
                        gix = np.floor(arr[:, 0] / grid.resolution_m).astype(np.int32)
                        giy = np.floor(arr[:, 1] / grid.resolution_m).astype(np.int32)
                        cell_pairs = [(int(x), int(y)) for x, y in zip(gix.tolist(), giy.tolist())]
                        free_hit_count = sum(1 for cp in cell_pairs if cp in free_keys)
                        accepted = free_hit_count >= self.min_points
                        if not accepted and len(comp_bins) <= 5 and occ_keys:
                            # 兼容已被 operator_map 标为 code==1 的孤立行人小岛，拒绝 >28 格墙体与停放车辆。
                            span_x = float(np.ptp(arr[:, 0]))
                            span_y = float(np.ptp(arr[:, 1]))
                            if max(span_x, span_y) <= 1.15:
                                seeds = {cp for cp in cell_pairs if cp in occ_keys}
                                if seeds:
                                    seen_occ: set[tuple[int, int]] = set(seeds)
                                    free_border: set[tuple[int, int]] = set()
                                    queue = list(seeds)
                                    too_large = len(seen_occ) > 28
                                    while queue and not too_large:
                                        ox0, oy0 = queue.pop()
                                        for ox in (-1, 0, 1):
                                            for oy in (-1, 0, 1):
                                                if ox == 0 and oy == 0:
                                                    continue
                                                nk = (ox0 + ox, oy0 + oy)
                                                if nk in free_keys:
                                                    free_border.add(nk)
                                                elif nk in occ_keys and nk not in seen_occ:
                                                    seen_occ.add(nk)
                                                    if len(seen_occ) > 28:
                                                        too_large = True
                                                        break
                                                    queue.append(nk)
                                            if too_large:
                                                break
                                    if not too_large and len(free_border) >= 4:
                                        accepted = True
                        if not accepted:
                            continue
                        center = np.mean(arr, axis=0)
                        rad = float(
                            np.clip(
                                np.max(np.hypot(arr[:, 0] - center[0], arr[:, 1] - center[1])),
                                0.25,
                                0.65,
                            )
                        )
                        clusters.append((center, rad, free_hit_count >= self.min_points))

        # 贪心最近邻匹配已有轨迹
        used_tids: set[int] = set()
        for center, rad, from_free in clusters:
            best_tid = None
            best_dist = self.assoc_dist_m
            for tid, tr in self._tracks.items():
                if tid in used_tids:
                    continue
                d = float(np.linalg.norm(center[:2] - tr["center"][:2]))
                if d <= best_dist:
                    best_dist = d
                    best_tid = tid
            if best_tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {
                    "center": center.copy(),
                    "origin_center": center.copy(),
                    "ever_moved": bool(from_free),
                    "vel": np.zeros(3, dtype=np.float64),
                    "radius_m": rad,
                    "last_s": now_s,
                    "history": [tuple(float(v) for v in center)],
                    "hits": 1,
                }
                used_tids.add(tid)
            else:
                tr = self._tracks[best_tid]
                dt = now_s - float(tr["last_s"])
                if dt >= 0.05:
                    raw_vel = (center - tr["center"]) / dt
                    speed = float(np.linalg.norm(raw_vel[:2]))
                    if speed <= 3.5:
                        tr["vel"] = 0.55 * raw_vel + 0.45 * tr["vel"]
                if from_free:
                    tr["ever_moved"] = True
                elif not tr.get("ever_moved", False):
                    disp_origin = float(np.linalg.norm(center[:2] - tr["origin_center"][:2]))
                    cur_speed = float(np.linalg.norm(tr["vel"][:2]))
                    if disp_origin >= 0.22 and cur_speed >= 0.10:
                        tr["ever_moved"] = True
                tr["center"] = center.copy()
                tr["radius_m"] = rad
                tr["last_s"] = now_s
                tr["hits"] += 1
                hist = list(tr["history"])
                hist.append(tuple(float(v) for v in center))
                tr["history"] = hist[-self.max_history :]
                used_tids.add(best_tid)

        overlays: list[EgoDynamicOverlay] = []
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            if (now_s - tr["last_s"]) > 0.80 or not tr.get("ever_moved", True):
                continue
            overlays.append(
                EgoDynamicOverlay(
                    track_id=f"T{tid}",
                    xyz_m=(float(tr["center"][0]), float(tr["center"][1]), float(tr["center"][2])),
                    vel_xyz_mps=(float(tr["vel"][0]), float(tr["vel"][1]), float(tr["vel"][2])),
                    radius_m=float(tr["radius_m"]),
                    label="dynamic_cluster",
                    history_xyz=tuple(tr["history"]),
                )
            )
        return overlays


def _project_grid_to_body_window(
    grid: StaticFloorGrid | None,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    max_xy_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """单次扫描静态栅格并将窗口内（code 为 0 或 1）的栅格单元转换到机体系。"""
    empty_f = np.zeros(0, dtype=np.float64)
    empty_i = np.zeros(0, dtype=np.int32)
    if grid is None or grid.ix.size == 0:
        return empty_f, empty_f, empty_f, empty_i
    valid_code = (grid.code == 0) | (grid.code == 1)
    if not np.any(valid_code):
        return empty_f, empty_f, empty_f, empty_i
    res = float(grid.resolution_m)
    wx = (grid.ix[valid_code].astype(np.float64) + 0.5) * res
    wy = (grid.iy[valid_code].astype(np.float64) + 0.5) * res
    dx = wx - float(robot_xyz[0])
    dy = wy - float(robot_xyz[1])
    near = (np.abs(dx) <= max_xy_m) & (np.abs(dy) <= max_xy_m)
    if not np.any(near):
        return empty_f, empty_f, empty_f, empty_i
    dx_n = dx[near]
    dy_n = dy[near]
    dist = np.hypot(dx_n, dy_n)
    fwd, left = _world_to_body_xy(dx_n, dy_n, yaw_rad)
    codes = grid.code[valid_code][near]
    return fwd, left, dist, codes


def _sector4_from_body(
    occ_fwd: np.ndarray,
    occ_left: np.ndarray,
    occ_dist: np.ndarray,
    occ_bearing: np.ndarray,
) -> tuple[dict[str, float | None], float | None]:
    """由已过滤的障碍机体系极坐标计算四向扇区净空与全局最小净空。"""
    sectors: dict[str, float | None] = {
        "front": None,
        "left": None,
        "right": None,
        "back": None,
    }
    if occ_dist.size == 0:
        return sectors, None
    _ = occ_fwd, occ_left
    masks = {
        "front": np.abs(occ_bearing) <= 45.0,
        "left": (occ_bearing > 45.0) & (occ_bearing <= 135.0),
        "right": (occ_bearing >= -135.0) & (occ_bearing < -45.0),
        "back": np.abs(occ_bearing) > 135.0,
    }
    for name, mask in masks.items():
        if np.any(mask):
            sectors[name] = round(float(np.min(occ_dist[mask])), 2)
    min_overall = round(float(np.min(occ_dist)), 2)
    return sectors, min_overall


def _sector8_from_body(
    occ_dist: np.ndarray,
    occ_bearing: np.ndarray,
) -> tuple[dict[str, float | None], float | None]:
    """由已过滤的障碍机体系极坐标计算 8 方向（45° 扇区）净空与全局最小净空。"""
    sectors: dict[str, float | None] = {name: None for name in DIRECTION_ANGLES_DEG}
    if occ_dist.size == 0:
        return sectors, None
    for name, center_deg in DIRECTION_ANGLES_DEG.items():
        diff = np.abs((occ_bearing - center_deg + 180.0) % 360.0 - 180.0)
        mask = diff <= 22.5
        if np.any(mask):
            sectors[name] = round(float(np.min(occ_dist[mask])), 2)
    min_overall = round(float(np.min(occ_dist)), 2)
    return sectors, min_overall


# 覆盖驻停、倒车三档（0.15/0.22/0.30）与前向/斜向各档步速包络
_CANDIDATE_EGO_SPEEDS: tuple[float, ...] = (0.0, 0.15, 0.22, 0.30, 0.35, 0.50, 0.62, 0.75, 0.90)
_MAX_DENSE_SUBGRID_PAD: int = 200


def _compute_overlay_corridor_ttc(
    ov_body: Sequence[tuple[float, float, float, float, float]],
    ux: float,
    uy: float,
    *,
    robot_radius_m: float,
    wall_guard_m: float = 0.15,
) -> float | None:
    """在动作坐标系 2.5s 时域内跨多档自车速度包络求解 2D 圆-圆二次型最小动态碰撞时间（TTC）。"""
    if not ov_body:
        return None
    horizon_s = 2.5
    min_ttc: float | None = None
    for ox_b, oy_b, vx_b, vy_b, ov_rad in ov_body:
        along = ox_b * ux + oy_b * uy
        cross = -ox_b * uy + oy_b * ux
        v_along = vx_b * ux + vy_b * uy
        v_cross = -vx_b * uy + vy_b * ux
        rad_sum = float(robot_radius_m) + float(ov_rad) + float(wall_guard_m)
        c = along * along + cross * cross - rad_sum * rad_sum
        if c <= 0.0:
            return 0.0

        # 枚举全包络候选自车速度，避免单一高速假定漏检低速/驻停工况下的迎面或横穿碰撞
        for v_ego in _CANDIDATE_EGO_SPEEDS:
            v_rel_x = v_along - v_ego
            v_rel_y = v_cross
            a = v_rel_x * v_rel_x + v_rel_y * v_rel_y
            if a <= 1e-9:
                continue
            b = 2.0 * (along * v_rel_x + cross * v_rel_y)
            disc = b * b - 4.0 * a * c
            if disc < 0.0:
                continue
            sqrt_d = math.sqrt(disc)
            t_enter = (-b - sqrt_d) / (2.0 * a)
            t_exit = (-b + sqrt_d) / (2.0 * a)
            if t_exit >= 0.0 and t_enter <= horizon_s:
                ttc = max(0.0, t_enter)
                if min_ttc is None or ttc < min_ttc:
                    min_ttc = ttc
    return min_ttc


def _build_local_dense_subgrid(
    grid: StaticFloorGrid,
    rx: float,
    ry: float,
    *,
    radius_m: float,
    corridor_half_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """在机器人局部窗口构造稠密 `int8` 源栅格切片（-1=未知，0=空地，1=障碍，障碍优先覆盖）。"""
    res = float(grid.resolution_m)
    pad_needed = int(math.ceil((float(radius_m) + corridor_half_w + res) / res)) + 1
    pad = min(pad_needed, _MAX_DENSE_SUBGRID_PAD)
    ix0 = int(math.floor(rx / res))
    iy0 = int(math.floor(ry / res))
    side = 2 * pad + 1
    dense = np.full((side, side), -1, dtype=np.int8)

    # 仅填充内层单元以保留外圈 1 格未知边界，防止高分辨率截断时越界误判空地
    lo_x = ix0 - pad + 1
    hi_x = ix0 + pad - 1
    lo_y = iy0 - pad + 1
    hi_y = iy0 + pad - 1
    gix = grid.ix
    giy = grid.iy
    in_box = (gix >= lo_x) & (gix <= hi_x) & (giy >= lo_y) & (giy <= hi_y)
    if np.any(in_box):
        sx = (gix[in_box] - (ix0 - pad)).astype(np.intp)
        sy = (giy[in_box] - (iy0 - pad)).astype(np.intp)
        sc = grid.code[in_box]
        free_sel = sc == 0
        if np.any(free_sel):
            dense[sy[free_sel], sx[free_sel]] = 0
        occ_sel = sc == 1
        if np.any(occ_sel):
            dense[sy[occ_sel], sx[occ_sel]] = 1

    xs_1d = (np.arange(ix0 - pad, ix0 + pad + 1, dtype=np.float64) + 0.5) * res - rx
    ys_1d = (np.arange(iy0 - pad, iy0 + pad + 1, dtype=np.float64) + 0.5) * res - ry
    dx_grid, dy_grid = np.meshgrid(xs_1d, ys_1d)
    return dx_grid.ravel(), dy_grid.ravel(), dense.ravel(), res


def _clip_cells_to_corridor_strip(
    dx: np.ndarray,
    dy: np.ndarray,
    res_m: float,
    ux: float,
    uy: float,
    strip_half_w: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将轴对齐世界方格单元精确裁剪至走廊侧向条带 `|c| <= strip_half_w`，返回 `(has_strip, a_min, a_max)`。"""
    n = int(dx.size)
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_f = np.zeros(0, dtype=np.float64)
        return empty_b, empty_f, empty_f
    half = 0.5 * float(res_m)
    # 按逆时针顺序构造方格四个角点相对单元中心的偏移
    ox = np.array([-half, half, half, -half], dtype=np.float64)
    oy = np.array([-half, -half, half, half], dtype=np.float64)
    cx = dx[:, None] + ox[None, :]
    cy = dy[:, None] + oy[None, :]
    va = cx * ux + cy * uy
    vc = -cx * uy + cy * ux

    w = float(strip_half_w)
    if w < 0.0:
        return (
            np.zeros(n, dtype=bool),
            np.full(n, np.inf, dtype=np.float64),
            np.full(n, -np.inf, dtype=np.float64),
        )
    a_min = np.full(n, np.inf, dtype=np.float64)
    a_max = np.full(n, -np.inf, dtype=np.float64)
    has_strip = np.zeros(n, dtype=bool)

    # 先纳入落在条带闭区间内的角点，避免端点恰在边界时被严格穿越条件漏判
    for k in range(4):
        vk_a = va[:, k]
        vk_c = vc[:, k]
        inside = np.abs(vk_c) <= w
        if np.any(inside):
            has_strip |= inside
            a_min = np.where(inside, np.minimum(a_min, vk_a), a_min)
            a_max = np.where(inside, np.maximum(a_max, vk_a), a_max)

    # 再按一维 Sutherland-Hodgman 裁剪求各边与 c = ±strip_half_w 的严格穿越交点
    for k in range(4):
        k2 = (k + 1) % 4
        c1 = vc[:, k]
        c2 = vc[:, k2]
        a1 = va[:, k]
        a2 = va[:, k2]
        dc = c2 - c1
        safe_dc = np.where(dc != 0.0, dc, 1.0)
        for c_line in (w, -w):
            cross = (c1 - c_line) * (c2 - c_line) < 0.0
            if np.any(cross):
                t = (c_line - c1) / safe_dc
                a_cross = a1 + t * (a2 - a1)
                has_strip |= cross
                a_min = np.where(cross, np.minimum(a_min, a_cross), a_min)
                a_max = np.where(cross, np.maximum(a_max, a_cross), a_max)

    return has_strip, a_min, a_max


def _action_feasibility_from_body(
    grid: StaticFloorGrid | None,
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    radius_m: float = 5.0,
    self_radius_m: float = 0.22,
    robot_radius_m: float = 0.30,
    wall_guard_m: float = 0.15,
    turning_circle_safe: bool = True,
) -> dict[str, dict[str, Any]]:
    """基于局部源栅格精确条带裁剪扫掠走廊与多速度动态 TTC 一次性评估 12 个动作的几何可行性。"""
    front_env = float(robot_radius_m) + float(wall_guard_m)
    corridor_half_w = front_env
    rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
    yaw = float(yaw_rad)
    ov_body: list[tuple[float, float, float, float, float]] = []
    for ov in overlays:
        ox_b, oy_b = _world_to_body_xy(float(ov.xyz_m[0]) - rx, float(ov.xyz_m[1]) - ry, yaw)
        vx_b, vy_b = _world_to_body_xy(float(ov.vel_xyz_mps[0]), float(ov.vel_xyz_mps[1]), yaw)
        ov_body.append((ox_b, oy_b, vx_b, vy_b, max(0.0, float(ov.radius_m))))

    has_grid = (
        grid is not None
        and grid.ix.size > 0
        and math.isfinite(float(grid.resolution_m))
        and float(grid.resolution_m) > 0.0
    )
    if has_grid:
        dx, dy, vals, res_m = _build_local_dense_subgrid(
            grid,  # type: ignore[arg-type]
            rx,
            ry,
            radius_m=float(radius_m),
            corridor_half_w=corridor_half_w,
        )
        # 计算每个方格最远角点到机器人的二维距离，仅剔除完全落在自车圆盘内的单元
        d_max = np.hypot(np.abs(dx) + 0.5 * res_m, np.abs(dy) + 0.5 * res_m)
    else:
        dx = dy = d_max = np.zeros(0, dtype=np.float64)
        vals = np.zeros(0, dtype=np.int8)
        res_m = 0.0

    result: dict[str, dict[str, Any]] = {}
    for dir_name, angle_deg in DIRECTION_ANGLES_DEG.items():
        theta_b = math.radians(angle_deg)
        ux_b = math.cos(theta_b)
        uy_b = math.sin(theta_b)
        min_ttc_s = _compute_overlay_corridor_ttc(
            ov_body,
            ux_b,
            uy_b,
            robot_radius_m=float(robot_radius_m),
            wall_guard_m=float(wall_guard_m),
        )

        obs_free_depth_m = 0.0
        static_occ_dist_m: float | None = None
        if has_grid:
            theta_world = yaw + theta_b
            ux = math.cos(theta_world)
            uy = math.sin(theta_world)
            vx = -uy
            vy = ux
            # 正方形栅格在任意航向角上的 AABB 投影半宽，用于精确裁剪前的粗筛加速
            h_theta = 0.5 * res_m * (abs(ux) + abs(uy))
            a_c = dx * ux + dy * uy
            c_c = dx * vx + dy * vy
            abs_c = np.abs(c_c)
            coarse = (
                (abs_c <= corridor_half_w + h_theta + 1e-9)
                & (a_c + h_theta > 1e-9)
                & (a_c - h_theta <= float(radius_m) + 1e-9)
            )

            occ_mask = coarse & (vals == 1) & (d_max > float(self_radius_m))
            if np.any(occ_mask):
                has_o, a_min_o, a_max_o = _clip_cells_to_corridor_strip(
                    dx[occ_mask],
                    dy[occ_mask],
                    res_m,
                    ux,
                    uy,
                    corridor_half_w + 1e-9,
                )
                hit_o = has_o & (a_max_o > 1e-9) & (a_min_o <= float(radius_m))
                if np.any(hit_o):
                    static_occ_dist_m = float(np.min(np.maximum(0.0, a_min_o[hit_o])))

            if np.any(coarse):
                vals_c = vals[coarse]
                has_c, a_min_c, a_max_c = _clip_cells_to_corridor_strip(
                    dx[coarse],
                    dy[coarse],
                    res_m,
                    ux,
                    uy,
                    corridor_half_w - 1e-9,
                )
                in_corr = has_c & (a_max_c > 1e-9) & (a_min_c <= float(radius_m))
                in_free = (vals_c == 0) & in_corr
                if np.any(in_free):
                    non_free = (vals_c != 0) & in_corr
                    if np.any(non_free):
                        obs_free_depth_m = float(np.min(np.maximum(0.0, a_min_c[non_free])))
                    else:
                        obs_free_depth_m = float(radius_m)

        # 扣除机器人前向安全包络，确保到达步长终点时车体前缘不探入未知区或墙体缓冲带
        free_step_cap = max(0.0, obs_free_depth_m - front_env)
        if static_occ_dist_m is not None:
            static_cap = max(0.0, static_occ_dist_m - front_env)
            raw_step = min(free_step_cap, static_cap)
        else:
            raw_step = free_step_cap
        if min_ttc_s is not None and min_ttc_s < 1.5:
            raw_step = 0.0 if min_ttc_s < 0.8 else min(raw_step, 0.4)

        blocked_by: str | None
        wall_block_dist = front_env + 0.15
        if static_occ_dist_m is not None and static_occ_dist_m <= wall_block_dist + 1e-6:
            status = "occupied"
            blocked_by = "wall"
            safe_step_m = 0.0
        elif grid is None or obs_free_depth_m < 0.20 or round(free_step_cap, 2) <= 0.15:
            status = "unknown"
            blocked_by = "unknown"
            safe_step_m = 0.0
        elif min_ttc_s is not None and min_ttc_s < 0.8:
            status = "occupied"
            blocked_by = "dynamic"
            safe_step_m = 0.0
        elif round(raw_step, 2) <= 0.15:
            status = "occupied"
            blocked_by = "wall"
            safe_step_m = 0.0
        else:
            status = "observed_free"
            blocked_by = None
            safe_step_m = round(raw_step, 2)

        result[dir_name] = {
            "status": status,
            "safe_step_m": safe_step_m,
            "obs_free_depth_m": round(obs_free_depth_m, 2),
            "static_occ_dist_m": round(static_occ_dist_m, 2) if static_occ_dist_m is not None else None,
            "min_ttc_s": round(min_ttc_s, 2) if min_ttc_s is not None else None,
            "blocked_by": blocked_by,
        }

    fwd_entry = result["FWD"]
    result["CONT"] = {
        "status": fwd_entry["status"],
        "ok": fwd_entry["status"] == "observed_free",
        "safe_step_m": fwd_entry["safe_step_m"],
        "min_ttc_s": fwd_entry["min_ttc_s"],
        "blocked_by": fwd_entry["blocked_by"],
    }
    result["HOLD"] = {"status": "observed_free", "ok": True}
    result["TURN_LEFT"] = {
        "status": "observed_free" if turning_circle_safe else "occupied",
        "ok": bool(turning_circle_safe),
        "yaw_deg": 45.0,
    }
    result["TURN_RIGHT"] = {
        "status": "observed_free" if turning_circle_safe else "occupied",
        "ok": bool(turning_circle_safe),
        "yaw_deg": -45.0,
    }
    return result


def _analyze_grid_geometry_single_pass(
    grid: StaticFloorGrid | None,
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    radius_m: float = 5.0,
    self_radius_m: float = 0.22,
    robot_radius_m: float = 0.30,
    wall_guard_m: float = 0.15,
    turning_circle_safe: bool = True,
) -> tuple[
    dict[str, float | None],
    float | None,
    dict[str, float | None],
    dict[str, dict[str, Any]],
]:
    """共享单次栅格扫描入口：同时产出 4 扇区、8 扇区净空与 12 动作可行性表。"""
    corridor_half_w = float(robot_radius_m) + float(wall_guard_m)
    res_pad = float(grid.resolution_m) if grid is not None else 0.0
    max_xy_m = float(radius_m) + corridor_half_w + res_pad
    fwd, left, dist, codes = _project_grid_to_body_window(
        grid, robot_xyz, yaw_rad, max_xy_m=max_xy_m
    )
    occ_keep = (codes == 1) & (dist >= float(self_radius_m)) & (dist <= float(radius_m))
    occ_fwd = fwd[occ_keep]
    occ_left = left[occ_keep]
    occ_dist = dist[occ_keep]
    occ_bearing = (
        np.degrees(np.arctan2(occ_left, occ_fwd))
        if occ_dist.size > 0
        else np.zeros(0, dtype=np.float64)
    )
    sector4, min_clear = _sector4_from_body(occ_fwd, occ_left, occ_dist, occ_bearing)
    sector8, _ = _sector8_from_body(occ_dist, occ_bearing)
    feasibility = _action_feasibility_from_body(
        grid,
        overlays,
        robot_xyz,
        yaw_rad,
        radius_m=radius_m,
        self_radius_m=self_radius_m,
        robot_radius_m=robot_radius_m,
        wall_guard_m=wall_guard_m,
        turning_circle_safe=turning_circle_safe,
    )
    return sector4, min_clear, sector8, feasibility


def compute_action_feasibility(
    grid: StaticFloorGrid | None,
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    radius_m: float = 5.0,
    self_radius_m: float = 0.22,
    robot_radius_m: float = 0.30,
    wall_guard_m: float = 0.15,
    turning_circle_safe: bool = True,
) -> dict[str, dict[str, Any]]:
    """计算 12 个快选动作在精确源栅格膨胀走廊与多速度动态 TTC 下的可行性与安全步长上限。"""
    return _action_feasibility_from_body(
        grid,
        overlays,
        robot_xyz,
        yaw_rad,
        radius_m=radius_m,
        self_radius_m=self_radius_m,
        robot_radius_m=robot_radius_m,
        wall_guard_m=wall_guard_m,
        turning_circle_safe=turning_circle_safe,
    )


def compute_sector_clearances(
    grid: StaticFloorGrid | None,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    radius_m: float = 5.0,
    self_radius_m: float = 0.22,
) -> tuple[dict[str, float | None], float | None]:
    """根据静态占据栅格计算前/左/右/后四扇区最近静态墙距与全局最小净空。"""
    res_pad = float(grid.resolution_m) if grid is not None else 0.0
    fwd, left, dist, codes = _project_grid_to_body_window(
        grid, robot_xyz, yaw_rad, max_xy_m=float(radius_m) + res_pad
    )
    occ_keep = (codes == 1) & (dist >= float(self_radius_m)) & (dist <= float(radius_m))
    occ_dist = dist[occ_keep]
    if occ_dist.size == 0:
        return {"front": None, "left": None, "right": None, "back": None}, None
    occ_fwd = fwd[occ_keep]
    occ_left = left[occ_keep]
    occ_bearing = np.degrees(np.arctan2(occ_left, occ_fwd))
    return _sector4_from_body(occ_fwd, occ_left, occ_dist, occ_bearing)


def compute_sector8_clearances(
    grid: StaticFloorGrid | None,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    radius_m: float = 5.0,
    self_radius_m: float = 0.22,
) -> tuple[dict[str, float | None], float | None]:
    """根据静态占据栅格计算 8 方向（45° 扇区）最近静态墙距与全局最小净空。"""
    res_pad = float(grid.resolution_m) if grid is not None else 0.0
    fwd, left, dist, codes = _project_grid_to_body_window(
        grid, robot_xyz, yaw_rad, max_xy_m=float(radius_m) + res_pad
    )
    occ_keep = (codes == 1) & (dist >= float(self_radius_m)) & (dist <= float(radius_m))
    occ_dist = dist[occ_keep]
    if occ_dist.size == 0:
        return {name: None for name in DIRECTION_ANGLES_DEG}, None
    occ_bearing = np.degrees(np.arctan2(left[occ_keep], fwd[occ_keep]))
    return _sector8_from_body(occ_dist, occ_bearing)


_SECTOR8_RING_ORDER: tuple[str, ...] = (
    "FWD",
    "DIAG_LEFT",
    "LEFT",
    "BACK_LEFT",
    "BACK",
    "BACK_RIGHT",
    "RIGHT",
    "DIAG_RIGHT",
)


def _adjacent_directions(dir_act: str) -> list[str]:
    """按 ±45°、±90° 顺序返回相邻逃逸方向候选。"""
    if dir_act not in _SECTOR8_RING_ORDER:
        return []
    idx = _SECTOR8_RING_ORDER.index(dir_act)
    n = len(_SECTOR8_RING_ORDER)
    return [
        _SECTOR8_RING_ORDER[(idx + 1) % n],
        _SECTOR8_RING_ORDER[(idx - 1) % n],
        _SECTOR8_RING_ORDER[(idx + 2) % n],
        _SECTOR8_RING_ORDER[(idx - 2) % n],
    ]


def clamp_direction_action_to_safe_goal(
    act: str,
    pace: str,
    sector8_clearance_m: Mapping[str, float | None],
    robot_xyz: Sequence[float],
    robot_yaw_rad: float,
    *,
    wall_guard_m: float = 0.45,
    fallback_min_clear_m: float = 0.80,
    action_feasibility: Mapping[str, Mapping[str, Any]] | None = None,
    turning_circle_safe: bool = True,
) -> dict[str, Any]:
    """将 S1 离散方向与节奏档位经可行性或 8 扇区净空几何钳位后翻译为安全局部目标或有界机动。"""
    raw_act = str(act or "CONT").strip().upper()
    dir_act = LEGACY_PLAYBOOK_TO_DIRECTION.get(raw_act, raw_act)
    pace_norm = str(pace or "normal").strip().lower()
    if pace_norm not in PACE_PROFILES:
        pace_norm = "normal"
    profile = PACE_PROFILES[pace_norm]

    if dir_act == "CONT":
        return {"mode": "continue", "direction": "CONT", "pace": pace_norm}
    if dir_act == "HOLD":
        return {"mode": "hold", "direction": "HOLD", "pace": pace_norm, "duration_s": 0.8}
    if dir_act in ("TURN_LEFT", "TURN_RIGHT"):
        turn_ok = bool(turning_circle_safe)
        if action_feasibility is not None and dir_act in action_feasibility:
            turn_ok = turn_ok and bool(action_feasibility[dir_act].get("ok", True))
        if not turn_ok:
            return {
                "mode": "hold",
                "direction": "HOLD",
                "pace": pace_norm,
                "duration_s": 0.8,
                "reason": "turning_circle_unsafe",
            }
        yaw_deg = 45.0 if dir_act == "TURN_LEFT" else -45.0
        return {"mode": "turn", "direction": dir_act, "yaw_deg": yaw_deg, "pace": pace_norm}
    if dir_act not in DIRECTION_ANGLES_DEG:
        return {"mode": "hold", "direction": "HOLD", "pace": pace_norm, "duration_s": 0.8, "reason": f"unknown_dir:{raw_act}"}

    def _clear_val(name: str) -> float | None:
        v = sector8_clearance_m.get(name)
        if v is None or isinstance(v, bool):
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None

    eff_dir = dir_act
    redirected_from: str | None = None
    clear_m: float | None = None
    legacy_sector_only = action_feasibility is None

    if action_feasibility is not None:
        entry = action_feasibility.get(dir_act) or {}
        status = str(entry.get("status", "unknown"))
        raw_safe = entry.get("safe_step_m", 0.0)
        safe_step = float(raw_safe) if raw_safe is not None and not isinstance(raw_safe, bool) else 0.0
        if not math.isfinite(safe_step):
            safe_step = 0.0

        if status != "observed_free" or safe_step <= 0.15:
            best_cand: str | None = None
            best_step = -1.0
            for cand in _adjacent_directions(dir_act):
                c_entry = action_feasibility.get(cand) or {}
                c_status = str(c_entry.get("status", "unknown"))
                c_raw = c_entry.get("safe_step_m", 0.0)
                c_step = float(c_raw) if c_raw is not None and not isinstance(c_raw, bool) else 0.0
                if c_status == "observed_free" and math.isfinite(c_step) and c_step >= 0.45 and c_step > best_step:
                    best_step = c_step
                    best_cand = cand
            if best_cand is None:
                return {
                    "mode": "hold",
                    "direction": "HOLD",
                    "pace": pace_norm,
                    "duration_s": 0.8,
                    "redirected_from": dir_act,
                    "reason": "all_adjacent_blocked_or_unknown",
                }
            redirected_from = dir_act
            eff_dir = best_cand
            entry = action_feasibility[eff_dir]
            safe_step = best_step

        clamped_step = max(0.0, min(profile["step_m"], safe_step))
        occ_raw = entry.get("static_occ_dist_m")
        if occ_raw is not None and not isinstance(occ_raw, bool) and math.isfinite(float(occ_raw)):
            clear_m = float(occ_raw)
        else:
            clear_m = _clear_val(eff_dir)
    else:
        # 旧版仅传入 sector8_clearance_m 时，绝不将 None/未知视作安全净空
        clear_m = _clear_val(eff_dir)
        if clear_m is None or clear_m < wall_guard_m:
            best_cand = None
            best_clear = -1.0
            saw_unknown = clear_m is None
            for cand in _adjacent_directions(dir_act):
                cand_clear = _clear_val(cand)
                if cand_clear is None:
                    saw_unknown = True
                    continue
                if cand_clear >= fallback_min_clear_m and cand_clear > best_clear:
                    best_clear = cand_clear
                    best_cand = cand
            if best_cand is None:
                return {
                    "mode": "hold",
                    "direction": "HOLD",
                    "pace": pace_norm,
                    "duration_s": 0.8,
                    "redirected_from": dir_act,
                    "reason": "all_adjacent_blocked_or_unknown" if saw_unknown else "all_adjacent_blocked",
                }
            redirected_from = dir_act
            eff_dir = best_cand
            clear_m = best_clear
        clamped_step = max(0.0, min(profile["step_m"], clear_m - wall_guard_m))

    if clamped_step <= 0.15:
        return {
            "mode": "hold",
            "direction": "HOLD",
            "pace": pace_norm,
            "duration_s": 0.8,
            "redirected_from": redirected_from or dir_act,
            "reason": "clamped_step_too_short",
        }

    if eff_dir == "BACK":
        back_speed_by_pace = {
            "cautious": -0.15,
            "normal": -0.22,
            "urgent": -0.30,
        }
        forward_mps = back_speed_by_pace.get(pace_norm, -0.22)
        duration_s = round(min(0.8, clamped_step / abs(forward_mps)), 3)
        actual_step_m = round(abs(forward_mps) * duration_s, 3)
        out: dict[str, Any] = {
            "mode": "maneuver",
            "direction": "BACK",
            "pace": pace_norm,
            "forward_mps": forward_mps,
            "yaw_rate_rps": 0.0,
            "duration_s": duration_s,
            "step_m": actual_step_m,
            "speed_limit_mps": min(profile["speed_mps"], abs(forward_mps)),
        }
        if legacy_sector_only:
            out["status"] = "legacy_sector_only"
        if redirected_from is not None:
            out["redirected_from"] = redirected_from
        return out

    ang_rad = float(robot_yaw_rad) + math.radians(DIRECTION_ANGLES_DEG[eff_dir])
    gx = float(robot_xyz[0]) + clamped_step * math.cos(ang_rad)
    gy = float(robot_xyz[1]) + clamped_step * math.sin(ang_rad)
    gz = float(robot_xyz[2]) if len(robot_xyz) >= 3 else 0.0
    out = {
        "mode": "local_waypoint",
        "direction": eff_dir,
        "pace": pace_norm,
        "xyz_m": [round(gx, 3), round(gy, 3), round(gz, 3)],
        "step_m": round(clamped_step, 3),
        "speed_limit_mps": profile["speed_mps"],
        "clearance_m": round(clear_m, 2) if clear_m is not None else None,
    }
    if legacy_sector_only:
        out["status"] = "legacy_sector_only"
    if redirected_from is not None:
        out["redirected_from"] = redirected_from
    return out


def summarize_tracks_body(
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    robot_radius_m: float = 0.30,
    robot_vel_xy_mps: Sequence[float] = (0.0, 0.0),
) -> list[dict[str, Any]]:
    """将动态目标汇总为紧凑机体系 JSON（含相对速度、方位角、逼近速度与 TTC）。"""
    rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
    rvx = (
        float(robot_vel_xy_mps[0])
        if len(robot_vel_xy_mps) >= 2
        and isinstance(robot_vel_xy_mps[0], (int, float))
        and math.isfinite(float(robot_vel_xy_mps[0]))
        else 0.0
    )
    rvy = (
        float(robot_vel_xy_mps[1])
        if len(robot_vel_xy_mps) >= 2
        and isinstance(robot_vel_xy_mps[1], (int, float))
        and math.isfinite(float(robot_vel_xy_mps[1]))
        else 0.0
    )
    items: list[dict[str, Any]] = []
    for ov in overlays:
        dx = float(ov.xyz_m[0]) - rx
        dy = float(ov.xyz_m[1]) - ry
        dist = math.hypot(dx, dy)
        fwd, left = _world_to_body_xy(dx, dy, yaw_rad)
        tvx = float(ov.vel_xyz_mps[0])
        tvy = float(ov.vel_xyz_mps[1])
        rel_vx = tvx - rvx
        rel_vy = tvy - rvy
        vx_b, vy_b = _world_to_body_xy(rel_vx, rel_vy, yaw_rad)
        bearing_deg = math.degrees(math.atan2(left, fwd)) if dist > 1e-6 else 0.0
        target_speed_mps = math.hypot(tvx, tvy)
        speed_mps = math.hypot(vx_b, vy_b)
        closing_mps = -(dx * rel_vx + dy * rel_vy) / dist if dist > 1e-6 else 0.0
        closing = closing_mps > 0.10
        eff_dist = max(0.0, dist - float(ov.radius_m) - float(robot_radius_m))
        ttc_s = round(eff_dist / closing_mps, 2) if closing else None
        items.append(
            {
                "track_id": ov.track_id,
                "semantic_label": ov.label,
                "lifecycle": "moving" if target_speed_mps >= 0.10 else "active",
                "center_xyz": [round(float(v), 2) for v in ov.xyz_m],
                "velocity_xyz": [round(float(v), 2) for v in ov.vel_xyz_mps],
                "dist_m": round(dist, 2),
                "bearing_deg": round(bearing_deg, 1),
                "rel_speed_mps": round(speed_mps, 2),
                "closing_mps": round(closing_mps, 2),
                "closing": closing,
                "ttc_s": ttc_s,
            }
        )
    items.sort(key=lambda row: row["dist_m"])
    return items


def _render_bev_canvas(
    grid: StaticFloorGrid | None,
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    sector_clearance_m: Mapping[str, float | None],
    robot_state: str = "IDLE_NO_GOAL",
    goal_xyz_m: Sequence[float] | None = None,
    size_px: int = 384,
    range_m: float = 5.0,
) -> Image.Image:
    """绘制单张 `size_px×size_px` 车头朝上 360° Ego-BEV 俯视图。"""
    canvas = np.full((size_px, size_px, 3), (212, 216, 222), dtype=np.uint8)
    half = size_px * 0.5
    ppm = half / float(range_m)
    rx, ry = float(robot_xyz[0]), float(robot_xyz[1])

    def _body_to_px(fwd_val: float, left_val: float) -> tuple[int, int]:
        # 图像横轴向右为 +right（-left），纵轴向上为 +fwd
        px = int(round(half - left_val * ppm))
        py = int(round(half - fwd_val * ppm))
        return px, py

    if grid is not None and grid.ix.size > 0:
        wx = (grid.ix.astype(np.float64) + 0.5) * grid.resolution_m
        wy = (grid.iy.astype(np.float64) + 0.5) * grid.resolution_m
        dx = wx - rx
        dy = wy - ry
        near = (np.abs(dx) <= range_m * 1.5) & (np.abs(dy) <= range_m * 1.5)
        if np.any(near):
            fwd, left = _world_to_body_xy(dx[near], dy[near], yaw_rad)
            codes = grid.code[near]
            cell_px = max(2, int(math.ceil(grid.resolution_m * ppm)))
            px_arr = np.round(half - left * ppm).astype(np.int32)
            py_arr = np.round(half - fwd * ppm).astype(np.int32)
            in_bounds = (
                (px_arr >= -cell_px)
                & (px_arr < size_px + cell_px)
                & (py_arr >= -cell_px)
                & (py_arr < size_px + cell_px)
            )
            px_arr, py_arr, codes = px_arr[in_bounds], py_arr[in_bounds], codes[in_bounds]
            # 先绘空地再绘障碍，保证硬墙在视觉上始终不被覆盖
            r_half = cell_px // 2
            for code_val, color in ((0, (248, 250, 252)), (1, (30, 34, 40))):
                sel = codes == code_val
                if not np.any(sel):
                    continue
                xs = px_arr[sel]
                ys = py_arr[sel]
                for oy in range(-r_half, r_half + 1):
                    yy = np.clip(ys + oy, 0, size_px - 1)
                    for ox in range(-r_half, r_half + 1):
                        xx = np.clip(xs + ox, 0, size_px - 1)
                        canvas[yy, xx] = color

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    # 同心距离环（1m / 2m / 3m / 4m）与十字坐标参考线
    for r_m in (1.0, 2.0, 3.0, 4.0):
        rad_px = r_m * ppm
        draw.ellipse(
            (half - rad_px, half - rad_px, half + rad_px, half + rad_px),
            outline=(165, 175, 188),
            width=1,
        )
        draw.text((half + 3, half - rad_px + 2), f"{int(r_m)}m", fill=(100, 110, 125))
    draw.line((half, 0, half, size_px), fill=(195, 202, 212), width=1)
    draw.line((0, half, size_px, half), fill=(195, 202, 212), width=1)

    # 航点方向箭头（若无目标则在顶部醒目标注 IDLE_NO_GOAL）
    if goal_xyz_m is not None and len(goal_xyz_m) >= 2:
        g_fwd, g_left = _world_to_body_xy(float(goal_xyz_m[0]) - rx, float(goal_xyz_m[1]) - ry, yaw_rad)
        g_dist = math.hypot(g_fwd, g_left)
        clamp_scale = min(1.0, (range_m - 0.35) / max(g_dist, 1e-6))
        gx, gy = _body_to_px(g_fwd * clamp_scale, g_left * clamp_scale)
        draw.line((half, half, gx, gy), fill=(37, 99, 235), width=2)
        draw.ellipse((gx - 5, gy - 5, gx + 5, gy + 5), fill=(37, 99, 235), outline=(255, 255, 255))
        draw.text((gx + 6, gy - 6), f"GOAL {g_dist:.1f}m", fill=(29, 78, 216))

    # 绘制 360° 动态目标、历史尾迹与 1.5s 预测速度箭头
    for ov in overlays:
        for idx, hpt in enumerate(ov.history_xyz[:-1]):
            hf, hl = _world_to_body_xy(float(hpt[0]) - rx, float(hpt[1]) - ry, yaw_rad)
            hx, hy = _body_to_px(hf, hl)
            if 0 <= hx < size_px and 0 <= hy < size_px:
                dot_r = 2 if idx < len(ov.history_xyz) - 2 else 3
                draw.ellipse((hx - dot_r, hy - dot_r, hx + dot_r, hy + dot_r), fill=(248, 113, 113))
        df, dl = _world_to_body_xy(float(ov.xyz_m[0]) - rx, float(ov.xyz_m[1]) - ry, yaw_rad)
        ox, oy = _body_to_px(df, dl)
        rad_px = max(6, int(round(max(0.20, float(ov.radius_m)) * ppm)))
        dist = math.hypot(df, dl)
        if -rad_px <= ox < size_px + rad_px and -rad_px <= oy < size_px + rad_px:
            draw.ellipse(
                (ox - rad_px, oy - rad_px, ox + rad_px, oy + rad_px),
                fill=(220, 38, 38),
                outline=(255, 255, 255),
                width=2,
            )
            vf, vl = _world_to_body_xy(float(ov.vel_xyz_mps[0]), float(ov.vel_xyz_mps[1]), yaw_rad)
            if math.hypot(vf, vl) >= 0.08:
                ex, ey = _body_to_px(df + vf * 1.5, dl + vl * 1.5)
                draw.line((ox, oy, ex, ey), fill=(234, 88, 12), width=3)
                draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=(234, 88, 12))
            tx = max(4, min(size_px - 88, ox + rad_px + 3))
            ty = max(24, min(size_px - 18, oy - 7))
            draw.rectangle((tx - 2, ty - 1, tx + 78, ty + 13), fill=(255, 255, 255))
            draw.text((tx, ty), f"{ov.track_id} {dist:.1f}m", fill=(185, 28, 28))

    # 机器人中心轮廓与朝上航向箭头
    c_px = int(round(half))
    draw.polygon(
        [(c_px, c_px - 13), (c_px - 9, c_px + 9), (c_px + 9, c_px + 9)],
        fill=(22, 163, 74),
        outline=(255, 255, 255),
    )
    draw.line((c_px, c_px - 13, c_px, c_px - 24), fill=(22, 163, 74), width=2)

    # 四向方位与实时净空标签
    def _sec_label(name: str, short: str) -> tuple[str, tuple[int, int, int]]:
        val = sector_clearance_m.get(name)
        if val is None:
            return f"{short}:>5m", (21, 128, 61)
        color = (185, 28, 28) if val < 0.70 else (21, 128, 61)
        return f"{short}:{val:.1f}m", color

    for key, short, pos in (
        ("front", "FWD", (c_px - 28, 26)),
        ("back", "BACK", (c_px - 32, size_px - 16)),
        ("left", "L", (6, c_px - 7)),
        ("right", "R", (size_px - 58, c_px - 7)),
    ):
        txt, col = _sec_label(key, short)
        draw.rectangle((pos[0] - 2, pos[1] - 1, pos[0] + len(txt) * 6 + 3, pos[1] + 12), fill=(255, 255, 255))
        draw.text(pos, txt, fill=col)

    # 顶部状态横幅
    banner_color = (180, 83, 9) if "IDLE" in robot_state else (15, 23, 42)
    draw.rectangle((0, 0, size_px, 21), fill=banner_color)
    draw.text((6, 4), f"360 EGO-BEV (+/-{int(range_m)}m) | {robot_state}", fill=(255, 255, 255))
    return img


def render_ego_bev_and_composite(
    *,
    grid: StaticFloorGrid | None,
    overlays: Sequence[EgoDynamicOverlay],
    robot_xyz: Sequence[float],
    yaw_rad: float,
    bev_out_path: str | Path,
    front_rgb_path: str | Path | None = None,
    composite_out_path: str | Path | None = None,
    robot_state: str = "IDLE_NO_GOAL",
    goal_xyz_m: Sequence[float] | None = None,
    size_px: int = 384,
    range_m: float = 5.0,
    turning_circle_safe: bool = True,
    robot_vel_xy_mps: Sequence[float] = (0.0, 0.0),
) -> EgoBevObservation:
    """渲染 360° Ego-BEV 并按需与前视 RGB 拼接为 `768×384` 双联图。"""
    t0 = time.perf_counter()
    sector_clearance, min_clearance, sector8_clearance, action_feasibility = (
        _analyze_grid_geometry_single_pass(
            grid,
            overlays,
            robot_xyz,
            yaw_rad,
            radius_m=range_m,
            turning_circle_safe=turning_circle_safe,
        )
    )
    tracks_body = summarize_tracks_body(
        overlays,
        robot_xyz,
        yaw_rad,
        robot_vel_xy_mps=robot_vel_xy_mps,
    )
    bev_img = _render_bev_canvas(
        grid,
        overlays,
        robot_xyz,
        yaw_rad,
        sector_clearance_m=sector_clearance,
        robot_state=robot_state,
        goal_xyz_m=goal_xyz_m,
        size_px=size_px,
        range_m=range_m,
    )
    bev_path = _atomic_save_jpeg(bev_img, Path(bev_out_path), quality=82)

    comp_path: Path | None = None
    if front_rgb_path is not None and composite_out_path is not None and Path(front_rgb_path).is_file():
        try:
            comp = Image.new("RGB", (size_px * 2, size_px), (15, 23, 42))
            with Image.open(front_rgb_path) as raw_rgb:
                rgb = raw_rgb.convert("RGB")
                # 等比缩放至 384x(size_px-21) 并居中留边，保留真实透视比例
                max_h = size_px - 22
                scale = min(size_px / max(1, rgb.width), max_h / max(1, rgb.height))
                nw = max(1, int(round(rgb.width * scale)))
                nh = max(1, int(round(rgb.height * scale)))
                resized = rgb.resize((nw, nh))
                ox = (size_px - nw) // 2
                oy = 22 + (max_h - nh) // 2
                comp.paste(resized, (ox, oy))
            cdraw = ImageDraw.Draw(comp)
            cdraw.rectangle((0, 0, size_px - 1, 21), fill=(15, 23, 42))
            cdraw.text((6, 4), "FRONT RGB (~85 deg FOV)", fill=(255, 255, 255))
            comp.paste(bev_img, (size_px, 0))
            cdraw.line((size_px, 0, size_px, size_px), fill=(255, 255, 255), width=2)
            comp_path = _atomic_save_jpeg(comp, Path(composite_out_path), quality=82)
        except Exception:
            comp_path = None

    render_ms = (time.perf_counter() - t0) * 1000.0
    return EgoBevObservation(
        bev_image_path=bev_path,
        composite_image_path=comp_path,
        sector_clearance_m=sector_clearance,
        min_static_clearance_m=min_clearance,
        dynamic_tracks_body=tracks_body,
        render_ms=round(render_ms, 2),
        sector8_clearance_m=sector8_clearance,
        action_feasibility=action_feasibility,
    )


__all__ = [
    "EgoBevObservation",
    "EgoDynamicOverlay",
    "LiveDynamicClusterTracker",
    "StaticFloorGrid",
    "clamp_direction_action_to_safe_goal",
    "compute_action_feasibility",
    "compute_sector8_clearances",
    "compute_sector_clearances",
    "load_measured_map_points_and_stamps",
    "load_recent_measured_points",
    "load_static_grid_for_floor",
    "render_ego_bev_and_composite",
    "sanitize_static_grid_with_live_points",
    "summarize_tracks_body",
]
