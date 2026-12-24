"""基于实测位姿的楼层分配、局部占据和观测坐标变换。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.common.geometry.ray_grid import ray_traverse_cells
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust

from ._common import (
    DEFAULT_BAND_WIDTH_M,
    DEFAULT_HYSTERESIS_M,
    DEFAULT_MAX_RANGE_M,
    DEFAULT_MAX_SENSOR_RANGE_M,
    DEFAULT_RESOLUTION_M,
    FREE,
    NEIGHBOURS_8,
    OCCUPIED,
    UNKNOWN,
    as_point_array,
    finite_float,
    frame_name,
    rounded,
)
from .poses import Extrinsic, as_transform


@dataclass(frozen=True)
class Level:
    """根据实测位姿高度跟踪的楼层。"""

    index: int
    z_m: float
    observations: int


@dataclass(frozen=True)
class LevelMatch:
    """实测位姿高度与楼层的匹配结果。"""

    level_index: object
    level_z_m: object
    observed_z_m: float
    ambiguous: bool
    created: bool
    reasons: tuple = ()

    def as_dict(self):
        """导出匹配状态和楼层高度。"""
        return {
            "level_index": self.level_index,
            "level_z_m": rounded(self.level_z_m),
            "observed_z_m": rounded(self.observed_z_m),
            "ambiguous": self.ambiguous,
            "created": self.created,
            "reasons": list(self.reasons),
        }


class LevelTracker:
    """仅按实测高度聚类，层高取已分配观测的均值。超出所有兼容高度带及滞回范围时才新增楼层。
    高度带接近且无法区分时返回歧义状态，调用方应暂停使用该层地图。"""

    def __init__(
        self,
        band_width_m=DEFAULT_BAND_WIDTH_M,
        hysteresis_m=DEFAULT_HYSTERESIS_M,
        max_levels=64,
    ):
        self.band_width_m = finite_float(band_width_m, "band_width_m")
        self.hysteresis_m = finite_float(hysteresis_m, "hysteresis_m")
        if self.band_width_m <= 0.0:
            raise ValueError("band_width_m must be positive")
        if self.hysteresis_m < 0.0:
            raise ValueError("hysteresis_m must be non-negative")
        self.max_levels = int(max_levels)
        if self.max_levels < 1:
            raise ValueError("max_levels must be at least 1")
        self._sums = []
        self._counts = []

    @property
    def band_half_width_m(self):
        """返回单层高度带的半宽。"""
        return self.band_width_m / 2.0

    @property
    def claim_radius_m(self):
        """返回既有楼层接收新观测的最大高度差。"""
        return self.band_half_width_m + self.hysteresis_m

    @property
    def levels(self):
        """按实测高度排序当前楼层。"""
        levels = [
            Level(index, self._sums[index] / self._counts[index], self._counts[index])
            for index in range(len(self._sums))
            if self._counts[index] > 0
        ]
        levels.sort(key=lambda level: level.z_m)
        return tuple(levels)

    def level_z_m(self, level_index):
        """返回指定楼层高度，未跟踪时返回空值。"""
        if not isinstance(level_index, int) or level_index < 0:
            return None
        if level_index >= len(self._sums) or self._counts[level_index] <= 0:
            return None
        return self._sums[level_index] / self._counts[level_index]

    def observe(self, pose_z_m, *, compatible_levels=None):
        """为实测高度分配楼层，必要时新增楼层或报告歧义。"""
        observed = finite_float(pose_z_m, "pose z")
        if not self._sums:
            self._sums.append(observed)
            self._counts.append(1)
            return LevelMatch(0, observed, observed, False, True)
        centers = [self.level_z_m(index) for index in range(len(self._sums))]
        # 独立支撑面证据可排除旧高度带。新中心仍取自实测位姿，不移动旧栅格或楼面。
        distances = [
            abs(observed - center)
            if compatible_levels is None or index in compatible_levels
            else math.inf
            for index, center in enumerate(centers)
        ]
        order = sorted(range(len(distances)), key=lambda index: (distances[index], index))
        nearest = order[0]
        claim_radius = self.claim_radius_m
        if len(order) > 1:
            second = order[1]
            if (
                distances[nearest] <= claim_radius
                and distances[second] <= claim_radius
                and abs(distances[nearest] - distances[second])
                <= self.hysteresis_m
            ):
                return LevelMatch(
                    None,
                    None,
                    observed,
                    True,
                    False,
                    ("ambiguous_level",),
                )
        if distances[nearest] <= claim_radius:
            self._sums[nearest] += observed
            self._counts[nearest] += 1
            return LevelMatch(
                nearest,
                self._sums[nearest] / self._counts[nearest],
                observed,
                False,
                False,
            )
        if len(self._sums) >= self.max_levels:
            return LevelMatch(
                None,
                None,
                observed,
                False,
                False,
                ("too_many_levels",),
            )
        self._sums.append(observed)
        self._counts.append(1)
        return LevelMatch(len(self._sums) - 1, observed, observed, False, True)

    def to_dict(self):
        """导出可序列化的楼层摘要。"""
        return [
            {
                "level_index": level.index,
                "z_m": rounded(level.z_m),
                "observations": level.observations,
            }
            for level in self.levels
        ]


class LevelGrid:
    """单层稀疏占据栅格。下取整得到单元索引，缺失表示未知，空闲观测不能覆盖已有占据。"""

    def __init__(self, resolution_m=DEFAULT_RESOLUTION_M):
        self.resolution_m = finite_float(resolution_m, "resolution_m")
        if not 0.02 <= self.resolution_m <= 0.5:
            raise ValueError("resolution_m must be within [0.02, 0.5]")
        self._cells = {}
        self._surface_trust = {}

    def __len__(self):
        return len(self._cells)

    def index_of(self, x, y):
        """由地图系平面坐标计算格子索引。"""
        return (
            int(math.floor(finite_float(x, "x") / self.resolution_m)),
            int(math.floor(finite_float(y, "y") / self.resolution_m)),
        )

    def center_of(self, ix, iy):
        """返回格子中心的地图系平面坐标。"""
        return (
            (int(ix) + 0.5) * self.resolution_m,
            (int(iy) + 0.5) * self.resolution_m,
        )

    def code_at(self, ix, iy):
        """查询指定格子的空闲、占据或未知状态。"""
        return self._cells.get((int(ix), int(iy)), UNKNOWN)

    def is_empty(self):
        """判断是否尚无已观测的格子。"""
        return not self._cells

    def counts(self):
        """依次返回占据和空闲格数。"""
        occupied = 0
        free = 0
        for code in self._cells.values():
            if code == OCCUPIED:
                occupied += 1
            elif code == FREE:
                free += 1
        return occupied, free

    def _mark(self, points_xy, code):
        array = np.asarray(points_xy, dtype=float)
        if array.size == 0:
            return 0
        if array.ndim != 2 or array.shape[1] != 2:
            array = array.reshape(-1, 2)
        finite = np.isfinite(array).all(axis=1)
        array = array[finite]
        if array.size == 0:
            return 0
        indices = np.floor(array / self.resolution_m).astype(np.int64)
        unique = np.unique(indices, axis=0)
        cells = self._cells
        for ix, iy in unique:
            key = (int(ix), int(iy))
            if code == OCCUPIED:
                cells[key] = OCCUPIED
            else:
                cells.setdefault(key, FREE)
        return int(unique.shape[0])

    def mark_occupied_points(self, points_xy):
        """将地图系障碍点标为占据并返回涉及的格数。"""
        return self._mark(points_xy, OCCUPIED)

    def mark_free_points(self, points_xy):
        """将已观测地面点标为空闲并返回涉及的格数。"""
        return self._mark(points_xy, FREE)

    def mark_surface_rays(self, origins_xy, points_xy, trust):
        """接收同层实测首交点及逐束属性。未知行不造障、不清空，玻璃与镜面截断后续清空。"""
        points = np.asarray(points_xy, dtype=float)
        origins = np.broadcast_to(np.asarray(origins_xy, dtype=float), points.shape)
        if points.shape != (len(trust), 2):
            raise ValueError("首交平面坐标和可信状态必须逐束配对")
        targets = []
        for start, point, state in zip(origins, points, trust):
            state = SurfaceTrust(state)
            if state.blocks_traversal:
                key = self.index_of(*point)
                targets.append((start, key, state))
        for _, key, state in targets:
            self._cells[key] = OCCUPIED
            self._remember_boundary(key, state)
        for start, key, _ in targets:
            self.mark_free_rays(start, (key,))

    def _remember_boundary(self, key, state):
        # 栅格量化会让相邻材质共格。镜面优先阻断直视，普通占据不能抹除已知光学边界。
        current = self.surface_trust_at(*key)
        if current is SurfaceTrust.UNKNOWN or state is SurfaceTrust.SPECULAR_MIRROR:
            self._surface_trust[key] = state
        elif state.can_see_through and current is SurfaceTrust.SOLID:
            self._surface_trust[key] = state

    def surface_trust_at(self, ix, iy) -> SurfaceTrust:
        """查询已确认光学边界，普通占据格不能据此推断材质。"""
        return self._surface_trust.get((ix, iy), SurfaceTrust.UNKNOWN)

    def mark_free_rays(self, origin_xy, target_cells):
        """只标记实测传感器原点和首个障碍格之间的空闲格。原点应包含安装外参，不能用底盘中心替代。"""
        origin = np.asarray(origin_xy, dtype=float).reshape(-1)
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError("origin_xy must contain 2 finite numbers")
        ox = float(origin[0])
        oy = float(origin[1])
        resolution = self.resolution_m
        cells = self._cells
        for tx, ty in target_cells:
            target_key = (int(tx), int(ty))
            cx, cy = self.center_of(tx, ty)
            dx = cx - ox
            dy = cy - oy
            distance = math.hypot(dx, dy)
            if distance <= resolution:
                continue
            if self._surface_trust:
                # 逐格步进避免斜射时跨过单格玻璃，普通栅格保持原有采样口径。
                direction = np.array([dx, dy, 0.]) / distance
                traversed = ray_traverse_cells(np.array([ox, oy, 0.]), direction, resolution, distance)
                if self.surface_trust_at(*traversed[0][:2]).blocks_traversal:
                    continue
                for ix, iy, _ in traversed[1:]:
                    if (ix, iy) == target_key or (ix, iy) in self._surface_trust:
                        break
                    cells.setdefault((ix, iy), FREE)
                continue
            usable = distance - resolution * 0.5
            steps = int(math.ceil(usable / resolution))
            for step in range(1, steps + 1):
                traveled = step * resolution
                if traveled >= usable:
                    break
                fraction = traveled / distance
                x = ox + dx * fraction
                y = oy + dy * fraction
                key = (int(math.floor(x / resolution)), int(math.floor(y / resolution)))
                if key == target_key:
                    continue
                cells.setdefault(key, FREE)
        return None

    def frontier(self, pose_xy):
        """按距离返回与未知区域相邻的已观测空闲格。"""
        cells = self._cells
        frontier = []
        for (ix, iy), code in cells.items():
            if code != FREE:
                continue
            for dx, dy in NEIGHBOURS_8:
                if (ix + dx, iy + dy) not in cells:
                    frontier.append((ix, iy))
                    break
        px = float(pose_xy[0])
        py = float(pose_xy[1])
        resolution = self.resolution_m
        frontier.sort(
            key=lambda cell: (
                ((cell[0] + 0.5) * resolution - px) ** 2
                + ((cell[1] + 0.5) * resolution - py) ** 2,
                cell,
            )
        )
        return frontier

    def unknown_boundary_cells(self):
        """返回与已观测格相邻的未知格，作为未知区域的下界。"""
        known = self._cells
        unknown = set()
        for ix, iy in known:
            for dx, dy in NEIGHBOURS_8:
                neighbour = (ix + dx, iy + dy)
                if neighbour not in known:
                    unknown.add(neighbour)
        return unknown

    def unknown_estimate_area_m2(self):
        """以平方米估计边界未知格的面积。"""
        return len(self.unknown_boundary_cells()) * self.resolution_m ** 2

    def cells(self):
        """返回已观测格及其状态的独立副本。"""
        return dict(self._cells)

    def copy(self):
        """复制栅格与光学边界，后续写入互相独立。"""
        clone = LevelGrid(self.resolution_m)
        clone._cells = dict(self._cells)
        clone._surface_trust = dict(self._surface_trust)
        return clone

    def merge(self, other):
        """合并同分辨率栅格，优先保留占据证据。"""
        if not isinstance(other, LevelGrid):
            raise TypeError("merge expects a LevelGrid")
        if abs(other.resolution_m - self.resolution_m) > 1e-12:
            raise ValueError("cannot merge grids with different resolutions")
        cells = self._cells
        for key, state in other._surface_trust.items():
            self._remember_boundary(key, state)
        for key, code in other._cells.items():
            if code == OCCUPIED:
                cells[key] = OCCUPIED
            else:
                cells.setdefault(key, FREE)
        return self

    def to_dict(self):
        """导出分辨率及已知格计数。"""
        occupied, free = self.counts()
        return {
            "resolution_m": self.resolution_m,
            "occupied_cells": occupied,
            "free_cells": free,
            "known_cells": occupied + free,
        }


@dataclass(frozen=True)
class NormalizedPoints:
    """记录变换后的地图系点及其原始坐标约定和变换。"""

    points_map: object
    declared_frame: str
    applied_transform: object
    dropped_nonfinite: int = 0
    dropped_range: int = 0


def points_to_map(
    points,
    frame,
    *,
    pose=None,
    extrinsic=None,
    max_range_m=None,
    max_sensor_range_m=DEFAULT_MAX_SENSOR_RANGE_M,
):
    """按声明的坐标系将点云变换到地图系。底盘系需要实测位姿，传感器系还需要安装外参。
    坐标声明、尺寸或量程不符时报错。剔除并统计非有限点和超出可用距离的点。"""
    declared = frame_name(frame)
    array = as_point_array(points)
    finite = np.isfinite(array).all(axis=1)
    dropped_nonfinite = int((~finite).sum())
    array = array[finite]

    if declared in ("sensor", "base"):
        ranges = np.linalg.norm(array, axis=1) if array.size else np.zeros(0)
        if ranges.size and float(ranges.max()) > float(max_sensor_range_m):
            raise ValueError(
                f"declared {declared!r} frame but point range "
                f"{float(ranges.max()):.3f} m exceeds {float(max_sensor_range_m):.3f} m; "
                "the cloud is probably already in map coordinates"
            )

    if declared == "sensor":
        if extrinsic is None:
            raise ValueError(
                "extrinsic_missing: a sensor-frame cloud requires the "
                "sensor->base extrinsic"
            )
        sensor_to_base = (
            extrinsic if isinstance(extrinsic, Extrinsic) else Extrinsic(extrinsic)
        )
        if pose is None:
            raise ValueError(
                "pose_required: a sensor-frame cloud requires the measured "
                "base pose"
            )
        base_pose = as_transform(pose, "pose")
        applied = base_pose @ sensor_to_base.matrix
        origin = base_pose[:3, 3]
    elif declared == "base":
        if extrinsic is not None and not isinstance(extrinsic, Extrinsic):
            extrinsic = Extrinsic(extrinsic)
        if pose is None:
            raise ValueError(
                "pose_required: a base-frame cloud requires the measured base pose"
            )
        base_pose = as_transform(pose, "pose")
        applied = base_pose
        origin = base_pose[:3, 3]
    else:
        applied = np.eye(4, dtype=float)
        base_pose = None if pose is None else as_transform(pose, "pose")
        origin = None if base_pose is None else base_pose[:3, 3]

    if array.shape[0] == 0:
        points_map = np.zeros((0, 3), dtype=float)
        return NormalizedPoints(points_map, declared, applied, dropped_nonfinite, 0)

    homogeneous = np.hstack([array, np.ones((array.shape[0], 1))])
    points_map = (applied @ homogeneous.T).T[:, :3]
    dropped_range = 0
    if max_range_m is not None and origin is not None:
        limit = finite_float(max_range_m, "max_range_m")
        distances = np.linalg.norm(points_map - np.asarray(origin, dtype=float), axis=1)
        keep = distances <= limit
        dropped_range = int((~keep).sum())
        points_map = points_map[keep]
    return NormalizedPoints(
        np.array(points_map, dtype=float, copy=True),
        declared,
        np.array(applied, dtype=float, copy=True),
        dropped_nonfinite,
        dropped_range,
    )


def depth_image_to_points(
    depth,
    *,
    fx,
    fy,
    cx,
    cy,
    stride=1,
    min_range_m=0.05,
    max_range_m=DEFAULT_MAX_RANGE_M,
):
    """将深度图转成光学系三维点，横轴向右、纵轴向下、深度向前。
    剔除零值、非有限及越界深度，调用方用实际外参转换到机体系。"""
    image = np.asarray(depth, dtype=float)
    if image.ndim != 2:
        raise ValueError("depth must be a 2D array")
    for name, value in (("fx", fx), ("fy", fy), ("cx", cx), ("cy", cy)):
        finite_float(value, name)
    step = int(stride)
    if step < 1:
        raise ValueError("stride must be at least 1")
    height, width = image.shape
    rows = np.arange(0, height, step)
    columns = np.arange(0, width, step)
    uu, vv = np.meshgrid(columns, rows)
    zz = image[vv, uu]
    valid = np.isfinite(zz) & (zz > float(min_range_m)) & (zz <= float(max_range_m))
    z_valid = zz[valid]
    if z_valid.size == 0:
        return np.zeros((0, 3), dtype=float)
    u_valid = uu[valid].astype(float)
    v_valid = vv[valid].astype(float)
    return PinholeCamera(fx, fy, cx, cy).backproject(u_valid, v_valid, z_valid)
