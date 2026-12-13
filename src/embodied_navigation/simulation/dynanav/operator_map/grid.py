from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera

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
    """One measured level tracked from the measured pose z."""

    index: int
    z_m: float
    observations: int


@dataclass(frozen=True)
class LevelMatch:
    """Result of assigning one measured pose z to a level."""

    level_index: object
    level_z_m: object
    observed_z_m: float
    ambiguous: bool
    created: bool
    reasons: tuple = ()

    def as_dict(self):
        return {
            "level_index": self.level_index,
            "level_z_m": rounded(self.level_z_m),
            "observed_z_m": rounded(self.observed_z_m),
            "ambiguous": self.ambiguous,
            "created": self.created,
            "reasons": list(self.reasons),
        }


class LevelTracker:
    """Dynamic level clustering from measured pose z only.

    A level is created the first time a measured pose z is farther than the
    band half width plus hysteresis from every tracked level. An observation
    within the band of exactly one level is assigned to it; within the
    hysteresis margin it stays with the nearest level instead of creating a
    spurious floor. When an observation is claimed with a near tie by two
    levels (their bands are closer than the hysteresis) the tracker reports
    ambiguous_level and returns no level: the caller must not act on a map
    whose floor membership is unresolved.

    No building floor constant ever enters this class. The only inputs are
    measured pose z values and optional compatibility of already evidenced
    floors; level z is the running mean of the measured poses assigned to it.
    """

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
        return self.band_width_m / 2.0

    @property
    def claim_radius_m(self):
        """Distance within which a level keeps an observation before spawning one."""
        return self.band_half_width_m + self.hysteresis_m

    @property
    def levels(self):
        """Return the tracked levels sorted by z."""
        levels = [
            Level(index, self._sums[index] / self._counts[index], self._counts[index])
            for index in range(len(self._sums))
            if self._counts[index] > 0
        ]
        levels.sort(key=lambda level: level.z_m)
        return tuple(levels)

    def level_z_m(self, level_index):
        """Return the tracked z of one level index, or None."""
        if not isinstance(level_index, int) or level_index < 0:
            return None
        if level_index >= len(self._sums) or self._counts[level_index] <= 0:
            return None
        return self._sums[level_index] / self._counts[level_index]

    def observe(self, pose_z_m, *, compatible_levels=None):
        """Assign one measured pose z to a level, creating or refusing as needed."""
        observed = finite_float(pose_z_m, "pose z")
        if not self._sums:
            self._sums.append(observed)
            self._counts.append(1)
            return LevelMatch(0, observed, observed, False, True)
        centers = [self.level_z_m(index) for index in range(len(self._sums))]
        # A caller may exclude a previously anchored height band when the
        # current independently observed support surface belongs to another
        # floor. Centers are still created only from this measured pose z;
        # an incompatible old grid and its immutable floor are never moved.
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
        """Return a JSON-friendly level summary."""
        return [
            {
                "level_index": level.index,
                "z_m": rounded(level.z_m),
                "observations": level.observations,
            }
            for level in self.levels
        ]


class LevelGrid:
    """Sparse 2D occupancy grid for one level.

    Cells are indexed by floor(x / resolution) and store only FREE or
    OCCUPIED. Absence means never observed. Marking is monotone in the safe
    direction: a cell that was observed occupied is never downgraded to free.
    """

    def __init__(self, resolution_m=DEFAULT_RESOLUTION_M, *, origin_xy=(0., 0.)):
        self.origin_xy = tuple(map(float, origin_xy))
        self.resolution_m = finite_float(resolution_m, "resolution_m")
        if not 0.02 <= self.resolution_m <= 0.5:
            raise ValueError("resolution_m must be within [0.02, 0.5]")
        self._cells = {}

    @classmethod
    def from_planner_slice(cls, view, floor_z, *, floor_only):
        """从同一三态块及实测支撑重建本层，撤销的占据不残留。"""
        grid = cls(view.resolution_m, origin_xy=view.grid_origin_W[:2])
        heights = {}
        for xy, column in view.columns.items():
            floors = (n for n in column if n.role in {"floor", "stair_tread"})
            floor = min(floors, key=lambda n: abs(n.xyz[2] - floor_z), default=None)
            if floor is None or abs(floor.xyz[2] - floor_z) > view.profile.max_step_up_m:
                continue
            heights[xy] = floor.xyz[2]
            if floor.signed_distance_m < 0:
                grid._cells[xy] = OCCUPIED
            elif floor.observed_support:
                grid._cells[xy] = FREE
        for (ix, iy, iz), label in view.voxels.labels.items():
            xy = (ix, iy)
            if xy in heights:
                continue
            # 未观察到支撑的柱仍可有近地障碍；只取与当前机体高度带相交的格。
            bottom = view.grid_origin_W[2] + iz * view.resolution_m
            if bottom + view.resolution_m <= floor_z or bottom >= floor_z + view.profile.height_m:
                continue
            if label == "occupied" and view.voxels.body_obstacle((ix, iy, iz), floor_z, view.profile):
                grid._cells[xy] = OCCUPIED
            elif label == "free" and not floor_only:
                grid._cells.setdefault(xy, FREE)
        return grid, heights

    def __len__(self):
        return len(self._cells)

    def index_of(self, x, y):
        """Return the integer cell index of a map-frame XY position."""
        return (
            int(math.floor((finite_float(x, "x") - self.origin_xy[0]) / self.resolution_m)),
            int(math.floor((finite_float(y, "y") - self.origin_xy[1]) / self.resolution_m)),
        )

    def center_of(self, ix, iy):
        """Return the world XY center of a cell index."""
        return (
            self.origin_xy[0] + (int(ix) + 0.5) * self.resolution_m,
            self.origin_xy[1] + (int(iy) + 0.5) * self.resolution_m,
        )

    def code_at(self, ix, iy):
        """Return FREE, OCCUPIED or UNKNOWN for a cell index."""
        return self._cells.get((int(ix), int(iy)), UNKNOWN)

    def is_empty(self):
        return not self._cells

    def counts(self):
        """Return (occupied_cells, free_cells)."""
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
        indices = np.floor((array - self.origin_xy) / self.resolution_m).astype(np.int64)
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
        """Mark the cells of map-frame XY points occupied; return cell count."""
        return self._mark(points_xy, OCCUPIED)

    def mark_free_points(self, points_xy):
        """Mark the cells of observed floor XY points free; return cell count."""
        return self._mark(points_xy, FREE)

    def mark_free_rays(self, origin_xy, target_cells):
        """Mark cells along measured rays from the sensor origin to hits free.

        origin_xy must be the map-frame measured *sensor* origin of the frame
        (measured base pose composed with the declared sensor->base extrinsic),
        not the base origin: points between the base and the sensor were not
        traversed by the ray and must not be carved free. The ray endpoint (the
        obstacle cell) is never marked free. This turns an obstacle hit into
        the traversed free space in front of it, which is what a frontier
        needs, without inventing free space beyond a hit.
        """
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
            usable = distance - resolution * 0.5
            steps = int(math.ceil(usable / resolution))
            for step in range(1, steps + 1):
                traveled = step * resolution
                if traveled >= usable:
                    break
                fraction = traveled / distance
                x = ox + dx * fraction
                y = oy + dy * fraction
                key = self.index_of(x, y)
                if key == target_key:
                    continue
                cells.setdefault(key, FREE)
        return None

    def frontier(self, pose_xy):
        """Return observed-free cells adjacent to unknown, sorted by distance."""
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
                (self.origin_xy[0] + (cell[0] + 0.5) * resolution - px) ** 2
                + (self.origin_xy[1] + (cell[1] + 0.5) * resolution - py) ** 2,
                cell,
            )
        )
        return frontier

    def unknown_boundary_cells(self):
        """Return unknown cells touching any observed cell (lower-bound unknown)."""
        known = self._cells
        unknown = set()
        for ix, iy in known:
            for dx, dy in NEIGHBOURS_8:
                neighbour = (ix + dx, iy + dy)
                if neighbour not in known:
                    unknown.add(neighbour)
        return unknown

    def unknown_estimate_area_m2(self):
        """Return the boundary-unknown area estimate in square metres."""
        return len(self.unknown_boundary_cells()) * self.resolution_m ** 2

    def cells(self):
        """Return a copy of the observed cell code mapping (never unknown)."""
        return dict(self._cells)

    def copy(self):
        """Return an independent copy of this grid."""
        clone = LevelGrid(self.resolution_m, origin_xy=self.origin_xy)
        clone._cells = dict(self._cells)
        return clone

    def merge(self, other):
        """Merge another grid of the same resolution; occupied wins."""
        if not isinstance(other, LevelGrid):
            raise TypeError("merge expects a LevelGrid")
        if abs(other.resolution_m - self.resolution_m) > 1e-12 or self.origin_xy != other.origin_xy:
            raise ValueError("cannot merge grids with different resolutions")
        cells = self._cells
        for key, code in other._cells.items():
            if code == OCCUPIED:
                cells[key] = OCCUPIED
            else:
                cells.setdefault(key, FREE)
        return self

    def to_dict(self):
        """Return a JSON-friendly grid summary."""
        occupied, free = self.counts()
        return {
            "resolution_m": self.resolution_m,
            "occupied_cells": occupied,
            "free_cells": free,
            "known_cells": occupied + free,
        }


@dataclass(frozen=True)
class NormalizedPoints:
    """Map-frame points plus the declaration and transform that produced them."""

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
    """Transform a declared point cloud into the map frame.

    frame="map": the points already carry the measured map pose; pose is
    optional (and only used for the range filter).
    frame="base": a measured 4x4 base pose is required.
    frame="sensor": a measured base pose and a validated Extrinsic are both
    required; the applied transform is T_map_base @ T_base_sensor.

    A declaration that cannot be honoured raises ValueError: unknown frame,
    missing pose/extrinsic, wrong array shape, or a cloud declared as
    sensor/base but far outside the sensor range (the usual sign that map
    coordinates were passed with the wrong declaration). Non-finite points are
    dropped and counted; points beyond max_range_m from the sensor origin are
    dropped and counted.
    """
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
    """Convert a depth image to sensor-frame (N, 3) points, numpy only.

    Points are returned in the depth camera optical convention: x right,
    y down, z forward. The caller's explicit Extrinsic is responsible for
    the optical->base rotation, so this helper does not bake in a mount.
    Zero, non-finite and out-of-range depths are dropped.
    """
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
