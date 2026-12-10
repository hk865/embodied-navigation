"""Operator-side measured occupancy and frontier map for waypoint selection.

This module is the operator counterpart of the simulator-side interactive
waypoint explorer. The simulator publishes measured topics (estimator
odometry plus live depth/lidar); the operator turns them into an explicit,
gate-checked occupancy snapshot so the next waypoint can be chosen from what
was really observed. It is pure numpy and stdlib at module scope: no rclpy, no
Isaac and no ROS message classes are imported here, which keeps the offline
unit tests independent of a running ROS graph. A ROS adapter may call these
functions from inside a node, but nothing in this file touches ROS itself.

The hard invariants, each of which exists to prevent a plausible-looking but
fake map:

* The base pose is always a measured estimator pose. Ground-truth pose names
  are rejected before any geometry is used, and ground_truth_used is
  hard-coded false in every receipt.
* The sensor->base extrinsic is never optional and never guessed. It is a
  4x4 homogeneous transform supplied by the caller (or an equivalent
  translation plus quaternion) and is validated for orthonormality (1e-3) and
  finite translation before use. Missing or invalid -> ValueError.
* A point cloud declares its frame. "map" means the points already carry
  the map pose; "base" means a measured base pose is applied; "sensor"
  means the base pose and the extrinsic are applied. Unknown frames raise
  ValueError, and a declared sensor/base cloud whose points are obviously in
  map coordinates (out of sensor range) is rejected instead of silently
  transformed.
* A point may only be occupied in the level whose measurement produced it.
  Levels are created from the *measured pose z* only, with a 0.3 m band and a
  0.15 m hysteresis. An independently evidenced support floor may exclude an
  incompatible old height band without moving that band's grid or anchor.
  Points are never assigned to a level from a hard-coded
  building floor height. If one pose lies in two level bands the tracker
  reports ambiguous_level and refuses to produce an actionable result.
* A level's floor offset is estimated from the low quantile of the level's
  observed point z values, never from a world constant, but the estimate is
  only *used* when it is backed by independent credible evidence in the same
  frame and level. A surface being below the base and densely sampled is not
  enough: a kerb, step edge, pallet or low panel sits there too. One of three
  measured evidence routes must hold: (1) the candidate agrees with the floor
  already established for the level AND the support band lies inside that
  established floor's free band; (2) the caller supplies a measured
  body-support/stand height that agrees with the candidate; or (3) with no
  established floor and no proof, the measured base stands at least
  MIN_BODY_SUPPORT_STANDOFF_M above the candidate and the support is observed
  across both horizontal axes (not a narrow ledge). Without one of these the
  frame is refused with floor_evidence_unconfirmed, the cells stay unknown,
  the level is not actionable, and the receipt/snapshot carries the explicit
  reason. No floor height is ever injected from ground truth or a building
  floor constant.
* Occupied cells are points 0.15 m to max_height_m above that evidenced floor,
  below it the floor returns are observed free, and everything else stays
  unknown.
* Free-space ray carving starts at the measured *sensor* origin of the frame:
  the measured base pose composed with the declared sensor->base extrinsic
  (T_map_base @ T_base_sensor), never at the base origin. A point between the
  base origin and the sensor origin is therefore not carved free.
* A frontier cell is an observed-free cell adjacent to a never-observed cell.
  It is *actionable* only when every gate passes: pose fresh (sim age <= 0.25
  s and wall age <= 0.5 s, supplied by the caller), cloud/pose pairing within
  max_pair_dt (0.10 s), valid extrinsic, unambiguous level, at least
  min_points measured points in the level, and credible floor evidence for the
  level. A failed gate still returns the frontier cells, but with
  actionable=False and explicit reasons.
* Freshness is re-evaluated on every snapshot. Clock authority is explicit:
  every arrival is recorded on time.monotonic(); a caller-supplied now_wall_s
  must be that same monotonic clock, and now_sim_s is the source/estimator
  clock of the ingested stamps. The two clocks are never substituted for each
  other. Each age is now minus the reference stamp of its own clock, no cached
  now and no cached age is reused. When no caller now is given, the recorded
  arrival is compared with time.monotonic(), so a stalled stream still goes
  stale. The cloud reference is kept separately from the pose stream and per
  level, so a fresh pose - or a fresh frame on another level - never stands in
  for a fresh cloud on this level. When either the source age or the arrival
  age of either stream cannot be evaluated (missing arrival, or a present but
  non-finite now), the snapshot is not actionable and names the reason. A
  refused latest frame keeps the previously observed map geometry but makes
  the level non-actionable until a new frame is accepted: map contents and
  current actionability are separate facts.

The JSON snapshot intentionally separates measured path length from observed
area, and separates a single-frame snapshot from an accumulated map. A
snapshot is evidence of what was observed; it is not the accumulated map
unless the caller says so. path_length_is_not_coverage and
snapshot_is_accumulated_map record that distinction. occupied_cells and
free_cells are cell counts; frontier.cells carries positions, and
unknown_estimate_area_m2 is a local boundary lower bound, not the total unseen
area.

Quaternions are always (x, y, z, w) unless a helper says otherwise.
"""

from __future__ import annotations

from ._common import (
    DEFAULT_BAND_WIDTH_M,
    DEFAULT_BASE_FRAME,
    DEFAULT_EXTRINSIC_TOLERANCE,
    DEFAULT_FLOOR_QUANTILE,
    DEFAULT_FREE_MODE,
    DEFAULT_HYSTERESIS_M,
    DEFAULT_MAP_FRAME,
    DEFAULT_MAX_HEIGHT_M,
    DEFAULT_MAX_PAIR_DT_S,
    DEFAULT_MAX_POSE_SIM_AGE_S,
    DEFAULT_MAX_POSE_WALL_AGE_S,
    DEFAULT_MAX_RANGE_M,
    DEFAULT_MAX_SENSOR_RANGE_M,
    DEFAULT_MIN_POINTS,
    DEFAULT_NOTE,
    DEFAULT_RESOLUTION_M,
    DEFAULT_SENSOR_FRAME,
    FLOOR_SEARCH_ABOVE_M,
    FLOOR_SEARCH_BELOW_M,
    FORBIDDEN_CLOUD_SOURCES,
    FORBIDDEN_POSE_SOURCES,
    FREE,
    FREE_FLOOR_BELOW_M,
    FREE_MODES,
    GROUND_FLOOR_CONSISTENCY_M,
    MIN_BODY_SUPPORT_STANDOFF_M,
    MIN_GROUND_SUPPORT_POINTS,
    MIN_GROUND_SUPPORT_SPAN_M,
    MIN_OBSTACLE_CLEARANCE_M,
    NEIGHBOURS_8,
    OCCUPIED,
    POINT_FRAMES,
    REASON_CLOCK_INVALID,
    REASON_CLOUD_AGE_INVALID,
    REASON_CLOUD_AGE_UNEVALUATED,
    REASON_CLOUD_AGE_UNKNOWN,
    REASON_FLOOR_EVIDENCE_INCONSISTENT,
    REASON_FLOOR_EVIDENCE_MISSING,
    REASON_FLOOR_EVIDENCE_UNCONFIRMED,
    REASON_FLOOR_EVIDENCE_UNKNOWN,
    REASON_LATEST_FRAME_REFUSED,
    REASON_POSE_AGE_INVALID,
    REASON_SIM_CLOCK_REGRESSION,
    REASON_STALE_CLOUD_SIM_AGE,
    REASON_STALE_CLOUD_WALL_AGE,
    REASON_UNTRUSTED_GENERATION,
    REASON_WALL_CLOCK_REGRESSION,
    SCHEMA_VERSION,
    STAND_PROOF_CONSISTENCY_M,
    UNKNOWN,
    UNKNOWN_ESTIMATE_DEFINITION,
    as_point_array as _as_point_array,
    check_source as _check_source,
    finite_float as _finite_float,
    frame_name as _frame_name,
    free_mode_name as _free_mode,
    optional_finite_float as _optional_finite_float,
    rounded as _round,
    validate_map_cloud_source,
)
from .accumulator import OccupancyAccumulator
from .grid import (
    Level,
    LevelGrid,
    LevelMatch,
    LevelTracker,
    NormalizedPoints,
    depth_image_to_points,
    points_to_map,
)
from .poses import (
    Extrinsic,
    PairingResult,
    PosePairer,
    as_extrinsic as _as_extrinsic,
    as_transform as _as_transform,
    interpolate_pose as _interpolate_pose,
    validate_rotation as _validate_rotation,
    quaternion_xyzw_from_matrix,
    quaternion_xyzw_from_yaw,
    slerp_quaternion_xyzw,
    transform_from_position_quaternion,
)
from .snapshot import build_map_snapshot
from .snapshot_view import OccupancySnapshotView as _OccupancySnapshotMixin

__all__ = [
    "DEFAULT_BAND_WIDTH_M",
    "DEFAULT_EXTRINSIC_TOLERANCE",
    "DEFAULT_FLOOR_QUANTILE",
    "DEFAULT_FREE_MODE",
    "DEFAULT_HYSTERESIS_M",
    "DEFAULT_MAP_FRAME",
    "DEFAULT_MAX_HEIGHT_M",
    "DEFAULT_MAX_PAIR_DT_S",
    "DEFAULT_MAX_POSE_SIM_AGE_S",
    "DEFAULT_MAX_POSE_WALL_AGE_S",
    "DEFAULT_MAX_RANGE_M",
    "DEFAULT_MAX_SENSOR_RANGE_M",
    "DEFAULT_MIN_POINTS",
    "DEFAULT_RESOLUTION_M",
    "FREE",
    "FREE_MODES",
    "FORBIDDEN_CLOUD_SOURCES",
    "FORBIDDEN_POSE_SOURCES",
    "GROUND_FLOOR_CONSISTENCY_M",
    "MIN_BODY_SUPPORT_STANDOFF_M",
    "MIN_GROUND_SUPPORT_POINTS",
    "MIN_GROUND_SUPPORT_SPAN_M",
    "MIN_OBSTACLE_CLEARANCE_M",
    "STAND_PROOF_CONSISTENCY_M",
    "OCCUPIED",
    "POINT_FRAMES",
    "SCHEMA_VERSION",
    "Extrinsic",
    "Level",
    "LevelGrid",
    "LevelMatch",
    "LevelTracker",
    "NormalizedPoints",
    "OccupancyAccumulator",
    "PairingResult",
    "PosePairer",
    "build_map_snapshot",
    "depth_image_to_points",
    "points_to_map",
    "quaternion_xyzw_from_matrix",
    "quaternion_xyzw_from_yaw",
    "slerp_quaternion_xyzw",
    "transform_from_position_quaternion",
    "validate_map_cloud_source",
    "UNKNOWN_ESTIMATE_DEFINITION",
]
