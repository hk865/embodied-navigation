from __future__ import annotations

import math

import numpy as np

from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES

SCHEMA_VERSION = 1

# Grid codes. Unknown cells are never stored: absence from the grid means
# never observed, which is the only honest representation of unknown.
FREE = 0
OCCUPIED = 1
UNKNOWN = -1

DEFAULT_RESOLUTION_M = 0.05
DEFAULT_MAX_PAIR_DT_S = 0.10
DEFAULT_MAX_POSE_SIM_AGE_S = 0.25
DEFAULT_MAX_POSE_WALL_AGE_S = 0.50
DEFAULT_BAND_WIDTH_M = 0.30
DEFAULT_HYSTERESIS_M = 0.15
DEFAULT_MIN_POINTS = 200
DEFAULT_FLOOR_QUANTILE = 0.05
DEFAULT_MAX_HEIGHT_M = 2.2
DEFAULT_MAX_RANGE_M = 12.0
DEFAULT_MAX_SENSOR_RANGE_M = 20.0
DEFAULT_EXTRINSIC_TOLERANCE = 1e-3
MIN_OBSTACLE_CLEARANCE_M = 0.15
FREE_FLOOR_BELOW_M = 0.20
# Credible ground evidence. A low percentile is only a floor candidate; it
# becomes the level floor only through independent measured evidence: agreement
# with the level's established floor (once one exists) with the support band
# inside that floor's free band, or a caller-supplied measured body-support
# height, or - for a level's first floor - a measured base standoff of two
# obstacle clearances plus observed lateral extent. "Below the base plus 50
# points" alone is not evidence: a kerb, step edge, pallet or low panel also
# sits below the base. These are fail-closed evidence rules derived from the
# existing clearance scale, never building floor heights.
MIN_GROUND_SUPPORT_POINTS = 50
MIN_BODY_SUPPORT_STANDOFF_M = 2.0 * MIN_OBSTACLE_CLEARANCE_M
MIN_GROUND_SUPPORT_SPAN_M = 0.50
# A caller-measured body-support height must agree with the candidate within
# the obstacle-clearance scale: a 0.15 m low surface is exactly the kind of
# mismatch this route has to reject.
STAND_PROOF_CONSISTENCY_M = MIN_OBSTACLE_CLEARANCE_M
GROUND_FLOOR_CONSISTENCY_M = 2.0 * MIN_OBSTACLE_CLEARANCE_M
# Explicit reasons. Existing reasons keep their meaning; these are added for
# the new fail-closed paths (never silently reusing an old value).
REASON_FLOOR_EVIDENCE_MISSING = "floor_evidence_missing"
REASON_FLOOR_EVIDENCE_INCONSISTENT = "floor_evidence_inconsistent"
REASON_FLOOR_EVIDENCE_UNCONFIRMED = "floor_evidence_unconfirmed"
REASON_FLOOR_EVIDENCE_UNKNOWN = "floor_evidence_unknown"
REASON_STALE_CLOUD_SIM_AGE = "stale_cloud_sim_age"
REASON_STALE_CLOUD_WALL_AGE = "stale_cloud_wall_age"
REASON_CLOUD_AGE_UNKNOWN = "cloud_age_unknown"
REASON_CLOUD_AGE_UNEVALUATED = "cloud_age_unevaluated"
REASON_UNTRUSTED_GENERATION = "untrusted_generation"
REASON_CLOUD_AGE_INVALID = "cloud_age_invalid"
REASON_POSE_AGE_INVALID = "pose_age_invalid"
REASON_CLOCK_INVALID = "clock_invalid"
REASON_LATEST_FRAME_REFUSED = "latest_frame_refused"
REASON_SIM_CLOCK_REGRESSION = "sim_clock_regression"
REASON_WALL_CLOCK_REGRESSION = "wall_clock_regression"
# A level's floor search window around the measured pose z. It is wide enough
# to hold the floor below the base and the obstacle band above it, and narrow
# enough that a point cloud from an adjacent floor cannot leak into the floor
# estimate. These are search bounds for the estimator, not building constants.
FLOOR_SEARCH_BELOW_M = 2.5
FLOOR_SEARCH_ABOVE_M = 4.0

DEFAULT_SENSOR_FRAME = "sensor"
DEFAULT_BASE_FRAME = "base"
DEFAULT_MAP_FRAME = "map"
POINT_FRAMES = ("sensor", "base", "map")

FREE_MODES = ("floor", "rays", "both", "none")
DEFAULT_FREE_MODE = "both"

FORBIDDEN_CLOUD_SOURCES = ("ground_truth", "gt_mesh", "oracle_mesh")

DEFAULT_NOTE = (
    "operator-side measured map snapshot; levels, floor offset and frontier "
    "are derived from measured estimator pose and live points, never from "
    "simulator ground truth or a navigation map"
)

UNKNOWN_ESTIMATE_DEFINITION = (
    "area of unknown cells adjacent to observed cells (8-connected) times the "
    "cell area; a local lower bound on unseen area, not the total unseen area"
)

NEIGHBOURS_8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


def _finite_float(value, name):
    """Return value as a finite float or raise ValueError."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def _optional_finite_float(value, name):
    """Return a finite float, or None when absent or non-finite.

    Optional clock and age inputs may be absent. A present but non-finite
    value (NaN/Inf) is never clipped to a number and never passes a
    comparison: it becomes None so the caller records that age as unevaluable
    and the corresponding gate fails closed. A non-numeric value is still a
    programming error and raises ValueError.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number or None")
    number = float(value)
    return number if math.isfinite(number) else None


def _round(value, digits=6):
    """Round a float for a JSON receipt, preserving None."""
    if value is None:
        return None
    return round(float(value), digits)


def _as_point_array(points, name="points"):
    """Return a finite (N, 3) float64 copy of a declared point cloud."""
    try:
        array = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be an (N, 3) array of finite numbers") from error
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must be an (N, 3) array, got shape {array.shape}")
    return np.array(array, dtype=float, copy=True)


def _frame_name(frame):
    """Normalise and validate a declared point-cloud frame."""
    if frame is None:
        raise ValueError(
            "point cloud frame declaration is required: one of "
            + ", ".join(POINT_FRAMES)
        )
    if not isinstance(frame, str):
        raise ValueError("point cloud frame declaration must be a string")
    name = frame.strip().lower()
    if name not in POINT_FRAMES:
        raise ValueError(
            f"unknown point cloud frame {frame!r}; expected one of "
            + ", ".join(POINT_FRAMES)
        )
    return name


def _free_mode(mode):
    """Normalise and validate an observed-free construction mode."""
    if mode is None:
        return DEFAULT_FREE_MODE
    if not isinstance(mode, str) or mode.strip().lower() not in FREE_MODES:
        raise ValueError(
            f"unknown free mode {mode!r}; expected one of " + ", ".join(FREE_MODES)
        )
    return mode.strip().lower()


def validate_map_cloud_source(source):
    """Raw rotating scans cannot use this map's single-pose frame transform."""
    if isinstance(source, str) and source.strip().lower() in (
        "/dynanav/lidar_rtx", "lidar_rtx", "rtx_lidar"
    ):
        raise ValueError(
            "raw RTX LiDAR scans require FAST-LIVO IMU deskew before operator mapping; "
            "one scan-start pose cannot represent every return. A correctly framed "
            "deskewed-output adapter is required, not a topic rename"
        )
    return source


def _check_source(source, forbidden, name):
    """Reject a forbidden (ground-truth) source name; return a clean name."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{name} must be a non-empty string")
    name_clean = source.strip()
    if name_clean.lower() in forbidden:
        raise ValueError(f"{name} {source!r} is a ground-truth source and is refused")
    return name_clean
