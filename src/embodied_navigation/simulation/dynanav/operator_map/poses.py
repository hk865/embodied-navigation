from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry import quaternion_matrix

from ._common import (
    DEFAULT_BASE_FRAME,
    DEFAULT_EXTRINSIC_TOLERANCE,
    DEFAULT_MAX_PAIR_DT_S,
    DEFAULT_SENSOR_FRAME,
    _finite_float,
    _round,
)

# ---------------------------------------------------------------------------
# Quaternion and transform helpers (numpy only; no scipy dependency).
# ---------------------------------------------------------------------------


def quaternion_xyzw_from_yaw(yaw_rad):
    """Return the unit quaternion (x, y, z, w) of a yaw rotation."""
    angle = _finite_float(yaw_rad, "yaw_rad")
    return np.array(
        [0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)], dtype=float
    )


def quaternion_xyzw_from_matrix(matrix):
    """Return the unit quaternion (x, y, z, w) of a 3x3 rotation matrix."""
    rotation = np.asarray(matrix, dtype=float)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("rotation matrix must be a finite 3x3 array")
    trace = float(rotation[0, 0] + rotation[1, 1] + rotation[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    elif rotation[0, 0] >= rotation[1, 1] and rotation[0, 0] >= rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        w = (rotation[2, 1] - rotation[1, 2]) / scale
        x = 0.25 * scale
        y = (rotation[0, 1] + rotation[1, 0]) / scale
        z = (rotation[0, 2] + rotation[2, 0]) / scale
    elif rotation[1, 1] >= rotation[2, 2]:
        scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        w = (rotation[0, 2] - rotation[2, 0]) / scale
        x = (rotation[0, 1] + rotation[1, 0]) / scale
        y = 0.25 * scale
        z = (rotation[1, 2] + rotation[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        w = (rotation[1, 0] - rotation[0, 1]) / scale
        x = (rotation[0, 2] + rotation[2, 0]) / scale
        y = (rotation[1, 2] + rotation[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.array([x, y, z, w], dtype=float)
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("rotation matrix cannot be converted to a quaternion")
    return quaternion / norm


def slerp_quaternion_xyzw(start, end, alpha):
    """Spherical interpolation of (x, y, z, w) quaternions, shortest arc."""
    q_start = np.asarray(start, dtype=float)
    q_end = np.asarray(end, dtype=float)
    if q_start.shape != (4,) or q_end.shape != (4,):
        raise ValueError("quaternions must contain 4 numbers")
    if not np.isfinite(q_start).all() or not np.isfinite(q_end).all():
        raise ValueError("quaternions must contain finite numbers")
    norm_start = float(np.linalg.norm(q_start))
    norm_end = float(np.linalg.norm(q_end))
    if norm_start <= 0.0 or norm_end <= 0.0:
        raise ValueError("quaternions must have non-zero norm")
    q_start = q_start / norm_start
    q_end = q_end / norm_end
    fraction = _finite_float(alpha, "alpha")
    fraction = max(0.0, min(1.0, fraction))
    dot = float(q_start @ q_end)
    if dot < 0.0:
        q_end = -q_end
        dot = -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 1.0 - 1e-9:
        quaternion = q_start
    elif dot > 0.9995:
        quaternion = q_start + fraction * (q_end - q_start)
    else:
        angle_start = math.acos(dot)
        sine_start = math.sin(angle_start)
        angle = angle_start * fraction
        quaternion = (
            math.sin(angle_start - angle) / sine_start * q_start
            + math.sin(angle) / sine_start * q_end
        )
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("quaternion interpolation produced a zero quaternion")
    return quaternion / norm


def transform_from_position_quaternion(position, quaternion_xyzw):
    """Return the 4x4 rigid transform of a position and (x, y, z, w) quat."""
    xyz = np.asarray(position, dtype=float)
    quaternion = np.asarray(quaternion_xyzw, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("position must contain 3 finite numbers")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion_xyzw must contain 4 finite numbers")
    norm = float(np.linalg.norm(quaternion))
    if abs(norm - 1.0) > DEFAULT_EXTRINSIC_TOLERANCE:
        raise ValueError("quaternion_xyzw must be unit length within 1e-3")
    x, y, z, w = quaternion / norm
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = quaternion_matrix(w, x, y, z)
    transform[:3, 3] = xyz
    return transform


def _validate_rotation(rotation, name, tolerance=DEFAULT_EXTRINSIC_TOLERANCE):
    """Raise ValueError unless a 3x3 block is orthonormal with det +1."""
    matrix = np.asarray(rotation, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a finite 3x3 rotation")
    orthonormal_error = float(np.max(np.abs(matrix.T @ matrix - np.eye(3))))
    if orthonormal_error > tolerance:
        raise ValueError(
            f"{name} is not orthonormal within {tolerance:g} "
            f"(max |R^T R - I| = {orthonormal_error:.3g})"
        )
    determinant = float(np.linalg.det(matrix))
    if abs(determinant - 1.0) > tolerance:
        raise ValueError(
            f"{name} determinant must be +1 within {tolerance:g}, got {determinant:.6g}"
        )
    return matrix


def _as_transform(value, name="transform"):
    """Return a validated 4x4 homogeneous transform.

    Accepts a 4x4 array-like, a dict with position/translation and a
    quaternion (quaternion_xyzw, quaternion_wxyz, {x,y,z,w} or a sequence
    documented as xyzw), or a (position, quaternion) pair. Rotation
    orthonormality is not demanded here because measured estimator poses may
    be slightly noisy; the extrinsic path validates it explicitly.
    """
    if isinstance(value, dict):
        position = value.get("position", value.get("translation"))
        if position is None:
            raise ValueError(f"{name} dict must contain position or translation")
        if "quaternion_xyzw" in value:
            quaternion = value["quaternion_xyzw"]
        elif all(key in value for key in ("x", "y", "z", "w")):
            quaternion = [value["x"], value["y"], value["z"], value["w"]]
        elif "quaternion_wxyz" in value:
            w, x, y, z = value["quaternion_wxyz"]
            quaternion = [x, y, z, w]
        elif "quaternion" in value:
            quaternion = value["quaternion"]
        else:
            raise ValueError(f"{name} dict must contain a quaternion")
        return transform_from_position_quaternion(position, quaternion)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return transform_from_position_quaternion(value[0], value[1])
    try:
        matrix = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a 4x4 homogeneous transform") from error
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a 4x4 homogeneous transform")
    if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    return np.array(matrix, dtype=float, copy=True)


class Extrinsic:
    """Explicit, validated sensor->base extrinsic.

    The transform maps a point expressed in the sensor frame to the base
    frame: p_base = T_base_sensor @ p_sensor. It must be supplied by the
    caller; this class never guesses a camera mount, never drops a rotation
    and never treats a yaw-only assumption as a calibration.
    """

    def __init__(
        self,
        transform=None,
        *,
        translation=None,
        quaternion_xyzw=None,
        sensor_frame=DEFAULT_SENSOR_FRAME,
        base_frame=DEFAULT_BASE_FRAME,
        tolerance=DEFAULT_EXTRINSIC_TOLERANCE,
    ):
        if transform is None:
            if translation is None or quaternion_xyzw is None:
                raise ValueError(
                    "extrinsic_missing: sensor->base extrinsic requires a 4x4 "
                    "transform or translation plus quaternion_xyzw"
                )
            transform = transform_from_position_quaternion(
                translation, quaternion_xyzw
            )
        matrix = _as_transform(transform, "extrinsic")
        _validate_rotation(matrix[:3, :3], "extrinsic rotation", tolerance)
        if not isinstance(sensor_frame, str) or not sensor_frame.strip():
            raise ValueError("sensor_frame must be a non-empty string")
        if not isinstance(base_frame, str) or not base_frame.strip():
            raise ValueError("base_frame must be a non-empty string")
        if sensor_frame.strip() == base_frame.strip():
            raise ValueError("sensor_frame and base_frame must differ")
        self._matrix = np.array(matrix, dtype=float, copy=True)
        self._matrix.setflags(write=False)
        self.sensor_frame = sensor_frame.strip()
        self.base_frame = base_frame.strip()
        self.sha256 = hashlib.sha256(
            np.ascontiguousarray(self._matrix, dtype="<f8").tobytes()
        ).hexdigest()

    @property
    def matrix(self):
        """Return a writable copy of the sensor->base transform."""
        return np.array(self._matrix, dtype=float, copy=True)

    @property
    def inverse(self):
        """Return the base->sensor inverse transform."""
        rotation = self._matrix[:3, :3]
        translation = self._matrix[:3, 3]
        inverse = np.eye(4, dtype=float)
        inverse[:3, :3] = rotation.T
        inverse[:3, 3] = -(rotation.T @ translation)
        return inverse

    def to_dict(self):
        """Return a JSON-friendly description of the calibration."""
        return {
            "sensor_frame": self.sensor_frame,
            "base_frame": self.base_frame,
            "matrix": self.matrix.tolist(),
            "sha256": self.sha256,
        }

    def __repr__(self):
        return (
            f"Extrinsic(sensor_frame={self.sensor_frame!r}, "
            f"base_frame={self.base_frame!r}, sha256={self.sha256[:12]!r}...)"
        )


@dataclass(frozen=True)
class PairingResult:
    """Outcome of pairing one cloud stamp with the measured pose stream."""

    ok: bool
    pose: object
    query_stamp_s: float
    used_pose_stamp_s: object
    dt_s: object
    interpolated: bool
    reason: object
    bracket_stamps: object = None

    def as_dict(self):
        return {
            "ok": self.ok,
            "query_stamp_s": _round(self.query_stamp_s),
            "used_pose_stamp_s": _round(self.used_pose_stamp_s),
            "dt_s": _round(self.dt_s),
            "interpolated": self.interpolated,
            "reason": self.reason,
            "bracket_stamps": (
                None
                if self.bracket_stamps is None
                else [_round(self.bracket_stamps[0]), _round(self.bracket_stamps[1])]
            ),
        }


class PosePairer:
    """Nearest-neighbour / linear-and-slerp pose pairing in stamp time.

    Samples are (stamp_s, pose) pairs of measured estimator poses. For a
    query stamp the pairer returns the nearest pose within max_pair_dt_s;
    when the two bracketing samples are both within the bound it linearly
    interpolates the position and spherically interpolates the rotation.
    Beyond the bound it returns None (pair_pose) / a failed PairingResult with
    reason="pairing_gap". In both cases the used sample stamp, the query stamp
    and the signed dt = used - query are recorded so a caller can see *why* a
    frame was rejected instead of silently using the nearest pose.

    dt_s is used_pose_stamp_s - query_stamp_s: positive means the pose is
    newer than the cloud. The pairing gate uses abs(dt_s) <= max_pair_dt.
    """

    def __init__(self, max_pair_dt_s=DEFAULT_MAX_PAIR_DT_S, samples=None):
        self.max_pair_dt_s = _finite_float(max_pair_dt_s, "max_pair_dt_s")
        if self.max_pair_dt_s <= 0.0:
            raise ValueError("max_pair_dt_s must be positive")
        self._stamps = []
        self._poses = []
        self._last = PairingResult(
            False, None, float("nan"), None, None, False, "no_pose", None
        )
        if samples is not None:
            self.extend(samples)

    def __len__(self):
        return len(self._stamps)

    @property
    def stamps(self):
        """Return the sorted sample stamps as a float64 array."""
        return np.asarray(self._stamps, dtype=float)

    @property
    def last_pairing(self):
        """Return the most recent pairing outcome."""
        return self._last

    def add(self, stamp_s, pose):
        """Add one measured pose sample; out-of-order stamps stay sorted."""
        stamp = _finite_float(stamp_s, "pose stamp")
        transform = _as_transform(pose, "pose")
        position = bisect_right(self._stamps, stamp)
        self._stamps.insert(position, stamp)
        self._poses.insert(position, transform)
        return None

    def extend(self, samples):
        """Add an iterable of (stamp_s, pose) pairs or sample dicts."""
        for sample in samples:
            if isinstance(sample, dict):
                self.add(sample["stamp_s"], sample["pose"])
            else:
                stamp, pose = sample
                self.add(stamp, pose)
        return None

    def _record(self, result):
        self._last = result
        return result

    def preview(self, query_stamp_s):
        """Return the pairing outcome for a query without keeping it recorded.

        Runs exactly the same pairing algorithm as pair(); only the stored
        last_pairing is rolled back, so a caller can ask whether a cloud would pair
        without mutating the pairer or any map state.
        """
        previous = self._last
        try:
            return self.pair(query_stamp_s)
        finally:
            self._last = previous

    def pair(self, query_stamp_s):
        """Return the full pairing outcome for a query stamp."""
        query = _finite_float(query_stamp_s, "query stamp")
        stamps = np.asarray(self._stamps, dtype=float)
        if stamps.size == 0:
            return self._record(
                PairingResult(False, None, query, None, None, False, "no_pose", None)
            )
        position = int(np.searchsorted(stamps, query, side="left"))
        lower = position - 1 if position > 0 else None
        upper = position if position < stamps.size else None
        candidates = [index for index in (lower, upper) if index is not None]
        nearest = min(candidates, key=lambda index: (abs(stamps[index] - query), index))
        nearest_dt = float(stamps[nearest] - query)
        if lower is not None and upper is not None:
            lower_dt = abs(float(stamps[lower] - query))
            upper_dt = abs(float(stamps[upper] - query))
            if lower_dt <= self.max_pair_dt_s and upper_dt <= self.max_pair_dt_s:
                span = float(stamps[upper] - stamps[lower])
                if span > 0.0:
                    alpha = (query - float(stamps[lower])) / span
                    if 1e-9 < alpha < 1.0 - 1e-9:
                        pose = _interpolate_pose(
                            self._poses[lower], self._poses[upper], alpha
                        )
                        return self._record(
                            PairingResult(
                                True,
                                pose,
                                query,
                                float(stamps[nearest]),
                                nearest_dt,
                                True,
                                None,
                                (float(stamps[lower]), float(stamps[upper])),
                            )
                        )
        if abs(nearest_dt) <= self.max_pair_dt_s:
            return self._record(
                PairingResult(
                    True,
                    np.array(self._poses[nearest], dtype=float, copy=True),
                    query,
                    float(stamps[nearest]),
                    nearest_dt,
                    False,
                    None,
                    None,
                )
            )
        return self._record(
            PairingResult(
                False,
                None,
                query,
                float(stamps[nearest]),
                nearest_dt,
                False,
                "pairing_gap",
                None,
            )
        )

    def pair_pose(self, query_stamp_s):
        """Return the paired 4x4 pose or None when the pairing gap is too wide."""
        result = self.pair(query_stamp_s)
        return result.pose if result.ok else None


def _interpolate_pose(start, end, alpha):
    """Linear position and slerp rotation between two 4x4 poses."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    position = (1.0 - alpha) * start[:3, 3] + alpha * end[:3, 3]
    q_start = quaternion_xyzw_from_matrix(start[:3, :3])
    q_end = quaternion_xyzw_from_matrix(end[:3, :3])
    quaternion = slerp_quaternion_xyzw(q_start, q_end, alpha)
    return transform_from_position_quaternion(position, quaternion)


def _as_extrinsic(value):
    """Coerce an Extrinsic / 4x4 / dict into an Extrinsic, refusing absence."""
    if value is None:
        raise ValueError(
            "extrinsic_missing: an explicit sensor->base extrinsic is required"
        )
    if isinstance(value, Extrinsic):
        return value
    return Extrinsic(value)
