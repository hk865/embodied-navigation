from __future__ import annotations

import hashlib

import numpy as np

from embodied_navigation.common.geometry.pose_buffer import (
    PairingResult, PoseBuffer as PosePairer, interpolate_pose,
)
from embodied_navigation.common.geometry.rigid import (
    DEFAULT_EXTRINSIC_TOLERANCE, as_transform, inverse_transform,
    quaternion_xyzw_from_matrix, quaternion_xyzw_from_yaw, slerp_quaternion_xyzw,
    transform_from_position_quaternion, validate_rotation,
)
from ._common import DEFAULT_BASE_FRAME, DEFAULT_SENSOR_FRAME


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
        matrix = as_transform(transform, "extrinsic")
        validate_rotation(matrix[:3, :3], "extrinsic rotation", tolerance)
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
        """返回基座到传感器的逆变换。"""
        return inverse_transform(self._matrix)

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


def as_extrinsic(value):
    """Coerce an Extrinsic / 4x4 / dict into an Extrinsic, refusing absence."""
    if value is None:
        raise ValueError(
            "extrinsic_missing: an explicit sensor->base extrinsic is required"
        )
    if isinstance(value, Extrinsic):
        return value
    return Extrinsic(value)
