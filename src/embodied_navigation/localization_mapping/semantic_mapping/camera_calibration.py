"""Resolve a ledger camera's optical pinhole model for reconstruction and export."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .core import validate_rigid_pose


def _calibration_value(row, supplied, key):
    if isinstance(supplied, Mapping):
        supplied = supplied.get(row["observation_id"], supplied.get(row.get("extrinsic_ver", "v1")))
    return (row.get("metadata") or {}).get(key) if supplied is None else supplied


def resolve_optical_extrinsic(row, *, T_body_cam_optical, convention, camera_height_m,
                              require_explicit_pinhole=True):
    transform = _calibration_value(row, T_body_cam_optical, "T_body_cam_optical")
    mode = convention or (row.get("metadata") or {}).get("camera_convention")
    if mode not in (None, "robotics_zup", "pinhole_optical"):
        raise ValueError(f"unsupported camera convention {mode!r}")
    if transform is None:
        if mode == "pinhole_optical":
            if require_explicit_pinhole:
                raise ValueError("pinhole_optical requires explicit T_body_cam_optical")
            transform = np.eye(4)
        else:
            transform = [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, camera_height_m], [0, 0, 0, 1]]
    return validate_rigid_pose(transform)


def resolve_camera_calibration(row, *, width, height, hfov_deg, K, **extrinsic):
    meta = row.get("metadata") or {}
    if int(meta.get("width", width)) != width or int(meta.get("height", height)) != height:
        raise ValueError("camera metadata dimensions differ from image dimensions")
    if str(meta.get("camera_model", "PINHOLE")).upper() != "PINHOLE" or any(
        np.any(meta.get(key, ())) for key in ("distortion_coefficients", "distortion_coeffs", "D")
    ) or meta.get("depth_registered") is False:
        raise ValueError("reconstruction requires rectified PINHOLE imagery and registered depth")
    matrix = _calibration_value(row, K, "K")
    if matrix is None:
        if not 0 < hfov_deg < 180:
            raise ValueError("camera horizontal FOV must be between 0 and 180 degrees")
        focal = 0.5 * width / math.tan(math.radians(hfov_deg) * 0.5)
        matrix = [[focal, 0, 0.5 * width], [0, focal, 0.5 * height], [0, 0, 1]]
    matrix = np.asarray(matrix, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0 or matrix[0, 1] or matrix[1, 0]
            or not np.array_equal(matrix[2], [0, 0, 1])):
        raise ValueError("PINHOLE requires finite intrinsics, positive focal lengths and zero skew")
    return matrix, resolve_optical_extrinsic(row, **extrinsic)
