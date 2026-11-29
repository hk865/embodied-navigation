"""Shared schema constants, GPU lock, and geometry/path helpers for offline_recon_assets."""

from __future__ import annotations

import math
from pathlib import Path
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.pose_graph import invert

OFFLINE_RECON_MANIFEST_SCHEMA = "embodied_navigation.offline_recon_assets.v1"
PROTOTYPE_LIBRARY_SCHEMA = "embodied_navigation.object_prototype_library.v1"
PBR_BUNDLE_SCHEMA = "embodied_navigation.pbr_asset_bundle.v1"
COLMAP_MANIFEST_SCHEMA = "embodied_navigation.colmap_export.v1"

HUNYUAN3D_VRAM_BUDGET_LIMIT_GB = 14.0
TWODGS_VRAM_BUDGET_LIMIT_GB = 16.0

_GPU_SERIAL_LOCK = threading.Lock()


def _to_world(points_local: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return pts @ T_world_local[:3, :3].T + T_world_local[:3, 3]


def _to_local(points_world: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    T_lw = invert(T_world_local)
    return pts @ T_lw[:3, :3].T + T_lw[:3, 3]


def _rot_z(yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _robotics_zup_to_optical_extrinsic(camera_height_m: float) -> np.ndarray:
    """Exact ``T_body_cam_optical`` matching ``backproject_depth_16bit_to_points(..., 'robotics_zup')``."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T[:3, 3] = np.array([0.0, 0.0, float(camera_height_m)], dtype=np.float64)
    return T


def _matrix_to_colmap_qvec_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 SO(3) rotation matrix to canonical unit ``[qw, qx, qy, qz]``."""
    quat_xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    qw, qx, qy, qz = float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (qw, qx, qy, qz)


def _assert_relative_path_text(rel: str | Path, name: str = "path") -> str:
    text = str(rel).replace("\\", "/")
    if not text or text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"{name} must be a relative path without drive/root prefix: {rel!r}")
    if ".." in Path(text).parts:
        raise ValueError(f"{name} must not escape bundle root via '..': {rel!r}")
    return text
