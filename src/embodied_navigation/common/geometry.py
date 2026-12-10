from collections.abc import Sequence
import math
import numpy as np

def wrap_angle(value):
    """Wrap radians to [-pi, pi] with atan2(sin, cos); either signed pi endpoint is possible."""
    return math.atan2(math.sin(value), math.cos(value))

def quaternion_matrix(w, x, y, z):
    """3x3 rotation of an already-normalised quaternion given as separate w, x, y, z components.

    Callers keep their own validation and normalisation; this is only the shared formula."""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def pose_transform(position, quat_wxyz):
    """Validate finite XYZ and a unit WXYZ quaternion; return the 4x4 SE(3) transform."""
    try:
        xyz = np.asarray(position, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("position must contain 3 finite numbers") from error
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("position must contain 3 finite numbers")
    try:
        quaternion = np.asarray(quat_wxyz, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("quaternion_wxyz must contain 4 finite numbers") from error
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion_wxyz must contain 4 finite numbers")
    norm = float(np.linalg.norm(quaternion))
    if abs(norm - 1.0) > 1e-3:
        raise ValueError("quaternion_wxyz must be unit length within 1e-3")
    w, x, y, z = quaternion / norm
    transform = np.eye(4)
    transform[:3, :3] = quaternion_matrix(w, x, y, z)
    transform[:3, 3] = xyz
    return transform


def aabb_obb_disjoint(lo, hi, box, eps):
    """Test whether an axis-aligned box [lo, hi] and oriented box {c, h, r} are disjoint."""
    center = (lo + hi) / 2
    half = (hi - lo) / 2
    delta = box["c"] - center
    axes = [*np.eye(3), *box["r"].T]
    axes += [np.cross(a, b) for a in np.eye(3) for b in box["r"].T]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            continue
        axis = axis / norm
        radius = np.abs(axis) @ half + np.abs(axis @ box["r"]) @ box["h"]
        if abs(axis @ delta) > radius + eps:
            return True
    return False


def pose_from_xyz_yaw(xyz: Sequence[float], yaw_rad: float = 0.0) -> np.ndarray:
    """用三维位置与绕 Z 轴的航向角构造刚体位姿矩阵。"""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = float(xyz[0])
    T[1, 3] = float(xyz[1])
    T[2, 3] = float(xyz[2])
    return T
