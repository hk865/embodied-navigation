"""刚体变换、四元数与空间距离的公共数值计算。"""

from collections.abc import Sequence
import math

import numpy as np

DEFAULT_EXTRINSIC_TOLERANCE = 1e-3


def wrap_angle(value):
    """将弧度规约到负 π 至正 π。"""
    return math.atan2(math.sin(value), math.cos(value))


def quaternion_matrix(w, x, y, z):
    """由已归一化的四元数分量构造旋转矩阵。"""
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def pose_transform(position, quat_wxyz):
    """校验位置与单位四元数，构造刚体变换。"""
    return _pose_from_quaternion(position, quat_wxyz, "wxyz")


def _pose_from_quaternion(position, quat, order):
    try:
        xyz = np.asarray(position, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("position must contain 3 finite numbers") from error
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("position must contain 3 finite numbers")
    try:
        quaternion = np.asarray(quat, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"quaternion_{order} must contain 4 finite numbers") from error
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError(f"quaternion_{order} must contain 4 finite numbers")
    norm = float(np.linalg.norm(quaternion))
    if abs(norm - 1.0) > DEFAULT_EXTRINSIC_TOLERANCE:
        raise ValueError(f"quaternion_{order} must be unit length within 1e-3")
    if order == "xyzw":
        quaternion = quaternion[[3, 0, 1, 2]]
    w, x, y, z = quaternion / norm
    transform = np.eye(4)
    transform[:3, :3] = quaternion_matrix(w, x, y, z)
    transform[:3, 3] = xyz
    return transform


def aabb_obb_disjoint(lo, hi, box, eps):
    """用分离轴判断轴对齐盒与有向盒是否分离。"""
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


def transform_points(T_a_b: np.ndarray, points_b: np.ndarray) -> np.ndarray:
    """将一批点从坐标系 b 变换到坐标系 a。"""
    return points_b @ T_a_b[:3, :3].T + T_a_b[:3, 3]


def finite_float(value, name):
    """将有限数值转为浮点数。"""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def rounded(value, digits=6):
    """舍入回执中的浮点数并保留空值。"""
    if value is None:
        return None
    return round(float(value), digits)


def quaternion_xyzw_from_yaw(yaw_rad):
    """从航向角生成按 xyzw 排列的单位四元数。"""
    angle = finite_float(yaw_rad, "yaw_rad")
    return np.array(
        [0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)], dtype=float
    )


def quaternion_xyzw_from_matrix(matrix):
    """将旋转矩阵转换为按 xyzw 排列的单位四元数。"""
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
    """沿最短弧在两个四元数之间做球面插值。"""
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
    fraction = finite_float(alpha, "alpha")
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
    """由平移和 xyzw 单位四元数构造刚体变换。"""
    return _pose_from_quaternion(position, quaternion_xyzw, "xyzw")


def validate_rotation(rotation, name, tolerance=DEFAULT_EXTRINSIC_TOLERANCE):
    """检查旋转矩阵正交性与行列式。"""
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


def as_transform(value, name="transform"):
    """解析矩阵或位姿字段，检查齐次末行并返回副本。"""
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


def point_to_segment_dist_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    norm2 = dx * dx + dy * dy
    if norm2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / norm2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def inverse_transform(T):
    """对已经校验过的刚体变换求逆。"""
    inverse = np.eye(4)
    inverse[:3, :3] = T[:3, :3].T
    inverse[:3, 3] = -(inverse[:3, :3] @ T[:3, 3])
    return inverse


def rotation_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """两个旋转之间的测地角，单位为弧度。"""
    return float(np.arccos(np.clip((np.trace(R_a.T @ R_b) - 1.0) * 0.5, -1.0, 1.0)))


def pose_difference(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """返回相对变换的平移距离和旋转角。"""
    delta = inverse_transform(A) @ B
    return float(np.linalg.norm(delta[:3, 3])), rotation_angle(A[:3, :3], B[:3, :3])


class SO3:
    """三维旋转，矩阵按主动旋转约定作用于列向量。"""

    def __init__(self, matrix):
        self.matrix = validate_rotation(matrix, "rotation").copy()
        self.matrix.setflags(write=False)

    def inverse(self):
        return SO3(self.matrix.T)

    @classmethod
    def exp(cls, phi):
        from .lie import so3_exp
        return cls(so3_exp(phi))

    def log(self):
        from .lie import so3_log
        return so3_log(self.matrix.copy())

    def compose(self, other):
        return SO3(self.matrix @ other.matrix)


class SE3:
    """平移与旋转组成的刚体变换。"""

    def __init__(self, matrix):
        self.matrix = as_transform(matrix)
        validate_rotation(self.matrix[:3, :3], "rotation")
        self.matrix.setflags(write=False)

    def inverse(self):
        return SE3(inverse_transform(self.matrix))

    @classmethod
    def exp(cls, xi):
        from .lie import se3_exp
        return cls(se3_exp(xi))

    def log(self):
        from .lie import se3_log
        return se3_log(self.matrix.copy())

    def compose(self, other):
        return SE3(self.matrix @ other.matrix)

    def apply(self, points):
        return transform_points(self.matrix, np.asarray(points))
