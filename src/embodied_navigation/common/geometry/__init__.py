"""跨平台共用的位姿、相机和距离计算。"""

from .camera import PinholeCamera
from .pose_buffer import PoseBuffer
from .rigid import (
    SE3,
    SO3,
    aabb_obb_disjoint,
    point_to_segment_dist_2d,
    pose_from_xyz_yaw,
    pose_transform,
    quaternion_matrix,
    slerp_quaternion_xyzw,
    transform_points,
    wrap_angle,
)

SLERP = slerp_quaternion_xyzw
