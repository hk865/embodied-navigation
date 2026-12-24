"""轮式里程计单轴速度观测，使用消息时间和速度协方差。"""

import math
import struct

import numpy as np


def decode_wheel(payload: memoryview) -> tuple[int, float, float, float]:
    """按 ROS1 nav_msgs/Odometry 布局只解码消息头、纵向轮速、偏航率和速度方差。"""
    sec, ns, size = struct.unpack_from("<3I", payload, 4)
    child_size = struct.unpack_from("<I", payload, 16 + size)[0]
    child = 20 + size
    if bytes(payload[16:16 + size]) != b"odom_combined" or bytes(payload[child:child + child_size]) != b"base_footprint":
        raise ValueError("轮式里程计坐标系与标定不一致")
    # 越过 7 个位姿分量和 36 个位姿协方差元素，直接取子坐标系中发布的速度。
    speed, yaw_rate, variance = struct.unpack_from("<d32xdd", payload, child + child_size + 43 * 8)
    if not np.isfinite([speed, yaw_rate, variance]).all() or variance < 0:
        raise ValueError("轮速、偏航率或纵向方差无效")
    return sec * 10**9 + ns, speed, yaw_rate, variance


def speed_sigma(variance: float, yaw_rate: float, lateral_arm: float) -> float:
    """采用运动时标称方差下限，转弯时将未校验横向杆臂引起的可能误差合入标准差。"""
    # 静止时发布的 1e-9 会让一个标量观测几乎锁死速度；运动档方差为 1e-3。
    return math.hypot(math.sqrt(max(variance, 1e-3)), lateral_arm * yaw_rate)
