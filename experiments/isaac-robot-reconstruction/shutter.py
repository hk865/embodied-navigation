"""核对多频率 RTX 相机。渲染位姿关键点、曝光射线与所报光轴深度可能在三个不同的参考系。"""

from __future__ import annotations

import numpy as np

from scipy.spatial.transform import Rotation, Slerp
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_PERIOD_NS, COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS,
)


def exposure_pose(poses, i):
    """本次同频相机和雷达按原生渲染关键点插值。第一个静止窗口向前常值延拓。"""
    if not i:
        return poses[0]
    weight = 1-COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS/COMPLETE_SCAN_PERIOD_NS
    # 接近单位旋转时也保持恒角速率，避免长焦远墙上积累可测的像素误差。
    pair = poses[i-1:i+1]
    pose = (1.-weight)*pair[0] + weight*pair[1]
    pose[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(pair[:, :3, :3]))(weight).as_matrix()
    return pose


def convert_depth(measured, rays, at_exposure, at_readout):
    """对 z_readout = (R · ray)_z × z_exposure + t_z 逐像素反解。只供深度核验。"""
    row = (np.linalg.inv(at_readout) @ at_exposure)[2]
    valid = measured > 0
    z = np.zeros(measured.shape, dtype=np.float32)
    z[valid] = (measured[valid]-row[3])/(rays[valid] @ row[:3])
    return z
