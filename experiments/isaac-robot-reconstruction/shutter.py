"""核对多频率 RTX 相机。渲染位姿关键点、曝光射线与所报光轴深度可能在三个不同的参考系。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.observations import exposure_pose

__all__ = (
    "convert_depth", "exposure_pose",
)


def convert_depth(measured, rays, at_exposure, at_readout):
    """对 z_readout = (R · ray)_z × z_exposure + t_z 逐像素反解。只供深度核验。"""
    row = (np.linalg.inv(at_readout) @ at_exposure)[2]
    valid = measured > 0
    z = np.zeros(measured.shape, dtype=np.float32)
    z[valid] = (measured[valid]-row[3])/(rays[valid] @ row[:3])
    return z
