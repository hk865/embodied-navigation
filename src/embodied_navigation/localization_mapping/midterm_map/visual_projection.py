"""按原始点序投影实测回波，近表面之外的空间保持未知。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.perception.dynamic_track_estimator import _build_static_zbuffer


def project_inside(
    points_odom: np.ndarray, camera: PinholeCamera, T_cam_odom: np.ndarray,
    shape: tuple[int, int], border: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回浮点像素、光轴深度及可采样标记，保留原始点序。"""
    h, w = shape
    xyz = transform_points(T_cam_odom, points_odom)
    front = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)
    uv = np.full((len(xyz), 2), np.nan)
    uv[front] = camera.project(xyz[front])
    inside = (
        front & (uv[:, 0] >= border) & (uv[:, 0] <= w - 1 - border)
        & (uv[:, 1] >= border) & (uv[:, 1] <= h - 1 - border)
    )
    return uv, xyz[:, 2], inside


def nearest_depth(
    points_odom: np.ndarray, camera: PinholeCamera, T_cam_odom: np.ndarray, shape: tuple[int, int],
) -> np.ndarray:
    """复用已有深度缓冲，只记录本像素的第一回波，不推断旁边像素的可见性。"""
    intrinsics = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])
    return _build_static_zbuffer(
        points_odom, T_cam_odom[:3, :3], T_cam_odom[:3, 3], intrinsics, shape,
        min_depth_m=0.0, occlusion_grid_px=1,
    )


def visible_returns(
    points_odom: np.ndarray, valid: np.ndarray, camera: PinholeCamera, T_cam_odom: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    """冻结图像可见子集，逐像素按光轴深度取最近实测点，后续光流质量不得影响分母。"""
    uv, depth, inside = project_inside(points_odom, camera, T_cam_odom, shape)
    ids = np.flatnonzero(valid & inside)
    zbuf = nearest_depth(points_odom[ids], camera, T_cam_odom, shape)
    u, v = np.rint(uv[ids]).astype(np.intp).T
    visible = np.zeros(len(valid), dtype=bool)
    visible[ids] = depth[ids] <= zbuf[v, u]
    return visible
