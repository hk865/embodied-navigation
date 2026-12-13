"""按采集顺序以相邻 RGB-D 帧估计位姿，输出首帧基座坐标系中的米制轨迹。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import PinholeCamera, transform_points
from embodied_navigation.common.geometry.rigid import as_transform, validate_rotation
from embodied_navigation.localization_mapping.backend.registration import icp_point_to_plane
from embodied_navigation.localization_mapping.backend.trajectory_metrics import align_umeyama_se3


@dataclass(frozen=True)
class DepthCalibration:
    """相对基座的光学外参与水平视场角，来自创建传感器时的冻结配置。"""

    T_body_camera: tuple = ((0., 0., 1., 0.), (-1., 0., 0., 0.),
                            (0., -1., 0., 0.88), (0., 0., 0., 1.))
    hfov_deg: float = 90.0

    def __post_init__(self):
        matrix = as_transform(self.T_body_camera, "T_body_camera")
        validate_rotation(matrix[:3, :3], "T_body_camera")
        if not 0 < self.hfov_deg < 180:
            raise ValueError("invalid camera field of view")
        object.__setattr__(self, "T_body_camera", tuple(tuple(row) for row in matrix))

    @classmethod
    def floor_visible_unprivileged(cls) -> "DepthCalibration":
        """返回无特权离散执行用的下地面可见相机标定，保证全向偏航下足印与前向一步地面均在视域内。"""
        base = cls()
        matrix = [list(row) for row in base.T_body_camera]
        matrix[0][3] = -0.25
        return cls(T_body_camera=tuple(tuple(row) for row in matrix), hfov_deg=160.0)

    def camera(self, shape):
        height, width = shape[:2]
        focal = 0.5 * width / math.tan(math.radians(self.hfov_deg) * 0.5)
        return PinholeCamera(focal, focal, (width - 1) / 2, (height - 1) / 2)

    def point_image(self, depth, stride=1):
        """保留采样像素邻接关系，以便同时求支撑法向与配准点。"""
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[2] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2 or min(depth.shape) < 2:
            raise ValueError("invalid depth image")
        v, u = np.mgrid[:depth.shape[0]:stride, :depth.shape[1]:stride]
        d = depth[v, u]
        d = np.where(np.isfinite(d) & (d > 0.05) & (d <= 10.), d, np.nan)
        return transform_points(np.asarray(self.T_body_camera), self.camera(depth.shape).backproject(u, v, d))


class RGBDOdometry:
    """动作只给配准初值，未获得可用配准时停止推进里程。"""

    def __init__(self, calibration=DepthCalibration()):
        self.calibration = calibration
        self.reset()

    def reset(self):
        self.T_episode_body = np.eye(4)
        self.capture_id = -1
        self.tracking = False
        self._cloud = None
        self._colors = None

    def _register_color(self, cloud, colors, initial):
        """在动作初值邻域内联合颜色与米制位置求互近邻，再剔除大残差。"""
        if min(len(cloud), len(self._cloud)) < 24 or np.max(np.std(colors, axis=0)) < 0.05:
            return None
        transformed = transform_points(initial, cloud)
        source = np.column_stack((transformed, 1.5 * colors))
        target = np.column_stack((self._cloud, 1.5 * self._colors))
        distances, matches = cKDTree(target).query(source)
        _, reverse = cKDTree(source).query(target)
        good = (distances < 0.25) & (reverse[matches] == np.arange(len(matches)))
        if np.sum(good) < max(24, len(cloud) * 0.20):
            return None
        xyz, refs = cloud[good], self._cloud[matches[good]]
        for _ in range(3):
            R, t = align_umeyama_se3(xyz, refs)
            error = np.linalg.norm(xyz @ R.T + t - refs, axis=1)
            mask = error <= min(0.10, max(0.02, np.median(error) * 2.))
            if mask.sum() < 24:
                return None
            xyz, refs = xyz[mask], refs[mask]
        if np.median(np.linalg.norm(xyz @ R.T + t - refs, axis=1)) > 0.035:
            return None
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = R, t
        return out

    def update(self, capture_id, rgb, depth, action_prior=None):
        """重复采集幂等，倒序帧拒绝；所有观测均用实际光学外参反投影。"""
        if capture_id < self.capture_id:
            raise ValueError("out of order RGB-D capture")
        if capture_id == self.capture_id:
            return self.tracking
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[:2] != depth.shape[:2]:
            raise ValueError("RGB-D dimensions disagree")
        # 广角标定按更高采样密度保持边缘几何与法向稳定；常规视场保持原 72 格采样。
        target_grid = 72 if self.calibration.hfov_deg <= 100.0 else 144
        stride = max(1, math.ceil(max(depth.shape[:2]) / target_grid))
        points = self.calibration.point_image(depth, stride=stride)
        valid = np.isfinite(points).all(axis=2)
        cloud = points[valid]
        colors = rgb[::stride, ::stride, :3][valid].astype(float) / 255.
        self.capture_id = capture_id
        prior = np.eye(4) if action_prior is None else action_prior
        if self._cloud is None:
            self.tracking = len(cloud) >= 24
        elif self.tracking:
            relative = None
            if len(cloud) >= 24:
                if np.array_equal(cloud, self._cloud) and np.array_equal(colors, self._colors):
                    relative = np.eye(4)
                else:
                    reg = icp_point_to_plane(cloud, self._cloud, prior, iterations=18,
                                             max_correspondence_m=0.30, voxel_m=0.07)
                    if reg.converged and reg.fitness >= 0.45 and reg.rmse_m <= 0.065:
                        relative = reg.T_target_source
                    else:
                        relative = self._register_color(cloud, colors, prior)
            self.tracking = relative is not None
            if self.tracking:
                self.T_episode_body = self.T_episode_body @ relative
        if self.tracking:
            self._cloud, self._colors = cloud, colors
        return self.tracking
