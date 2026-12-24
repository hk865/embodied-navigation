"""将相邻两帧的彩深观测转换为后一帧惯导系速度及标准差。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import transform_points, validate_rotation


def corner_quality(xx, xy, yy):
    """结构张量最小特征值至少为 9，且不低于最大值的 5%，排除平坦区和单边缘。"""
    gap = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    small = (xx + yy - gap) / 2
    return (small >= 9) & (small >= 0.05 * (xx + yy - small))


def select_pixels(gray: np.ndarray, depth_mm: np.ndarray) -> np.ndarray:
    """逐格选取梯度能量最大的有效角点，排除深度空洞和前后景交界。"""
    import cv2

    def local(image):
        """计算五像素方窗均值。"""
        return cv2.blur(image, (5, 5))

    intensity = gray.astype(np.float32)
    gx = cv2.Sobel(intensity, -1, 1, 0, scale=0.125)
    gy = cv2.Sobel(intensity, -1, 0, 1, scale=0.125)
    xx, xy, yy = local(gx * gx), local(gx * gy), local(gy * gy)
    contrast = local(intensity * intensity) - local(intensity) ** 2
    lo, hi = cv2.erode(depth_mm, None), cv2.dilate(depth_mm, None)
    valid = (lo >= 500) & (hi <= 8000) & (hi - lo <= 150) & (contrast >= 49)
    valid[:10] = valid[-10:] = False
    valid[:, :10] = valid[:, -10:] = False
    energy = np.where(valid & corner_quality(xx, xy, yy), xx + yy, 0)
    # 补齐不满十六像素的边缘格，补零位置不可能入选。
    h, w = energy.shape
    grid = np.pad(energy, ((0, -h % 16), (0, -w % 16)))
    cols = grid.shape[1] // 16
    score = grid.reshape(-1, 16, cols, 16).transpose(0, 2, 1, 3).reshape(-1, 256)
    idx = score.argmax(axis=1)
    peak = score[np.arange(len(idx)), idx]
    good = np.flatnonzero(peak > 0)
    top = good[np.argsort(-peak[good])[:160]]
    x, y = (top % cols) * 16 + idx[top] % 16, (top // cols) * 16 + idx[top] // 16
    return np.column_stack([x, y]).astype(np.float32)


class RgbdVelocity:
    """从已标定的彩深相机得到短时速度，不读轨迹或未来帧。"""

    def __init__(self, camera: PinholeCamera, rotation_body_camera, camera_origin_body):
        """外参将光学坐标转至惯导坐标，光心平移单位为米。"""
        self.camera = camera
        self.intrinsic = np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]], float)
        self.rotation = validate_rotation(rotation_body_camera, "rotation_body_camera")
        self.lever = self.rotation.T @ np.asarray(camera_origin_body, float)

    def body_velocity(self, rotation, translation, dt):
        """从静态点前帧至后帧变换求惯导原点速度，扣除转动杆臂效应。"""
        lever = (rotation - np.eye(3)) @ self.lever
        return self.rotation @ (lever - translation.reshape(3)) / dt

    def velocity_sigma(self, jacobian, d_rotation, error, dt):
        """把重投影的联合位姿不确定度传播至速度，返回最弱轴标准差。"""
        d_arm = d_rotation.reshape(3, 3, 3) @ self.lever
        transform = self.rotation @ np.column_stack([d_arm.T, -np.eye(3)]) / dt
        j = jacobian[:, :6]
        try:
            cov = transform @ np.linalg.solve(j.T @ j, transform.T)
        except np.linalg.LinAlgError:
            return np.inf
        # 沿用已验证的开发参数，考虑光流和深度的相关误差及运动采样误差。
        return float(np.sqrt(0.08**2 + (2 * max(0.6, error))**2 * np.linalg.eigvalsh(cov)[-1]))

    def estimate_motion(self, xyz, uv, dt, *, surface=None, T_map_camera=None):
        """前帧光学系点对应当前像素。若有冻结面，在抽样前逐束核验首交材质和深度。"""
        if not 0 < dt <= 0.2:
            return None
        if surface is not None:
            if T_map_camera is None:
                raise ValueError("光路校验需要前帧光学坐标至冻结地图的变换")
            valid = surface.camera_anchor_mask(T_map_camera[:3, 3], transform_points(T_map_camera, xyz))
            xyz, uv = xyz[valid], uv[valid]
        if len(xyz) < 12:
            return None
        import cv2

        ok, rot, shift, ids = cv2.solvePnPRansac(
            xyz, uv, self.intrinsic, None, iterationsCount=100, reprojectionError=2.0,
            confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or len(ids) < max(12, 0.5 * len(xyz)):
            return None
        xyz, uv = xyz[ids.ravel()], uv[ids.ravel()]
        rot, shift = cv2.solvePnPRefineLM(xyz, uv, self.intrinsic, None, rot, shift)
        rotation, derivative = cv2.Rodrigues(rot)
        if np.any(xyz @ rotation[2] + shift[2, 0] <= 0):
            return None
        pixels, jac = cv2.projectPoints(xyz, rot, shift, self.intrinsic, None)
        error = float(np.sqrt(np.mean((pixels.reshape(-1, 2) - uv) ** 2)))
        sigma = self.velocity_sigma(jac, derivative, error, dt)
        if not np.isfinite(sigma) or sigma > 0.6 or error > 1.5:
            return None
        return self.body_velocity(rotation, shift, dt), sigma, len(ids), error

    def measure(self, previous, depth_mm, current, dt, *, surface=None, T_map_camera=None):
        """以同戳的前帧灰度、毫米深度和当前灰度做双向光流，不使用当前深度或下一帧。"""
        import cv2

        points = select_pixels(previous, depth_mm)
        if len(points) < 12:
            return None
        settings = dict(winSize=(21, 21), maxLevel=2)
        new, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, **settings)
        old, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, new, None, **settings)
        height, width = current.shape
        inside = ((new >= 10) & (new < [width - 10, height - 10])).all(axis=1)
        keep = (forward & backward).ravel().astype(bool) & inside & (np.linalg.norm(old - points, axis=1) <= 1)
        x, y = points[keep].astype(int).T
        xyz = self.camera.backproject(x, y, depth_mm[y, x] * 0.001)
        return self.estimate_motion(xyz, new[keep].astype(float), dt, surface=surface, T_map_camera=T_map_camera)
