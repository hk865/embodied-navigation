"""只读的切向运动证据。逐点比较图块观测位移和固定世界点的预期位移。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from .visual_projection import nearest_depth, project_inside


@dataclass(frozen=True)
class FlowConfig:
    """十赫兹相机的短、长时间差和图块质量约束，距离单位米，像素速度单位像素每秒。"""

    long_gap_s: float = 0.3
    gap_tolerance_s: float = 0.025
    short_gap_s: float = 0.1
    window_px: int = 15
    pyramid_levels: int = 3
    fb_limit_px: float = 1.0
    min_zncc: float = 0.80
    min_speed_px_s: float = 5.0
    min_direction_cos: float = 0.85
    depth_radius_px: int = 5
    depth_tolerance_m: float = 0.10
    radial_speed_m_s: float = 1.5


@dataclass(frozen=True)
class MotionEvidence:
    """所有数组按输入点序排列。拒判点不能解释成静态，残差仅在已核验点有效。"""

    checked: np.ndarray
    motion: np.ndarray
    raw_motion: np.ndarray
    residual_px: np.ndarray


@dataclass(frozen=True)
class PatchView:
    """同一曝光时刻的灰度图、相机外姿与光轴深度，像素坐标以数组下标为中心。"""

    stamp_ns: int
    gray: np.ndarray
    T_cam_odom: np.ndarray
    depth: np.ndarray


def centered_patches(gray, uv, radius=3):
    """双线性取样小图块并去掉直流分量，按行计算亮度归一化相关。"""
    import cv2

    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    block = cv2.remap(
        gray, uv[:, :1] + x.ravel(), uv[:, 1:] + y.ravel(), cv2.INTER_LINEAR,
    ).astype(np.float32)
    return block - block.mean(axis=1, keepdims=True)


def _correlated(first, second, minimum):
    dot = np.einsum("ij,ij->i", first, second)
    norm = np.sqrt(np.einsum("ij,ij->i", first, first) * np.einsum("ij,ij->i", second, second))
    return (norm > 0) & (dot >= minimum * norm)


def _consistent(short, long, dt_short, dt_long, cfg):
    """仅接受短长两次均有显著位移、方向一致的同一点，不向同簇或邻点扩张。"""
    a = np.linalg.norm(short, axis=1)
    b = np.linalg.norm(long, axis=1)
    return (
        (a >= cfg.min_speed_px_s * dt_short) & (b >= cfg.min_speed_px_s * dt_long)
        & (np.einsum("ij,ij->i", short, long) >= cfg.min_direction_cos * a * b)
    )


class VisualMotionProbe:
    """用当前实测回波向历史两帧回查。只缓存过去的灰度、深度和位姿，不接触动静标签。"""

    def __init__(self, camera: PinholeCamera, config: FlowConfig = FlowConfig()):
        self.camera = camera
        self.config = config
        self._history: deque[PatchView] = deque()

    def track_static_patches(self, gray, points, uv, eligible, previous: PatchView):
        """直接比较指定视角，不读写动态跟踪队列。固定面无径向速度容差。"""
        return self._track(gray, points, uv, eligible, previous, dt=0.)

    def _track(self, gray, points, uv, eligible, previous, dt):
        """以静态重投影初始化金字塔光流，依次检查往返、观测支撑、遮挡和纹理。"""
        import cv2

        cfg = self.config
        border = cfg.window_px // 2
        projected, depth, available = project_inside(
            points, self.camera, previous.T_cam_odom, previous.gray.shape, border,
        )
        ids = np.flatnonzero(eligible & available)
        raw = np.zeros_like(uv)
        residual = np.zeros_like(uv)
        passed = np.zeros(len(points), dtype=bool)
        if not len(ids):
            return passed, raw, residual
        # 只比较有实测前景的射线，不允许把当前点投到历史遮挡物后面。
        u, v = np.rint(projected[ids]).astype(np.intp).T
        ids = ids[depth[ids] <= previous.depth[v, u] + cfg.depth_tolerance_m]
        if not len(ids):
            return passed, raw, residual
        origin = np.ascontiguousarray(uv[ids], dtype=np.float32)
        seed = np.ascontiguousarray(projected[ids], dtype=np.float32)
        # 与 9954ff5 的双向跟踪共用往返误差约束。这里使用激光点，初值来自已冻结的位姿。
        options = dict(winSize=(cfg.window_px, cfg.window_px), maxLevel=cfg.pyramid_levels,
                       flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        target, forward, _ = cv2.calcOpticalFlowPyrLK(gray, previous.gray, origin, seed, **options)
        h, w = previous.gray.shape
        good = (
            forward.ravel().astype(bool) & (target[:, 0] >= border) & (target[:, 0] < w - border)
            & (target[:, 1] >= border) & (target[:, 1] < h - border)
        )
        ids, origin, target = ids[good], origin[good], target[good]
        if not len(ids):
            return passed, raw, residual
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            previous.gray, gray, target, origin.copy(), **options,
        )
        u, v = np.rint(target).astype(np.intp).T
        supported = np.abs(previous.depth[v, u] - depth[ids]) <= (
            cfg.depth_tolerance_m + cfg.radial_speed_m_s * dt
        )
        good = (reverse.ravel().astype(bool) & supported
                & (np.linalg.norm(back - origin, axis=1) <= cfg.fb_limit_px))
        ids, origin, target = ids[good], origin[good], target[good]
        if len(ids):
            textured = _correlated(centered_patches(gray, origin), centered_patches(previous.gray, target), cfg.min_zncc)
            ids, target = ids[textured], target[textured]
            passed[ids] = True
            raw[ids] = target - uv[ids]
            residual[ids] = target - projected[ids]
        return passed, raw, residual

    def validate_image(self, stamp_ns: int, gray: np.ndarray) -> None:
        """在推进激光历史之前拒绝乱序图像和不兼容的灰度输入。"""
        if self._history and stamp_ns <= self._history[-1].stamp_ns:
            raise ValueError("图像时刻必须严格递增")
        if gray.ndim != 2 or gray.dtype != np.uint8 or (self._history and gray.shape != self._history[-1].gray.shape):
            raise ValueError("光流要求同分辨率的单通道八位图像")

    def observe(self, stamp_ns: int, gray: np.ndarray, T_cam_odom: np.ndarray,
                points_odom: np.ndarray, *, query_mask: np.ndarray | None = None) -> MotionEvidence:
        """完整可见域提供遮挡和历史深度，只有查询点参与光流。拒判点保持未知。"""
        import cv2

        cfg = self.config
        self.validate_image(stamp_ns, gray)
        if query_mask is not None and (query_mask.dtype != bool or query_mask.shape != (len(points_odom),)):
            raise ValueError("查询掩码须与可见回波逐点对齐")
        while self._history and (stamp_ns - self._history[0].stamp_ns) * 1e-9 > cfg.long_gap_s + cfg.gap_tolerance_s:
            self._history.popleft()
        zbuf = nearest_depth(points_odom, self.camera, T_cam_odom, gray.shape).astype(np.float32)
        width = 2 * cfg.depth_radius_px + 1
        depth = cv2.erode(zbuf, np.ones((width, width), np.uint8))
        past = tuple(self._history)
        self._history.append(PatchView(stamp_ns, gray.copy(), T_cam_odom.copy(), depth))
        checked = np.zeros(len(points_odom), dtype=bool)
        error = np.full(len(points_odom), np.nan, dtype=np.float32)
        if query_mask is not None and not np.any(query_mask):
            return MotionEvidence(checked, checked.copy(), checked.copy(), error)
        refs = []
        for gap in (cfg.short_gap_s, cfg.long_gap_s):
            candidates = [(abs(dt - gap), dt, f) for f in past
                          if abs((dt := (stamp_ns - f.stamp_ns) * 1e-9) - gap) <= cfg.gap_tolerance_s]
            if not candidates:
                return MotionEvidence(checked, checked.copy(), checked.copy(), error)
            _, dt, view = min(candidates, key=lambda hit: hit[0])
            refs.append((dt, view))
        uv, z, valid = project_inside(points_odom, self.camera, T_cam_odom, gray.shape, cfg.window_px // 2)
        if query_mask is not None:
            valid &= query_mask
        # 图块连同双线性采样边缘覆盖前后两层时，相机平移会产生伪运动。
        # 允许前后各一份深度误差，以及平面斜率为一时跨图块的深度差。
        span = cfg.window_px + 2
        kernel = np.ones((span, span), np.uint8)
        near = cv2.erode(zbuf, kernel)
        far = cv2.dilate(np.where(np.isfinite(zbuf), zbuf, 0), kernel)
        ids = np.flatnonzero(valid)
        u, v = np.rint(uv[ids]).astype(np.intp).T
        valid[ids] &= (far[v, u] - near[v, u] <=
                       2 * cfg.depth_tolerance_m + span * z[ids] / min(self.camera.fx, self.camera.fy))
        (t1, short), (t2, long) = refs
        first, raw1, res1 = self._track(gray, points_odom, uv, valid, short, t1)
        checked, raw2, res2 = self._track(gray, points_odom, uv, first, long, t2)
        error[checked] = np.linalg.norm(res2[checked], axis=1)
        return MotionEvidence(
            checked, checked & _consistent(res1, res2, t1, t2, cfg),
            checked & _consistent(raw1, raw2, t1, t2, cfg), error,
        )
