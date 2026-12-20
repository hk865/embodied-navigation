"""切向运动、相机运动和遮挡的独立受控基准。

沿用 ce0dd99 的慢板速度及十赫兹采样。按相机射线与无边界平面求交，
不沿用随物体平移的激光采样网格。每一帧点号仅标识射线，不能跟踪材质。
坐标系取首帧相机光学系，右、下、前依次为三轴。真值只供外部评分。
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from embodied_navigation.common.geometry import PinholeCamera, SO3
from embodied_navigation.common.geometry.rigid import inverse_transform


@dataclass(frozen=True)
class ControlledFrame:
    """同时刻的灰度图、已知相机位姿、稀疏首回波及独立运动标签。"""

    stamp_ns: int
    gray: np.ndarray
    T_cam_odom: np.ndarray
    points_odom: np.ndarray
    moving: np.ndarray
    camera: PinholeCamera


def _radiance(seed: int) -> np.ndarray:
    """在物体自身坐标下生成非重复纹理，留足视野外余量以免边界泄漏。"""
    noise = np.random.default_rng(seed).standard_normal((768, 768))
    smooth = gaussian_filter(noise, sigma=1.35)
    return 128.0 + 36.0 * smooth / smooth.std()


def _sample(texture: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """每米材质采样 76.8 格，正对五米处每格占一像素。"""
    uv = np.stack((y, x)) * 76.8 + 384.0
    return map_coordinates(texture, uv, order=1)


def iter_scene(kind: str) -> Iterator[ControlledFrame]:
    """生成十二帧。静态、慢移、无纹理三组逐帧共享相同的位姿和几何。"""
    if kind not in {"static", "slow", "rotation", "occlusion", "blank"}:
        raise ValueError(f"未知受控场景 {kind!r}")
    camera = PinholeCamera(fx=384.0, fy=384.0, cx=160.0, cy=120.0)
    v, u = np.indices((240, 320))
    rays = camera.backproject(u, v, 1.0)
    wall = _radiance(173)
    screen = _radiance(641) if kind == "occlusion" else None
    sliding = kind in {"slow", "blank"}
    for i in range(12):
        t = i * 0.1
        pose = np.eye(4)
        if kind == "rotation":
            pose[:3, :3] = SO3.exp([0.0, 0.12 * t, 0.0]).matrix
        else:
            # 平移五个采样间隔后，静态墙的投影左移恰好十二个像素。
            pose[0, 3] = 0.3125 * t
        directions = rays @ pose[:3, :3].T
        slopes = directions[..., :2] / directions[..., 2:]
        xy = pose[:2, 3] + 5.0 * slopes
        depth = np.full(u.shape, 5.0)
        if kind == "blank":
            image = np.full(u.shape, 128.0)
        else:
            material = xy - np.array([0.08, 0.06]) * t if sliding else xy
            image = _sample(wall, material[..., 0], material[..., 1])

        if screen is not None:
            # 三米处放置窄静态挡板。仅因相机平移，中心射线会先遮挡再露出墙。
            front = pose[:2, 3] + 3.0 * slopes
            hit = (front[..., 0] >= 0.10) & (front[..., 0] < 0.24)
            depth[hit] = 3.0
            xy[hit] = front[hit]
            image[hit] = _sample(screen, front[hit, 0], front[hit, 1])

        # 固定每八像素一束，无论材质、时刻、遮挡如何都保留同一射线顺序。
        samples = np.s_[8::8, 8::8]
        points = np.column_stack((xy[samples].reshape(-1, 2), depth[samples].ravel()))
        yield ControlledFrame(
            stamp_ns=1_000_000_000 + i * 100_000_000,
            gray=np.clip(np.rint(image), 0, 255).astype(np.uint8),
            T_cam_odom=inverse_transform(pose),
            points_odom=points,
            moving=np.full(len(points), sliding, dtype=bool),
            camera=camera,
        )
