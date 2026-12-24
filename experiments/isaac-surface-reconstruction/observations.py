"""从相机和原始射线构造建模输入，不解析场景图、语义或留出观测。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.geometry import beam_measurements
from embodied_navigation.localization_mapping.continuous_surface.reference_views import ReferenceViews, Rig

__all__ = (
    "Rig", "Training", "beam_measurements", "inside", "optical_axes", "perturb_depth",
    "read_beams", "read_depth", "read_laser", "read_rgb",
)


def inside(points, region):
    """按下界闭合、上界开放的规则检查点是否在建模范围内。"""
    return ((points >= region[0]) & (points < region[1])).all(-1)


def optical_axes(xyz):
    """由同心雷达前左上转换为相机右下前，起点和终点使用相同的外参。"""
    x, y, z = xyz.T
    return np.stack([-y, -z, x], axis=1)


def read_beams(root, key):
    """保留一次补偿后的原点。定位质心对照只有固定安装原点，不能据此恢复逐束时刻。"""
    with np.load(root / "laser" / (key+".npz")) as packet:
        end = optical_axes(packet["xyz"])
        origin = None
        if ("ray_source" in packet and str(packet["ray_source"]) in ("deskewed", "snapshot_centroids")) or (
                "ray_source" not in packet and "origins" in packet):
            origin = optical_axes(packet["origins"])
    return end, origin


def read_laser(root, key):
    """仅做点集配准时只需端点。"""
    return read_beams(root, key)[0]


def read_rgb(root, key):
    """按帧键读取红、绿、蓝通道顺序的图像。"""
    return cv2.cvtColor(cv2.imread(str(root / "rgb" / (key+".png"))), cv2.COLOR_BGR2RGB)


def read_depth(root, key):
    """读取以毫米存储的光轴深度并换算为米。"""
    return cv2.imread(str(root / "depth" / (key+".png")), -1).astype(np.float32) * .001


def perturb_depth(depth, seed, key):
    """注入逐帧共同偏差、独立测距误差、量化、随机丢点和边缘飞点。参数为压力测试假设。"""
    rng = np.random.default_rng([seed, int(key)])
    sigma = .002 + .00075*depth**2
    bias = rng.normal(0., .0015)
    z = depth + bias + sigma*rng.standard_normal(depth.shape, dtype=np.float32)
    neighbor = np.roll(depth, int(rng.choice([-2, 2])), axis=int(rng.integers(2)))
    edge = (np.abs(neighbor-depth) > .05) & (neighbor > 0)
    draw = rng.random(depth.shape, dtype=np.float32)
    fly = edge & (draw > .72)
    z[fly] += (neighbor[fly] - z[fly]) * rng.uniform(.1, .9, fly.sum())
    z[(depth <= 0) | (draw < .08) | (edge & (draw < .44)) | (z > 8.) | (z <= .15)] = 0.
    return z.round(3)


@dataclass(frozen=True)
class Training(ReferenceViews):
    """从历史视角选择训练子集，深度扰动仅用于离线压力测试。"""

    @classmethod
    def open(cls, root, subset="all"):
        """抽取稀疏或有连续缺帧的视角，保留完整索引上的标定和初始锚点。"""
        views = super().open(root)
        if subset == "all":
            return views
        keys = views.keys
        if subset == "sparse":
            keys = keys[::4]
        elif subset == "outage":
            keys = tuple(k for i, k in enumerate(keys) if not (len(keys)*.22 <= i < len(keys)*.41))
        else:
            raise ValueError(subset)
        return replace(views, keys=keys)

    def depth(self, key, seed):
        """读取训练深度，给定种子时施加可重复的逐帧扰动。"""
        z = read_depth(self.root, key)
        return perturb_depth(z, seed, key) if seed is not None else z
