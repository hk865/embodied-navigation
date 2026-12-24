"""从相机和原始射线构造建模输入，不解析场景图、语义或留出观测。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import load_json


@dataclass(frozen=True)
class Rig:
    """同光心相机的分辨率和像素焦距。"""
    width: int
    height: int
    focal: float

    @property
    def camera(self):
        """构造主点位于图像中心的针孔相机。"""
        return PinholeCamera(self.focal, self.focal, self.width / 2, self.height / 2)

    @property
    def K(self):
        """返回三阶相机内参矩阵。"""
        return np.array([[self.focal, 0., self.width/2], [0., self.focal, self.height/2],
                         [0., 0., 1.]], dtype=np.float32)

    def rays(self, step=1):
        """按像素中心反投影光轴深度为一的采样射线。"""
        v, u = np.mgrid[:self.height:step, :self.width:step].astype(np.float32)
        return self.camera.backproject(u+.5, v+.5, np.ones_like(v))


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


def beam_measurements(endpoints, origins):
    """同一参考时刻的逐束端点与原点决定量程和单位方向，停稳数据共用零原点。"""
    rays = endpoints if origins is None else endpoints - origins
    ranges = np.linalg.norm(rays, axis=1)
    return rays/ranges[:, None], ranges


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
class Training:
    """训练帧索引、相机、建模范围和初始锚点。"""
    root: Path
    rig: Rig
    keys: tuple[str, ...]
    region: np.ndarray
    anchor: np.ndarray

    @classmethod
    def open(cls, root, subset="all"):
        """从已核验索引打开指定的训练子集。"""
        info = load_json(root / "training.json")
        keys = info["keys"]
        if subset == "sparse":
            keys = keys[::4]
        elif subset == "outage":
            keys = [k for i, k in enumerate(keys) if not (len(keys)*.22 <= i < len(keys)*.41)]
        elif subset != "all":
            raise ValueError(subset)
        return cls(root, Rig(*info["calibration"]), tuple(keys), np.asarray(info["region"]),
                   np.asarray(info["anchor"]))

    def poses(self, path):
        """按训练帧键的顺序读取成组位姿。"""
        poses = load_json(path)
        return np.stack([poses[k] for k in self.keys])

    def depth(self, key, seed):
        """读取训练深度，给定种子时施加可重复的逐帧扰动。"""
        z = read_depth(self.root, key)
        return perturb_depth(z, seed, key) if seed is not None else z
