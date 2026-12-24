"""连续面定位的历史视角索引，读取冻结的关键帧顺序、相机与位姿。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class ReferenceViews:
    """与冻结几何同一坐标系的历史观测索引，按原始键查询位姿。"""

    root: Path
    rig: Rig
    keys: tuple[str, ...]
    region: np.ndarray
    anchor: np.ndarray

    @classmethod
    def open(cls, root):
        """读取建图阶段封存的完整索引，不接触后续复访的图像或时钟。"""
        info = load_json(root / "training.json")
        return cls(root, Rig(*info["calibration"]), tuple(info["keys"]), np.asarray(info["region"]),
                   np.asarray(info["anchor"]))

    def poses(self, path):
        """按视角索引顺序返回每个历史时刻的相机位姿。"""
        poses = load_json(path)
        return np.stack([poses[k] for k in self.keys])
