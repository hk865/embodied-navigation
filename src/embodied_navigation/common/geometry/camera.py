"""针孔相机在光学坐标系内的投影和反投影。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float

    def backproject(self, u, v, depth):
        """按右、下、前三轴返回以深度为纵坐标的点。"""
        z = np.asarray(depth)
        x = (np.asarray(u) - self.cx) * z / self.fx
        y = (np.asarray(v) - self.cy) * z / self.fy
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)

    def project(self, points):
        """把光学坐标系中的三维点投影到像素中心坐标。"""
        x, y, z = np.moveaxis(np.asarray(points), -1, 0)
        return np.stack((self.fx * x / z + self.cx, self.fy * y / z + self.cy), axis=-1)
