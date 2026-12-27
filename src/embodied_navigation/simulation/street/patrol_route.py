"""街区标定路线。按弧长行走，在观察点减速、驻足、转头和重新起步。"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from embodied_navigation.common.geometry import wrap_angle


@dataclass(frozen=True)
class PatrolFrame:
    """只供仿真端推进机位，不作为导航估计值。"""

    x: float
    y: float
    yaw: float
    pitch: float
    meters: float
    station: str
    watching: bool


def in_bounds(xy, rect):
    lo, hi = np.reshape(rect, (2, 2))
    return np.all((lo <= xy) & (xy < hi), axis=-1)


def camera_turn_samples(a, b, fps):
    yaw, pitch = a
    dy = math.degrees(wrap_angle(math.radians(b[0] - yaw)))
    dp = b[1] - pitch
    # 三次平滑插值的峰值角速度是平均角速度的 1.5 倍。
    count = math.ceil(max(abs(dy), abs(dp)) * fps / 42)
    for s in np.linspace(0, 1, count + 1)[1:]:
        r = s * s * (3 - 2 * s)
        yield yaw + r * dy, pitch + r * dp


def _move(points, speed, fps):
    """在两次驻足之间平滑折线，端点固定。返向发生在驻足处。"""
    raw = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0, raw[-1], math.ceil(raw[-1] / 0.05) + 1)
    xy = np.array([np.interp(grid, raw, v) for v in points.T]).T
    curve = gaussian_filter1d(xy, 12, axis=0, mode="nearest")
    # 平滑不会移动起止观察点。用局部渐变将两端接回原始坐标。
    curve += np.maximum(0, 1 - grid[:, None] / 1.5) * (points[0] - curve[0])
    curve += np.maximum(0, 1 - (grid[-1] - grid[:, None]) / 1.5) * (points[-1] - curve[-1])
    dx, dy = np.gradient(curve, axis=0).T
    angles = gaussian_filter1d(np.unwrap(np.arctan2(dy, dx)), 13)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    # 匀加速和匀减速各一秒，按整数帧数反求巡航速度，消除末步跳变。
    n = math.ceil((arc[-1] / speed + 1) * fps)
    t = np.arange(n + 1) / fps
    t_end = n / fps
    ramp = min(1.0, t_end / 2)
    v = arc[-1] / (t_end - ramp)
    s = v * np.where(t < ramp, 0.5 * t**2 / ramp,
                     np.where(t_end - t < ramp, t_end - ramp - 0.5 * (t_end - t)**2 / ramp, t - ramp / 2))
    x, y = (np.interp(s, arc, vals) for vals in curve.T)
    heading = np.rad2deg(np.interp(s, arc, angles))
    return np.column_stack((x, y, heading, s))


def patrol_frames(cfg, path):
    """将有序驻足点编译成逐帧轨迹，允许在折线的分数位置停留。"""
    points = np.asarray(path, float)
    stops = cfg["stops"]
    indices = [s["at"] for s in stops]
    if (indices[0] != 0 or indices[-1] != len(path) - 1 or np.any(np.diff(indices) <= 0)
            or len(set(s["id"] for s in stops)) != len(stops)):
        raise ValueError("必须顺序覆盖首尾，驻足点标识不可重复")
    if not np.array_equal(points[0], points[-1]) or not in_bounds(points, cfg["bounds_m"]).all():
        raise ValueError("巡逻折线必须闭合且在本区之内")
    fps = cfg["fps"]
    x, y = points[0]
    gaze = tuple(stops[0]["look"][0][:2])
    meters = 0.0
    for i, stop in enumerate(stops):
        name = stop["id"]
        for yaw, pitch, hold in stop["look"]:
            for orient in camera_turn_samples(gaze, (yaw, pitch), fps):
                yield PatrolFrame(x, y, *orient, meters, name, False)
            gaze = yaw, pitch
            for _ in range(round(hold * fps)):
                yield PatrolFrame(x, y, *gaze, meters, name, True)
        if i == len(stops) - 1:
            break
        a, b = indices[i:i + 2]
        idx = np.r_[a, np.arange(math.floor(a) + 1, math.ceil(b)), b]
        segment = np.array([np.interp(idx, np.arange(len(axis)), axis) for axis in points.T]).T
        movement = _move(segment, cfg["cruise_mps"], fps)
        for orient in camera_turn_samples(gaze, (movement[0, 2], 0), fps):
            yield PatrolFrame(x, y, *orient, meters, name, False)
        for x, y, yaw, s in movement[1:]:
            yield PatrolFrame(x, y, yaw, 0.0, meters + s, "", False)
        gaze = yaw, 0.0
        meters += movement[-1, 3]
