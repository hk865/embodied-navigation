"""真实室内资产的制景路径。仅在独立采集器使用导航网，交付验证不读取这里的锚点。"""

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .patrol_route import camera_turn_samples


def room_xyz(native):
    """将实扫空间的右手、向上为 Y 的坐标转成右手、向上为 Z 的采集坐标。"""
    points = np.asarray(native)
    return points[..., [0, 2, 1]] * [1, -1, 1]


def habitat_route(finder, room):
    """按原生连通性组装路径。目标点若在另一座导航岛，不移到本岛冒充成功。"""
    import habitat_sim

    anchors = np.asarray(room["at"])
    knots = np.array([np.asarray(finder.snap_point(q)) for q in anchors])
    if not np.isfinite(knots).all() or np.max(np.linalg.norm(knots - anchors, axis=1)) > 0.1:
        raise ValueError("室内定位点不在原导航网附近，请复核数据集与坐标系")
    chain = [knots[0]]
    for a, b in zip(knots, knots[1:]):
        part = habitat_sim.ShortestPath()
        part.requested_start, part.requested_end = a, b
        if not finder.find_path(part):
            return None
        chain.extend(np.asarray(p) for p in part.points[1:])
    # 最短路径常擦着网格拐角。只在同一层的小邻域内向通道内侧移动。
    curve = _sample(np.array(chain), 0.06)
    angles = np.arange(12) * (math.pi / 6)
    offsets = np.stack((np.cos(angles), np.zeros_like(angles), np.sin(angles)), axis=1)
    for i in range(1, len(curve) - 1):
        point = curve[i]
        if finder.distance_to_closest_obstacle(point, 0.24) >= 0.21:
            continue
        choices = [point]
        for offset in offsets:
            q = np.asarray(finder.snap_point(point + 0.18 * offset))
            if np.isfinite(q).all() and abs(q[1] - point[1]) < 0.07:
                choices.append(q)
        values = [finder.distance_to_closest_obstacle(q, 0.24) - 0.13 * np.linalg.norm(point-q)
                  for q in choices]
        curve[i] = choices[int(np.argmax(values))]
    smooth = gaussian_filter1d(curve, 3, axis=0, mode="nearest")
    smooth[0], smooth[-1] = knots[0], knots[-1]
    track = np.array([np.asarray(finder.snap_point(p)) for p in smooth])
    if not np.isfinite(track).all() or np.max(np.linalg.norm(np.diff(track, axis=0), axis=1)) > 0.3:
        raise ValueError("平滑后轨迹出现跨层跳变或丢失地面")
    return room_xyz(track)


def _sample(points, step):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    target = np.linspace(0, arc[-1], 1 + math.ceil(arc[-1] / step))
    return np.column_stack([np.interp(target, arc, col) for col in points.T])


def _angles(v):
    return np.arctan2(v[..., 1], v[..., 0]), np.arctan2(v[..., 2], np.linalg.norm(v[..., :2], axis=-1))


def indoor_poses(points, gaze, config):
    """沿曲线匀速采样，在急转角限速。输出相机位置和水平、俯仰角度。"""
    fps = config["fps"]
    samples = _sample(np.asarray(points, float), 0.03)
    samples[:, 2] += config["rig_height_m"]
    yaw, tilt = _angles(np.gradient(samples, axis=0))
    heading = np.rad2deg(gaussian_filter1d(np.unwrap(yaw), 8))
    pitch = np.clip(np.rad2deg(gaussian_filter1d(tilt, 10)) + 5, -15, 22)
    track = np.column_stack((samples, heading, pitch))
    start = np.rad2deg(_angles(gaze[0] - samples[0]))
    end = np.rad2deg(_angles(gaze[-1] - samples[-1]))
    seconds = np.linalg.norm(np.diff(samples, axis=0), axis=1) / config["cruise_mps"]
    turns = np.maximum(np.abs(np.diff(heading)), np.abs(np.diff(pitch))) / 48
    t = np.r_[0, np.cumsum(np.maximum(seconds, turns))]
    ticks = np.linspace(0, t[-1], 1 + math.ceil(t[-1]*fps))
    moving = np.column_stack([np.interp(ticks, t, v) for v in track.T])
    yield from [(*samples[0], *start)] * (fps * 2)
    for angles in camera_turn_samples(start, track[0, 3:], fps):
        yield (*samples[0], *angles)
    yield from moving
    for angles in camera_turn_samples(track[-1, 3:], end, fps):
        yield (*samples[-1], *angles)
    yield from [(*samples[-1], *end)] * (fps * 2)


def forward(pose):
    """右手、向上为 Z 的单位光轴。"""
    a, b = np.deg2rad(pose[3:])
    return np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)])
