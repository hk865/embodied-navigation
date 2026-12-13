"""从同一相机的分割和深度拟合可见物体盒，单面观测保留为未定。"""

from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.perception.vision_tools import _resize_mask_nearest


@dataclass(frozen=True)
class ObjectCamera:
    evidence: object
    camera: PinholeCamera
    T_K_camera: tuple
    shape: tuple


def _face(normals, points, axis):
    """沿主法向找最密的同面点集，排除平行的远处背景。"""
    aligned = np.abs(normals @ axis) >= np.cos(np.deg2rad(12))
    offsets = np.sort(points[aligned] @ axis)
    if len(offsets) < 6:
        return np.zeros(len(points), dtype=bool)
    ends = np.searchsorted(offsets, offsets + 0.035)
    begin = np.argmax(ends - np.arange(len(ends)))
    center = np.median(offsets[begin:ends[begin]])
    return aligned & (np.abs(points @ axis - center) <= .035)


def _dominant(normals):
    candidates = normals[::max(1, len(normals) // 96)]
    votes = np.abs(normals @ candidates.T) >= np.cos(np.deg2rad(12))
    selected = normals[votes[:, np.argmax(votes.sum(axis=0))]]
    return np.linalg.eigh(selected.T @ selected)[1][:, -1]


def measured_box(camera, depth, mask, *, policy_projection=False):
    """只有同一掩码内实测到至少两个正交面时才估计三轴，尺寸只延伸至可见点。"""
    if mask is None:
        return None
    mask = np.asarray(mask)
    depth = np.asarray(depth, dtype=float)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    if mask.ndim != 2 or mask.size == 0 or depth.shape != camera.shape:
        return None
    height, width = depth.shape
    valid = (_resize_mask_nearest(mask.astype(bool), height, width) & np.isfinite(depth)
             & (depth >= .25) & (depth <= 8.))
    y, x = np.nonzero(valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:])
    if len(y) < 30:
        return None
    # 均匀抽取同一面上的相邻像素，保留深度突变的排除依据。
    selected = np.linspace(0, len(y) - 1, min(1600, len(y)), dtype=int)
    y, x = y[selected], x[selected]
    optics = camera.camera

    def backproject(x, y):
        z = depth[y, x]
        if policy_projection:
            # 策略画布为九十度；按采集端相同的最近邻规则找回原图射线。
            scale = optics.fx / (width * .5)
            x = np.rint((x - optics.cx) * scale + optics.cx)
            y = np.rint((y - optics.cy) * scale + optics.cy)
        return optics.backproject(x, y, z)

    points = backproject(x, y)
    dx, dy = backproject(x + 1, y) - points, backproject(x, y + 1) - points
    cross = np.cross(dx, dy)
    area = np.linalg.norm(cross, axis=1)
    max_edge = np.maximum(.045, 5 * points[:, 2] / min(optics.fx, width * .5))
    keep = ((area > 1e-9) & (np.linalg.norm(dx, axis=1) <= max_edge)
            & (np.linalg.norm(dy, axis=1) <= max_edge))
    if np.count_nonzero(keep) < 30:
        return None
    normals = cross[keep] / area[keep, None]
    points = points[keep]
    first = _dominant(normals)
    side = np.abs(normals @ first) <= np.sin(np.deg2rad(12))
    need = max(6, int(.08 * len(points)))
    if np.count_nonzero(side) < need:
        return None
    second = _dominant(normals[side])
    second -= first * (first @ second)
    second /= np.linalg.norm(second)
    axes = np.column_stack((first, second, np.cross(first, second)))
    faces = [_face(normals, points, axis) for axis in axes.T]
    if min(np.count_nonzero(f) for f in faces[:2]) < need:
        return None
    supported = np.logical_or.reduce(faces)
    if np.count_nonzero(supported) < .60 * len(points):
        return None
    low, high = np.percentile(points[supported] @ axes, [1, 99], axis=0)
    half = .5 * (high - low)
    if min(half) <= .015:
        return None
    frame = np.eye(4)
    frame[:3, 3] = axes @ (.5 * (high + low))
    order = np.argsort(-half)
    frame[:3, :3] = axes[:, order]
    if np.linalg.det(frame[:3, :3]) < 0:
        frame[:3, 2] *= -1
    half = half[order]
    # 边长接近时绕对应轴可能发生交换，留给后续不同视角消除歧义。
    flags = tuple(bool(abs(a - b) > .10 * max(a, b)) for a, b in zip(np.roll(half, 1), np.roll(half, -1)))
    return np.asarray(camera.T_K_camera) @ frame, tuple(map(float, half)), flags
