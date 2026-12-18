"""按相机视线检查三维支撑和遮挡，沿面元切平面生成共同采样格。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.perception import dynamic_track_estimator as photometry
from .archive import Observation


class Visibility(IntEnum):
    MISSING = 0
    BEHIND = 1
    OUTSIDE = 2
    GRAZING = 3
    SMALL = 4
    UNSUPPORTED = 5
    OCCLUDED = 6
    MIXED = 7
    HOLE = 8
    HIT = 9
    THROUGH = 10


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def directions(points):
    return points / np.maximum(np.linalg.norm(points, axis=-1, keepdims=True), 1e-12)


def inside(points, planes):
    """沿用回放叶盒与三倍平面半径圆盘的交集。"""
    return (np.all(np.abs(points - planes[..., 6:9]) <= planes[..., 9, None], axis=-1) &
            (np.linalg.norm(points - planes[..., :3], axis=-1) <= 3 * planes[..., 10]))


def plane_grid(planes):
    """以重力方向固定面内竖轴，避免随相机旋转或缩放改变取样的空间部位。"""
    n = directions(planes[:, 3:6])
    up = np.where(np.abs(n[:, 2:3]) < .95, [0., 0., 1.], [0., 1., 0.])
    x = directions(np.cross(up, n))
    y = np.cross(n, x)
    v, u = np.mgrid[-1:1:9j, -1:1:9j]
    span = np.minimum(.05, np.minimum(1.8 * planes[:, 10], .7 * planes[:, 9]))
    delta = (x[:, None] * u.reshape(-1, 1) + y[:, None] * v.reshape(-1, 1))
    return planes[:, None, :3] + delta * span[:, None, None]


def sample(image, uv):
    """复用感知层双线性采样器，返回灰度和像素有效性。"""
    coords = uv.reshape(-1, 2)
    gray, valid = photometry._bilinear_sample(image, coords[:, 0], coords[:, 1])
    return gray.reshape(uv.shape[:-1]), valid.reshape(uv.shape[:-1])


def intersect(origin, q, planes):
    """对实际回波连线求交，返回交点、射线余弦和是否位于有效面内。"""
    n, ray = directions(planes[:, 3:6]), q - origin
    den = dot(n, ray)
    scale = np.divide(dot(n, planes[:, :3] - origin), den,
                      out=np.zeros(len(q)), where=np.abs(den) > 1e-9)
    point = origin + ray * scale[:, None]
    cosine = np.abs(dot(n, directions(ray)))
    return point, cosine, (scale > 0) & inside(point, planes)


def check_depth(obs, planes, center_uv, z):
    """只使用单次激光回波给相机视线作稀疏深度核验，缺测不视为可见。"""
    result = np.full(len(planes), Visibility.HOLE, np.uint8)
    cam = obs.optical(obs.points)
    valid = np.flatnonzero(cam[:, 2] > 0)
    if not len(valid) or not len(planes):
        return result
    uv = obs.camera.project(cam[valid])
    radius = np.maximum(4., .06 * obs.camera.fx / z)
    groups = cKDTree(uv).query_ball_point(center_uv, radius)
    counts = np.fromiter(map(len, groups), int)
    if not counts.sum():
        return result
    row = np.repeat(np.arange(len(planes)), counts)
    indices = valid[np.concatenate(groups[counts > 0])]
    p, q = planes[row], obs.points[indices]
    surface, cosine, ok = intersect(obs.origin, q, p)
    dz = cam[indices, 2] - obs.optical(surface)[:, 2]
    ok &= cosine >= .35
    close = ok & (dz < -.12)
    back = ok & (dz >= .30)
    normal_dist = np.abs(dot(directions(p[:, 3:6]), q - p[:, :3]))
    contact = ok & (np.abs(dz) <= .10) & (normal_dist <= .07) & inside(q, p)

    # 参考点必须同时满足激光与相机两条实测连线的同面支撑，约束杆臂带来的视差。
    cross, laser_cos, laser_ok = intersect(obs.laser, q, p)
    hit = (contact & laser_ok & (laser_cos >= .30) &
           (np.linalg.norm(q - cross, axis=1) <= .10))
    result[row[hit]] = Visibility.HIT
    result[row[back]] = Visibility.THROUGH
    mixed = ((np.bincount(row[contact], minlength=len(planes)) > 0) &
             (np.bincount(row[back], minlength=len(planes)) > 0))
    result[mixed] = Visibility.MIXED
    result[row[close]] = Visibility.OCCLUDED
    return result


def contrast(values, valid):
    count = np.maximum(valid.sum(axis=1), 1)
    mean = (values * valid).sum(axis=1) / count
    centered = (values - mean[:, None]) * valid
    return mean, np.sqrt(dot(centered, centered) / count), centered


@dataclass
class View:
    obs: Observation
    state: np.ndarray
    row: np.ndarray
    uv: np.ndarray
    value: np.ndarray
    valid: np.ndarray
    reference: np.ndarray
    version_seen: np.ndarray
    vote: np.ndarray
    past: bool


def observe_planes(obs, planes, votes, version_seen, past=False):
    """短期要求几何组同帧命中，远期另要求当时快照含完全相同的叶版本。"""
    rows = np.flatnonzero(version_seen) if past else np.arange(len(planes))
    state = np.full(len(planes), Visibility.MISSING, np.uint8)
    center = obs.optical(planes[rows, :3])
    state[rows] = Visibility.BEHIND
    front = center[:, 2] > .1
    rows, center = rows[front], center[front]
    uv = obs.camera.project(center)
    height, width = obs.image.shape
    state[rows] = Visibility.OUTSIDE
    fov = np.all((uv >= 0.) & (uv < [width - 1, height - 1]), axis=1)
    rows, center, uv = rows[fov], center[fov], uv[fov]
    angle = dot(directions(planes[rows, :3] - obs.origin), directions(planes[rows, 3:6]))
    state[rows] = Visibility.GRAZING
    visible = np.abs(angle) >= .35
    rows, center, uv = rows[visible], center[visible], uv[visible]

    world = plane_grid(planes[rows])
    optical = obs.optical(world)
    grid = obs.camera.project(optical)
    # 两条投影对边中点连线组成雅可比近似，最小奇异值对应较窄方向。
    spans = grid[:, [44, 76]] - grid[:, [36, 4]]
    ok = np.linalg.svd(spans, compute_uv=False)[:, 1] >= 4.
    state[rows] = Visibility.SMALL
    mask = (inside(world, planes[rows, None, :]) & (optical[:, :, 2] > .05) &
            np.all((grid >= 0) & (grid < [width - 1, height - 1]), axis=-1))
    state[rows[ok]] = Visibility.UNSUPPORTED
    ok &= mask.sum(axis=1) >= 60
    rows = rows[ok]
    state[rows] = check_depth(obs, planes[rows], uv[ok], center[ok, 2])
    eligible = ((state[rows] == Visibility.HIT) | (state[rows] == Visibility.THROUGH))
    rows, grid, mask = rows[eligible], grid[ok][eligible], mask[ok][eligible]
    gray, valid = sample(obs.image, grid)
    mask &= valid
    _, sigma, _ = contrast(gray, mask)
    is_ref = np.zeros(len(planes), bool)
    is_ref[rows] = ((state[rows] == Visibility.HIT) & (sigma >= 8.) &
                    (past | (votes[rows] == 1)))
    ids = np.full(len(planes), -1, np.int32)
    ids[rows] = np.arange(len(rows))
    return View(obs, state, ids, grid, gray, mask, is_ref, version_seen, votes, past)
