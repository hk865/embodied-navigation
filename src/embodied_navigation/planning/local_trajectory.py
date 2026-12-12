"""用有限的前进、转向和驻停动作树核验整个扫掠区，只签发首个原语。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

from embodied_navigation.common.geometry import pose_from_xyz_yaw, wrap_angle


@dataclass(frozen=True)
class ActionProfile:
    forward_m: float = 0.25
    turn_rad: float = math.pi / 6
    radius_m: float = 0.2
    goal_radius_m: float = 0.18
    horizon: int = 3

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.forward_m, self.turn_rad, self.radius_m, self.goal_radius_m)):
            raise ValueError("invalid action dimensions")
        if not 1 <= self.horizon <= 6:
            raise ValueError("action horizon out of bounds")

    def transform(self, action):
        if action == "move_forward":
            return pose_from_xyz_yaw((self.forward_m, 0., 0.))
        yaw = {"turn_left": self.turn_rad, "turn_right": -self.turn_rad, "wait": 0.}[action]
        return pose_from_xyz_yaw((0., 0., 0.), yaw)


@dataclass(frozen=True)
class ActionChoice:
    action: str
    reason: str
    prefix: Tuple[str, ...]


def next_action(pose, goal, profile: ActionProfile, sweep: Callable) -> ActionChoice:
    """费用兼顾平移距离与剩余转角；未知和碰撞均不进入后续树层。"""
    target = np.asarray(goal, dtype=float)
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("invalid goal")
    transforms = [(act, profile.transform(act)) for act in ("move_forward", "turn_left", "turn_right")]

    def score(matrix):
        delta = target - matrix[:3, 3]
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
        residual = np.linalg.norm(delta)
        bearing = abs(wrap_angle(math.atan2(delta[1], delta[0]) - yaw))
        return residual + (0.06 * bearing if residual > profile.goal_radius_m else 0.)

    residual = np.linalg.norm(target - pose[:3, 3])
    if residual <= profile.goal_radius_m:
        destination = pose.copy()
        destination[:3, 3] = target
        status = "free" if residual <= 1e-6 else sweep(pose, destination, "move_forward")
        return ActionChoice("wait", "waypoint_reached" if status == "free" else status, ())
    best, prefix = score(pose), ()
    leaves = [(pose, ())]
    reasons = []
    for _ in range(profile.horizon):
        layer = []
        for current, actions in leaves:
            for act, transform in transforms:
                end = current @ transform
                verdict = sweep(current, end, act)
                if verdict != "free":
                    reasons.append(verdict)
                    continue
                sequence = actions + (act,)
                cost = score(end) + 0.003 * len(sequence)
                if cost < best:
                    best, prefix = cost, sequence
                layer.append((end, sequence))
        leaves = layer
    if prefix:
        return ActionChoice(prefix[0], "certified_primitive", prefix)
    reason = "occupied" if "occupied" in reasons else "unknown"
    return ActionChoice("wait", reason, ())


def swept_disc_cells(start, end, resolution_m, radius_m):
    """枚举与平移圆盘扫掠胶囊相交的格子，半格对角余量覆盖边界触碰。"""
    a, b = np.asarray(start, dtype=float)[:2], np.asarray(end, dtype=float)[:2]
    half_diag = resolution_m / math.sqrt(2.)
    lo = np.floor((np.minimum(a, b) - radius_m) / resolution_m).astype(int)
    hi = np.floor((np.maximum(a, b) + radius_m) / resolution_m).astype(int)
    diff = b - a
    norm_sq = float(diff @ diff)
    for ix in range(lo[0], hi[0] + 1):
        for iy in range(lo[1], hi[1] + 1):
            center = (np.array((ix, iy)) + 0.5) * resolution_m
            alpha = float(np.clip((center - a) @ diff / norm_sq, 0., 1.)) if norm_sq else 0.
            if np.linalg.norm(center - (a + alpha * diff)) <= radius_m + half_diag:
                yield ix, iy


class DepthSweep:
    """当前采集的局部三维扫掠；自由射线与脚下回波分别核验，帧间不积累支撑。"""

    def __init__(self, views, contact_xyz, radius_m, height_m, resolution_m=0.08):
        self.views = []
        self.contact = np.asarray(contact_xyz)
        self.resolution = float(resolution_m)
        self.radius = float(radius_m)
        self.height = float(height_m)
        self.obstacles = set()
        self._cache = {}
        contact_hits, clouds = [], []
        for depth, camera, optical_pose in views:
            depth = np.asarray(depth, dtype=float)
            if depth.ndim == 3:
                depth = depth[:, :, 0]
            v, u = np.indices(depth.shape)
            world = camera.backproject(u, v, depth) @ optical_pose[:3, :3].T + optical_pose[:3, 3]
            valid = np.isfinite(depth) & (depth > 0.05)
            # 用相邻像素三角片的局部法向排除桌腿、竖壁和遮挡深度跳变。
            with np.errstate(invalid="ignore"):
                du = world[1:, 1:] - world[1:, :-1]
                dv = world[1:, 1:] - world[:-1, 1:]
                normal = np.cross(du, dv)
                norm = np.linalg.norm(normal, axis=2)
                floor = ((-normal[:, :, 2] > 0.92 * norm)
                         & (np.linalg.norm(du, axis=2) <= self.resolution)
                         & (np.linalg.norm(dv, axis=2) <= self.resolution))
            cloud = world[1:, 1:]
            under = (np.linalg.norm(cloud[:, :, :2] - self.contact[:2], axis=2) <= self.radius)
            near_foot = np.abs(cloud[:, :, 2] - self.contact[2]) <= 0.22
            contact_hits.append(cloud[floor & under & near_foot & valid[1:, 1:]])
            clouds.append(world[valid])
            self.views.append((camera, optical_pose, depth, floor))
        self.plane = self._contact_plane(contact_hits)
        for cloud in clouds:
            floor_z = self._floor_z(cloud[:, :2]) if self.plane is not None else self.contact[2]
            obstacle = (cloud[:, 2] > floor_z + 0.06) & (cloud[:, 2] <= self.contact[2] + height_m)
            occupied = np.floor(cloud[obstacle, :2] / self.resolution).astype(int)
            self.obstacles.update(map(tuple, np.unique(occupied, axis=0)))

    def _contact_plane(self, observations):
        """只用当前圆形足印内的朝上回波拟合接触高度，按 XY 格均衡采样。"""
        points = np.concatenate(observations) if observations else np.empty((0, 3))
        if len(points) < 3:
            return None
        xy = points[:, :2] - self.contact[:2]
        cells, ids = np.unique(np.floor(xy / (self.resolution / 2.)).astype(int), axis=0,
                               return_inverse=True)
        if len(cells) < 3:
            return None
        samples = np.vstack([np.median(points[ids == i], axis=0) for i in range(len(cells))])
        design = np.column_stack((samples[:, :2] - self.contact[:2], np.ones(len(samples))))
        c, _, rank, _ = np.linalg.lstsq(design, samples[:, 2], rcond=None)
        if rank < 3 or np.linalg.norm(c[:2]) > math.tan(math.radians(25.)):
            return None
        if np.max(np.abs(design @ c - samples[:, 2])) > 0.035:
            return None
        return c

    def _floor_z(self, xy):
        return (xy - self.contact[:2]) @ self.plane[:2] + self.plane[2]

    def _column(self, cell):
        if cell in self._cache:
            return self._cache[cell]
        if self.plane is None:
            return False
        xy = (np.array(cell) + 0.5) * self.resolution
        ground = np.r_[xy, self._floor_z(xy)]
        # 逐个高度取实测深度，后方遮挡或视野外保持未知。
        column_height = self.contact[2] + self.height - ground[2]
        xyz = np.repeat(ground[None, :], 1 + math.ceil(column_height/self.resolution), axis=0)
        xyz[:, 2] += np.linspace(0., column_height, len(xyz))
        air = np.zeros(len(xyz) - 1, dtype=bool)
        support = False
        for camera, pose, depth, floor in self.views:
            opt = (xyz - pose[:3, 3]) @ pose[:3, :3]
            ahead = opt[:, 2] > 0.05
            if not np.any(ahead):
                continue
            uv = np.zeros((len(opt), 2), dtype=int)
            uv[ahead] = np.rint(camera.project(opt[ahead])).astype(int)
            u, v = uv[:, 0], uv[:, 1]
            visible = (ahead & (u >= 1) & (v >= 1) & (u < depth.shape[1]) & (v < depth.shape[0]))
            d = np.zeros(len(opt))
            d[visible] = depth[v[visible], u[visible]]
            trusted = visible & np.isfinite(d) & (d > 0.05)
            if trusted[0] and floor[v[0]-1, u[0]-1] and abs(d[0] - opt[0, 2]) <= self.resolution * .5:
                support = True
            axial_margin = np.maximum(0.005, opt[1:, 2] * 0.01)
            air |= trusted[1:] & (d[1:] > opt[1:, 2] + axial_margin)
        self._cache[cell] = support and np.all(air)
        return self._cache[cell]

    def __call__(self, start, end, action):
        cells = tuple(swept_disc_cells(start[:3, 3], end[:3, 3], self.resolution, self.radius))
        if any(cell in self.obstacles for cell in cells):
            return "occupied"
        if np.array_equal(start[:3, 3], self.contact) and action.startswith("turn_"):
            # 原地转动圆柱体没有新增扫掠体积。
            return "free"
        direction = end[:2, 3] - self.contact[:2]
        for cell in cells:
            center = (np.array(cell) + .5) * self.resolution
            # 凸圆盘直行时，初始中心后半平面没有新增体积。
            if (np.array_equal(start[:3, 3], self.contact)
                    and float((center - self.contact[:2]) @ direction)
                    + .5 * self.resolution * np.sum(np.abs(direction)) <= 0.):
                continue
            if np.linalg.norm(center - self.contact[:2]) + self.resolution / math.sqrt(2) <= self.radius:
                continue
            if not self._column(cell):
                return "unknown"
        return "free"
