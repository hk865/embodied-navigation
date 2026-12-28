"""街道交互点路网、社会力偏好与互惠速度障碍。只求解场景人物的运动。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse.csgraph import shortest_path

from .perception import intersects


def normalize(x, limit=1.):
    length = math.hypot(*x)
    return x * (limit / length) if length > 1e-8 else np.zeros(2)


def clamp_speed(v, speed):
    length = math.hypot(*v)
    return v if length <= speed else v * (speed / length)


def bearing(yaw):
    return np.array([math.cos(yaw), math.sin(yaw)])


def left(v):
    return np.array([-v[1], v[0]])


@dataclass(frozen=True)
class ScenarioPoint:
    name: str
    kind: str
    xy: np.ndarray
    yaw: float
    capacity: int


class Network:
    """在街景静态碰撞体间建立连通图，交互槽位和排队顺序由调度器持有。"""

    def __init__(self, spec, obstacles, *, radius=.31):
        self.spec = spec
        self.points = {k: ScenarioPoint(k, v["kind"], np.asarray(v["xy"], float), math.radians(v["yaw_deg"]),
                                        v["capacity"]) for k, v in spec["points"].items()}
        self.bounds = np.asarray(spec["bounds"], float).reshape(2, 2)
        self.nodes = np.asarray(spec["nodes"], float)
        self.boxes = np.asarray(obstacles, float).reshape(-1, 2, 3)
        self.lo, self.hi = self.boxes[:, 0, :2], self.boxes[:, 1, :2]
        self.radius = radius
        edges = np.zeros((len(self.nodes), len(self.nodes)))
        for i, point in enumerate(self.nodes):
            d = np.linalg.norm(self.nodes - point, axis=1)
            edges[i] = np.where((d < 9.) & self.connects(point, self.nodes), d, 0.)
        self.distances, self.previous = shortest_path(edges, directed=False, return_predecessors=True)

    def height(self, xy):
        road = self.spec.get("road")
        if road and road["y"][0] < xy[1] < road["y"][1]:
            return road["floor_m"]
        return self.spec["floor_m"]

    def connects(self, a, points):
        r = self.radius
        return ~np.any(intersects(a, np.asarray(points)[:, None, :], self.lo - r, self.hi + r), axis=1)

    def free(self, x, radius=None):
        r = self.radius if radius is None else radius
        if np.any(x < self.bounds[0]) or np.any(x > self.bounds[1]):
            return False
        return not np.any(np.all((x >= self.lo - r) & (x <= self.hi + r), axis=1))

    def route(self, a, b):
        """相邻交互点可直达，受阻时从可见接入点中选最短路。无路不穿墙。"""
        if not self.free(b):
            return []
        if not intersects(a, b, self.lo - self.radius, self.hi + self.radius).any():
            return [b]
        costs = self.distances + np.linalg.norm(self.nodes - a, axis=1)[:, None]
        costs += np.linalg.norm(self.nodes - b, axis=1)[None, :]
        costs[~self.connects(a, self.nodes), :] = np.inf
        costs[:, ~self.connects(b, self.nodes)] = np.inf
        i, j = np.unravel_index(np.argmin(costs), costs.shape)
        if not np.isfinite(costs[i, j]):
            return []
        path = [b, self.nodes[j]]
        while i != j:
            j = self.previous[i, j]
            path.append(self.nodes[j])
        return path[::-1]

    def nearest(self, a, within):
        """静态物体的最近表面，楼墙与车身按各自包围范围计算。"""
        delta = np.clip(a, self.lo, self.hi) - a
        idx = np.flatnonzero(np.sum(delta * delta, axis=1) < within * within)
        return delta[idx]


def half_plane(delta, velocity, other_velocity, radius, horizon, dt, fraction):
    """以截断圆或锥边最近点作边界，返回可行侧法向及有向距离。"""
    rel = velocity - other_velocity
    d2 = float(delta @ delta)
    rr = radius * radius
    inv = 1. / (dt if d2 <= rr else horizon)
    w = rel - delta * inv
    length = math.hypot(*w)
    proj = float(w @ delta)
    if d2 <= rr or (proj < 0 and proj * proj > rr * length * length):
        normal = w / length if length > 1e-7 else -normalize(delta)
        shift = (radius * inv - length) * normal
    else:
        leg = math.sqrt(max(0., d2 - rr))
        cross = delta[0] * w[1] - delta[1] * w[0]
        direction = ((leg if cross > 0 else -leg) * delta + radius * left(delta)) / d2
        normal = left(direction)
        shift = float(rel @ direction) * direction - rel
    return normal, float(normal @ (velocity + fraction * shift))


def solve_velocity(preferred, maximum, constraints):
    """在限速圆内逐条投影到可行线段，冲突时保持先加入的近距约束。"""
    value = clamp_speed(preferred, maximum)
    for i, (n, boundary) in enumerate(constraints):
        if float(n @ value) >= boundary - 1e-7:
            continue
        if boundary > maximum and not i:
            value = maximum * n
            continue
        if abs(boundary) > maximum:
            continue
        direction, base = left(n), n * boundary
        bound = math.sqrt(max(0., maximum**2 - boundary**2))
        lo, hi = -bound, bound
        for axis, intercept in constraints[:i]:
            den, rem = float(direction @ axis), float(intercept - base @ axis)
            if abs(den) < 1e-7:
                if rem > 1e-7:
                    hi = lo - 1.
                    break
            elif den > 0:
                lo = max(lo, rem / den)
            else:
                hi = min(hi, rem / den)
        if hi >= lo:
            value = base + direction * min(hi, max(lo, float(direction @ (preferred - base))))
    return value


def sweep_fraction(start, displacement, radius=.60):
    """最后一道机械接触约束，不用于视觉决策。投影到两人连线，按比例限幅向内分量。

    沿原轨段缩短动作不会增加对静态墙体的侵入，任一中间时刻的间距也不小于轴向投影。
    """
    change = np.asarray(displacement)
    delta = start[None, :, :] - start[:, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    ii, jj = np.nonzero(np.triu(distance < radius + 2 * np.linalg.norm(change, axis=1).max(), 1))
    weight = np.ones(len(start))
    if not len(ii):
        return weight
    d = distance[ii, jj]
    normal = delta[ii, jj] / np.maximum(d[:, None], 1.e-8)
    first = np.einsum("ij,ij->i", change[ii], normal)
    second = np.einsum("ij,ij->i", -change[jj], normal)
    inward = np.maximum(first, 0.) + np.maximum(second, 0.)
    frac = np.maximum(0., d - radius) / np.maximum(inward, 1.e-9)
    np.minimum.at(weight, ii, np.where(first > 0., frac, 1.))
    np.minimum.at(weight, jj, np.where(second > 0., frac, 1.))
    return weight


def steer(person, people, seen, target, speed, graph, dt, parcels, *, evasive=False):
    """决策器给目标，社会力给偏好，互惠约束给速度。静态结构和机器狗不承担互惠义务。"""
    at = person.xy
    v = person.velocity
    residual = target - at
    preferred = clamp_speed(residual / .55, speed)
    constraints = []
    hazards = [(d, np.zeros(2), .32, 1.) for d in graph.nearest(at, 1.75)]
    for p in parcels:
        hazards.append((p - at, np.zeros(2), .59, 1.))
    for idx in seen.neighbors:
        other = people[idx]
        delta = other.xy - at
        hazards.append((delta, other.velocity, .64, 1. if other.anchored else .5))
        if person.group and person.group == other.group:
            dist = math.hypot(*delta)
            if dist > 1.12:
                preferred += .32 * (dist - 1.12) * normalize(delta)
            preferred += .18 * (other.velocity - v)
    if seen.dog is not None:
        avoid = .59 + .22 * person.traits.compliance
        hazards.append((seen.dog.xyz[:2] - at, seen.dog.velocity[:2], avoid, 1.))
    for delta, vel, radius, share in sorted(hazards, key=lambda h: math.hypot(*h[0]) - h[2]):
        distance = math.hypot(*delta)
        if not 1e-6 < distance < 4.5:
            continue
        separation = distance - radius
        preferred -= normalize(delta, (.11 + .15 * person.traits.caution) * math.exp(-separation / .32))
        if float(delta @ preferred) > 0 and separation < 1.9:
            preferred -= left(normalize(delta, .085))
        constraints.append(half_plane(delta, v, vel, radius, 1.6, dt, share))
    desired = solve_velocity(preferred, speed, constraints)
    acceleration = 4.6 if evasive else 2.3
    velocity = v + clamp_speed(desired - v, acceleration * dt)
    # 限加速度可能使已求出的速度重新进入障碍物。检验整个平移段并保留可行的切向分量。
    for trial in (velocity, velocity * [1, 0], velocity * [0, 1]):
        end = at + trial * dt
        if graph.free(end) and graph.connects(at, end[None])[0]:
            return trial
    return np.zeros(2)
