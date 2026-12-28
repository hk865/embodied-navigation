"""街道交互点路网、社会力偏好与互惠速度障碍。只求解场景人物的运动。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse.csgraph import shortest_path

from .perception import intersects

SLOT_SPACING_M = .87
RESPONSE_S = .55
WALK_ACCELERATION = 2.3
EVASIVE_ACCELERATION = 4.6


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
    bag_side: str = "left"


class Network:
    """在街景静态碰撞体间建立连通图，交互槽位和排队顺序由调度器持有。"""

    def __init__(self, spec, obstacles, *, radius=.31):
        self.spec = spec
        self.points = {k: ScenarioPoint(k, v["kind"], np.asarray(v["xy"], float), math.radians(v["yaw_deg"]),
                                        v["capacity"], v.get("bag_side", "left")) for k, v in spec["points"].items()}
        self.bounds = np.asarray(spec["bounds"], float).reshape(2, 2)
        self.nodes = np.asarray(spec["nodes"], float)
        self.boxes = np.asarray(obstacles, float).reshape(-1, 2, 3)
        self.lo, self.hi = self.boxes[:, 0, :2], self.boxes[:, 1, :2]
        self.radius = radius
        self.step_lo, self.step_hi = self.lo - radius, self.hi + radius
        # 街道的两侧可步行区按路缘分开。长椅占用路缘时容许沿边绕过，不能借此走向对岸。
        self.opposite = {x: y for pair in spec.get("crossings", []) for x, y in (pair, pair[::-1])}
        self.bottom, self.top = spec.get("road", {}).get("y", (0., 0.))
        self.lanes = self._lanes()
        self.walkways = {}
        # 只扩充寻路图，不改变按原始布点抽样的出生序列。狭窄拐角需要贴墙的可见折点。
        turns = []
        for lo, hi in zip(self.lo, self.hi):
            for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                corner = np.array([lo[0] if dx < 0 else hi[0], lo[1] if dy < 0 else hi[1]])
                point = corner + .39 * np.array([dx, dy])
                if self.free(point, .36):
                    turns.append(point)
        nodes = np.vstack((self.nodes, *turns))
        self.graphs = {0: self._graph(nodes)}
        if self.opposite:
            for side in (1, -1):
                self.graphs[side] = self._graph(nodes[[self.bank(p, .48) == side for p in nodes]])

    def measure_connectivity(self):
        """按原始路网节点统计通达性，拦截辅助体或坐标单位错误导致的全场冻结。"""
        n = len(self.nodes)
        distance = self.graphs[0][1][:n, :n]
        reachable = np.isfinite(distance) & (distance > 0.)
        if not reachable.any():
            raise ValueError("舞台障碍阻断了全部人行线路，请检查导航辅助体、楼层和模型单位")
        return dict(nodes=n, connected_nodes=int(reachable.any(axis=1).sum()),
                    connected_pairs=int(np.count_nonzero(np.triu(reachable))))

    def _graph(self, nodes):
        edges = np.zeros((len(nodes), len(nodes)))
        for i, point in enumerate(nodes):
            d = np.linalg.norm(nodes - point, axis=1)
            edges[i] = np.where((d < 9.) & self.connects(point, nodes), d, 0.)
        distances, previous = shortest_path(edges, directed=False, return_predecessors=True)
        return nodes, distances, previous

    def bank(self, xy, margin=0.):
        """上侧为正，下侧为负。道路内部和未设路口的室内场景都不预设人行岸。"""
        if self.opposite:
            if xy[1] >= self.top - margin:
                return 1
            if xy[1] <= self.bottom + margin:
                return -1
        return 0

    def _lanes(self):
        """沿斑马线选两条方向相反的通道，避开出口处真实的座椅和灯柱。"""
        lanes = {}
        for a, b in self.spec.get("crossings", []):
            upper, lower = sorted((a, b), key=lambda k: self.points[k].xy[1], reverse=True)
            center = self.points[upper].xy[0]
            valid = []
            for x in center + np.arange(-.8, .81, .1):
                edges = np.array([[x, self.top + .54], [x, self.bottom - .54]])
                if all(self.free(p) for p in edges) and self.connects(edges[0], edges[1:])[0]:
                    valid.append(x)
            if valid:
                for key, target in ((upper, min(center - .43, max(valid) - .8)),
                                    (lower, max(center + .43, min(valid) + .8))):
                    lanes[key] = min(valid, key=lambda x: abs(x - target))
        return lanes

    def crosswalk_goal(self, source, *, arrive=False, rank=0):
        """出发者沿人行道排队，到达者沿本方向通道先离开路面，避免对向人流争同一落脚点。"""
        sign = self.bank(self.points[source].xy)
        side = -sign if arrive else sign
        edge = self.top if side > 0 else self.bottom
        xy = np.array([self.lanes[source], edge + side * .54])
        if not rank:
            return xy
        depth = np.array([0., side * .78])
        lateral = np.array([-sign * .78, 0.])
        for offset in (depth * rank, lateral * rank, depth * (rank // 2) + lateral * (1 + rank % 2)):
            if self.free(xy + offset):
                return xy + offset
        return xy

    def walkway_point(self, key, side, rank, party_size=1):
        """导向点可能在路中。同行者整体投影到同一段可步行空间，防止分别落在停靠车辆两端。"""
        spread = SLOT_SPACING_M * (party_size - 1) / 2
        offset = 0. if spread else rank * SLOT_SPACING_M
        token = (key, side, offset, party_size)
        if token not in self.walkways:
            point = self.points[key].xy
            edge = self.top if side > 0 else self.bottom
            x = point[0] + offset
            options = []
            for dx in (0., .8, -.8, 1.6, -1.6):
                for back in (.54, 1.34, 2.14, 2.94, 3.74):
                    candidate = np.array([x + dx, edge + side * back])
                    if back < 1.4 and any(abs(candidate[0] - self.points[k].xy[0]) < 1.1 + spread for k in self.lanes):
                        continue
                    if not self.free(candidate):
                        continue
                    if spread:
                        a, b = candidate - [spread, 0.], candidate + [spread, 0.]
                        if not self.free(a) or not self.free(b) or not self.connects(a, b[None])[0]:
                            continue
                    options.append((math.hypot(dx, back), candidate))
                    break
            self.walkways[token] = min(options, key=lambda v: v[0])[1] if options else None
        center = self.walkways[token]
        return center + [rank * SLOT_SPACING_M, 0.] if spread and center is not None else center

    def duty_origin(self, xy):
        """只有岗位被两侧障碍同时夹住时才退到同一局部空间的宽处，避免封住唯一通道。"""
        near = self.nearest(xy, .68)
        if len(near) < 2 or np.min(near @ near.T) >= 0:
            return xy.copy()
        for radius in (.85, 1.15, 1.5):
            for angle in np.arange(0., 2 * math.pi, math.pi / 24):
                candidate = xy + radius * bearing(angle)
                if (self.free(candidate, .71) and self.connects(xy, candidate[None])[0]
                        and self.bank(candidate) == self.bank(xy)):
                    return candidate
        return xy.copy()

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

    def clear_step(self, a, b):
        """先用完整步幅的包围盒筛查，触及膨胀边界时仍核验落点和整段。"""
        x, y = b
        lo, hi = self.bounds
        if x < lo[0] or y < lo[1] or x > hi[0] or y > hi[1]:
            return False
        low, high = self.step_lo, self.step_hi
        overlap = (low[:, 0] <= max(a[0], x)) & (high[:, 0] >= min(a[0], x))
        overlap &= (low[:, 1] <= max(a[1], y)) & (high[:, 1] >= min(a[1], y))
        return not overlap.any() or (self.free(b) and self.connects(a, b[None])[0])

    def route(self, a, b):
        """相邻交互点可直达，受阻时从本侧可见接入点中选最短路。无路不穿墙。"""
        if not self.free(b):
            return []
        if not intersects(a, b, self.lo - self.radius, self.hi + self.radius).any():
            return [b]
        side = self.bank(a, .48)
        nodes, distances, previous = self.graphs[side if side == self.bank(b, .48) else 0]
        if not len(nodes):
            return []
        costs = distances + np.linalg.norm(nodes - a, axis=1)[:, None]
        costs += np.linalg.norm(nodes - b, axis=1)[None, :]
        costs[~self.connects(a, nodes), :] = np.inf
        costs[:, ~self.connects(b, nodes)] = np.inf
        i, j = np.unravel_index(np.argmin(costs), costs.shape)
        if not np.isfinite(costs[i, j]):
            return []
        path = [b, nodes[j]]
        while i != j:
            j = previous[i, j]
            path.append(nodes[j])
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


def near_foot(seen):
    """只返回已感知的近足位置，不将匿名近足提升成社交对象。"""
    return seen.dog.xyz[:2] if seen.dog is not None else seen.leg_obstacle


def _leg_offset(seated):
    """避碰与侧退都要为已看到的坐姿腿部留出同一块空间。"""
    return .48 * bearing(seated.yaw)


def observed_clearances(people, seen):
    """提供退避需要的局部占位及当前速度，未进入本人感官快照的居民不会被查询。"""
    for index in seen.neighbors:
        other = people[index]
        yield other.xy, other.velocity, .64
        if other.label == "seated":
            yield other.xy + _leg_offset(other), np.zeros(2), .61
    for item in seen.visible:
        if item.kind in ("person_down", "box_down"):
            yield item.xyz[:2], np.zeros(2), .64


def _pull_over(person, people, seen, target, graph):
    """窄口迎面受阻时，让一方先退到可见的侧后空位。只用近身邻居，下一段仍交给速度障碍求解。"""
    if person.blocked < 3. or person.label not in ("going", "return_duty", "queue_advance"):
        return target
    now = person.last_progress + person.blocked
    if now < person.detour_until + .45:
        return target
    at = person.xy
    neighbors = [people[j] for j in seen.neighbors if math.dist(people[j].xy, at) <= 1.8]
    # 先按编号让一方退避。已贴身且半秒后仍走不动时，对方可能受墙角约束，本人也要尝试侧退。
    waiting = [q.xy for q in neighbors if math.dist(q.xy, at) < .9 and (
        q.anchored or person.index > q.index or (person.blocked >= 3.5 and math.dist(q.xy, at) < .62))]
    feet = [q.xy + _leg_offset(q) for q in neighbors if q.label == "seated"]
    waiting.extend(pt for pt in feet if math.dist(pt, at) < .9)
    if not waiting:
        return target
    axis = normalize(min(waiting, key=lambda pt: math.dist(pt, at)) - at)
    tangent = left(axis)
    away = np.array([p.xy - at for p in neighbors] + [pt - at for pt in feet])
    side = graph.bank(at, .48)
    best, selected = -math.inf, None
    for radius in (.85, .56):
        for d in (tangent, -tangent, tangent-axis, -tangent-axis, -axis):
            step = normalize(d, radius)
            xy = at + step
            if side and graph.bank(xy, .48) != side:
                # 贴路缘时把退避方向投影到路缘切线，保留向后退开的一步。
                if abs(step[0]) < radius * .5:
                    continue
                step = np.array([math.copysign(radius, step[0]), 0.])
                xy = at + step
            if not graph.free(xy) or not graph.connects(at, xy[None])[0]:
                continue
            t = np.clip((away @ step) / (radius * radius), 0., 1.)
            # 最近点就在起点说明正从接触处分离。此时不因上一步的数值舍入禁止撤离。
            if np.any((t > 0.) & (np.linalg.norm(away - t[:, None] * step, axis=1) < .60)):
                continue
            clearance = np.min(np.linalg.norm(away - step, axis=1))
            score = min(clearance, 1.2) + .3 * graph.free(xy, .55) - .3 * math.dist(xy, target)
            if score > best:
                best, selected = score, xy
    if selected is None:
        return target
    person.detour, person.detour_until = selected, now + 1.5
    return selected


def _pedestrian_lane(person, velocity, graph, dt):
    """约束日常行走的下一小步，不能因避障切向运动或局部绕路直接穿越另一岸。"""
    if not graph.opposite:
        return
    crossing = person.label == "crossing" or (person.label == "yield" and person.phase_name == "crossing")
    if crossing and person.reservation in graph.opposite:
        # 尽量保持在涂线范围内。受惊闪避和盲区突入不属于普通过街动作。
        offset = person.xy[0] - graph.points[person.reservation].xy[0]
        left_edge = min(0., -.94 - offset)
        right_edge = max(0., .94 - offset)
        velocity[0] = min(right_edge / dt, max(left_edge / dt, velocity[0]))
    elif person.label in ("going", "queue_advance", "form_circle", "block", "yield"):
        side = graph.bank(person.xy, .48)
        on_path = person.target is not None and graph.bank(person.target, .48) == side
        if side and (person.label in ("form_circle", "block", "yield") or on_path):
            edge = graph.top if side == 1 else graph.bottom
            available = .48 + side * (person.xy[1] - edge)
            if velocity[1] * side * dt < -available:
                velocity[1] = -side * available / dt


def steer(person, people, seen, target, speed, graph, dt, parcels, *, evasive=False):
    """决策器给目标，社会力给偏好，互惠约束给速度。静态结构和机器狗不承担互惠义务。"""
    at = person.xy
    v = person.velocity
    target = _pull_over(person, people, seen, target, graph)
    residual = target - at
    preferred = clamp_speed(residual / RESPONSE_S, speed)
    constraints = []
    hazards = [(d, np.zeros(2), .32, 1.) for d in graph.nearest(at, 1.75)]
    for p in parcels:
        hazards.append((p - at, np.zeros(2), .59, 1.))
    for cue in seen.visible:
        # 倒地者的头与站立根节点位置不同，目击者同时为可见的头部留出空间。
        if cue.kind == "person_down":
            hazards.append((cue.xyz[:2] - at, np.zeros(2), .64, 1.))
    for idx in seen.neighbors:
        other = people[idx]
        delta = other.xy - at
        hazards.append((delta, other.velocity, .64, 1. if other.anchored else .5))
        if other.label == "seated":
            # 座前有伸出的腿。仅依据本人近距看到或感受到的坐姿和朝向让出落脚区。
            hazards.append((delta + _leg_offset(other), np.zeros(2), .61, 1.))
        if person.group and person.group == other.group:
            dist = math.hypot(*delta)
            if dist > 1.12:
                preferred += .32 * (dist - 1.12) * normalize(delta)
            preferred += .18 * (other.velocity - v)
    if seen.dog is not None:
        avoid = .73 + .22 * person.traits.compliance
        hazards.append((seen.dog.xyz[:2] - at, seen.dog.velocity[:2], avoid, 1.))
    elif seen.leg_obstacle is not None:
        hazards.append((seen.leg_obstacle - at, np.zeros(2), .85, 1.))
    # 排序、斥力和切向偏移使用同一距离。保持原始等距次序，不能按角色编号重新排序。
    ranked = [(math.hypot(h[0][0], h[0][1]), h) for h in hazards]
    ranked.sort(key=lambda pair: pair[0] - pair[1][2])
    for distance, (delta, vel, radius, share) in ranked:
        if not 1e-6 < distance < 4.5:
            continue
        separation = distance - radius
        force = (.11 + .15 * person.traits.caution) * math.exp(-separation / .32)
        preferred -= delta * (force / distance)
        if separation < 1.9 and float(delta @ preferred) > 0:
            preferred -= left(delta * (.085 / distance))
        constraints.append(half_plane(delta, v, vel, radius, 1.6, dt, share))
    desired = solve_velocity(preferred, speed, constraints)
    acceleration = EVASIVE_ACCELERATION if evasive else WALK_ACCELERATION
    velocity = v + clamp_speed(desired - v, acceleration * dt)
    # 近足制动会把朝向机器狗的整步缩到零。在接触前先保留切向速度以便侧绕。
    obstacle = near_foot(seen)
    if obstacle is not None:
        offset = obstacle - at
        distance = math.hypot(*offset)
        if evasive and float(velocity @ offset) > 0. and float(velocity @ residual) < 0.:
            # 狭道里的互惠速度有时会指向机器狗。先在同一加速度限制下刹车，避免反射倒退时越冲越快。
            velocity = v + clamp_speed(-v, acceleration * dt)
        if 1.e-6 < distance < .85 + speed * dt:
            axis = offset / distance
            velocity -= axis * max(0., float(axis @ velocity) - max(0., distance - .85) / dt)
    _pedestrian_lane(person, velocity, graph, dt)
    # 限加速度可能使已求出的速度重新进入障碍物。检验整个平移段并保留可行的切向分量。
    for trial in (velocity, velocity * [1, 0], velocity * [0, 1]):
        end = at + trial * dt
        if graph.clear_step(at, end):
            return trial
    return np.zeros(2)
