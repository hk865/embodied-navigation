"""人物感官只从局部锥、通视和近场脉冲生成快照。听觉不能给出事件类别或身份。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from ..patrol_metrics import closest_approach


@dataclass(frozen=True)
class Robot:
    xyz: np.ndarray
    velocity: np.ndarray
    yaw: float

    @property
    def speed(self):
        return math.hypot(*self.velocity[:2])


@dataclass(frozen=True)
class Visual:
    kind: str
    source: int
    xyz: np.ndarray
    subject: int | None = None
    onset: float = 0.


@dataclass(frozen=True)
class Sound:
    center: np.ndarray
    radius: float
    ends: float


class StimulusBus:
    """第一手声响与可见姿态分开。围观者仅作为二级视觉目标，不再继承或重发原声。"""

    def __init__(self):
        self.sounds: list[Sound] = []
        self.images: list[Visual] = []

    def emit(self, position, radius, now):
        self.sounds.append(Sound(np.array(position, dtype=float), radius, now + .8))

    def begin(self, now):
        self.sounds = [s for s in self.sounds if now < s.ends]
        self.images.clear()

    def listen(self, eye):
        for sound in reversed(self.sounds):
            direction = sound.center[:2] - eye[:2]
            if .3 < np.linalg.norm(direction) <= sound.radius:
                return math.atan2(direction[1], direction[0])
        return None


def intersects(origin, target, lo, hi):
    """逐轴求有限线段与一组包围盒的重叠区，平行轴只看是否在板内。"""
    delta = np.asarray(target) - origin
    moving = np.abs(delta) > 1e-10
    div = np.where(moving, delta, 1.)
    left = (lo - origin) / div
    right = (hi - origin) / div
    near = np.where(moving, np.minimum(left, right), -np.inf)
    far = np.where(moving, np.maximum(left, right), np.inf)
    outside = np.any((~moving) & ((origin < lo) | (origin > hi)), axis=-1)
    enter, exit_ = near.max(axis=-1), far.min(axis=-1)
    return ~outside & (exit_ >= enter) & (enter < 1. - 1e-6) & (exit_ > 1e-6)


def cones(eye, axis, targets, cfg, distracted):
    """前轴来自上一物理步的头部骨架。空间夹角同时体现朝向和俯仰。"""
    # 只在观察者轴上广播，仍逐个目标以相同顺序计算三维内积。
    vector = targets - np.asarray(eye)[..., None, :]
    norm = np.linalg.norm(vector, axis=-1)
    cos = (vector @ np.asarray(axis)[..., :, None])[..., 0] / np.maximum(norm, 1e-9)
    zone = np.zeros(norm.shape, dtype=np.int8)
    reading = np.asarray(distracted)[..., None]
    scale = cfg["phone_scale"]
    for name, number in (("peripheral", 1), ("central", 2)):
        angle, reach = cfg[name]
        regular = (norm <= reach) & (cos >= math.cos(math.radians(angle)))
        narrow = (norm <= reach * scale) & (cos >= math.cos(math.radians(angle * scale)))
        zone[np.where(reading, narrow, regular)] = number
    return zone


class Visibility:
    """对静态网格和人体十六段凸包做有限线段测试。粗筛合并盒，精筛逐段世界包围盒。"""

    def __init__(self, static, centers, half_sizes):
        self.static = np.asarray(static).reshape(-1, 2, 3)
        self.local, self.half = centers, half_sizes

    def update(self, transforms):
        r, t = transforms[..., :3, :3], transforms[..., :3, 3]
        centers = t + np.einsum("...ij,...j->...i", r, self.local)
        radii = np.einsum("...ij,...j->...i", np.abs(r), self.half)
        self.lo, self.hi = centers - radii, centers + radii
        self.a = np.vstack((self.lo.min(axis=1), self.static[:, 0]))
        self.b = np.vstack((self.hi.max(axis=1), self.static[:, 1]))

    def clear(self, observer, subject, eye, point):
        candidates = intersects(eye, point, self.a, self.b)
        count = len(self.lo)
        if candidates[count:].any():
            return False
        candidates[observer] = False
        if subject >= 0:
            candidates[subject] = False
        body = candidates[:count]
        return not body.any() or not intersects(eye, point, self.lo[body], self.hi[body]).any()

    def trace(self, eyes, points, observers=None, subjects=None):
        """并行检测一组有限线段，无主体编号时只查静态近接。精筛仍用原有逐轴判据。"""
        touch = observers is None
        lo, hi = (self.static[:, 0], self.static[:, 1]) if touch else (self.a, self.b)
        low, high = np.minimum(eyes, points), np.maximum(eyes, points)
        # 线段包围盒只排除确定不相交的组合，边界相等的交给精筛，保留近乎平行和端点容差。
        mask = (low[:, 0, None] <= hi[:, 0]) & (high[:, 0, None] >= lo[:, 0])
        for axis in (1, 2):
            mask &= low[:, axis, None] <= hi[:, axis]
            mask &= high[:, axis, None] >= lo[:, axis]
        rows, ids = np.nonzero(mask)
        if not touch:
            keep = (ids >= len(self.lo)) | ((ids != observers[rows]) & (ids != subjects[rows]))
            rows, ids = rows[keep], ids[keep]
        hit = intersects(eyes[rows], points[rows], lo[ids], hi[ids])
        rows, ids = rows[hit], ids[hit]
        if not touch and rows.size:
            person = ids < len(self.lo)
            rays, actors = rows[person], ids[person]
            fine = intersects(eyes[rays, None], points[rays, None], self.lo[actors], self.hi[actors])
            rows = np.concatenate((rows[~person], rays[fine.any(axis=1)]))
        visible = np.ones(len(eyes), dtype=bool)
        visible[rows] = False
        return visible

    def adjacent(self, a, b):
        """近身挤压可被遮住眼睛的人感知，但不能穿过实墙。"""
        return not intersects(a, b, self.static[:, 0], self.static[:, 1]).any()


@dataclass(frozen=True)
class NeighborPose:
    """可用于局部避让的最近一次观测，不含对方日程、身份标签或尚未执行的动作。"""

    index: int
    xy: np.ndarray
    velocity: np.ndarray
    yaw: float
    group: str
    label: str
    anchored: bool


@dataclass
class Percept:
    dog: Robot | None = None
    channel: str = ""
    bearing: float | None = None
    visible: list[Visual] = field(default_factory=list)
    neighbors: list[int] = field(default_factory=list)
    ttc: float = math.inf
    startled: bool = False
    dog_distance: float = math.inf
    leg_obstacle: np.ndarray | None = None
    nearby: dict[int, NeighborPose] | None = None
    familiar: set[int] | None = None
    glance: float | None = None

    @property
    def companions(self):
        """近身只知道有障碍。同行者必须先认出，手工感知则沿用给定的可见名单。"""
        return self.neighbors if self.familiar is None else self.familiar

    def local_people(self, people):
        """手工给定的近身观测按同一名单取值，仿真与重演均传入本人的不可变快照。"""
        return self.nearby if self.nearby is not None else {j: people[j] for j in self.neighbors}


def _visible_targets(eyes, zones, hips, targets, images, clear, adjacent, trace):
    """共用视锥与近身筛选。原生和重演按整批求交，单条回调用相同输入逐线求交。"""
    # 第一列为机器狗，主体号为负，与逐线回调一致，不排除任何受测人体。
    sources = np.array([-1, *(cue.source for cue in images), *range(len(hips))], dtype=int)
    first = 1 + len(images)
    distance = np.linalg.norm(hips[:, None, :2] - hips[None, :, :2], axis=2)
    near = distance <= 1.2
    np.fill_diagonal(near, False)
    active = zones != 0
    active[:, first:] &= distance <= 4.5
    active &= sources[None, :] != np.arange(len(eyes))[:, None]
    # 近身挤压允许遮住眼睛，不允许隔墙。已确认的近身对象不再发视觉射线。
    a, b = np.nonzero(near)
    if trace is not None:
        squeezed = trace(hips[a], hips[b])
    else:
        squeezed = np.array([adjacent is not None and adjacent(hips[i], hips[j]) for i, j in zip(a, b)], bool)
    active[a[squeezed], first + b[squeezed]] = False
    i, j = np.nonzero(active)
    if trace is not None:
        active[i, j] = trace(eyes[i], targets[j], i, sources[j])
    else:
        active[i, j] = [clear(int(row), int(sources[k]), eyes[row], targets[k]) for row, k in zip(i, j)]
    active[a[squeezed], first + b[squeezed]] = True
    return active


class Sense:
    """每人的反应计时从首次连续看见开始。失去视线后不延续目标真值。"""

    def __init__(self, spec, n, watchers=(), groups=()):
        self.recognition = {p.index: {q.index: -math.inf for q in party if q is not p}
                            for party in groups for p in party}
        self.watchers = watchers
        self.spec = spec
        self.n = n
        self.seen_since = np.full(n, np.inf)
        self.stimulus_since = [{} for _ in range(n)]
        self.blocks = np.zeros(n, dtype=int)
        self.cone_ticks = np.zeros(n, dtype=int)
        self.acquisitions = np.zeros(n, dtype=int)
        self.near_ticks = np.zeros(n, dtype=int)
        self.footing_ticks = np.zeros(n, dtype=int)

    def sample(self, now, people, heads, axes, hips, robot, bus, clear, adjacent=None, *, trace=None):
        cfg = self.spec["perception"]
        reflex = self.spec["reflex"]
        targets = np.vstack([robot.xyz, *(v.xyz for v in bus.images), hips])
        offset = 1 + len(bus.images)
        eyes = heads + .077 * axes
        zones = cones(eyes, axes, targets, cfg, [npc.phone_active for npc in people])
        visible = _visible_targets(eyes, zones, hips, targets, bus.images, clear, adjacent, trace)
        frames = []
        for i, npc in enumerate(people):
            eye, zone = eyes[i], zones[i]
            reading = Percept(bearing=bus.listen(eye))
            rel = robot.xyz[:2] - npc.xy
            distance = math.hypot(*rel)
            velocity = robot.velocity[:2] - npc.velocity
            fast_approach = robot.speed > reflex["speed_mps"] and float(rel @ robot.velocity[:2]) < 0.
            near = distance < cfg["pressure_m"] and fast_approach
            # 距离极近时允许身后脚步告警，但墙后只能听见方向，不知道机器狗位置。
            if near and reading.bearing is None:
                reading.bearing = math.atan2(rel[1], rel[0])
            direct = bool(visible[i, 0])
            if zone[0]:
                self.cone_ticks[i] += 1
                self.blocks[i] += int(not direct)
            if direct:
                if not np.isfinite(self.seen_since[i]):
                    self.seen_since[i] = now
                    self.acquisitions[i] += 1
            else:
                self.seen_since[i] = math.inf
            peripheral_delay = npc.reaction_s * (1. + .36 * npc.traits.distraction)
            delay = peripheral_delay if zone[0] == 1 else npc.reaction_s
            if direct and now - self.seen_since[i] + 1e-9 >= delay:
                reading.channel = "central" if zone[0] == 2 else "peripheral"
            elif near and (direct or clear(i, -1, eye, robot.xyz)):
                self.near_ticks[i] += 1
                reading.channel = "pressure"
            if reading.channel:
                if reading.channel == "pressure":
                    # 未达到视觉识别条件时，落脚避碰也只能按脚步速度方向估计来者朝向。
                    direction = math.atan2(robot.velocity[1], robot.velocity[0])
                    reading.dog = Robot(robot.xyz, robot.velocity, direction)
                else:
                    reading.dog = robot
                reading.dog_distance = distance
                reading.ttc = float(closest_approach(rel, velocity, .62))
                # 远离或切向经过不算主动闯入。本人仍可能撞向正在退让的机器狗，保留独立的相对碰撞判据。
                intrusion = fast_approach and distance < reflex["distance_m"]
                converging = float(rel @ velocity) < 0.
                reading.startled = converging and (intrusion or reading.ttc < reflex["ttc_s"])
            elif distance < 1.25 and (direct or clear(i, -1, hips[i], robot.xyz)):
                # 脚边的低矮实体仅作为局部落脚障碍。没有类别、航向、速度，也不提前触发社交或报警。
                reading.leg_obstacle = robot.xyz[:2].copy()
                self.footing_ticks[i] += 1
            # 听声可以即时转头。读屏时认出事件仍需连续通视，遮挡、换人或再次掉落都重新计时。
            started = {}
            for j in np.flatnonzero(visible[i, 1:offset]):
                stim = bus.images[j]
                if not npc.phone_active:
                    reading.visible.append(stim)
                    continue
                key = (stim.kind, stim.source, stim.subject, stim.onset)
                started[key] = self.stimulus_since[i].get(key, now)
                latency = peripheral_delay if zone[1+j] == 1 else npc.reaction_s
                if now - started[key] + 1e-9 >= latency:
                    reading.visible.append(stim)
            self.stimulus_since[i] = started
            reading.neighbors = np.flatnonzero(visible[i, offset:]).tolist()
            frames.append(reading)
        self._watch_bags(frames, people, eyes, hips, zones[:, offset:], clear)
        self._recognize(now, frames, eyes, hips, zones[:, offset:], clear)
        return frames

    def _watch_bags(self, frames, people, eyes, hips, zones, clear):
        # 近身触感不能认出看管人。初见只记录与包同框的近旁行人，之后仍要眼睛通视才知道其去向。
        for i in self.watchers:
            if people[i].departed:
                continue
            person = people[i].watched_person
            bags = [s.xyz[:2] for s in frames[i].visible if s.kind == "bag"]
            candidates = [person] if person is not None else np.flatnonzero(zones[i])
            for j in candidates:
                if j == i or not zones[i, j]:
                    continue
                if person is None and not any(math.dist(hips[j, :2], xy) < 1.2 for xy in bags):
                    continue
                if clear(i, int(j), eyes[i], hips[j]):
                    frames[i].visible.append(Visual("attendant", int(j), hips[j]))

    def _recognize(self, now, frames, eyes, hips, zones, clear):
        # 同伴交谈时转头不必立即失认。但仅从人群背后擦身经过，不能识别一个从未见过的同行者。
        for i, memory in self.recognition.items():
            reading = frames[i]
            reading.familiar = set()
            for j in memory:
                if j not in reading.neighbors or not clear(i, j, eyes[i], hips[j]):
                    continue
                if zones[i, j]:
                    memory[j] = now
                if now - memory[j] < 3.:
                    reading.familiar.add(j)
            # 转头只基于已感到的近身方位。同行记忆衰减时再看一眼，对方离开后不再跟踪。
            glance = [j for j in reading.familiar if now - memory[j] >= 1.5]
            if not reading.familiar:
                glance = [j for j in reading.neighbors if not zones[i, j]]
            if glance:
                person = min(glance, key=lambda j: math.dist(hips[j, :2], hips[i, :2]))
                delta = hips[person, :2] - hips[i, :2]
                reading.glance = math.atan2(delta[1], delta[0])
