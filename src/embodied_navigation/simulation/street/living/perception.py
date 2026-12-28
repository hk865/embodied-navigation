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
    vector = targets - eye
    norm = np.linalg.norm(vector, axis=-1)
    cos = vector @ axis / np.maximum(norm, 1e-9)
    zone = np.zeros(len(targets), dtype=np.int8)
    scale = cfg["phone_scale"] if distracted else 1.
    for name, number in (("peripheral", 1), ("central", 2)):
        angle, reach = cfg[name]
        zone[(norm <= reach * scale) & (cos >= math.cos(math.radians(angle * scale)))] = number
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

    def adjacent(self, a, b):
        """近身挤压可被遮住眼睛的人感知，但不能穿过实墙。"""
        return not intersects(a, b, self.static[:, 0], self.static[:, 1]).any()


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


class Sense:
    """每人的反应计时从首次连续看见开始。失去视线后不延续目标真值。"""

    def __init__(self, spec, n):
        self.spec = spec
        self.n = n
        self.seen_since = np.full(n, np.inf)
        self.stimulus_since = [{} for _ in range(n)]
        self.blocks = np.zeros(n, dtype=int)
        self.cone_ticks = np.zeros(n, dtype=int)
        self.acquisitions = np.zeros(n, dtype=int)
        self.near_ticks = np.zeros(n, dtype=int)
        self.footing_ticks = np.zeros(n, dtype=int)

    def sample(self, now, people, heads, axes, hips, robot, bus, clear, adjacent=None):
        cfg = self.spec["perception"]
        reflex = self.spec["reflex"]
        targets = np.vstack([robot.xyz, *(v.xyz for v in bus.images), hips])
        offset = 1 + len(bus.images)
        frames = []
        for i, npc in enumerate(people):
            eye = heads[i] + .077 * axes[i]
            reading = Percept(bearing=bus.listen(eye))
            zone = cones(eye, axes[i], targets, cfg, npc.phone_active)
            rel = robot.xyz[:2] - npc.xy
            distance = math.hypot(*rel)
            velocity = robot.velocity[:2] - npc.velocity
            fast_approach = robot.speed > reflex["speed_mps"] and float(rel @ robot.velocity[:2]) < 0.
            near = distance < cfg["pressure_m"] and fast_approach
            # 距离极近时允许身后脚步告警，但墙后只能听见方向，不知道机器狗位置。
            if near and reading.bearing is None:
                reading.bearing = math.atan2(rel[1], rel[0])
            direct = bool(zone[0]) and clear(i, -1, eye, robot.xyz)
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
            for j in np.flatnonzero(zone[1:offset]):
                stim = bus.images[j]
                if stim.source != i and clear(i, stim.source, eye, stim.xyz):
                    if not npc.phone_active:
                        reading.visible.append(stim)
                        continue
                    key = (stim.kind, stim.source, stim.subject, stim.onset)
                    started[key] = self.stimulus_since[i].get(key, now)
                    latency = peripheral_delay if zone[1+j] == 1 else npc.reaction_s
                    if now - started[key] + 1e-9 >= latency:
                        reading.visible.append(stim)
            self.stimulus_since[i] = started
            # 对邻人只感知近身挤压或视野内的运动。人群配对不提供穿墙的位置。
            norm = np.linalg.norm(hips[:, :2] - hips[i, :2], axis=1)
            near_body = (norm <= 1.2) | ((zone[offset:] > 0) & (norm <= 4.5))
            for j in np.flatnonzero(near_body):
                if i == j:
                    continue
                squeezed = norm[j] <= 1.2 and adjacent is not None and adjacent(hips[i], hips[j])
                if squeezed or clear(i, int(j), eye, hips[j]):
                    reading.neighbors.append(int(j))
            frames.append(reading)
        return frames
