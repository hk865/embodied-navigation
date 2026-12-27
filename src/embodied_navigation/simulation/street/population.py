"""社区行人在原生导航网上往来、让行、停留。控制器与出生点只供仿真使用。"""

from dataclasses import dataclass
import random

import numpy as np
from scipy.spatial import cKDTree

from .patrol_route import in_bounds


@dataclass
class Resident:
    body: object
    controller: object
    zone: str
    pace: float
    goal: object = None
    rest_until: float = 0.0
    due: float = 0.0
    yield_until: float = -float("inf")


class PedestrianPopulation:
    def __init__(self, scene, profile):
        self.scene = scene
        self.rng = random.Random(scene.cfg["seed"])
        self.people = []
        self.zones = {}
        self.lost = {}
        self.inactive = {}
        self.target = scene.cfg["profiles"][profile]

    def _walkways(self):
        """按街块采样避开车道，主街两个独立计数区保留各自配额。"""
        cfg = self.scene.cfg
        nav = self.scene.world.get_random_location_from_navigation
        pts = [p for p in (nav() for _ in range(9000)) if p is not None and p.z < 0.3]
        xy = np.array([(p.x, p.y) for p in pts])
        self.nav = pts
        self.xy = xy
        self.tree = cKDTree(xy)
        usable = in_bounds(xy, cfg["bounds_m"])
        # 起点的行李、横道事件与车辆留在原位，不能让人从重叠位置出生。
        usable &= ~in_bounds(xy, (-85, 2, -68, 9))
        for zone, rect in cfg["corridors"].items():
            inside = in_bounds(xy, rect)
            self.zones[zone] = [pts[i] for i in np.flatnonzero(inside & usable)]
            usable &= ~inside
        self.zones["blocks"] = [pts[i] for i in np.flatnonzero(usable)]

    def setup(self):
        scene = self.scene
        scene.world.set_pedestrians_cross_factor(0.0)
        self._walkways()
        library = sorted((b.id for b in scene.library.filter("walker.pedestrian.*")
                          if b.get_attribute("age").as_str() == "adult"))
        occupied = []
        roles = []
        for name, points in self.zones.items():
            count = self.target.get(name, self.target["people"] - len(occupied))
            self.rng.shuffle(points)
            for p in points:
                if count <= 0:
                    break
                if any((p.x - x)**2 + (p.y - y)**2 < 1.15**2 for x, y in occupied):
                    continue
                pos = scene.api.Location(p.x, p.y, p.z + 1.15)
                tr = scene.api.Transform(pos, scene.api.Rotation(yaw=self.rng.uniform(-180, 180)))
                bp = scene.library.find(self.rng.choice(library))
                bp.set_attribute("is_invincible", "false")
                actor = scene.world.try_spawn_actor(bp, tr)
                if actor:
                    occupied.append((p.x, p.y))
                    roles.append((name, actor))
                    count -= 1
            if count:
                raise RuntimeError(f"{name} 可用出生点不足，还差 {count} 人")
        ctrl = scene.library.find("controller.ai.walker")
        for zone, actor in roles:
            aid = scene.world.spawn_actor(ctrl, scene.api.Transform(), attach_to=actor)
            self.people.append(Resident(actor, aid, zone, self.rng.uniform(1.05, 1.52)))
        scene.world.tick()
        for resident in self.people:
            resident.controller.start()
            self._depart(resident, resident.body.get_location(), 0)

    def _depart(self, person, point, t):
        """商业街沿街往返，普通街块优先选择同街块目的地。"""
        choices = self.rng.choices(self.zones[person.zone], k=50)
        if person.zone == "blocks":
            def block(p):
                return p.x < -45, p.y < 18, p.y < 65, p.x < 42
            nearby = [p for p in choices if block(p) == block(point)]
            candidates = nearby or choices
            goal = min(candidates, key=lambda p: abs(p.distance(point) - 34))
        else:
            goal = max(choices, key=lambda p: abs(p.x - point.x))
        person.controller.go_to_location(goal)
        person.controller.set_max_speed(person.pace)
        person.goal = goal
        person.due = t + 1.8 * point.distance(goal) / person.pace + 15

    def update(self, t):
        """接近目的地短暂停留，若导航停滞则在原地重新选点。"""
        for index, r in enumerate(self.people):
            if index in self.inactive or index in self.lost:
                continue
            if t < max(r.yield_until, r.rest_until):
                continue
            p = r.body.get_location()
            if np.isfinite(r.yield_until):
                r.yield_until = -float("inf")
                r.controller.go_to_location(r.goal)
                r.controller.set_max_speed(r.pace)
            if r.goal is None or t > r.due:
                self._depart(r, p, t)
            elif (p.x - r.goal.x)**2 + (p.y - r.goal.y)**2 < 1.0:
                r.controller.set_max_speed(0)
                r.rest_until = t + self.rng.uniform(2, 12)
                r.goal = None

    def make_room(self, t, frame, ahead):
        """人行道上的邻近行人提前绕行。只调行人目的地，机位不读取人群真值。"""
        now = np.array([frame.x, frame.y])
        future = np.array([ahead.x, ahead.y])
        route = future - now
        here = self.positions()[:, :2]
        for k in np.flatnonzero(np.linalg.norm(here - now, axis=1) < 5.0):
            person = self.people[k]
            if k in self.inactive or t < person.yield_until or person.goal is None:
                continue
            v = person.body.get_velocity()
            q = here[k] - now
            d = np.array([v.x, v.y]) * 2 - route
            closest = q + d * np.clip(-(q @ d) / max(1e-6, d @ d), 0, 1)
            if np.linalg.norm(closest) > 1.55:
                continue
            # 只选附近导航网上的点，目标尽量沿原前进方向，远离即将经过的路段。
            ids = self.tree.query_ball_point(here[k], 3.2)
            if not ids:
                continue
            candidates = self.xy[ids]
            r = candidates - now
            u = np.clip(r @ route / max(1e-6, route @ route), 0, 1)
            gap = np.linalg.norm(r - u[:, None] * route, axis=1)
            step = candidates - here[k]
            score = np.minimum(gap, 2.2) + 0.28 * step @ [v.x, v.y] - 0.16 * np.linalg.norm(step, axis=1)
            person.controller.go_to_location(self.nav[ids[int(score.argmax())]])
            person.yield_until = t + 2.0

    def positions(self):
        """独立保留每个出生角色的轨迹列。退场后留空，不在原位复制角色。"""
        points = np.full((len(self.people), 3), np.nan)
        for index, r in enumerate(self.people):
            if index in self.lost:
                continue
            if not r.body.is_alive:
                self.lost[index] = dict(frame=self.scene.world.get_snapshot().frame, actor=r.body.id,
                                        controller_alive=r.controller.is_alive)
                continue
            p = r.body.get_location()
            # 原生控制器有时先于角色消失。保留躯体的几何占用，单独记录失控时刻。
            if index not in self.inactive and not r.controller.is_alive:
                self.inactive[index] = dict(frame=self.scene.world.get_snapshot().frame, actor=r.body.id,
                                            x=p.x, y=p.y, z=p.z, controller=r.controller.id)
            points[index] = p.x, p.y, p.z
        if len(self.lost.keys() | self.inactive.keys()) == len(self.people):
            raise RuntimeError("场景内所有行人均已失效")
        return points

    def close(self):
        for r in self.people:
            if r.controller.is_alive:
                r.controller.stop()
        destroy = self.scene.api.command.DestroyActor
        self.scene.client.apply_batch_sync([destroy(a) for r in self.people for a in (r.controller, r.body)
                                            if a.is_alive], False)
