"""预约交互点，按精力、同行关系、距离和排队成本调度日常生活。"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from .citizens import Intent, NpcArchetype, seat_point
from .reaction import face
from .steering import bearing, left


class Schedule:
    def __init__(self, network, people, announce, dt=.1):
        self.net, self.people, self.announce = network, people, announce
        self.dt = dt
        self.unattended = set()
        self.slots = defaultdict(list)
        self.in_transit = defaultdict(list)
        self.groups = defaultdict(list)
        self.opposite = {}
        for a, b in network.spec["crossings"]:
            self.opposite[a], self.opposite[b] = b, a
        for p in people:
            if p.group:
                self.groups[p.group].append(p)
            if p.assignment in ("owner", "return_bag"):
                self.reserve(p, p.home)
            p.routine_after = p.rng.uniform(11., 31.)

    def release(self, p):
        if p.reservation:
            group = self.in_transit[p.reservation]
            if p.index in group:
                group.remove(p.index)
            else:
                self.slots[p.reservation].remove(p.index)
            p.reservation = ""

    def reserve(self, p, key):
        self.release(p)
        self.slots[key].append(p.index)
        p.next_point = p.reservation = key

    def green(self, now):
        red, green, amber = self.net.spec["signal_s"]
        return red <= now % (red + green + amber) < red + green

    def choose(self, p, now):
        group = self.groups[p.group] if p.group else [p]
        lead = group[0].reservation
        if (p is not group[0] and lead and group[0].phase_name != "crossing"
                and len(self.slots[lead]) < self.net.points[lead].capacity):
            key = lead
        else:
            best, key = -math.inf, ""
            for q in self.net.points.values():
                load = len(self.slots[q.name])
                if load + len(group) > q.capacity or q.name == p.next_point or q.name in self.unattended:
                    continue
                if q.kind not in p.preferred and q.kind != "transit":
                    continue
                if p.occupied_hands and q.kind in ("bench", "chat", "photo"):
                    continue
                if q.kind == "crossing" and q.name not in self.opposite:
                    continue
                if q.kind != "bench" and not self.net.free(q.xy):
                    continue
                d = math.dist(q.xy, p.xy)
                if d < 2.2:
                    continue
                score = p.rng.gumbel() - .064 * d - .45 * load
                score += 1.7 * (q.kind in p.preferred)
                score += 4.7 * (1. - p.energy) * (q.kind in ("bench", "rest"))
                score += 1.5 * p.traits.curiosity * (q.kind in ("display", "photo"))
                score += 1.2 * (q.kind == "chat" and bool(p.group))
                if score > best:
                    best, key = score, q.name
        if key:
            self.reserve(p, key)
            p.start("going", now)
        else:
            p.start("waiting", now, .8)

    def initial(self, p, now):
        task = p.assignment
        if task == "chat":
            p.start("chat", now, 7.8)
        elif task in ("shoe", "photo", "pick_self"):
            self.micro(p, now, task)
        elif task == "cross" and p.home in self.opposite:
            self.reserve(p, self.opposite[p.home])
            p.start("going", now)
        elif task in ("cross", "line", "commute", "rest"):
            self.reserve(p, p.home)
            p.start("going", now)
        else:
            self.choose(p, now)

    def micro(self, p, now, name):
        duration = {"shoe": p.rng.uniform(4., 6.), "pick_self": 2.5, "stretch": 3.8,
                    "watch_time": 2.3, "photo": 4.1}[name]
        self.announce(name, p, "routine")
        p.start(name, now, duration)

    def chat(self, p, now, seen):
        group = self.groups[p.group]
        person = next((q for q in group if q.index in seen.neighbors), None)
        return Intent("chat", pose="wave" if int(now / 2.8) % len(group) == group.index(p) else "look",
                      face=face(p.xy, person.xy) if person else None)

    def _goal(self, p, q):
        forward = bearing(q.yaw)
        crossing = self.in_transit[q.name]
        rank = (crossing if p.index in crossing else self.slots[q.name]).index(p.index)
        if q.kind == "queue":
            return q.xy - .94 * rank * forward
        if q.kind == "bench":
            return seat_point(q, 0.) + .75 * forward
        group = self.groups[p.group]
        if p.group:
            rank = group.index(p) - (len(group) - 1) / 2
        goal = q.xy + left(forward) * (rank * .87)
        return goal if self.net.free(goal) else q.xy

    def _arrived(self, p, q, now):
        if q.kind == "queue":
            p.start("in_line", now, p.rng.uniform(2., 4.))
        elif q.name in self.opposite and p.phase_name != "crossing":
            p.start("check_traffic", now, p.rng.uniform(.85, 1.65))
        elif q.kind == "bench":
            p.hold_origin = p.xy.copy()
            p.start("seated", now, p.rng.uniform(9., 18.))
            self.announce("rest", p, "bench")
        elif q.kind == "chat" and p.group:
            p.start("chat", now, 5.)
            self.announce("chat", p, "friends")
        elif p.group:
            p.start("regroup", now, 4.8)
        elif q.kind in ("display", "photo", "rest", "loading", "shop"):
            p.start("browse", now, p.rng.uniform(3., 6.5))
            self.announce("browse", p, q.kind)
        else:
            self.release(p)
            self.choose(p, now)

    def chair(self, p, q, now, side=0.):
        """入座背移，起身向前离开。坐定时根节点对准座面，不能穿过椅背去寻路。"""
        elapsed, remaining = now - p.phase_since, p.due - now
        anchor = seat_point(q, side)
        ratio = max(0., min(1., min(elapsed, remaining) / 1.32))
        p.xy = p.hold_origin + (anchor - p.hold_origin) * ratio
        return Intent("seated", pose="chair", duration=p.due - p.phase_since, face=q.yaw)

    def next(self, p, now, seen):
        if p.phase_name == "new":
            self.initial(p, now)
        if p.phase_name == "going" and now >= p.routine_after and not p.group and not p.occupied_hands:
            p.routine_after = now + p.rng.uniform(24., 48.)
            lo, hi = self.net.spec["road"]["y"]
            if (p.role not in (NpcArchetype.COMMUTER, NpcArchetype.PHONE, NpcArchetype.COURIER)
                    and not lo < p.xy[1] < hi):
                self.micro(p, now, str(p.rng.choice(["shoe", "watch_time", "stretch", "pick_self"])))
        for _ in range(3):
            state = p.phase_name
            q = self.net.points.get(p.reservation)
            if state in ("going", "crossing"):
                goal = self._goal(p, q)
                if math.dist(p.xy, goal) < (.19 if q.kind == "bench" else .34):
                    self._arrived(p, q, now)
                    continue
                if p.blocked > 6.:
                    self.release(p)
                    self.choose(p, now)
                    continue
                pace = p.speed
                if p.group:
                    for peer in self.groups[p.group]:
                        if peer.index in seen.neighbors and math.dist(p.xy, peer.xy) > 1.45:
                            if math.dist(p.xy, goal) < math.dist(peer.xy, goal):
                                pace *= .66
                return Intent(state, goal, pace)
            if state == "in_line":
                first = self.slots[q.name][0] == p.index
                goal = self._goal(p, q)
                if math.dist(p.xy, goal) > .24:
                    p.due = now + 2.1
                    return Intent("queue_advance", goal, .72)
                if not first or now < p.due:
                    return Intent("queue_wait", pose="look", face=q.yaw)
            if state == "check_traffic":
                destination = self.opposite[q.name]
                if (now < p.due or not self.green(now) or seen.ttc < 3.
                        or len(self.in_transit[destination]) >= q.capacity):
                    return Intent(state, pose="look", face=q.yaw, focus=q.yaw + .95 * math.sin(2.4 * now))
                # 穿行者释放本侧等待位，进入过街通道，避免两岸满员互相等空位。
                self.release(p)
                self.in_transit[destination].append(p.index)
                p.next_point = p.reservation = destination
                p.start("crossing", now)
                self.announce("crossing", p, "signal")
                continue
            if state == "seated":
                result = self.chair(p, q, now)
                if now < p.due:
                    return result
                p.energy = 1.
            if now < p.due:
                if state == "regroup":
                    peers = [peer for peer in self.groups[p.group] if peer is not p]
                    if not all(peer.index in seen.neighbors and math.dist(p.xy, peer.xy) < 2.1 for peer in peers):
                        return Intent("regroup", pose="look", face=q.yaw)
                    self.release(p)
                    self.choose(p, now)
                    continue
                if state == "chat":
                    return self.chat(p, now, seen)
                if state == "browse":
                    return Intent("browse", pose="watch", face=q.yaw)
                pose = {"shoe": "bend", "pick_self": "grip", "photo": "watch", "stretch": "tired",
                        "watch_time": "look"}.get(state, "idle")
                return Intent(state, pose=pose, duration=p.due - p.phase_since,
                              overlay="phone" if state in ("photo", "watch_time") else "")
            if state in ("shoe", "pick_self", "stretch", "watch_time", "photo") and q:
                p.start("going", now)
            else:
                self.release(p)
                self.choose(p, now)
        return Intent("waiting", pose="idle")
