"""同行者只记住本人在视线或无墙近接范围中感知过的位置。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .citizens import Intent
from .reaction import face
from .steering import normalize


# 缓存的向量均为当时的副本。失联后不再持有同行者或其当前位置的引用。
@dataclass
class _Contact:
    time_s: float
    peer: np.ndarray
    observer: np.ndarray
    speed: float | None
    look_until: float | None = None


class CompanionMemory:
    """短时失联时转身确认同伴。会合仍由日程中的约定地点和等候期限负责。"""

    def __init__(self):
        self.last: dict[int, _Contact] = {}
        self.retried = False

    def observe(self, person, now, visible):
        self.last = {k: v for k, v in self.last.items() if now - v.time_s < 4.5}
        for index, xy in visible:
            previous = self.last.get(index)
            speed = None
            if previous and 0. < now - previous.time_s < .25:
                speed = math.dist(xy, previous.peer) / (now - previous.time_s)
            self.last[index] = _Contact(now, xy.copy(), person.xy.copy(), speed)

    def look_back(self, person, now, goal, seen, road):
        # 普通到站照常会合。让出路口、过街队列和局部避让空间，不在机器狗近前或拥堵中停步。
        if (not self.last or math.dist(person.xy, goal) < 1.45 or person.reservation in road.opposite
                or seen.leg_obstacle is not None or seen.dog_distance < 2.2 or seen.ttc < 3. or person.blocked > 1.7):
            return None
        side = road.bank(person.xy, -.45)
        if road.opposite and (not side or any(math.dist(person.xy, road.crosswalk_goal(k)) < 1.3 for k in road.lanes)):
            return None
        for contact in self.last.values():
            age = now - contact.time_s
            if age < .8 or contact.speed is None or (road.opposite and road.bank(contact.peer) != side):
                continue
            if contact.look_until is None:
                # 按最后两次近距观测的速率假设同伴已经转向追赶。只在仍明显落后时回望。
                axis = normalize(goal - contact.observer)
                if ((contact.observer - contact.peer) @ axis <= 0.
                        or (person.xy - contact.peer) @ axis - age * contact.speed < 2.25):
                    continue
                # 同一条观测只触发一次。等待期间不因外推间距来回抖动而碎步启停。
                contact.look_until = now + 1.2
            if now < contact.look_until:
                return Intent("regroup", pose="look", face=face(person.xy, contact.peer))

    def retry(self, person, goal):
        """有失散迹象时为本次预约重算一次路线，持续堵塞仍会按原期限改约。"""
        if self.retried:
            return False
        # 保留约定的条件是队伍已散开，且最后观察到的同伴仍落后或几乎停住。
        if not any(math.dist(c.observer, c.peer) > 1.45 and c.speed is not None
                   and (c.speed < .3 or (c.peer - c.observer) @ (goal - c.observer) < 0.)
                   for c in self.last.values()):
            return False
        self.retried = True
        person.target = None
        return True
