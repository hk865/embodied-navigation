"""场景导演只布设机会。本人视听、物品占有关系和真实到达共同决定事件能否发生。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from embodied_navigation.common.geometry.rigid import wrap_angle

from .citizens import Intent, seat_point
from .perception import Visual
from .reaction import face
from .steering import bearing


@dataclass
class Item:
    kind: str
    owner: int
    holder: int | None
    xyz: np.ndarray
    yaw: float
    state: str
    since: float = 0.


class Activities:
    def __init__(self, schedule, incidents, announce, bus, config):
        self.schedule = schedule
        self.net = schedule.net
        self.people = schedule.people
        self.incidents, self.announce, self.bus = incidents, announce, bus
        self.radius = config["perception"]["sound_m"]
        self.items = {}
        self.reach = {}
        self.gates = set()
        self.travel = 0.
        self.last_pos = None
        self.carrier_state = None
        for p in self.people:
            if p.assignment == "senior" and "fall" in incidents:
                # 取消事件角色已经使用的休息席，不改变通行区域和施救者的感知。
                self.schedule.unattended.add(p.home)
            if p.assignment in ("owner", "return_bag"):
                q = self.net.points[p.home]
                held = p.assignment == "return_bag"
                position = np.r_[seat_point(q, .26) + .18 * bearing(q.yaw), self.net.height(q.xy) + .429]
                self.items[p.home] = Item("bag", p.index, p.index if held else None, position, q.yaw,
                                          "held" if held else "bench")
                if not held:
                    p.hold_origin = seat_point(q, -.30) + .80 * bearing(q.yaw)
                    p.start("seated", -3., 1000. if "removal" in incidents else 18.)
                    self.announce("bench_bag", p, "bench")
            if p.assignment == "carrier":
                self.items["box"] = Item("box", p.index, p.index, np.zeros(3), p.yaw, "held")

    def advance(self, robot):
        # 阈值滤去原地站立时的小幅足式姿态抖动，不能用仿真时长替代行进。
        pos = robot.xyz[:2]
        self.carrier_state = robot
        if self.last_pos is None:
            self.last_pos = pos.copy()
        walked = math.dist(pos, self.last_pos)
        if walked >= .18:
            self.travel += walked
            self.last_pos = pos.copy()
        for key, gate in self.net.spec["gates"].items():
            if self.travel >= gate["travel_m"] and math.dist(pos, gate["center"]) <= gate["radius_m"]:
                self.gates.add(key)

    def broadcast(self, now, heads, hips):
        for p in self.people:
            if p.phase_name == "fallen" and heads[p.index, 2] < self.net.height(p.xy) + .64:
                self.bus.images.append(Visual("person_down", p.index, heads[p.index], onset=p.phase_since))
            if p.label in ("kneel_check", "beckon", "watch_circle", "call"):
                self.bus.images.append(Visual("gather", p.index, hips[p.index]))
        for k, item in enumerate(self.items.values()):
            if item.state == "bench":
                self.bus.images.append(Visual("bag", -2-k, item.xyz, item.owner))
                self.bus.images.append(Visual("attendant", item.owner, hips[item.owner]))
            elif item.state == "removed" and now - item.since < 3.:
                self.bus.images.append(Visual("taking_bag", item.holder, hips[item.holder], item.owner, item.since))
            elif item.state == "ground":
                self.bus.images.append(Visual("box_down", -2-k, item.xyz, item.owner, item.since))

    def _handling(self, p, now, q, item, take):
        forward = bearing(q.yaw)
        reach, side = self.reach.get(p.model, (.52, .01))
        goal = item.xyz[:2] + reach * forward + side * bearing(q.yaw + math.pi / 2)
        heading = q.yaw + math.pi
        action = "pickup" if take else "place"
        if p.phase_name != action:
            gap = math.dist(p.xy, goal)
            if gap > .29:
                return Intent("approach_bag", goal, min(p.speed, 1.), focus=face(p.xy, q.xy))
            # 座面邻近处不能要求通用避碰器消灭最后几厘米的余量。只对已抵达且可达的手部工作位对正。
            if gap > .001:
                if not self.net.connects(p.xy, goal[None])[0]:
                    return Intent("approach_bag", goal, .65, focus=heading)
                delta = min(gap, .42 * self.schedule.dt)
                p.xy = p.xy + (goal-p.xy) * (delta/gap)
                p.covered += delta
                return Intent("align_bag", face=heading)
            p.start(action, now, 2.6)
        intruder = p.index != item.owner
        if now - p.phase_since + 1e-8 >= 1.3:
            if take and item.state == "bench":
                item.holder, item.since = p.index, now
                item.state = "removed" if intruder else "held"
                self.schedule.unattended.discard(q.name)
                self.announce("third_party_pickup" if intruder else "own_pickup", p, "grip", item.owner)
            if not take and item.state == "held":
                item.holder, item.since, item.state = None, now, "bench"
                self.announce("own_place", p, "bench")
        if now < p.due:
            return Intent(action, pose="grip" if take else "place", face=heading, duration=2.6)
        if not take:
            p.start("approach_seat", now)
        else:
            p.departed = True
            self.schedule.release(p)
            p.start("leaving", now)
            self.schedule.reserve(p, self.net.spec["departures"]["escape" if intruder else "owner"])
            p.start("going", now)
        return None

    def _bench(self, p, now, q, seen):
        item = self.items[p.home]
        if p.phase_name in ("new", "place"):
            intent = self._handling(p, now, q, item, False)
            if intent:
                return intent
        if p.phase_name == "approach_seat":
            approach = seat_point(q, -.30) + .80 * bearing(q.yaw)
            if math.dist(p.xy, approach) > .18:
                return Intent("approach_seat", approach, .87, face=q.yaw)
            p.hold_origin = p.xy.copy()
            p.start("seated", now, p.rng.uniform(8.5, 13.))
        if p.phase_name == "seated":
            if p.assignment == "owner" and "removal" in self.incidents and "removal" in self.gates:
                p.due = min(p.due, now + 1.75)
            intent = self.schedule.chair(p, q, now, side=-.30, seen=seen)
            if now < p.due:
                return intent
            if p.assignment == "owner" and "removal" in self.incidents:
                p.left_item = p.departed = True
                self.schedule.unattended.add(q.name)
                self.announce("left_bag", p, "departure")
                self.schedule.reserve(p, self.net.spec["departures"]["browse"])
                p.start("going", now)
                return None
            p.start("to_pick", now)
        return self._handling(p, now, q, item, True)

    def _observe_bag(self, p, seen, q, now):
        item = self.items[q.name]
        bag = next((s for s in seen.visible if s.kind == "bag" and s.subject == item.owner), None)
        owner = None
        if bag:
            p.bag_seen, p.last_bag = bag.xyz[:2].copy(), now
            owner = next((s for s in seen.visible if s.kind == "attendant" and s.source == bag.subject), None)
            if owner and math.dist(owner.xyz[:2], p.bag_seen) < 2.6:
                p.saw_owner, p.left_item, p.first_unattended = True, False, math.inf
            elif p.saw_owner and (owner or p.left_item):
                p.left_item = True
                p.first_unattended = min(p.first_unattended, now)
        if p.phase_name in ("toward_bag", "pickup"):
            if item.state == "bench" and not p.left_item:
                p.start("new", now)
                return Intent("abort_pickup", pose="look", face=q.yaw + math.pi)
            if p.phase_name == "pickup" or (now - p.last_bag < 3. and p.left_item):
                return self._handling(p, now, q, item, True)
            p.start("new", now)
        toward = face(p.xy, p.bag_seen if p.bag_seen is not None else q.xy)
        if p.phase_name == "scout":
            if now < p.due:
                return Intent("scout", pose="watch", face=toward,
                              focus=toward + 1.09 * math.sin((now - p.phase_since) * 2.65))
            if bag and p.left_item:
                p.start("toward_bag", now)
                self.announce("approach_unattended", p, "sight", item.owner)
            elif now - p.due > 1.8:
                p.start("new", now)
        elif bag and now - p.first_unattended > 1.75 and "removal" in self.incidents:
            p.start("scout", now, 2.4)
        # 同时看得见人和包时，头部跟随两条视线的角平分线。身体继续面向长椅。
        # 一旦失去视线，只回看上次亲眼见过的包，不根据隐藏主人位置作判断。
        focus = toward
        if owner is not None and not p.left_item:
            focus += .5 * wrap_angle(face(p.xy, owner.xyz) - toward)
        return Intent("browse_bench", pose="idle", face=toward, focus=focus)

    def _clear_landing(self, person, yaw):
        """导演只在身体扫掠段可用时释放失衡动作。预测来人时只延后开场，不给角色提供隐蔽目标。"""
        start = person.xy
        axis = bearing(yaw)
        end = start + 1.84 * axis
        if not self.net.free(end) or not self.net.connects(start, end[None])[0]:
            return False
        others = [(p.xy, p.velocity, .68) for p in self.people if p is not person]
        if self.carrier_state is not None:
            robot = self.carrier_state
            others.append((robot.xyz[:2], robot.velocity[:2], .92))
        for origin, v, clearance in others:
            delta = origin - start
            projection = min(1.84, max(0., float(delta @ axis)))
            if math.hypot(*(delta - projection * axis)) < clearance:
                return False
            relative = v - axis * (1.84 / 1.33)
            t = min(1.33, max(0., -float(relative @ delta) / max(float(relative @ relative), 1.e-8)))
            if math.hypot(*(delta + t * relative)) < clearance + .14:
                return False
        return True

    def _fall(self, p, now, q):
        if p.phase_name != "fallen":
            if "fall" not in self.gates or not self._clear_landing(p, q.yaw):
                return Intent("winded", pose="tired", face=q.yaw)
            p.start("fallen", now, p.rng.uniform(12., 25.) + 5.4)
            p.hold_origin, p.fall_heading = p.xy.copy(), q.yaw
            self.announce("person_fall", p, "loss_of_balance")
        t = now - p.phase_since
        if p.pause_s < 1.2 <= t:
            self.bus.emit(p.xy, self.radius, now)
            self.announce("impact", p, "ground")
        p.pause_s = t
        dist = np.interp(t, [0., .33, .67, 1., 1.33], [0., .38, .97, 1.53, 1.84])
        p.xy = p.hold_origin + dist * bearing(p.fall_heading)
        p.due = min(p.due, max(p.phase_since + 9., p.assisted_at + 8.))
        if now < p.due:
            return Intent("fallen", pose="fall", duration=p.due - p.phase_since, face=p.fall_heading)
        self.announce("recovery", p, "assisted" if np.isfinite(p.assisted_at) else "rest")
        p.departed = True
        self.schedule.unattended.discard(p.home)
        self.schedule.reserve(p, self.net.spec["departures"]["recovery"])
        p.start("going", now)
        return None

    def _carrier(self, p, now):
        if "drop" not in self.gates:
            return Intent("secure_box", pose="lift")
        if p.phase_name != "drop":
            p.start("drop", now, 1.5)
        if now < p.due:
            return Intent("unsteady", self.net.points[p.home].xy, 1.28)
        box = self.items["box"]
        box.state, box.holder, box.since = "released", None, now
        self.announce("box_release", p, "lost_grip")
        p.departed = True
        p.start("waiting", now, 1.55)
        return Intent("surprise", pose="watch")

    def landed(self, position, now):
        box = self.items["box"]
        box.xyz = np.asarray(position).copy()
        if box.state == "released" and box.xyz[2] < self.net.height(box.xyz) + .25:
            box.state = "ground"
            box.since = now
            self.bus.emit(box.xyz, self.radius, now)
            self.announce("box_drop", self.people[box.owner], "impact")

    def priority(self, p):
        return p.phase_name in {"seated", "pickup", "place", "fallen"} or (
            p.assignment == "senior" and not p.departed and "fall" in self.gates and "fall" in self.incidents)

    def next(self, p, now, seen):
        task, q = p.assignment, self.net.points[p.home]
        if p.departed:
            return None
        if task in ("owner", "return_bag"):
            return self._bench(p, now, q, seen)
        if task == "watch_bag" and "removal" in self.incidents:
            return self._observe_bag(p, seen, q, now)
        if task == "carrier" and "drop" in self.incidents:
            return self._carrier(p, now)
        if task == "senior" and "fall" in self.incidents:
            return self._fall(p, now, q)
        if task == "blind":
            if "blind" not in self.gates:
                return Intent("phone_wait", pose="idle", face=q.yaw)
            p.departed = True
            self.schedule.reserve(p, self.net.spec["departures"]["blind"])
            p.start("crossing", now)
            self.announce("blind_cut_in", p, "phone")
            return None
        if task in ("guard", "first_aid") or (task == "witness" and "fall" in self.incidents):
            if p.hold_origin is None:
                p.hold_origin, p.fall_heading = self.net.duty_origin(p.xy), p.yaw
            if math.dist(p.xy, p.hold_origin) > .25:
                return Intent("return_duty", p.hold_origin, p.speed)
            if task != "witness" and (now + p.phase * 10.) % 22. < 2.8:
                return Intent("greet", pose="wave", face=p.fall_heading)
            return Intent("duty", pose="look" if task != "witness" else "watch", face=p.fall_heading)
        if task == "inspect" and now < 9. and p.cooldown < 0.:
            return Intent("browse", pose="look")
        return None
