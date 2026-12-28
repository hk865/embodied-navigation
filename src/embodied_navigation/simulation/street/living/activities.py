"""场景导演只布设机会。本人视听、物品占有关系和真实到达共同决定事件能否发生。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from embodied_navigation.common.geometry.rigid import wrap_angle

from .citizens import Intent, seat_point
from .perception import Visual
from .posture import aid_pose, prone
from .reaction import face
from .steering import WALK_ACCELERATION, bearing


# 失衡动捕的根向前位移。骨架驱动只保留局部姿势，平移先过每步机械限幅。
FALL_TIME_S = (0., .33, .67, 1., 1.33)
FALL_TRAVEL_M = (0., .38, .97, 1.53, 1.84)


def fall_velocity(person, now, dt):
    """按同一动作时钟提取本步增量。遇实体后不在下一拍补做被截断的位移。"""
    t = now - person.phase_since
    before, after = np.interp((t, t+dt), FALL_TIME_S, FALL_TRAVEL_M)
    return bearing(person.fall_heading) * ((after - before) / dt)


@dataclass
class Item:
    kind: str
    owner: int
    holder: int | None
    xyz: np.ndarray
    yaw: float
    state: str
    since: float = 0.

    def grip_offset(self, person, network, bank):
        """取物帧的双掌相对包中心偏移。渲染、物理和观察者视线均沿用原座面高度。"""
        x, y = bank.reach[person.model]
        root = self.xyz[:2] + x*bearing(self.yaw) + y*bearing(self.yaw + math.pi/2)
        contact_z = network.height(root) + bank.grip_height[person.model]
        return self.xyz[2] - contact_z

    def held_center(self, pair, offset):
        center = pair.mean(axis=0)
        if self.kind == "bag":
            center[2] += offset
        return center


class Activities:
    def __init__(self, schedule, episode, announce, bus, config):
        self.schedule = schedule
        self.net = schedule.net
        self.people = schedule.people
        incidents = episode["incidents"]
        self.blind_mode = episode["blind_mode"]
        self.incidents, self.announce, self.bus = incidents, announce, bus
        self.radius = config["perception"]["sound_m"]
        self.reflex = config["reflex"]
        self.items = {}
        self.reach = {}
        self.gates = set()
        self.travel = 0.
        self.last_pos = None
        self.carrier_state = None
        self.progress_x = deque(maxlen=config["decision_hz"] + 1)
        self.crossing_lines = {}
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
        self.progress_x.append(float(pos[0]))
        if self.last_pos is None:
            self.last_pos = pos.copy()
        walked = math.dist(pos, self.last_pos)
        if walked >= .18:
            self.travel += walked
            self.last_pos = pos.copy()
        for key, gate in self.net.spec["gates"].items():
            if self.travel >= gate["travel_m"] and math.dist(pos, gate["center"]) <= gate["radius_m"]:
                self.gates.add(key)

    def _crossing_opportunity(self, p):
        """导演只调节出发机会。按最近一秒的已走距离估计交会时间，不向低头族提供狗的位置。"""
        if not self.net.opposite or self.carrier_state is None:
            return True
        robot = self.carrier_state.xyz[:2]
        progress = self.progress_x[-1] - self.progress_x[0]
        if self.net.bank(robot) or abs(progress) < .18:
            return False
        goal = self.schedule.blind_exit(p)
        start = p.xy
        if goal is None or (start[1] - robot[1]) * (goal[1] - robot[1]) >= 0.:
            return False
        # 遇停靠车辆按可通行折线估算。起步加速损失为 v²/(2a)，不假设行人能瞬间满速。
        distance = p.speed**2 / (2. * WALK_ACCELERATION)
        for end in self.net.route(start, goal):
            length = math.dist(start, end)
            dy = end[1] - start[1]
            if dy and (start[1] - robot[1]) * (end[1] - robot[1]) <= 0.:
                fraction = (robot[1] - start[1]) / dy
                x = start[0] + fraction * (end[0] - start[0])
                elapsed = (len(self.progress_x) - 1) * self.schedule.dt
                arrival = (x - robot[0]) * elapsed / progress
                walking = (distance + fraction * length) / p.speed
                if self.blind_mode == "advance":
                    # 常规巡逻给行人留出个人反应和近险时窗，慢行时也要提前一个近身半径。
                    lead = max(self.reflex["ttc_s"] + p.reaction_s,
                               self.reflex["distance_m"] * elapsed / abs(progress))
                    return walking <= arrival <= walking + lead
                return 0. <= arrival <= walking
            distance += length
            start = end
        return False

    def lifted_bags(self, palms, bank):
        """只在实际提包期间提供上个物理步的包心。出生即手持、刚接触和普通携带不触发查看。"""
        raised = {}
        for name, item in self.items.items():
            if item.kind != "bag" or item.holder is None:
                continue
            person = self.people[item.holder]
            if person.phase_name == "pickup":
                center = item.held_center(palms[item.holder], item.grip_offset(person, self.net, bank))
                # 与离线提离证据使用相同的八厘米门槛。
                if center[2] >= item.xyz[2] + .08:
                    raised[name] = center
        return raised

    def _aid(self, patient, now, heads, hips):
        """看见患者并决定上前还不算施救。只在同一次跌倒旁实际俯身的检查者才能缩短休息时间。"""
        j = patient.index
        for person in self.people:
            if (person.label != "kneel_check" or person.witness != "aid" or not person.helped
                    or person.witness_key != ("person_down", j, patient.phase_since)):
                continue
            i = person.index
            height = heads[i, 2] - self.net.height(hips[i, :2])
            if aid_pose(height, math.dist(hips[i, :2], heads[j, :2])):
                patient.checked_at = now
                return

    def broadcast(self, now, heads, hips, lifted_bags=None):
        # 仅当上一物理步的骨架髋部和动作根都跨过出发时的巡逻线才记录。换约或只晃动身体不算。
        for index, (line, start_side) in list(self.crossing_lines.items()):
            person = self.people[index]
            if person.phase_name != "crossing":
                del self.crossing_lines[index]
            elif (person.xy[1] - line) * start_side <= 0. and (hips[index, 1] - line) * start_side <= 0.:
                self.announce("blind_route_crossing", person, "observed_pose")
                del self.crossing_lines[index]
        for p in self.people:
            if p.phase_name == "fallen":
                i = p.index
                if prone(heads[i, 2], hips[i, 2], self.net.height(hips[i, :2])):
                    if not p.impacted:
                        p.impacted = True
                        self.bus.emit(hips[i, :2], self.radius, now)
                        self.announce("impact", p, "ground")
                    self.bus.images.append(Visual("person_down", i, heads[i], onset=p.phase_since))
                    if p.assisted_at >= p.phase_since and p.assisted_at < now < p.checked_at:
                        self._aid(p, now, heads, hips)
            if p.label in ("kneel_check", "beckon", "watch_circle", "call"):
                self.bus.images.append(Visual("gather", p.index, hips[p.index]))
        for k, (name, item) in enumerate(self.items.items()):
            if item.state == "bench":
                self.bus.images.append(Visual("bag", -2-k, item.xyz))
            elif lifted_bags and name in lifted_bags:
                # 取回与第三人取走共用物体编号。以包心做射线，提包者自己的身体也可能遮住它。
                self.bus.images.append(Visual("taking_bag", -2-k, lifted_bags[name], onset=item.since))
            elif item.state == "ground":
                self.bus.images.append(Visual("box_down", -2-k, item.xyz, onset=item.since))

    def _handling(self, p, now, q, item, take, seen):
        forward = bearing(q.yaw)
        reach, side = self.reach.get(p.model, (.52, .01))
        # 动作只朝本人最后见到的包。真实包位只能在手指合拢时用于验证接触。
        intruder = p.assignment == "watch_bag"
        position = p.bag_seen if intruder else item.xyz
        goal = position[:2] + reach * forward + side * bearing(q.yaw + math.pi / 2)
        heading = q.yaw + math.pi
        action = "pickup" if take else "place"
        if p.phase_name != action:
            approach = self.schedule.align(p, goal, heading, q.xy, "bag", seen)
            if approach:
                return approach
            p.start(action, now, 2.6)
        if now - p.phase_since + 1e-8 >= 1.3:
            if (intruder and item.holder != p.index
                    and (item.state != "bench" or math.dist(position, item.xyz) > .001 or math.dist(p.xy, goal) > .001)):
                # 原位已空，或在锁脚后物品被移走。停止本次拿取，不能隔空转交。
                p.watched_person = p.watched_bag = None
                p.left_item, p.first_unattended = False, math.inf
                p.start("new", now)
                return Intent("abort_pickup", pose="look", face=heading)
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
            intent = self._handling(p, now, q, item, False, seen)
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
        return self._handling(p, now, q, item, True, seen)

    def _visible_bag(self, p, seen, q):
        """只看自己关注的长椅，已确认的包不能被另一只同类包替换。"""
        bags = [s for s in seen.visible if s.kind == "bag"]
        if p.watched_bag is not None:
            return next((s for s in bags if s.source == p.watched_bag), None)
        benches = [b for b in self.net.points.values() if b.kind == "bench"]
        nearby = [s for s in bags if min(benches, key=lambda b: math.dist(b.xy, s.xyz[:2])) is q]
        return min(nearby, key=lambda s: math.dist(s.xyz[:2], q.xy), default=None)

    def _observe_bag(self, p, seen, q, now):
        item = self.items[q.name]
        bag = self._visible_bag(p, seen, q)
        owner = None
        if bag:
            p.bag_seen, p.last_bag = bag.xyz.copy(), now
        if p.saw_owner:
            owner = next((s for s in seen.visible if s.kind == "attendant" and s.source == p.watched_person), None)
        elif bag:
            # 多人挤在一起时不能猜测看管关系。先要求包和旁人同时可见，随后才能追认离场。
            nearby = [s for s in seen.visible if s.kind == "attendant" and math.dist(s.xyz[:2], bag.xyz[:2]) < 1.2]
            if len(nearby) == 1:
                owner = nearby[0]
                p.watched_person, p.watched_bag = owner.source, bag.source
        if owner and math.dist(owner.xyz[:2], p.bag_seen[:2]) < 2.6:
            p.left_item, p.first_unattended = False, math.inf
        elif bag and p.saw_owner and (owner or p.left_item):
            p.left_item = True
            p.first_unattended = min(p.first_unattended, now)
        if p.phase_name in ("toward_bag", "pickup"):
            if not p.left_item and item.holder != p.index:
                p.start("new", now)
                return Intent("abort_pickup", pose="look", face=q.yaw + math.pi)
            if p.phase_name == "pickup" or (now - p.last_bag < 3. and p.left_item):
                return self._handling(p, now, q, item, True, seen)
            p.start("new", now)
        toward = face(p.xy, p.bag_seen if p.bag_seen is not None else q.xy)
        if p.phase_name == "scout":
            if now < p.due:
                return Intent("scout", pose="watch", face=toward,
                              focus=toward + 1.09 * math.sin((now - p.phase_since) * 2.65))
            if bag and p.left_item:
                p.start("toward_bag", now)
                self.announce("approach_unattended", p, "sight", p.watched_person)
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
        length, span = FALL_TRAVEL_M[-1], FALL_TIME_S[-1]
        end = start + length * axis
        if not self.net.free(end) or not self.net.connects(start, end[None])[0]:
            return False
        others = [(p.xy, p.velocity, .68) for p in self.people if p is not person]
        if self.carrier_state is not None:
            robot = self.carrier_state
            # 启动前机器狗可能原地静止，随后加速切入。按受限前进上限给落区留出一段可达距离。
            # 该检查只延后失衡，不给本人或目击者发送视野外的位姿。
            delta = robot.xyz[:2] - start
            projection = min(length, max(0., float(delta @ axis)))
            if math.hypot(*(delta - projection * axis)) < .92 + span * max(1., robot.speed):
                return False
        for origin, v, clearance in others:
            delta = origin - start
            projection = min(length, max(0., float(delta @ axis)))
            if math.hypot(*(delta - projection * axis)) < clearance:
                return False
            relative = v - axis * (length / span)
            t = min(span, max(0., -float(relative @ delta) / max(float(relative @ relative), 1.e-8)))
            if math.hypot(*(delta + t * relative)) < clearance + .14:
                return False
        return True

    def _fall(self, p, now, q):
        if p.phase_name != "fallen":
            # 受惊退避或社会互动后先自然回到落脚区，再按身体当前朝向核对完整扑倒段。
            if math.dist(p.xy, q.xy) > .35:
                return Intent("return_duty", q.xy, p.speed)
            if ("fall" not in self.gates or abs(wrap_angle(q.yaw - p.yaw)) > .15
                    or not self._clear_landing(p, q.yaw)):
                return Intent("winded", pose="tired", face=q.yaw)
            p.start("fallen", now, p.rng.uniform(12., 25.) + 5.4)
            p.impacted, p.assisted_at, p.checked_at = False, math.inf, math.inf
            p.fall_heading = q.yaw
            self.announce("person_fall", p, "loss_of_balance")
        p.due = min(p.due, max(p.phase_since + 9., p.checked_at + 8.))
        if now < p.due:
            return Intent("fallen", pose="fall", duration=p.due - p.phase_since, face=p.fall_heading)
        self.announce("recovery", p, "assisted" if np.isfinite(p.checked_at) else "rest")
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
        # 落脚区尚未放行时人仍然站着，近身防御必须优先于开场条件。
        return p.phase_name in {"seated", "pickup", "place", "fallen"}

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
            if self.blind_mode == "signal":
                p.departed = True
                self.schedule.signal_walk(p, now)
                return None
            if ("blind" not in self.gates or not self._crossing_opportunity(p)
                    or not self.schedule.reserve(p, self.net.spec["departures"]["blind"])):
                return Intent("phone_wait", pose="idle", face=q.yaw)
            p.departed = True
            if self.net.opposite and self.carrier_state is not None:
                line = float(self.carrier_state.xyz[1])
                self.crossing_lines[p.index] = (line, math.copysign(1., p.xy[1] - line))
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
