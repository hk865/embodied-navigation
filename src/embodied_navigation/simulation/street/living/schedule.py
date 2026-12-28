"""预约交互点，按精力、同行关系、距离和排队成本调度日常生活。"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from embodied_navigation.common.geometry.rigid import point_to_segment_dist_2d, wrap_angle
from .citizens import Intent, NpcArchetype, seat_point
from .kinematics import rotate_xy
from .reaction import face
from .reunion import CompanionMemory
from .seating import SEAT_SLIDE_S
from .signal import phase
from .steering import SLOT_SPACING_M, bearing, left, near_foot


def _lateral_offsets(capacity):
    """从中心向两侧试探，奇偶大小相邻的编队中心可相差半格。"""
    yield 0.
    for step in range(1, 2 * capacity + 1):
        yield step / 2
        yield -step / 2


class Schedule:
    def __init__(self, network, people, announce, dt=.1):
        self.net, self.people, self.announce = network, people, announce
        self.dt = dt
        self.unattended = set()
        self.slots = defaultdict(list)
        self.meeting_blocks = defaultdict(dict)
        self.in_transit = defaultdict(list)
        self.groups = defaultdict(list)
        self.opposite = network.opposite
        self.pending = {}
        self.companions = {p.index: CompanionMemory() for p in people if p.group}
        self.side = {p.index: self.net.bank(p.xy, .48) for p in people}
        for p in people:
            if p.group:
                self.groups[p.group].append(p)
            if p.assignment in ("owner", "return_bag"):
                self.reserve(p, p.home)
            p.routine_after = p.rng.uniform(11., 31.)
            p.routine_distance = 6. + 8. * p.traits.stamina
            if p.carries_bottle and p.assignment != "pick_self":
                # 只让一部分普通持瓶者发生手滑，按已行走的路程错开，不在开场集体掉瓶。
                slip = p.traits.distraction * (1. - p.traits.caution)
                if p.assignment in ("ambient", "line") and p.rng.random() >= slip:
                    p.routine_distance = math.inf
                else:
                    p.routine_distance += p.rng.uniform(9., 42.)

    def release(self, p):
        self.pending.pop(p.index, None)
        if p.group:
            self.companions[p.index].retried = False
        if p.reservation:
            transit = self.in_transit[p.reservation]
            (transit if p.index in transit else self.slots[p.reservation]).remove(p.index)
            key, p.reservation = p.reservation, ""
            party = self.groups[p.group] if p.group else [p]
            if not any(peer.reservation == key for peer in party):
                for side in (-1, 0, 1):
                    self.meeting_blocks.get((key, side), {}).pop(party[0].index, None)

    def _side(self, p):
        # 被抢占后可能正站在路缘外，仍从最近所处的人行道出发。
        side = self.net.bank(p.xy)
        if side:
            self.side[p.index] = side
        return self.side[p.index]

    def _first(self, p, key):
        """目的地保持不变，换岸先订本侧等候点。盲区切入由事件层发起，另走专用路径。"""
        q = self.net.points[key]
        if not self.opposite or (p.assignment == "blind" and key == self.net.spec["departures"]["blind"]):
            return key
        side = self._side(p)
        if key in self.opposite:
            if not side:
                side = 1 if p.xy[1] > (self.net.bottom + self.net.top) / 2 else -1
            return key if self.net.bank(q.xy) == side else self.opposite[key]
        if side * self.net.bank(q.xy) != -1:
            return key
        # 有同伴已经订好本岸的过街点时，沿用双方约定的路线，不能读取视线外的同伴位置。
        if p.group:
            lead = self.groups[p.group][0]
            if (lead is not p and lead.next_point == key and lead.reservation in self.opposite
                    and self.net.bank(self.net.points[lead.reservation].xy) == side):
                return lead.reservation
        candidates = []
        for source in self.opposite:
            if source not in self.net.lanes or self.net.bank(self.net.points[source].xy) != side:
                continue
            entering = self.net.crosswalk_goal(source)
            leaving = self.net.crosswalk_goal(source, arrive=True)
            path = math.dist(p.xy, entering) + math.dist(entering, leaving) + math.dist(leaving, q.xy)
            full = len(self.slots[source]) >= self.net.points[source].capacity
            candidates.append((path + .45 * len(self.slots[source]) + 2. * full, source))
        return min(candidates)[1] if candidates else None

    def _book(self, p, key):
        """按登记顺序补空位。未占到的位置既不写入槽位，也不把人物作为排队前驱。"""
        occupants = self.slots[key]
        first = next((i for i, target in self.pending.items() if target == key), p.index)
        if (len(occupants) >= self.net.points[key].capacity or first != p.index
                or key in self.unattended or (key in self.opposite and key not in self.net.lanes)):
            self.pending[p.index] = key
            return False
        self.pending.pop(p.index, None)
        occupants.append(p.index)
        p.reservation = key
        return True

    def reserve(self, p, key):
        """日程、初始剧本和事件后的强制离场共用容量约束。"""
        self.release(p)
        p.next_point = key
        stage = self._first(p, key)
        if stage is None:
            return False
        return self._book(p, stage)

    def green(self, now):
        return phase(self.net.spec["signal_s"], now) == "green"

    def _wait_for_party(self, p, now, state):
        """给后续同伴留一次红灯的会合时间，室内没有等灯开销。"""
        delay = self.net.spec["signal_s"][0] if self.opposite else 4.8
        p.start(state, now, delay)

    def choose(self, p, now):
        group = self.groups[p.group] if p.group else [p]
        lead = group[0].next_point
        following = p is not group[0] and bool(lead) and lead not in self.unattended
        # 同行者早到了，或领队刚过街还没选下一站。超时后改约，避免反复排同一个满位。
        arrived = lead == p.next_point and p.phase_name in ("regroup", "chat", "await_party")
        if following and (lead in self.opposite or arrived):
            if p.phase_name != "await_party":
                self._wait_for_party(p, now, "await_party")
                return
            following = False
        stalled = lead == p.next_point and now - p.phase_since >= 6.
        if following and not stalled:
            key = lead
        else:
            best, key = -math.inf, ""
            fallback = []
            for q in self.net.points.values():
                load = len(self.slots[q.name])
                # 所有其他会合点均满或太近时，下一个等候周期允许重新评估仍在远处的原目标。
                if q.name in self.unattended or (q.name == p.next_point and p.phase_name != "waiting"):
                    continue
                full = load + len(group) > q.capacity
                if full and (p.group or self.net.bank(p.xy) * self.net.bank(q.xy) == -1):
                    continue
                # 过街是到达对岸实际目的地的步骤，不能把出口当作新的过街起点。
                if q.kind == "crossing" or (q.kind not in p.preferred and q.kind != "transit"):
                    continue
                if p.occupied_hands and q.kind in ("bench", "chat", "photo"):
                    continue
                if q.kind != "bench" and not self.net.free(q.xy):
                    continue
                if p.group and (not self.opposite or self.net.bank(q.xy)):
                    # 按落脚间距的一半核对左右两端，避免到店后队友挤成一列。
                    half_step = SLOT_SPACING_M / 2
                    lateral = half_step * (len(group) - 1) * left(bearing(q.yaw))
                    if not all(self.net.free(q.xy + sign * lateral, half_step) for sign in (-1, 1)):
                        continue
                d = math.dist(q.xy, p.xy)
                if d < 2.2:
                    continue
                if full:
                    # 可选地点同时满位时提前登记本侧候补，避免晚出生者始终抢不到空位。
                    waiting = sum(target == q.name for target in self.pending.values())
                    fallback.append((waiting, d, q.name))
                    continue
                score = p.rng.gumbel() - .064 * d - .45 * load
                score += 1.7 * (q.kind in p.preferred)
                score += 4.7 * (1. - p.energy) * (q.kind in ("bench", "rest"))
                score += 1.5 * p.traits.curiosity * (q.kind in ("display", "photo"))
                score += 1.2 * (q.kind == "chat" and bool(p.group))
                if p.group and self.net.bank(p.xy) * self.net.bank(q.xy) == -1:
                    score -= 1.25
                if p.group and self.opposite and not self.net.bank(q.xy):
                    # 两个路中导向点有时会投影到同一落脚点，不能连续触发两次等候。
                    side = self._side(p)
                    if side:
                        rank = group.index(p) - (len(group) - 1) / 2
                        destination = self.net.walkway_point(q.name, side, rank, len(group))
                        if destination is None or math.dist(p.xy, destination) < .34:
                            continue
                if score > best:
                    best, key = score, q.name
            if not key and fallback:
                key = min(fallback)[-1]
        if key:
            self.reserve(p, key)
            p.start("going", now)
        else:
            p.start("waiting", now, .8)

    def initial(self, p, now):
        task = p.assignment
        if task == "chat":
            p.start("chat", now, 7.8)
        elif task in ("shoe", "pick_self"):
            if p.group:
                self.reserve(p, p.home)
            self.micro(p, now, task)
        elif task in ("cross", "line", "commute", "rest", "photo"):
            self.reserve(p, p.home)
            p.start("going", now)
        else:
            self.choose(p, now)

    def micro(self, p, now, name):
        if p.carries_bottle and p.bottle_stance is None:
            name = "pick_self"
        if name == "pick_self":
            # 在已到达的平坦空位放物，不把瓶子落在路缘下方或设施内部。
            spot = p.xy + rotate_xy(p.bottle_reach, p.yaw)
            if not p.carries_bottle or not self.net.free(spot, .17) or self.net.height(spot) != self.net.height(p.xy):
                name = "stretch"
            else:
                p.bottle_stance, p.bottle_yaw = p.xy.copy(), p.yaw
        duration = {"shoe": p.rng.uniform(4., 6.), "pick_self": 2.5, "stretch": 3.8,
                    "watch_time": 2.3, "photo": 4.1}[name]
        if name == "shoe":
            p.laces_done = True
        if name == "photo":
            p.photo_distance = p.covered + 8. + 8. * (1. - p.traits.curiosity)
        self.announce(name, p, "routine")
        p.start(name, now, duration)

    def _roadside_pause(self, p, now):
        """时间与本人已经走过的路程共同产生停步需求。拥挤路口、路面和静止排队期间不消耗机会。"""
        if (now < p.routine_after or p.covered < p.routine_distance or p.group or p.occupied_hands
                or p.role in (NpcArchetype.PHONE, NpcArchetype.COURIER)
                or (p.carries_bottle and p.bottle_stance is not None)):
            return
        if self.opposite and (not self.net.bank(p.xy, -self.net.radius)
                              or any(math.dist(p.xy, self.net.crosswalk_goal(k)) < 1.2 for k in self.net.lanes)):
            return
        if not self.net.free(p.xy, .47):
            return
        # 右手和左手同时参与系带。携带手机、饮品时不把道具穿进鞋面，也不重复掉落同一瓶。
        if p.carries_bottle:
            name = "pick_self"
        elif p.role == NpcArchetype.COMMUTER:
            # 匆忙通勤者通常只看一眼表，长距离赶路后才有一次停下整理鞋带的需要。
            tie = p.assignment == "commute" and not p.laces_done and p.covered >= 28. + 25. * p.phase
            name = "shoe" if tie else "watch_time"
        else:
            choices = ["watch_time", "stretch"]
            if not p.has_device and not p.laces_done:
                choices.append("shoe")
            name = str(p.rng.choice(choices))
        cooldown = p.rng.uniform(24., 48.)
        p.routine_after = now + cooldown * (1.6 if p.role == NpcArchetype.COMMUTER else 1.)
        p.routine_distance = p.covered + 6. + 8. * p.traits.stamina
        self.micro(p, now, name)

    def _blocked_step(self, p, end, seen):
        """入座和拾物都直接移动根节点。扫掠只负责机械限位，不给人物返回遮挡者身份。"""
        delta = end - p.xy
        distance = math.hypot(*delta)

        def blocked(point, radius):
            return (math.dist(point, p.xy) < radius + distance and float((point - p.xy) @ delta) > 0
                    and point_to_segment_dist_2d(*point, *p.xy, *end) < radius)

        foot = near_foot(seen) if seen is not None else None
        return ((foot is not None and blocked(foot, .85))
                or any(blocked(other.xy, .60) for other in self.people if other is not p))

    def align(self, p, goal, heading, target, name, seen):
        """手指工作位需要厘米级对准。只沿静态可达且本步没有近身接触的最后一小段收敛。"""
        gap = math.dist(p.xy, goal)
        if gap > .29:
            return Intent("approach_" + name, goal, min(p.speed, 1.), focus=face(p.xy, target))
        if gap > .001:
            if not self.net.connects(p.xy, goal[None])[0]:
                return Intent("approach_" + name, goal, .65, focus=heading)
            delta = min(gap, .42 * self.dt)
            end = p.xy + (goal-p.xy) * (delta/gap)
            if not self._blocked_step(p, end, seen):
                p.xy = end
                p.covered += delta
            return Intent("align_" + name, face=heading)

    def chat(self, p, now, seen):
        group = self.groups[p.group]
        person = next((q for q in group if q.index in seen.companions), None)
        return Intent("chat", pose="wave" if int(now / 2.8) % len(group) == group.index(p) else "look",
                      face=face(p.xy, person.xy) if person else None)

    def blind_exit(self, p):
        """专用横穿点标出车头所在横向位置，落脚点始终是出发岸对面的安全步道。"""
        key = self.net.spec["departures"]["blind"]
        start = self.net.bank(self.net.points[p.home].xy)
        return self.net.walkway_point(key, -start, 0)

    def signal_walk(self, p, now):
        """负对照沿普通过街队列行走。无斑马线的室内沿用普通预约，不依赖机器狗到达。"""
        target = self.net.spec["departures"]["blind"]
        if self.opposite:
            side = self._side(p)
            lanes = [k for k in self.net.lanes if self.net.bank(self.net.points[k].xy) == side
                     and self.net.route(p.xy, self.net.crosswalk_goal(k))]
            if not lanes:
                self.choose(p, now)
                return
            target = min(lanes, key=lambda k: math.dist(p.xy, self.net.crosswalk_goal(k)))
        self.reserve(p, target)
        p.start("going", now)

    def _meeting(self, p, q, side, rank):
        """各队在同岸共用落脚区。只读取预约信息与静态空间，不读取队友或其他到场者的位置。"""
        party = self.groups[p.group] if p.group else [p]
        leader = party[0].index
        blocks = self.meeting_blocks[q.name, side]
        if leader not in blocks:
            size = len(party)
            # 单队保持中心对称，先到的整队不因新预约而平移。独行者沿用原有的预约序号。
            offset = 0. if p.group else rank
            direction = np.array([1., 0.]) if side else left(bearing(q.yaw))
            center = (self.net.walkway_point(q.name, side, offset, size) if side else
                      q.xy + direction * (offset * SLOT_SPACING_M))
            if center is None:
                return None
            bank = side or self.net.bank(q.xy)
            delta = direction * SLOT_SPACING_M
            offsets = np.arange(size) - (size - 1) / 2
            # 只整体平移，不把个别成员退回已占用的中心，也不跨隔墙寻找空位。
            anchor = center if side else q.xy
            for shift in _lateral_offsets(q.capacity):
                points = center + (offsets + shift)[:, None] * delta
                if any(math.dist(a, b) < SLOT_SPACING_M - 1.e-8
                       for block in blocks.values() for a in block for b in points):
                    continue
                if not all(self.net.bank(x) == bank and self.net.free(x) for x in points):
                    continue
                if not self.net.connects(anchor, points).all():
                    continue
                blocks[leader] = points
                break
            else:
                return None
        return blocks[leader][party.index(p)].copy()

    def _goal(self, p, q):
        forward = bearing(q.yaw)
        if p.index in self.in_transit[q.name]:
            return self.net.crosswalk_goal(self.opposite[q.name], arrive=True)
        rank = self.slots[q.name].index(p.index)
        if q.name in self.opposite:
            return self.net.crosswalk_goal(q.name, rank=rank)
        if (self.opposite and p.phase_name == "crossing" and p.assignment == "blind"
                and q.name == self.net.spec["departures"]["blind"]):
            return self.blind_exit(p)
        if q.kind == "queue":
            return q.xy - .94 * rank * forward
        if q.kind == "bench":
            return seat_point(q, 0.) + .75 * forward
        # 路中间的导向点描述沿街方向。已在人行道的行人走对应一侧，避免为触点踏入车道。
        side = self._side(p)
        if not side and q.kind == "transit" and self.opposite:
            # 出生在车道中的行人也要离开斑马线后再停步，不能在人流中等下一次预约。
            side = self.side[p.index] = 1 if p.xy[1] >= (self.net.bottom + self.net.top) / 2 else -1
        projected = side if not self.net.bank(q.xy) else 0
        return self._meeting(p, q, projected, rank)

    def _can_enter(self, now, seen):
        # 绿灯最后几个物理步内开步，落脚时可能已切黄。检查整个决策周期的通行许可。
        return self.green(now) and self.green(now + self.dt) and seen.ttc >= 3.

    def _landed(self, p, side, now):
        """更新所在岸后恢复原目的。只释放等候或在途预约，不改变人物当前位置。"""
        self.side[p.index] = side
        self.release(p)
        if p.next_point in self.opposite:
            self.choose(p, now)
        else:
            self.reserve(p, p.next_point)
            p.start("going", now)

    def _waiting(self, p, now):
        """等候空位时让出斑马线两端的落脚区。只向本侧步道退让，不另占交互点。"""
        side = self.net.bank(p.xy, .48)
        if side and not self.net.bank(p.xy, -1.4):
            for key in self.net.lanes:
                if abs(self.net.points[key].xy[0] - p.xy[0]) < .94 + self.net.radius:
                    goal = self.net.walkway_point(key, side, p.index % 3 - 1)
                    if goal is not None:
                        return Intent("queue_advance", goal, min(.92, p.speed))
        key = self.pending.get(p.index)
        if key and side and now - p.phase_since >= 3.:
            # 已等过半个补位周期时，先向本侧的等候区缓行，但在正式预约前给入口留出余地。
            goal = self.net.walkway_point(key, side, p.index % 3 - 1)
            if goal is not None and math.dist(goal, p.xy) > 2.6:
                return Intent("queue_advance", goal, min(.86, p.speed))
        return Intent("waiting", pose="idle" if p.phase_name == "waiting" else "look")

    def _signal(self, p, q, now, seen):
        side = self.net.bank(p.xy)
        if side * self.net.bank(q.xy) == -1:
            # 救助或受惊之后已经到了另一侧，不能被旧排队号牵引着横穿回去。
            self._landed(p, side, now)
            return None
        dest = self.opposite[q.name]
        goal = self._goal(p, q)
        if math.dist(p.xy, goal) > .34:
            if p.blocked > 6.:
                self.release(p)
                self.choose(p, now)
                return None
            return Intent("going", goal, min(.90, p.speed))
        enough_green = True
        if p.group and self.groups[p.group][0] is p:
            # 领队为后排逐个前移留余量。每名成员仍须独立观察、等绿灯和确认车流间隙。
            extra = min(1.3 * (len(self.groups[p.group]) - 1), self.net.spec["signal_s"][1] * .45)
            enough_green = self.green(now + extra)
        if (not enough_green or self.slots[q.name][0] != p.index or now < p.due or not self._can_enter(now, seen)
                or len(self.in_transit[dest]) >= self.net.points[dest].capacity):
            return Intent("check_traffic", pose="look", face=q.yaw, focus=q.yaw + .95 * math.sin(2.4 * now))
        # 两岸都排满时照样能进过街通道，离开本侧腾出等候位，出口不抢对向等候位。
        self.release(p)
        self.in_transit[dest].append(p.index)
        p.reservation = dest
        p.start("crossing", now)
        self.announce("crossing", p, "signal")
        return None

    def _cross(self, p, q, now, seen):
        source = self.opposite[q.name]
        leaving = self.net.bank(self.net.points[source].xy)
        side = self.net.bank(p.xy)
        if side == leaving and abs(p.xy[0] - q.xy[0]) > .94:
            # 避让或受惊退回到入口以外，重新接入本侧队列，不能从灯柱背后斜穿。
            self.reserve(p, p.next_point)
            p.start("going", now)
            return None
        if side == leaving and not self._can_enter(now, seen):
            # 刚获准却被对向行人堵在路缘或中途退回原岸时，再查一次信号。已进入路面则优先清空通道。
            return Intent("check_traffic", pose="look", face=self.net.points[source].yaw)
        goal = self._goal(p, q)
        if side == -leaving and (math.dist(p.xy, goal) < .36 or self.net.bank(p.xy, -.42) == side):
            self._landed(p, side, now)
            return None
        return Intent("crossing", goal, p.speed)

    def _arrived(self, p, q, now):
        if q.kind == "queue":
            p.start("in_line", now, p.rng.uniform(2., 4.))
        elif q.name in self.opposite and p.phase_name != "crossing":
            p.start("check_traffic", now, p.rng.uniform(.85, 1.65))
        elif q.kind == "bench":
            p.hold_origin = p.xy.copy()
            p.start("seated", now, p.rng.uniform(9., 18.))
            self.announce("rest", p, "bench")
        elif p.group:
            self._wait_for_party(p, now, "regroup")
        elif (q.kind in ("display", "photo", "shop") and p.has_device and not p.phone_active
              and not p.occupied_hands and p.covered >= p.photo_distance and now >= p.cooldown):
            self.micro(p, now, "photo")
        elif q.kind in ("display", "photo", "rest", "loading", "shop"):
            p.start("browse", now, p.rng.uniform(3., 6.5))
            self.announce("browse", p, q.kind)
        else:
            self.release(p)
            self.choose(p, now)

    def chair(self, p, q, now, side=0., seen=None):
        """入座背移或起身前移。局部扫掠被占时同步推迟动作，绝不把人直接挪到落脚点。"""
        elapsed, remaining = now - p.phase_since, p.due - now
        anchor = seat_point(q, side)
        ratio = max(0., min(1., min(elapsed, remaining) / SEAT_SLIDE_S))
        target = p.hold_origin + (anchor - p.hold_origin) * ratio
        # 末段起立开始前先检查整个落脚区。已进入动作则每步复检，不把接触对象传给行为层。
        end = p.hold_origin if remaining <= 1.6 else target
        if math.dist(p.xy, end) > 1.e-8:
            if self._blocked_step(p, end, seen):
                p.due += self.dt
                if elapsed < SEAT_SLIDE_S:
                    p.phase_since += self.dt
                    p.label_since += self.dt
            else:
                p.xy = target
        return Intent("seated", pose="chair", duration=p.due - p.phase_since, face=q.yaw)

    def next(self, p, now, seen):
        if p.group:
            visible = ((peer.index, peer.xy) for peer in self.groups[p.group] if peer.index in seen.companions)
            self.companions[p.index].observe(p, now, visible)
        if p.phase_name == "new":
            self.initial(p, now)
        if p.phase_name == "going":
            self._roadside_pause(p, now)
        if p.group and p.phase_name in ("going", "regroup", "await_party"):
            # 候补时只共享约定地点，不传同伴坐标。途中改道要实际感知到领队。
            leader = self.groups[p.group][0]
            if p.phase_name == "await_party" or leader.index in seen.companions:
                shared = leader.next_point
                if shared and shared != p.next_point and shared not in self.unattended and shared not in self.opposite:
                    self.reserve(p, shared)
                    p.start("going", now)
        for _ in range(3):
            state = p.phase_name
            q = self.net.points.get(p.reservation)
            if state == "await_party" and now < p.due:
                return Intent("regroup", pose="look")
            if state == "waiting" and now < p.due:
                return self._waiting(p, now)
            if state in ("going", "crossing"):
                if not q:
                    pending = self.pending.get(p.index)
                    if pending and self._book(p, pending):
                        continue
                    if now - p.phase_since < 6.:
                        return self._waiting(p, now)
                    self.release(p)
                    self.choose(p, now)
                    continue
                if p.index in self.in_transit[q.name]:
                    action = self._cross(p, q, now, seen)
                    if action is not None:
                        return action
                    continue
                if state == "going" and self.net.bank(p.xy) * self.net.bank(q.xy) == -1:
                    # 一次救助或退避可能使承诺的日程落在另一侧，恢复时按当前岸重新接入。
                    self.reserve(p, p.next_point)
                    continue
                goal = self._goal(p, q)
                if goal is None:
                    self.release(p)
                    self.choose(p, now)
                    continue
                if math.dist(p.xy, goal) < (.19 if q.kind == "bench" else .34):
                    self._arrived(p, q, now)
                    continue
                if p.blocked > 6.:
                    retry = p.group and q.kind != "crossing" and self.companions[p.index].retry(p, goal)
                    if not retry:
                        self.release(p)
                        self.choose(p, now)
                        continue
                pace = p.speed
                if p.group:
                    for peer in self.groups[p.group]:
                        if peer.index in seen.companions and math.dist(p.xy, peer.xy) > 1.45:
                            if math.dist(p.xy, goal) < math.dist(peer.xy, goal):
                                pace *= .66
                    step = self.companions[p.index].look_back(p, now, goal, seen, self.net)
                    if step:
                        return step
                return Intent(state, goal, pace)

            if state == "in_line":
                first = self.slots[q.name][0] == p.index
                goal = self._goal(p, q)
                if math.dist(p.xy, goal) > .24:
                    # 只处理在当前排队位上确实受阻的人。队首刚离开时新目标前移，旧等待不计作卡住。
                    if p.blocked > 6. and p.target is not None and math.dist(goal, p.target) <= .36:
                        self.release(p)
                        self.choose(p, now)
                        continue
                    p.due = now + 2.1
                    return Intent("queue_advance", goal, .72)
                if not first or now < p.due:
                    return Intent("queue_wait", pose="look", face=q.yaw)
            if state == "check_traffic":
                action = self._signal(p, q, now, seen)
                if action is not None:
                    return action
                continue

            if state == "seated":
                result = self.chair(p, q, now, seen=seen)
                if now < p.due:
                    return result
                p.energy = 1.
            if state == "pick_self" and now >= p.due and p.bottle_held is False:
                # 握空不等于拿走。保留原来的落物站位，重新对准后完整重做，不生成第二件道具或第二条掉落事件。
                p.start("pick_self", now + self.dt, 2.5)
                return Intent("align_bottle", face=p.bottle_yaw)
            if now < p.due:
                if state == "regroup":
                    peers = [peer for peer in self.groups[p.group] if peer is not p]
                    close = [peer for peer in peers if peer.index in seen.companions and math.dist(p.xy, peer.xy) < 2.1]
                    if q.kind == "chat" and close and (len(close) == len(peers) or p.due - now <= 5.):
                        p.start("chat", now, 5.)
                        self.announce("chat", p, "friends")
                        return self.chat(p, now, seen)
                    if len(close) < len(peers):
                        return Intent("regroup", pose="look", face=q.yaw)
                    self.release(p)
                    self.choose(p, now)
                    continue
                if state == "chat":
                    if not any(peer.index in seen.companions for peer in self.groups[p.group]):
                        return Intent("regroup", pose="look")
                    return self.chat(p, now, seen)
                if state == "browse":
                    return Intent("browse", pose="watch", face=q.yaw)
                if state == "pick_self":
                    approach = self.align(p, p.bottle_stance, p.bottle_yaw, p.bottle_stance, "bottle", seen)
                    if approach is None and abs(wrap_angle(p.bottle_yaw - p.yaw)) > .04:
                        approach = Intent("align_bottle", face=p.bottle_yaw)
                    if approach:
                        p.phase_since, p.due = now + self.dt, now + self.dt + 2.5
                        return approach
                    return Intent(state, pose="retrieve", face=p.bottle_yaw, duration=2.5)
                pose = {"shoe": "bend", "photo": "lean", "stretch": "tired",
                        "watch_time": "look"}.get(state, "idle")
                return Intent(state, pose=pose, duration=p.due - p.phase_since,
                              face=q.yaw if state == "photo" and q else None,
                              overlay={"photo": "portrait", "watch_time": "phone"}.get(state, ""))
            if state in ("shoe", "pick_self", "stretch", "watch_time") and q:
                p.start("going", now)
            else:
                self.release(p)
                self.choose(p, now)
        return Intent("waiting", pose="idle")
