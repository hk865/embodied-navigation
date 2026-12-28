"""固定频率人群世界。驱动只接收刚结束的物理步，不向机器人端返回人物状态。"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from embodied_navigation.common.geometry.rigid import wrap_angle

from ..patrol_metrics import closest_approach
from .activities import Activities, fall_velocity
from .citizens import Intent, NpcArchetype, spawn
from .bottle import PersonalBottle
from .motion import Drive, RETRIEVE_S
from .perception import NeighborPose, Sense, StimulusBus
from .reaction import encounter, face, reflex, witness
from .schedule import Schedule
from .steering import WALK_ACCELERATION, Network, left, normalize, observed_clearances, steer, sweep_fraction


def response_speed(person, intent, target, cfg):
    """赶往施救点时才允许短跑。转角或接近查看位置时按剩余制动距离降到快步。"""
    if (intent.label != "approach_aid" or person.occupied_hands or person.role == NpcArchetype.ELDER
            or person.energy < .25 or person.detour is target):
        return intent.pace
    remaining = max(0., math.dist(person.xy, target) - 1.)
    safe = math.sqrt(intent.pace**2 + 2. * WALK_ACCELERATION * remaining)
    return min(cfg.get("assistance_jog_mps", intent.pace), safe)


class LivingWorld:
    def __init__(self, spec, layout, motion, episode, population, seed, obstacles):
        self.cfg = spec
        self.layout = layout
        self.time = 0.
        self.dt = 1. / spec["decision_hz"]
        self.net = Network(layout, obstacles)
        self.people = spawn(spec, layout, motion, population, seed, self.net)
        self.bus = StimulusBus()
        self.log = []
        self.schedule = Schedule(self.net, self.people, self.announce, self.dt)
        watchers = [p.index for p in self.people if p.assignment == "watch_bag"]
        self.senses = Sense(spec, len(self.people), watchers, self.schedule.groups.values())
        self.activities = Activities(self.schedule, spec["episodes"][episode],
                                     self.announce, self.bus, spec)
        self.intents = [Intent("new") for _ in self.people]
        for p in self.people:
            if p.phase_name == "seated":
                p.label, p.label_since = "seated", p.phase_since
                self.intents[p.index] = Intent("seated", pose="chair", duration=p.due - p.phase_since)
        self.observed = []
        self.reroutes = 0
        self.counters = {}
        self.bottles = {}

    def bind_bottle(self, person, height, bank):
        """实体舞台和独立重演都用同一角色的触地帧标定，不向居民传递瓶体位置。"""
        reach = bank.bottle_reach[person.model]
        person.bottle_reach = tuple(reach[:2])
        self.bottles[person.index] = PersonalBottle(height, reach, self.net.height)

    def bottle_targets(self, palms, drives=None, seconds=0.):
        """每个骨架子步生成瓶体目标。下一次决策只读本人上一步的握持触觉。"""
        targets = []
        for i, bottle in self.bottles.items():
            drive = drives[i] if drives is not None else None
            targets.append(bottle.target(palms[i, 0], drive, seconds))
            self.people[i].bottle_held = bottle.held
        return targets

    @property
    def items(self):
        return self.activities.items

    def announce(self, kind, person, cause, subject=None, *, seen=None):
        self.log.append(dict(kind=kind, index=person.index, sim_time_s=round(self.time, 5), cause=cause,
                             subject=subject, xyz_m=[*map(float, person.xy), self.net.height(person.xy)]))
        if kind == "social_startle_penalty":
            delta = seen.dog.xyz[:2] - person.xy
            radial = -float(seen.dog.velocity[:2] @ delta) / max(seen.dog_distance, 1.e-9)
            alternative = float(closest_approach(delta, -person.velocity, .62))
            self.log[-1].update(perceived_dog_speed_mps=seen.dog.speed, dog_closing_mps=radial,
                                dog_distance_m=seen.dog_distance, ttc_s=seen.ttc if math.isfinite(seen.ttc) else None,
                                ttc_if_dog_still_s=alternative if math.isfinite(alternative) else None)
        if kind == "assistance" and subject is not None and subject >= 0:
            target = self.people[subject]
            target.assisted_at = min(target.assisted_at, self.time)

    def _choose(self, p, seen):
        now = self.time
        p.occupied_hands = any(it.holder == p.index for it in self.items.values())
        intent = None
        if self.activities.priority(p):
            if p.phase_name != "fallen":
                reflex(p, seen, now, self.net, self.announce, planted=True)
        else:
            nearby = observed_clearances(seen.local_people(self.people), seen)
            intent = reflex(p, seen, now, self.net, self.announce, nearby=nearby)
            if not intent:
                intent = witness(p, seen, now, self.net, self.announce)
            if not intent:
                intent = encounter(p, seen, now, self.net, self.announce, nearby=nearby)
        if intent:
            # 互动抢占期间暂停原有日程的计时，不把未完成的动作算作已做完。
            if p.phase_name == "shoe" and now < p.due:
                # 退避或应援已打断下蹲，恢复后重新留出原抽样的完整系带、起身时长。
                p.phase_since, p.due = now, now + (p.due - p.phase_since)
            elif p.phase_name == "pick_self":
                # 已握住就携物避险。尚未握住则把水瓶留在原处，返回对准后重做下蹲。
                if p.bottle_held and now - p.phase_since >= RETRIEVE_S:
                    p.start("waiting", now)
                else:
                    p.phase_since, p.due = now, now + 2.5
            p.due += self.dt
            p.phase_since += self.dt
        else:
            intent = self.activities.next(p, now, seen) or self.schedule.next(p, now, seen)
        if intent.label != p.label:
            p.label, p.label_since = intent.label, now
            if intent.label in ("seated", "fallen", "pickup", "place"):
                p.label_since = p.phase_since
            if intent.label in ("greet", "beckon", "inspect", "block", "glare"):
                self.announce(intent.label, p, intent.layer)
        self.counters[intent.label] = self.counters.get(intent.label, 0) + 1
        return intent

    def _waypoint(self, p, target):
        if p.target is None or math.dist(target, p.target) > .36:
            p.route, p.target = self.net.route(p.xy, target), target.copy()
            p.detour, p.detour_until = None, -math.inf
            p.last_progress, p.last_dist = self.time, math.inf
        elif p.route:
            p.route[-1] = target
        elif math.dist(target, p.target) > .01:
            p.route, p.target = self.net.route(p.xy, target), target.copy()
        while (len(p.route) > 1 and math.dist(p.xy, p.route[0]) < .35
               and self.net.connects(p.xy, p.route[1][None])[0]):
            p.route.pop(0)
            p.last_dist = math.inf
        if not p.route:
            p.blocked += self.dt
            return None
        goal = p.route[0]
        distance = math.dist(p.xy, goal)
        if distance < p.last_dist - .075:
            p.last_progress, p.last_dist = self.time, distance
        p.blocked = self.time - p.last_progress
        if p.blocked > 1.7 and distance > .36 and self.time > p.detour_until + 1.2:
            side = normalize(left(goal - p.xy))
            for sign in (-1, 1):
                candidate = p.xy + sign * 1.1 * side + .44 * normalize(goal - p.xy)
                if self.net.free(candidate) and self.net.connects(p.xy, candidate[None])[0]:
                    p.detour, p.detour_until = candidate, self.time + 1.25
                    self.reroutes += 1
                    break
        if self.time < p.detour_until:
            return p.detour
        return goal

    def _policy(self, p, intent, seen):
        if intent.label == "fallen":
            return fall_velocity(p, self.time, self.dt)
        if intent.goal is None:
            # 主动停看或被社交事件抢占时没有尝试迈步，这段时间不应计入路线受阻。
            if p.phase_name in ("going", "in_line") and p.target is not None:
                p.last_progress += self.dt
            return np.zeros(2)
        target = self._waypoint(p, intent.goal)
        if target is None:
            return np.zeros(2)
        speed = response_speed(p, intent, target, self.cfg)
        if any(q.state == "removed" and q.holder == p.index for q in self.items.values()):
            speed = 1.82
        objects = [s.xyz[:2] for s in seen.visible if s.kind == "box_down"]
        v = steer(p, seen.local_people(self.people), seen, target, speed, self.net, self.dt, objects, evasive=intent.layer == "reflex")
        obstacle = seen.dog.xyz[:2] if seen.dog is not None else seen.leg_obstacle
        if obstacle is not None:
            v = limit_footstep(v, obstacle - p.xy, self.dt)
        return v

    def _integrate(self, p, intent, velocity, seen):
        dt = self.dt
        speed = math.hypot(*velocity)
        goal_yaw = intent.face
        if goal_yaw is None and speed > .085:
            goal_yaw = math.atan2(velocity[1], velocity[0])
        focus = intent.focus
        if seen.bearing is not None:
            p.last_focus, p.search_until = seen.bearing, self.time + 1.2
        searching = self.time < p.search_until and intent.layer != "reflex"
        anchored_alarm = self.time < p.startled_until and p.phase_name in ("seated", "pickup", "place")
        if anchored_alarm and seen.dog is not None:
            focus = face(p.xy, seen.dog.xyz)
        elif searching:
            focus = p.last_focus
        elif focus is None and seen.dog is not None and p.traits.curiosity > .42:
            focus = face(p.xy, seen.dog.xyz)
        elif focus is None and intent.label in ("going", "regroup", "chat"):
            focus = seen.glance
        # 超出颈部转角时将声源和视线合成一个转身目标，每个决策步只积分一次。
        if (focus is not None and speed < .05 and intent.layer != "reflex"
                and (searching or goal_yaw is None) and abs(wrap_angle(focus - p.yaw)) > 1.02
                and intent.label not in ("pick_self", "shoe") and not self.activities.priority(p)):
            goal_yaw = focus
        change = wrap_angle(goal_yaw - p.yaw) if goal_yaw is not None else 0.
        turn = 3.65 if intent.layer == "reflex" else 2.37
        p.heading_rate = min(turn, max(-turn, change / dt))
        p.yaw = wrap_angle(p.yaw + p.heading_rate * dt)
        if intent.layer != "reflex" and intent.face is None and abs(change) > 1.02:
            velocity = velocity * max(.0, math.cos(change))
        p.velocity = velocity
        p.xy = p.xy + velocity * dt
        step = 0. if intent.label == "fallen" else math.hypot(*velocity) * dt
        p.covered += step
        p.energy = max(0., min(1., p.energy - step * (.027 - .019 * p.traits.stamina)
                               + (.082 * dt if intent.label == "seated" else 0.)))
        offset = wrap_angle(focus - p.yaw) if focus is not None else 0.
        if p.phone_active and focus is None:
            offset = .25
        target = min(.96, max(-.96, offset))
        p.look += max(-.31, min(.31, target - p.look))
        pitch = .56 if p.phone_active else (.20 if focus is not None else 0.)
        if anchored_alarm and self.time < p.startled_until - 1.35:
            pitch = -.24
        elif intent.label == "watch_time":
            pitch = .44
        p.down += max(-.12, min(.12, pitch - p.down))

    def drives(self, now=None):
        result = []
        for p, intent in zip(self.people, self.intents):
            action, overlay = intent.pose, intent.overlay
            if intent.label == "shoe":
                action = "laces"
            if intent.label in ("chat", "greet", "beckon") and action == "wave":
                if intent.label == "chat" and p.index % 2:
                    action = "point"
                elif p.phase > .5 and not p.phone_active:
                    action = "signal"
            if intent.label == "inspect":
                overlay = "portrait"
            if p.phone_active and action in ("move", "idle"):
                overlay = "phone"
            held = next((i for i in self.items.values() if i.holder == p.index), None)
            if held is not None and action in ("left", "right", "back"):
                overlay = "lift"
            elif held is not None and action not in ("grip", "place", "fall"):
                action = "carry" if action == "move" else "lift"
                overlay = ""
            # 坐立时根位置已由本拍的座位扫掠确定，姿态不能领先一整个决策步。
            clock = self.time if now is None or action == "chair" else now
            elapsed = max(0., clock - p.label_since)
            down = p.down
            if intent.label == "inspect":
                # 俯身动作原本在低头看地。下蹲期间抬头看向所拍对象，起身时解除补偿。
                down -= .68 * np.clip(min(elapsed, intent.duration - elapsed) / .9, 0., 1.)
            bench_step = action == "chair" or (action == "move" and (
                intent.label == "align_bag" or (intent.label in ("approach_seat", "approach_bag")
                                                and math.dist(p.xy, intent.goal) < 1.1)))
            result.append(Drive((*p.xy, self.net.height(p.xy)), p.yaw, math.hypot(*p.velocity), p.covered,
                                action, elapsed, intent.duration, p.look, down, overlay, p.heading_rate, p.has_device, bench_step))
        return result

    def decide(self, now, robot, heads, axes, hips, clear, adjacent=None, *, lifted_bags=None, trace=None):
        self.time = now
        self.bus.begin(now)
        self.activities.advance(robot)
        self.activities.broadcast(now, heads, hips, lifted_bags)
        seen = self.senses.sample(now, self.people, heads, axes, hips, robot, self.bus, clear, adjacent, trace=trace)
        # 所有角色只依据同一感知时刻避让。选意图会改变坐姿、对准位置和停步状态，不能提前看到这些变化。
        poses = [NeighborPose(p.index, p.xy.copy(), p.velocity.copy(), p.yaw, "",
                              "seated" if p.label == "seated" else "", d.pose not in ("move", "left", "right", "back"))
                 for p, d in zip(self.people, self.intents)]
        for person, view in zip(self.people, seen):
            view.nearby = {j: poses[j] for j in view.neighbors}
            if person.group:
                for j in view.companions:
                    view.nearby[j] = replace(poses[j], group=person.group)
        self.observed = seen
        self.intents = [self._choose(p, s) for p, s in zip(self.people, seen)]
        velocities = [self._policy(p, d, s) for p, d, s in zip(self.people, self.intents, seen)]
        # 以下是接触约束，不改变任何意图。倒地根和步行根一起扫掠，不能先移到落点再判断相交。
        for p, d in zip(self.people, self.intents):
            if d.label == "fallen":
                velocities[p.index] = limit_footstep(velocities[p.index], robot.xyz[:2] - p.xy, self.dt)
        fractions = sweep_fraction(np.array([p.xy for p in self.people]), np.array(velocities) * self.dt)
        for p, d, v, s, ratio in zip(self.people, self.intents, velocities, seen, fractions):
            self._integrate(p, d, v * ratio, s)
        return self.drives(now + self.dt)


def limit_footstep(velocity, offset, dt):
    """近身急停的最后半步保留足尖余量。只缩短本人的已验位移，不改机器狗运动。"""
    d = math.hypot(*offset)
    approach = float(velocity @ offset) * dt
    available = max(0., d - .84) * d
    return velocity * (available / approach) if approach > available else velocity
