"""紧急反射优先于人机互动和目击者行为。所有响应只使用本人的感官快照。"""

import math

import numpy as np

from ..patrol_metrics import closest_approach
from .citizens import Intent, NpcArchetype
from .steering import bearing, left, normalize


def face(xy, other):
    return math.atan2(other[1] - xy[1], other[0] - xy[0])


def _escape(npc, seen, graph, retreat, nearby=(), *, keep_side=False):
    """先试原有的侧向让路，受阻则在远离机器狗的半平面寻找可达的短步。"""
    dog = seen.dog
    forward = bearing(npc.yaw)
    away = normalize(npc.xy - dog.xyz[:2])
    # 未看见时只能按脚步逼近方向选边，不借用视觉锥外的机体朝向。
    if seen.channel == "pressure":
        side = left(normalize(dog.velocity[:2]) if dog.speed > 0. else -away)
    else:
        side = left(bearing(dog.yaw))
    if float(side @ away) < 0:
        side *= -1.
    tangent = left(away)
    options = [side + .4*away, -side + .4*away, away, side, -side, -forward]
    for angle in (math.pi/6, math.pi/3, math.pi/2):
        for turn in (-1., 1.):
            options.append(math.cos(angle)*away + turn*math.sin(angle)*tangent)
    # 只使用本人感知列表。已经挤在一起时允许相互分离，不允许继续挤近。
    context = tuple(nearby)
    horizon = .86 if retreat else 1.8
    crossing = None
    best, separation = npc.xy, 0.
    for radius in (1.25 if retreat else npc.traits.bubble, .55):
        for direction in options:
            step = normalize(direction, radius)
            if float(step @ away) < -1.e-8:
                continue
            # 纯前进不匹配后撤动捕。侧向受限时宁可收住脚步。
            if retreat and float(step @ forward) > 0 and abs(float(step @ left(forward))) <= .35:
                continue
            goal = npc.xy + step
            if not graph.free(goal) or not graph.connects(npc.xy, goal[None])[0]:
                continue
            for position, velocity, clearance in context:
                offset = position - npc.xy
                move = step - velocity * horizon
                fraction = min(1., float(offset @ move) / max(float(move @ move), 1.e-9))
                if fraction > 0. and np.linalg.norm(offset - fraction*move) < clearance:
                    break
            else:
                offset = dog.xyz[:2] - npc.xy
                move = step - dog.velocity[:2]*horizon
                fraction = min(1., max(0., float(offset @ move) / max(float(move @ move), 1.e-9)))
                minimum = np.linalg.norm(offset - fraction*move)
                if minimum >= min(.84, np.linalg.norm(offset)):
                    # 先在原侧寻找合格的短步。只有原侧没有可行解，才考虑切过来者的行进方向。
                    if keep_side and float((goal - dog.xyz[:2]) @ side) < 0.:
                        if crossing is None:
                            crossing = goal
                        continue
                    return goal
                if minimum > separation:
                    best, separation = goal, minimum
    if crossing is not None:
        return crossing
    return best


def reflex(p, seen, now, network, announce, *, nearby=(), planted=False):
    # 急促侧闪只统计一次。持续危险时在第一步完成后重新找落脚位，不等冷却解除。
    first = p.startled_clear and now >= p.startled_until
    repeat = not p.startled_clear and not planted and now >= p.startled_until - .79
    if seen.startled and (first or repeat):
        p.startled_clear = False
        p.startled_until = now + 1.65
        p.cooldown = now + 8.
        # 就座或双手交接时保留脚位。头颈仍有惊跳，沿用同一事件计数和冷却。
        p.step_aside = p.xy.copy() if planted else _escape(p, seen, network, True, nearby)
        signed = float(left(bearing(p.yaw)) @ (p.step_aside - p.xy))
        if math.dist(p.step_aside, p.xy) < .01:
            p.flinch = "brace"
        else:
            p.flinch = ("left" if signed > 0 else "right") if abs(signed) > .35 else "back"
        # 同方向连续跨步时同一后撤片段已经播完，续步用按累计行程驱动的普通步态。
        if repeat and p.flinch != "brace" and p.label == "flinch_" + p.flinch:
            p.flinch = "stride"
        if first:
            announce("social_startle_penalty", p, seen.channel, seen=seen)
    if now > p.startled_until + 1.2 and seen.dog_distance > 1.9:
        p.startled_clear = True
    if planted:
        return None
    if now < p.startled_until:
        if now < p.startled_until - .79:
            if p.flinch == "stride":
                return Intent("yield", p.step_aside, 1.26, layer="reflex")
            if p.flinch == "brace":
                return Intent("flinch_brace", pose="watch", face=p.yaw, layer="reflex")
            return Intent("flinch_" + p.flinch, p.step_aside, 1.75, p.flinch, .86,
                          face=p.yaw, layer="reflex")
        return Intent("glare", pose="watch", face=face(p.xy, seen.dog.xyz) if seen.dog else None, layer="reflex")
    return None


def _glance(p, seen, now, announce):
    """只记住聚集者最后可见的位置。短时遮挡不重发刺激，也不反复抢占系鞋带等日程。"""
    if p.phase_name in ("shoe", "pick_self", "place", "pickup", "seated", "crossing"):
        return None
    if now >= p.glance_until:
        if p.traits.curiosity <= .4 or now < max(p.cooldown, p.glance_after):
            return None
        group = next((s for s in seen.visible if s.kind == "gather"), None)
        if group is None:
            return None
        p.glance_target = group.xyz[:2].copy()
        p.glance_until = now + .9 + p.traits.curiosity
        p.glance_after = p.glance_until + 7.
        announce("secondary_attention", p, "gather", group.source)
    return Intent("rubberneck", pose="watch", face=face(p.xy, p.glance_target), layer="social")


def _incident(p, seen, now):
    """只用本人的视野和短时记忆。看得见当前患者时，不按广播列表顺序切换同类目标。"""
    for kind in ("person_down", "box_down", "taking_bag"):
        candidate = None
        for stim in seen.visible:
            if stim.kind != kind:
                continue
            key = (kind, stim.source, stim.onset)
            if now >= p.incident_deadlines.get(key, math.inf):
                continue
            if key == p.witness_key:
                return stim
            if p.helped and now - p.last_witness <= 3.:
                # 开始查看后，保留短时遮挡前的目标。新患者可以抢占，旧目标不来回打断下蹲。
                if kind != "person_down" or (p.witness == "aid" and key in p.inspected_incidents):
                    continue
            if candidate is None:
                candidate = stim
        if candidate is not None:
            return candidate
    return None


def witness(p, seen, now, network, announce):
    if p.witness and now >= p.respond_until:
        p.witness = ""
        p.helped = False
    direct = _incident(p, seen, now)
    if p.witness and direct is None and now - p.last_witness > 3.:
        p.incident_deadlines[p.witness_key] = now
        p.witness = ""
        p.helped = False
    if direct:
        p.incident = direct.xyz[:2].copy()
        p.last_witness, p.victim = now, direct.source
        if not p.witness or p.witness_key != (direct.kind, direct.source, direct.onset):
            p.witness_key = (direct.kind, direct.source, direct.onset)
            p.helped = False
            p.glance_until = now
            if p.occupied_hands:
                p.witness = "bypass"
            elif direct.kind == "person_down" and p.traits.altruism > .6:
                p.witness = "aid"
            elif direct.kind != "person_down" and p.role == NpcArchetype.GUARD:
                p.witness = "check"
            elif p.traits.curiosity > .5:
                p.witness = "spectate"
            else:
                p.witness = "bypass"
            # 物体可以长时间留在路面。注意力会衰减，走路时仍把可见物纳入局部避碰。
            span = {"aid": 26., "check": 12., "spectate": 4. + 5. * p.traits.curiosity, "bypass": 4.}
            # 短暂切换后回来，只恢复原来的注意期限。重见同一事件不续期，也不重复报到。
            if p.witness_key not in p.incident_deadlines:
                p.incident_deadlines[p.witness_key] = now + span[p.witness]
                announce("witness_" + p.witness, p, "sight", direct.source)
            p.respond_until = p.incident_deadlines[p.witness_key]
            p.glance_after = p.respond_until + 4.
    if not p.witness:
        return _glance(p, seen, now, announce)
    toward = face(p.xy, p.incident)
    if p.witness in ("aid", "check"):
        goal = p.incident + normalize(p.xy - p.incident, 1.)
        # 受助者的头部会随动作摆动。同一次查看使用较宽的退出半径，换人或再次跌倒时重新接近。
        distance = math.dist(p.xy, p.incident)
        radius = 1.45 if p.helped else 1.25
        if distance > radius and network.free(goal):
            return Intent("approach_" + p.witness, goal, 1.68, layer="social")
        # 遮挡后只能去最后目击点寻找。亲眼重见患者或道具前，不确认施救、物品查看或招手。
        if direct is None and not p.helped:
            label = "look_for_patient" if p.witness == "aid" else "look_for_object"
            return Intent(label, pose="watch", face=toward, layer="social")
        if distance > 1.45:
            return Intent("call", pose="wave", face=toward, layer="social")
        if not p.helped:
            p.helped = True
            if p.label == "kneel_check":
                p.label_since = now
            if p.witness_key not in p.inspected_incidents:
                p.inspected_incidents.add(p.witness_key)
                announce("assistance" if p.witness == "aid" else "inspect_object", p, "sight", p.victim)
        elif (p.label == "kneel_check" and now - p.label_since >= 3.6) or p.label == "beckon":
            heading = face(p.xy, seen.dog.xyz) if seen.dog else toward + math.pi / 2
            return Intent("beckon", pose="wave", face=heading, layer="social")
        return Intent("kneel_check", pose="bend", duration=3.6, face=toward, layer="social")
    if p.witness == "spectate":
        radius = 3.08 + .8 * p.phase
        if abs(math.dist(p.xy, p.incident) - radius) < .38:
            return Intent("watch_circle", pose="watch", face=toward, layer="social")
        goal = p.incident + normalize(p.xy - p.incident, radius)
        if network.free(goal):
            return Intent("form_circle", goal, 1.12, focus=toward, layer="social")
        return Intent("watch_circle", pose="watch", face=toward, layer="social")
    offset = p.xy - p.incident
    goal = p.incident + normalize(offset, 2.8) + normalize(left(offset), 1.55)
    if np.linalg.norm(offset) < 3.2 and network.free(goal):
        return Intent("detour", goal, p.speed, focus=toward, layer="social")
    return None


def encounter(p, seen, now, network, announce, *, nearby=()):
    radius = max(2., p.traits.bubble + 1.)
    if seen.dog is not None and math.isfinite(p.yield_seen):
        if seen.dog_distance > radius + .45 or now - p.yield_seen > 3.:
            p.yield_seen = -math.inf
        else:
            p.yield_seen = now
    # 让行承诺持续到侧步落定。恰好踩在警戒半径上的人不应每帧重新起步。
    if p.encounter == "yield":
        if now < p.yield_until and math.dist(p.xy, p.step_aside) > .18:
            heading = face(p.xy, seen.dog.xyz) if seen.dog else None
            return Intent("yield", p.step_aside, 1.26, focus=heading, layer="social")
        p.encounter = ""
        p.yield_after = now + 2.4
    visual = seen.channel in ("central", "peripheral")
    if seen.dog is None or (not visual and p.encounter == "inspect"):
        if p.encounter == "inspect" and now >= p.interest_until:
            p.encounter, p.cooldown = "", now + 35.
        elif p.encounter == "inspect" and now - p.saw_dog < .7:
            # 低头拍摄会短时丢失目标。只保留刚才看到的位置，不能更新不可见对象的朝向。
            if p.label == "inspect":
                return Intent("inspect", pose="bend", duration=3., face=p.inspect_yaw, overlay="phone", layer="social")
            return Intent("block", p.inspect_at, .95, focus=p.inspect_yaw, layer="social")
        return None
    dog = seen.dog
    # 背后脚步与近身压迫允许避险，不能据此识别四足机器人、预判它的朝向或刷新拍摄目标。
    if visual:
        p.saw_dog = now
    toward = face(p.xy, dog.xyz)
    if visual and p.role == NpcArchetype.CURIOUS and now >= p.cooldown and seen.dog_distance < 7.5:
        if p.encounter != "inspect":
            p.interest_until = now + p.committed_s
            p.encounter = "inspect"
            announce("curious_approach", p, seen.channel)
        if now >= p.interest_until:
            p.cooldown, p.encounter = now + 35., "yield"
            p.step_aside = _escape(p, seen, network, False, nearby)
            p.yield_until = now + 1.8
            return Intent("yield", p.step_aside, 1.3, layer="social")
        ahead = dog.xyz[:2] + p.inspection_m * bearing(dog.yaw)
        p.inspect_at, p.inspect_yaw = ahead, toward
        margin = .72 if p.label == "inspect" else .32
        if math.dist(ahead, p.xy) < margin or not network.free(ahead):
            return Intent("inspect", pose="bend", duration=3., face=toward, overlay="phone", layer="social")
        return Intent("block", ahead, 1.22, focus=toward, layer="social")
    if visual and p.role == NpcArchetype.GUARD and seen.dog_distance < 5. and now >= p.cooldown:
        if p.label == "greet" and now - p.label_since >= 2.8:
            p.cooldown = now + 15.
        else:
            return Intent("greet", pose="wave", face=toward, layer="social")
    if seen.dog_distance < radius or seen.ttc < 2.8:
        if p.traits.compliance >= .5:
            if now < p.yield_after and seen.ttc > 1.8:
                return None
            if visual and math.isfinite(p.yield_seen) and seen.ttc >= 2.8:
                # 刚刚侧让且仍在错身时，仅在相对轨迹重新进入个人空间时再次让路。
                arrival = closest_approach(dog.xyz[:2] - p.xy, dog.velocity[:2] - p.velocity, p.traits.bubble)
                if arrival >= 2.8:
                    return None
            p.step_aside = _escape(p, seen, network, False, nearby, keep_side=True)
            p.yield_seen = now
            announce("yield", p, seen.channel)
            p.encounter, p.yield_until = "yield", now + 1.8
            return Intent("yield", p.step_aside, 1.26, focus=toward, layer="social")
        if p.encounter != "assert":
            announce("assert_right_of_way", p, seen.channel)
        p.encounter = "assert"
    else:
        p.encounter = ""
    return None
