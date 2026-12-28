"""封存后按物理样本评估接触、净空、相遇时间和路线覆盖，不参与控制。"""

from __future__ import annotations

from collections import Counter
import math
import re

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from embodied_navigation.planning.exploration.visual_map_overlay import GO2_LENGTH_M, GO2_WIDTH_M
from ..native_review import SUPPORT, contacts_without_floor
from ..patrol_metrics import closest_approach


def _entity(path):
    """人有十六个刚体。同一次相撞不能按肩、头、腿重复扣分。"""
    if path.startswith("/LiveBodies/A"):
        return path.split("_", 1)[0]
    if path.startswith(("/LiveBodies/", "/District/")):
        return "/".join(path.split("/")[:3])
    if path.startswith("/World/envs/env_0/"):
        return "/".join(path.split("/")[:5])
    return path


def _contact_kind(path):
    """仅按碰撞体本身的组件名归类。整车网格没有分轮数据时不推测撞到哪个零件。"""
    if path in SUPPORT:
        return "ground"
    if path.startswith("/LiveBodies/A"):
        return "npc"
    if path.startswith("/LiveBodies/"):
        return "prop"
    if path.startswith("/District/"):
        return "furniture"
    words = set(re.findall("[a-z]+", re.sub("([a-z])([A-Z])", r"\1_\2", path).lower()))
    if words & {"wheel", "tyre", "tire"}:
        return "wheel"
    if words & {"car", "suv", "vehicle", "van", "bus", "truck", "sedan"}:
        return "vehicle"
    return "other_scene"


def _pair(row, j):
    return dict(row, evidence_ref=f"private/contacts.jsonl#line={j+1}")


def _approach(event, motion, director, frames):
    """用碰撞前的骨盆与基座实测速率辨明谁在靠近。摆腿单列，不推断行人主观意图。"""
    stamp = event["first_s"]
    pair = event["first_pair"]
    body = next(a for a in pair["actors"] if a.startswith("/LiveBodies/A"))
    parts = director["parts"]
    person, segment = divmod(director["body_paths"].index(body), len(parts))
    hip = parts.index("Hip")
    item = dict(index=person, segment=parts[segment], description=director["actors"][person]["description"],
                initiator="indeterminate", npc_approached=None, threshold_mps=.05)
    times = motion["times"]
    # 不用接触后已经受冲量影响的样本。缺少完整的接触前时窗时不给出方向判断。
    last = int(np.searchsorted(times, stamp-1e-7)) - 1
    start = last - 40
    if start < 0:
        return item
    dt = times[last] - times[start]
    robot = motion["robot"][[start, last], :2]
    pelvis = motion["bodies"][[start, last], person, hip, :2]
    limb = motion["bodies"][[start, last], person, segment, :2]
    delta = pelvis[0] - robot[0]
    distance = np.linalg.norm(delta)
    if distance < 1e-6:
        return item
    direction = delta / distance
    dog, npc, part = [(x[1] - x[0]) / dt for x in (robot, pelvis, limb)]
    dog_in, npc_in, part_in = [float(v @ direction) for v in (dog, -npc, -part)]
    limits = item["threshold_mps"]
    approaching = (dog_in > limits, npc_in > limits)
    source = {(True, True): "both", (False, True): "npc", (True, False): "robot",
              (False, False): "indeterminate"}[approaching]
    label = int(np.searchsorted(frames["times"], stamp-1e-7)) - 1
    item.update(initiator=source, npc_approached=approaching[1],
                action=str(frames["labels"][label, person]) if label >= 0 else None,
                start_s=float(times[start]), end_s=float(times[last]),
                robot_speed_mps=float(np.linalg.norm(dog)), npc_speed_mps=float(np.linalg.norm(npc)),
                robot_closing_mps=dog_in, npc_closing_mps=npc_in, limb_closing_mps=part_in,
                range_decrease_m=float(distance-np.linalg.norm(pelvis[1]-robot[1])),
                evidence_ref=f"private/motion_samples.npz#robot,bodies[{start}:{last+1}]")
    return item


def contact_motion(report, motion, director, frames):
    """补齐首个接触对的来向和所属实体。无论哪方主动，碰撞硬门均不放行。"""
    for event in report["episodes"]:
        if event["kind"] == "npc":
            event["approach"] = _approach(event, motion, director, frames)
        elif event["kind"] == "prop":
            side = next(a for a in event["first_pair"]["actors"] if a.startswith("/LiveBodies/"))
            prop = director["body_paths"].index(side) - len(director["actors"])*len(director["parts"])
            event["prop"] = director["props"][prop]
    report["npc_collision_initiators"] = dict(Counter(e["approach"]["initiator"] for e in report["episodes"]
                                                        if e["kind"] == "npc"))
    report["approach_definition"] = ("以接触前二百毫秒的基座至骨盆连线为轴，双方平均速度向对方投影超过"
                                     "每秒五厘米记为靠近。仅说明运动学方向，不推断意图或责任。")


def contacts(rows, start, end):
    """同物体断开四十个物理步以上才另起一段。非足端触地另列，不混入非地面碰撞。"""
    recent, episodes = {}, []
    ground = nonfoot = external = self_pairs = before = after = 0
    total = sampled = 0
    first_sample = last_sample = None
    max_gap = 0.
    headers, first_by_kind = Counter(), {}
    first_pair = None
    for j, row in enumerate(rows):
        total += 1
        s = row["sim_time_s"]
        if not math.isfinite(s):
            raise ValueError("接触时戳不是有限物理秒")
        if s < start - 1e-8:
            before += 1
        elif s > end + 1e-8:
            after += 1
        if row["contacts"] <= 0:
            raise ValueError("接触账本出现空接触头")
        is_robot = [a.startswith("/World/Go2/") or p.startswith("/World/Go2/")
                    for a, p in zip(row["actors"], row["paths"])]
        if not any(is_robot):
            raise ValueError("接触不涉及本机 Go2")
        i = 0 if all(is_robot) else is_robot.index(False)
        scene, robot = row["paths"][i], row["paths"][1-i]
        kind = "self" if all(is_robot) else _contact_kind(scene)
        headers[kind] += 1
        if kind not in first_by_kind:
            first_by_kind[kind] = _pair(row, j)
            if first_pair is None:
                first_pair = first_by_kind[kind]
        if kind == "self":
            self_pairs += 1
            continue
        if start-1e-8 <= s <= end+1e-8:
            # 只有采样窗内真实发生的本体与场景正接触能说明报告源在工作。
            sampled += 1
            if first_sample is None:
                first_sample = s
            max_gap = max(max_gap, s - (start if last_sample is None else last_sample))
            last_sample = s
        if kind == "ground":
            ground += 1
            if not (robot.endswith("/sphere") and row["actors"][1-i].endswith("_calf")):
                nonfoot += 1
            continue
        external += 1
        key = _entity(scene)
        if key not in recent or s - recent[key]["last_s"] > .200001:
            recent[key] = dict(entity=key, kind=kind, first_pair=_pair(row, j),
                               first_s=s, last_s=s, headers=0, max_impulse=0.,
                               evidence_ref=f"private/contacts.jsonl#line={j+1}")
            episodes.append(recent[key])
        event = recent[key]
        event["headers"] += 1
        event["last_s"] = max(s, event["last_s"])
        event["max_impulse"] = max(event["max_impulse"], row["max_impulse"])
    return dict(collision_count=len(episodes), collision_free=not episodes, episodes=episodes,
                first_pair=first_pair, first_by_kind=first_by_kind, headers_by_kind=dict(headers),
                first_non_ground_pair=episodes[0]["first_pair"] if episodes else None,
                collision_counts_by_kind=dict(Counter(e["kind"] for e in episodes)),
                headers=total, non_ground_headers=external, support_headers=ground,
                non_foot_support_headers=nonfoot, self_headers=self_pairs,
                sampled_scene_headers=sampled, first_scene_sample_s=first_sample, last_scene_sample_s=last_sample,
                max_scene_silence_s=max(max_gap, end - (start if last_sample is None else last_sample)),
                before_sampling_headers=before, after_sampling_headers=after, merge_gap_s=.2)


def _return_visit(points, xy, times, tolerance):
    """分开检验离开再返回、沿途依次到点和终点停靠。往返一小段不能冒充巡完路线。"""
    distance = np.linalg.norm(xy - xy[0], axis=1)
    away = np.flatnonzero(distance >= 8.)
    after = int(away[0]) if len(away) else len(distance)
    nearby = np.flatnonzero(distance[after:] <= tolerance) + after
    visits = []
    offset = 0
    for target in points:
        inside = np.flatnonzero(np.linalg.norm(xy[offset:]-target, axis=1) <= tolerance)
        if not len(inside):
            break
        offset += int(inside[0])
        visits.append(float(times[offset]))
        offset += 1
    return dict(departure_radius_m=8., max_range_m=float(distance.max()),
                departed_s=float(times[after]) if len(away) else None,
                first_return_s=float(times[nearby[0]]) if len(nearby) else None,
                closest_after_departure_m=float(distance[after:].min()) if len(away) else None,
                ordered_waypoint_times_s=visits, waypoints=len(points),
                reached_all_in_order=len(visits) == len(points))


def route_coverage(route, xy, tolerance=1.25, *, times=None):
    """逐段投影到最近的基准线，累计实际扫过的弧长单元。跳变、静止和反复摆动不重复计路。"""
    points = np.asarray(route, dtype=float)
    steps = np.diff(points, axis=0)
    length = np.linalg.norm(steps, axis=1)
    arc = np.r_[0., np.cumsum(length)]
    total = float(arc[-1])
    stride = total / math.ceil(total / .25)
    centers = np.arange(stride/2, total, stride)
    path = np.array([np.interp(centers, arc, axis) for axis in points.T]).T
    distance, idx = cKDTree(path).query(xy)
    # 每个判据都依赖实测轨迹，起点近邻本身不能算作行走。
    moved = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    near = distance <= tolerance
    adjacent = np.abs(np.diff(idx))
    if np.allclose(points[0], points[-1]):
        adjacent = np.minimum(adjacent, len(path)-adjacent)
    valid = near[1:] & near[:-1] & (adjacent == 1) & (moved > 0.)
    crossed = np.zeros(len(path), bool)
    crossed[idx[1:][valid]] = True
    crossed[idx[:-1][valid]] = True
    # 拐角处存在最近投影跳跃。只对实际靠近且前后均有通行的短缺口补证。
    if np.max(np.linalg.norm(xy - xy[0], axis=1)) < stride:
        crossed[:] = False
    if crossed.any():
        gap, _ = cKDTree(xy).query(path)
        radius = math.ceil(tolerance / stride)
        covered = np.flatnonzero(crossed)
        for a, b in zip(covered[:-1], covered[1:]):
            if b-a <= 2*radius and np.all(gap[a:b] <= tolerance):
                crossed[a:b] = True
    metrics = dict(route_m=total, traversed_m=float(stride*crossed.sum()),
                   coverage=float(crossed.mean()), tolerance_m=tolerance, bin_m=stride,
                   outside_fraction=float((~near).mean()), return_gap_m=float(np.linalg.norm(xy[-1]-xy[0])),
                   path_m=float(moved.sum()))
    if times is not None:
        metrics["visit"] = _return_visit(points, xy, times, tolerance)
    return metrics


def _envelopes(director, geometry):
    limits = np.array([[[vertices.min(0), vertices.max(0)] for vertices in
                        (geometry[actor["model"]][name] for name in director["parts"])]
                       for actor in director["actors"]])
    return limits.mean(axis=-2), (limits[..., 1, :] - limits[..., 0, :]) / 2


def clearance(robot, bodies, director, geometry):
    """取十六段凸包包围盒在机体轴上的间隙下界。包围盒交叠本身不能证明实际相撞。"""
    midpoint, radius = _envelopes(director, geometry)
    half = np.array([GO2_LENGTH_M/2, GO2_WIDTH_M/2, .32])
    robot_rot = Rotation.from_quat(robot[:, 3:]).as_matrix().transpose(0, 2, 1)
    groups = []
    for i in range(0, len(robot), 512):
        segment = slice(i, i+512)
        poses = bodies[segment]
        world = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(*poses.shape[:-1], 3, 3)
        local = robot_rot[segment, None, None]
        axes = local @ world
        sizes = np.einsum("...ij,...j->...i", abs(axes), radius)
        centers = poses[..., :3] - robot[segment, None, None, :3]
        centers = np.einsum("...ij,...j->...i", local, centers) + np.einsum("...ij,...j->...i", axes, midpoint)
        gap = np.maximum(0., abs(centers)-sizes-half)
        groups.append(np.linalg.norm(gap, axis=-1).min(axis=-1))
    return np.concatenate(groups)


def proximity(samples, director, geometry):
    times, robot, body = samples["times"], samples["robot"], samples["bodies"]
    per_person = clearance(robot, body, director, geometry)
    i, j = np.unravel_index(per_person.argmin(), per_person.shape)
    clear = per_person.min(axis=1)
    # 离线取前后各 0.2 秒位置，以减轻骨盆摆动对瞬时速度的影响。与人群感知的在线计时分开。
    rel = body[:, :, director["parts"].index("Hip"), :2] - robot[:, None, :2]
    k = np.arange(len(times))
    lo, hi = np.maximum(0, k-40), np.minimum(len(times)-1, k+40)
    vel = (rel[hi]-rel[lo]) / (times[hi]-times[lo])[:, None, None]
    radius = math.hypot(GO2_LENGTH_M, GO2_WIDTH_M)/2 + .32
    ttc = closest_approach(rel, vel, radius).min(axis=1)
    finite = ttc[np.isfinite(ttc)]
    edges = [0., .5, 1.2, 2., 3., 5., np.inf]
    assessment = dict(min_clearance_m=float(clear[i]), clearance_actor=int(j), clearance_time_s=float(times[i]),
                      body_envelope_m=[GO2_LENGTH_M, GO2_WIDTH_M, .64],
                      definition="机体系内十六段凸包包围盒间隙下界，零间隙不等于碰撞。碰撞另用实际接触。",
                      ttc_radius_m=radius, ttc_min_s=float(finite.min()) if finite.size else None,
                      ttc_finite_p10_p50_p90_s=np.percentile(finite, [10, 50, 90]).tolist() if finite.size else None,
                      ttc_no_intersection=int(len(ttc)-len(finite)), ttc_bin_lower_s=edges[:-1],
                      ttc_bins=np.histogram(finite, edges)[0].tolist(), samples=len(ttc))
    return assessment, clear, ttc


def callback_evidence(rows, start, end):
    """原生收据只保留末段物理步。未记录计数的旧场次不能宣称已复核该段的回调进度。"""
    samples = [(row["time_s"], row.get("contact_callback_count")) for row in rows
               if "time_s" in row and start-1e-8 <= row["time_s"] <= end+1e-8]
    recorded = [(s, count) for s, count in samples if count is not None]
    result = dict(status="not_recorded", steps=len(samples), recorded_steps=len(recorded),
                  first_s=None, last_s=None, increments=None)
    if not recorded:
        return result
    result.update(first_s=recorded[0][0], last_s=recorded[-1][0])
    # 收据按物理步保留末段。截断的早期递增序列不能替代终止前的真实回调。
    if (len(recorded) != len(rows) or abs(recorded[-1][0]-end) > 1.e-8
            or any(type(count) is not int or count < 0 for _, count in recorded)
            or any(abs(b-a-.005) > 1.e-8 or i > j for (a, i), (b, j) in zip(recorded, recorded[1:]))):
        return dict(result, status="invalid")
    increments = recorded[-1][1] - recorded[0][1]
    status = "insufficient" if len(recorded) < 2 else "active" if increments > 0 else "silent"
    return dict(result, status=status, increments=increments)


def callback_span(summary, tail, executed_steps, required):
    """计数零号为采样前的累计值。按一至末步统计正增量与最长静默段，短暂无接触允许零增量。"""
    counts = summary.get("callback_counts")
    result = dict(required=required, expected_steps=executed_steps, recorded_steps=None,
                  first_active_step=None, last_active_step=None, active_steps=None, silent_steps=None,
                  max_silent_steps=None, max_silent_s=None, increments=None, matches_tail=None)
    if "callback_counts" not in summary:
        return dict(result, status="missing" if required else "not_recorded")
    if not isinstance(counts, list) or type(executed_steps) is not int or executed_steps <= 0:
        return dict(result, status="invalid", reason="step_contract")
    result["recorded_steps"] = len(counts) - 1
    if len(counts) != executed_steps + 1:
        return dict(result, status="invalid", reason="step_count")
    if (any(type(n) is not int or n < 0 for n in counts)
            or any(a > b for a, b in zip(counts, counts[1:]))):
        return dict(result, status="invalid", reason="counter_order")
    active = np.flatnonzero(np.diff(counts) > 0) + 1
    silence = int(np.max(np.diff(np.r_[0, active, executed_steps+1])) - 1)
    result.update(increments=counts[-1]-counts[0], active_steps=len(active), silent_steps=executed_steps-len(active),
                  max_silent_steps=silence, max_silent_s=silence/200.)
    if active.size:
        result.update(first_active_step=int(active[0]), last_active_step=int(active[-1]))
    if tail:
        result["matches_tail"] = (len(tail) <= executed_steps and
                                  [r.get("contact_callback_count") for r in tail] == counts[-len(tail):])
        if not result["matches_tail"]:
            return dict(result, status="invalid", reason="tail_mismatch")
    return dict(result, status="active" if active.size else "silent")


def _pair_totals(pairs):
    headers, points, spans = Counter(), Counter(), {}
    for row in pairs:
        key = tuple(sorted(zip(row["colliders"], row["actors"])))
        headers[key] += row["header_count"]
        points[key] += row["contact_point_count"]
        spans[key] = (row["first_physics_s"], row["last_physics_s"])
    return headers, points, spans


def _counted_rows(rows, headers, points, spans):
    for row in rows:
        key = tuple(sorted(zip(row["paths"], row["actors"])))
        headers[key] += 1
        points[key] += row["contacts"]
        stamp = row["sim_time_s"]
        first, last = spans.get(key, (stamp, stamp))
        spans[key] = min(first, stamp), max(last, stamp)
        yield row


def _prefix_matches(summary, prefix, start, observed):
    """按碰撞体和刚体配对守恒，既不凭首末跨窗猜测次数，也不允许相同总数下的错配。"""
    counts = summary.get("callback_counts")
    if (not counts or counts[0] != prefix["callback_count"] or prefix["pair_evictions"]
            or not abs(prefix["end_s"]+.005-start) <= 1e-8
            or any(not row["first_physics_s"] <= row["last_physics_s"] <= prefix["end_s"]+1e-8
                   for row in prefix["pairs"])):
        return False
    before_n, before_pts, old = _pair_totals(prefix["pairs"])
    total_n, total_pts, all_steps = _pair_totals(summary["pairs"])
    seen_n, seen_pts, recorded = observed
    for name, full, prior, current in (("robot_contact_headers", total_n, before_n, seen_n),
                                       ("robot_contact_points", total_pts, before_pts, seen_pts)):
        if (sum(full.values()) != summary[name] or sum(prior.values()) != prefix[name]
                or full != prior + current):
            return False
    # 两路记录来自同一个 PhysX 回调。只对总数会把采样期触碰误抵成启动期接触。
    if (len(old) != len(prefix["pairs"]) or len(all_steps) != len(summary["pairs"])
            or all_steps.keys() != old.keys() | recorded.keys()):
        return False
    for key, (first, last) in all_steps.items():
        expected_first = old[key][0] if key in old else recorded[key][0]
        expected_last = recorded[key][1] if key in recorded else old[key][1]
        if not (first <= last and abs(first-expected_first) <= 1e-8 and abs(last-expected_last) <= 1e-8):
            return False
    return True


def reconcile_contacts(rows, summary, start, end, *, callback_rows=(), executed_steps=None, require_span=False):
    """把原生全时段接触与本次逐步账本按同一物理窗复核，不把启动期落地算成采样丢失。"""
    prefix = summary.get("recording_prefix")
    observed = Counter(), Counter(), {}
    report = contacts(rows if prefix is None else _counted_rows(rows, *observed), start, end)
    before = [r for r in summary["pairs"] if r["last_physics_s"] < start - 1e-8]
    after = [r for r in summary["pairs"] if r["first_physics_s"] > end + 1e-8]
    pre = sum(r["header_count"] for r in before)
    tail = sum(r["header_count"] for r in after)
    delta = summary["robot_contact_headers"] - report["headers"]
    if prefix is None:
        startup = pre
        outside = contacts_without_floor(dict(pairs=before + after))
        accounted = pre+tail
        verified = None
    else:
        # 新场逐项核对。前缀之外的任何接触头都应有原始逐步证据，不能用尾部时间猜测补差。
        startup = accounted = prefix["robot_contact_headers"]
        outside = contacts_without_floor(prefix)
        verified = _prefix_matches(summary, prefix, start, observed)
    external = contacts_without_floor(summary)
    expected = sum(r["headers"] for r in external.values()) - sum(r["headers"] for r in outside.values())
    report.update(including_startup_headers=summary["robot_contact_headers"],
                  source_summary_evictions=summary["pair_evictions"],
                  source_minus_journal_headers=delta, pairs_wholly_before_headers=pre,
                  pairs_wholly_after_headers=tail, out_of_window_non_ground=outside,
                  startup_headers=startup, paired_prefix_verified=verified,
                  full_span_non_ground=external, unexplained_difference=delta-accounted,
                  consistent=not summary["pair_evictions"] and delta == accounted and verified is not False and
                  expected == report["non_ground_headers"])
    # 两份账本共用一个回调。静默时二者仍会相符，不能据此宣布零碰撞。
    tail_check = callback_evidence(callback_rows, start, end)
    span = callback_span(summary, callback_rows, executed_steps, require_span)
    if span["status"] == "active" and executed_steps != round((end-start)*200)+1:
        span.update(status="invalid", reason="physics_window")
    available = (report["sampled_scene_headers"] > 0 and tail_check["status"] == "active"
                 and span["status"] in ("active", "not_recorded"))
    report.update(callback_tail=tail_check, callback_span=span, evidence_available=available,
                  collision_verdict="collision" if report["collision_count"] else
                  "clear" if available and report["consistent"] else "unverified",
                  evidence_scope="采样窗内需有本体与场景正接触，原生末段回调须递增。"
                                 "有进程标识的场次还须提供逐步计数，首末有效步从一开始。"
                                 "允许离地期间局部零增量，旧场次缺全程计数单列。")
    return report


def safety_criteria(touching, startles):
    """证据可用、账本对得上、零物理碰撞及零惊扰分别裁定。空账不能替代有效的阴性结果。"""
    return dict(contact_evidence_available=touching["evidence_available"],
                contact_ledger_consistent=touching["consistent"], zero_non_ground_collisions=touching["collision_free"],
                zero_startles=startles == 0)


def startle_attribution(commands, reflex):
    """按同一相对位置的反事实区分行人自发切入与机器狗逼近。归责不改变原始硬判据。"""
    episodes = []
    fields = ["perceived_dog_speed_mps", "ttc_s", "dog_closing_mps", "dog_distance_m", "ttc_if_dog_still_s"]
    for i, cmd in enumerate(commands):
        if cmd["kind"] != "social_startle_penalty":
            continue
        speed, ttc, radial, distance, stopped = [cmd.get(k) for k in fields]
        if speed is None:
            reason = "missing_speed"
        elif speed <= .02:
            reason = "stationary"
        elif radial is None or distance is None:
            reason = "missing_geometry"
        elif radial <= 0.:
            reason = "not_approaching"
        elif speed > reflex["speed_mps"] and distance < reflex["distance_m"]:
            reason = "fast_intrusion"
        elif ttc is None or ttc >= reflex["ttc_s"] or "ttc_if_dog_still_s" not in cmd:
            reason = "unverified_ttc"
        elif stopped is not None and stopped < reflex["ttc_s"]:
            reason = "ttc_even_if_stationary"
        else:
            reason = "approach_ttc"
        episodes.append(dict(**{k: cmd.get(k) for k in fields}, reason=reason, index=cmd["index"],
                             sim_time_s=cmd["sim_time_s"], evidence_ref=f"private/events.jsonl#line={i+1}",
                             attributed_to_robot=reason in ("fast_intrusion", "approach_ttc")))
    return dict(episodes=episodes, raw_count=len(episodes), robot_attributed_count=sum(
        e["attributed_to_robot"] for e in episodes), reasons=dict(Counter(e["reason"] for e in episodes)),
        speed_deadband_mps=.02, reflex=reflex)
