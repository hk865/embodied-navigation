"""封存后按物理样本评估接触、净空、相遇时间和路线覆盖，不参与控制。"""

from __future__ import annotations

from collections import Counter
import math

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


def contacts(rows, start, end):
    """同物体断开四十个物理步以上才另起一段。非足端触地另列，不混入非地面碰撞。"""
    recent, episodes = {}, []
    ground = nonfoot = external = self_pairs = before = after = 0
    total = 0
    for j, row in enumerate(rows):
        total += 1
        s = row["sim_time_s"]
        if s < start - 1e-8:
            before += 1
        elif s > end + 1e-8:
            after += 1
        if not row["contacts"]:
            raise ValueError("接触账本出现空接触头")
        is_robot = [a.startswith("/World/Go2/") or p.startswith("/World/Go2/")
                    for a, p in zip(row["actors"], row["paths"])]
        if all(is_robot):
            self_pairs += 1
            continue
        if not any(is_robot):
            raise ValueError("接触不涉及本机 Go2")
        i = is_robot.index(False)
        scene, robot = row["paths"][i], row["paths"][1-i]
        if scene in SUPPORT:
            ground += 1
            if not (robot.endswith("/sphere") and row["actors"][1-i].endswith("_calf")):
                nonfoot += 1
            continue
        external += 1
        key = _entity(scene)
        if key not in recent or s - recent[key]["last_s"] > .200001:
            recent[key] = dict(entity=key, first_s=s, last_s=s, headers=0, max_impulse=0.,
                               evidence_ref=f"private/contacts.jsonl#line={j+1}")
            episodes.append(recent[key])
        event = recent[key]
        event["headers"] += 1
        event["last_s"] = max(s, event["last_s"])
        event["max_impulse"] = max(event["max_impulse"], row["max_impulse"])
    return dict(collision_count=len(episodes), collision_free=not episodes, episodes=episodes,
                headers=total, non_ground_headers=external, support_headers=ground,
                non_foot_support_headers=nonfoot, self_headers=self_pairs,
                before_sampling_headers=before, after_sampling_headers=after, merge_gap_s=.2)


def route_coverage(route, xy, tolerance=1.25):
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
    return dict(route_m=total, traversed_m=float(stride*crossed.sum()),
                coverage=float(crossed.mean()), tolerance_m=tolerance, bin_m=stride,
                outside_fraction=float((~near).mean()), return_gap_m=float(np.linalg.norm(xy[-1]-xy[0])),
                path_m=float(moved.sum()))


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


def reconcile_contacts(rows, summary, start, end):
    """把原生全时段接触与本次逐步账本按同一物理窗复核，不把启动期落地算成采样丢失。"""
    report = contacts(rows, start, end)
    before = [r for r in summary["pairs"] if r["last_physics_s"] < start - 1e-8]
    after = [r for r in summary["pairs"] if r["first_physics_s"] > end + 1e-8]
    pre = sum(r["header_count"] for r in before)
    tail = sum(r["header_count"] for r in after)
    delta = summary["robot_contact_headers"] - report["headers"]
    outside = contacts_without_floor(dict(pairs=before + after))
    external = contacts_without_floor(summary)
    expected = sum(r["headers"] for r in external.values()) - sum(r["headers"] for r in outside.values())
    # 成对汇总可能在启动边界两侧都有接触，遇到这种情况只报无法完全解释的差额。
    report.update(including_startup_headers=summary["robot_contact_headers"],
                  source_summary_evictions=summary["pair_evictions"],
                  source_minus_journal_headers=delta, pairs_wholly_before_headers=pre,
                  pairs_wholly_after_headers=tail, out_of_window_non_ground=outside,
                  full_span_non_ground=external, unexplained_difference=delta-pre-tail,
                  consistent=not summary["pair_evictions"] and delta == pre+tail and
                  expected == report["non_ground_headers"])
    return report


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
