"""离线人审镜头编排。只读取已封存的姿态，运镜不回写仿真或导航。"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.perception import intersects
from .spring_arm_camera import SpringArmCameraConfig, SpringArmCameraController


IMAGE_SIZE = (1248, 702)
FOCAL_MM = 23.
# 低于三秒的短镜头会让人难以分辨动作。长事件优先，普通动作仅取附近的代表片段。
WINDOW = {
    "person_fall": (10, 1.6, 24.), "third_party_pickup": (9, 3.6, 6.), "box_drop": (9, 2.3, 6.),
    "left_bag": (6, 1.8, 3.5), "own_pickup": (6, 2., 3.), "own_place": (6, 2., 3.),
    "blind_cut_in": (5, .9, 5.), "social_startle_penalty": (5, .9, 2.2),
    "block": (5, .9, 3.6), "shoe": (4, 1., 5.5), "pick_self": (4, .9, 2.8),
}


def highlights(times, robot, events):
    """镜头可提前切入；事件文字只在物理生效时出现。覆盖短时交叠时优先保留事故前后文。"""
    windows = []
    seen = set()
    for i, ev in enumerate(events):
        name = ev["kind"]
        if name not in WINDOW:
            continue
        priority, before, duration = WINDOW[name]
        onset = ev["physical_onset_s"]
        nearest = min(len(times) - 1, np.searchsorted(times, onset))
        distance = math.dist(robot[nearest, :2], ev["xyz_m"][:2])
        if priority <= 6 and distance > 8.:
            continue
        if name == "person_fall" and ev.get("end_s"):
            duration = min(31., max(9., ev["end_s"] - onset + 2.))
        windows.append((-priority, onset, i, onset - before, onset + duration))
    result = np.full(len(times), -1, dtype=int)
    for priority, onset, i, start, end in sorted(windows):
        name = events[i]["kind"]
        if priority > -6 and name in seen:
            continue
        selection = (times >= start) & (times < end)
        if not selection.any():
            continue
        near = (times >= start - 1.) & (times < end + 1.)
        if (result[near] >= 0).any():
            continue
        result[selection] = i
        seen.add(name)
    return result


def _tracking(times, robot, indoor):
    """沿原生机器狗基座使用现有弹簧臂滤波；实际障碍包围盒留到选侧时统一比较。"""
    config = SpringArmCameraConfig(
        desired_arm_length_m=3.45 if indoor else 4., look_ahead_m=1.28, look_height_m=.56,
        pitch_deg=22. if indoor else 26., anchor_height_m=.56,
    )
    arm = SpringArmCameraController(config)
    yaw = Rotation.from_quat(robot[:, 3:]).as_euler("ZYX")[:, 0]
    poses = [arm.update(base[:3], angle, stamp)["spring_follow"]
             for base, angle, stamp in zip(robot, yaw, times)]
    eye = np.asarray([p.position_xyz for p in poses])
    direction = Rotation.from_quat([p.quaternion_xyzw for p in poses]).apply([1., 0., 0.])
    xy_length = np.linalg.norm(direction[:, :2], axis=1)
    aim = eye + direction * ((config.look_ahead_m + config.desired_arm_length_m
                             * math.cos(math.radians(config.pitch_deg))) / xy_length)[:, None]
    return eye, aim


def _focus(event, robot, actor, heads, props, director, indoor):
    """事故镜头同时包含参与人和邻近的机器狗。过远则由角落地图保留双方空间关系。"""
    name, index = event["kind"], event["index"]
    center = np.array(actor[:, index], dtype=float)
    center[:, 2] = np.maximum(center[:, 2] + .44, (center[:, 2] + heads[:, index, 2]) / 2 + .08)
    if name in {"third_party_pickup", "own_pickup", "own_place", "left_bag", "box_drop"}:
        owner = event.get("subject") if name == "third_party_pickup" else index
        for j, item in enumerate(director["props"]):
            if item["owner"] == owner and item["kind"] != "phone":
                center += .42 * (props[:, j, :3] - center)
                break
    relative = robot[:, :3] - center
    distance = np.linalg.norm(relative[:, :2], axis=1)
    weight = np.clip((5.4 - distance) / 2.1, 0., 1.)
    offset = .38 * weight[:, None] * relative
    offset[:, 2] *= .4
    aim = gaussian_filter1d(center + offset, 3., axis=0, mode="nearest")
    # 方向以到达最近时的一帧为基准。中心随人移动，避免镜头反复绕转。
    delta = relative[int(np.argmin(distance)), :2]
    direction = math.atan2(delta[1], delta[0]) + .84
    distance = 2.65 + .95*weight if indoor else 2.9 + 1.22*weight
    eye = aim + distance[:, None] * np.array([math.cos(direction), math.sin(direction), 0.])
    eye[:, 2] = np.minimum(aim[:, 2] + 1.75, 2.52) if indoor else aim[:, 2] + 1.94
    return eye, aim, center


def _select(eye, aim, subject, boxes, indoor, bodies):
    """多方位轨道比较目标视线、墙面间隙与镜头切换代价，优先保持机位稳定。"""
    angles = np.deg2rad([0, 31, -31, 67, -67, 113, -113, 161, -161])
    offset = eye - aim
    delta = np.einsum("aij,tj->tai", Rotation.from_euler("z", angles).as_matrix(), offset)
    options = aim[:, None, :] + delta
    if indoor:
        options[:, :, 2] = np.minimum(options[:, :, 2], 2.52)
    else:
        options = np.concatenate([options, options + [0., 0., 1.48]], axis=1)
    cost = np.broadcast_to(np.tile(np.abs(angles), 1 if indoor else 2), options.shape[:2]).copy()
    cost[:, len(angles):] += .48
    boxes = np.asarray(boxes).reshape(-1, 2, 3)
    for start in range(0, len(eye), 96):
        sl = slice(start, start + 96)
        # 主体端点只截到前九成，避免正在接触的长椅、箱包错误地否决全部机位。
        start_xyz = options[sl, :, None]
        end_xyz = .91 * subject[sl, None, None, :] + .09 * start_xyz
        occluded = intersects(start_xyz, end_xyz, boxes[:, 0] - .09, boxes[:, 1] + .09)
        cost[sl] += 25. * occluded.any(axis=-1)
        crowd = bodies[sl, None, :, :, :3]
        hidden = intersects(start_xyz, end_xyz, crowd.min(axis=-2) - .09, crowd.max(axis=-2) + .09)
        cost[sl] += 6. * hidden.any(axis=-1)
    # 转向带来的瞬时遮挡和整段镜头被墙挡住的代价不同。最短路选择稳定的分段机位。
    n = cost.shape[1]
    switch = 43. * (1. - np.eye(n))
    via = np.zeros_like(cost, dtype=int)
    for t in range(1, len(cost)):
        candidates = cost[t-1, :, None] + switch
        cost[t] += candidates.min(axis=0)
        via[t] = candidates.argmin(axis=0)
    ids = np.empty(len(cost), dtype=int)
    ids[-1] = np.argmin(cost[-1])
    for t in range(len(cost) - 2, -1, -1):
        ids[t] = via[t+1, ids[t+1]]
    return options[np.arange(len(cost)), ids], ids


def cameras(frames, director, facts, events, indoor):
    times, robot = frames["times"], frames["robot"]
    camera, focus = _tracking(times, robot, indoor)
    subjects = robot[:, :3].copy()
    shots = highlights(times, robot, events)
    sid = np.empty(len(shots), dtype=int)
    heads = frames["bodies"][:, :, director["parts"].index("Head"), :3]
    cuts = np.r_[0, np.flatnonzero(np.diff(shots)) + 1, len(shots)]
    for i, j in zip(cuts[:-1], cuts[1:]):
        sl = slice(i, j)
        if shots[i] >= 0:
            camera[sl], focus[sl], subjects[sl] = _focus(
                events[shots[i]], robot[sl], frames["root"][sl], heads[sl],
                frames["props"][sl], director, indoor)
        others = np.ones(frames["bodies"].shape[1], bool)
        if shots[i] >= 0:
            others[events[shots[i]]["index"]] = False
        camera[sl], sid[sl] = _select(camera[sl], focus[sl], subjects[sl], facts["sight"], indoor,
                                     frames["bodies"][sl][:, others])
    return camera, focus, shots, sid
