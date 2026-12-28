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


def _prop_index(event, director):
    """先取本次事件的实体索引。旧归档按原主人和种类精确匹配，取包人可能不是原主人。"""
    name = event["kind"]
    kind = {"box_drop": "box", "pick_self": "bottle", "third_party_pickup": "bag",
            "own_pickup": "bag", "own_place": "bag", "left_bag": "bag"}.get(name)
    if kind is None:
        return None
    owner = event.get("subject") if name == "third_party_pickup" else event["index"]
    return next((i for i, item in enumerate(director["props"])
                 if item["owner"] == owner and item["kind"] == kind
                 and event.get("prop_index") in (None, i)), None)


def _self_shadow(eye, prop, body, parts, size):
    """沿视线测持有人各骨段对道具的遮挡。采样近端和中点，手掌接触不等于道具全被挡住。"""
    anchors = {name: body[:, i, :3] for i, name in enumerate(parts)}
    segments = [("Hip", "Waist", .15), ("Waist", "Spine02", .15),
                ("Spine02", "Head", .15)]
    for side in ("L_", "R_"):
        segments.extend((side + a, side + b, r) for a, b, r in (
            ("Upperarm", "Forearm", .075), ("Forearm", "Hand", .06),
            ("Thigh", "Calf", .09), ("Calf", "Foot", .07)))
    points, radii = [anchors["Head"] + [0., 0., .075]], [.12]
    for a, b, r in segments:
        if a in anchors and b in anchors:
            points.extend((anchors[a], .5 * (anchors[a] + anchors[b])))
            radii.extend((r, r))
    delta = np.stack(points, axis=1)[:, None] - eye[:, :, None]
    targets = prop[:, None, :3]
    if size is not None:
        # 沿道具三条局部轴采样，单独一条中心线无法区分手掌和整个躯干。
        axes = Rotation.from_quat(prop[:, 3:]).as_matrix().transpose(0, 2, 1)
        edges = axes * (.40 * np.asarray(size)[:, None])
        targets = np.concatenate([targets, targets + edges, targets - edges], axis=1)
    ray = targets[:, None] - eye[:, :, None]
    length = np.linalg.norm(ray, axis=-1, keepdims=True)
    depth = np.einsum("takj,tapj->tapk", delta, ray) / np.maximum(length, 1e-6)
    miss = np.einsum("takj,takj->tak", delta, delta)[:, :, None] - depth**2
    blocked = (depth > 0.) & (depth < length)
    shadow = blocked * np.clip(1.4 - miss / np.square(radii), 0., 1.)
    return shadow.max(axis=-1).mean(axis=-1)


def _prop_cost(eye, aim, boxes, crowd, detail, sl):
    """构图兼顾道具、实际持有者和附近的狗。人群与静态遮挡沿各自视线重新检查。"""
    pose, body, parts, dog, size = detail
    pose, body, dog = pose[sl], body[sl], dog[sl]
    prop = pose[:, :3]
    head = body[:, parts.index("Head"), :3] + [0., 0., .08]
    hip = body[:, parts.index("Hip"), :3] if "Hip" in parts else head
    targets = np.stack([prop, head, hip, dog[:, :3]], axis=1)
    delta = targets[:, None] - eye[:, :, None]
    forward = aim[:, None] - eye
    forward /= np.linalg.norm(forward, axis=-1, keepdims=True)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right, axis=-1, keepdims=True)
    up = np.cross(right, forward)
    basis = np.stack([right, up, forward], axis=-2)
    x, y, z = np.einsum("taij,takj->itak", basis, delta)
    # 旁观镜头为 36 毫米片幅，四边留白容纳头顶和物体轮廓。
    margin = .9 * 18. / FOCAL_MM * z
    outside = (np.abs(x) > margin) | (np.abs(y) > margin * IMAGE_SIZE[1] / IMAGE_SIZE[0])
    start = eye[:, :, None, None, :]
    end = targets[:, None, :, None, :]
    blocked = intersects(start, end, boxes[:, 0], boxes[:, 1]).any(axis=-1)
    others = crowd[:, None, None, :, :, :3]
    blocked |= intersects(start, end, others.min(axis=-2) - .09, others.max(axis=-2) + .09).any(axis=-1)
    base = dog[:, None, None, :3]
    half = np.array([.29, .21, .14])
    blocked[:, :, :3] |= intersects(eye[:, :, None], targets[:, None, :3], base - half, base + half)
    hidden = outside | blocked
    near = np.linalg.norm(dog[:, :2] - hip[:, :2], axis=1) < 5.4
    penalty = hidden[:, :, :3] @ np.array([13., 6., 4.])
    penalty += 2. * near[:, None] * hidden[:, :, 3]
    return penalty + 8. * _self_shadow(eye, pose, body, parts, size)


def _focus(event, robot, actor, heads, props, prop_index, indoor):
    """事故镜头同时包含参与人和邻近的机器狗。过远则由角落地图保留双方空间关系。"""
    index = event["index"]
    center = np.array(actor[:, index], dtype=float)
    center[:, 2] = np.maximum(center[:, 2] + .44, (center[:, 2] + heads[:, index, 2]) / 2 + .08)
    if prop_index is not None:
        center += .42 * (props[:, prop_index, :3] - center)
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
    if prop_index is not None and not indoor:
        # 留出约一个身宽的后移余量，让画面边缘的狗和近处路人也能入镜。
        distance += .35
    eye = aim + distance[:, None] * np.array([math.cos(direction), math.sin(direction), 0.])
    eye[:, 2] = np.minimum(aim[:, 2] + 1.75, 2.52) if indoor else aim[:, 2] + 1.94
    return eye, aim, center


def _select(eye, aim, subject, boxes, indoor, bodies, detail=None):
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
    if detail is not None:
        # 道具侧逆着默认跟拍方向时，仍优先看清动作。
        cost *= .1
    boxes = np.asarray(boxes).reshape(-1, 2, 3)
    # 道具段同时查四个目标，限制射线与上百名路人的广播矩阵大小。
    chunk = 24 if detail is not None else 96
    for start in range(0, len(eye), chunk):
        sl = slice(start, start + chunk)
        # 主体端点只截到前九成，避免正在接触的长椅、箱包错误地否决全部机位。
        start_xyz = options[sl, :, None]
        end_xyz = .91 * subject[sl, None, None, :] + .09 * start_xyz
        occluded = intersects(start_xyz, end_xyz, boxes[:, 0] - .09, boxes[:, 1] + .09)
        cost[sl] += 25. * occluded.any(axis=-1)
        crowd = bodies[sl, None, :, :, :3]
        hidden = intersects(start_xyz, end_xyz, crowd.min(axis=-2) - .09, crowd.max(axis=-2) + .09)
        cost[sl] += 6. * hidden.any(axis=-1)
        if detail is not None:
            cost[sl] += _prop_cost(options[sl], aim[sl], boxes, bodies[sl], detail, sl)
    # 转向带来的瞬时遮挡和整段镜头被墙挡住的代价不同。最短路选择稳定的分段机位。
    n = cost.shape[1]
    # 道具被自身短暂遮挡时容忍一次挥臂，持续约一秒全挡才抵得过一次切角。
    switch = (80. if detail is not None else 43.) * (1. - np.eye(n))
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
        detail = None
        others = np.ones(frames["bodies"].shape[1], bool)
        if shots[i] >= 0:
            event = events[shots[i]]
            index = event["index"]
            others[index] = False
            prop = _prop_index(event, director)
            camera[sl], focus[sl], subjects[sl] = _focus(
                event, robot[sl], frames["root"][sl], heads[sl], frames["props"][sl], prop, indoor)
            if prop is not None:
                detail = (frames["props"][sl, prop], frames["bodies"][sl, index], director["parts"],
                          robot[sl], director["props"][prop].get("size_xyz_m"))
        camera[sl], sid[sl] = _select(camera[sl], focus[sl], subjects[sl], facts["sight"], indoor,
                                     frames["bodies"][sl][:, others], detail)
    return camera, focus, shots, sid
