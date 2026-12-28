"""根据本人感知到的邻人方位，在原动捕上适当屈肘、收步。"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import unit
from .laces import elbow_point, swing


# 每人按左腕、左踝、右腕、右踝排列。同一时刻的关节链合并为一次批量逆解。
CHAINS = (("Upperarm", "Forearm", "Hand"), ("Thigh", "Calf", "Foot"))
ORDINARY = frozenset(("move", "idle", "point", "look", "watch"))


def observation(prior, observed, velocities):
    """只复制本人视觉或无墙近身感知到的邻人当前投影，不保留全场坐标或下一步计划。"""
    pairs = [(i, j) for i, seen in enumerate(observed) for j in seen.neighbors
             if math.dist(prior[i].position[:2], prior[j].position[:2]) < 1.32]
    if not pairs:
        return None
    own, other = np.asarray(pairs).T
    return own, np.array([prior[j].position[:2] for j in other]), np.array([velocities[j] for j in other])


def shoe_vertices(bank, group):
    """按实际模型的物理鞋底顶点判别支撑和摆动，复用同一动作库。"""
    pairs = [[bank.geometry[model][side + "_Foot"][0] for side in "LR"] for model in group]
    width = max(len(row) for feet in pairs for row in feet)
    return np.array([[np.pad(row, ((0, width - len(row)), (0, 0)), mode="edge")
                      for row in feet] for feet in pairs])


def _reach(drives, world, links, snapshot, age, desired, urgent):
    """只收回深入两人中线且确实向对面伸出的肢段。侧向错身和离开方向不收步。"""
    own, xy, velocity = snapshot
    roots = np.asarray([drives[i].position[:2] for i in own])
    delta = xy + velocity * age - roots
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    axes = delta / np.maximum(distance, 1.e-7)
    origin, end = (world[own[:, None], joint, :2, 3] for joint in (links[:, 0], links[:, 2]))
    arm = np.asarray([drives[i].action in ORDINARY for i in own])
    leg = arm | np.asarray([drives[i].action == "carry" for i in own])
    # 箱包的双手握持、反射侧闪、系带、摔倒等专用动作不重定向。
    # 单手持机时保持腕指相对姿态和机身朝向，和真人一样可以收肘。
    active = np.column_stack((arm, leg, arm, leg))
    reach = end - roots[:, None]
    extent = np.sum(reach * axes[:, None], axis=2)
    segment = np.sum((end - origin) * axes[:, None], axis=2)
    pull = np.minimum(.85 * segment, extent + [.15, .19, .15, .19] - .46 * distance)
    pull = np.where(active, np.clip(pull, 0., [.24, .21, .24, .21]), 0.)
    # 掌心抬起或举机时，收回靠近所见邻人上身的一侧。腕低垂时不启动额外动作。
    gesturing = np.asarray([drives[i].action in ("wave", "signal", "lean") for i in own])
    if gesturing.any():
        rows = np.flatnonzero(gesturing)
        shoulder, elbow, hand = links[::2].T
        p, k, w = (world[own[rows, None], joint, :3, 3] for joint in (shoulder, elbow, hand))
        raised = w[..., 2] - p[..., 2]
        height = np.clip((raised + .36) / .15, 0., 1.)
        # 手肘接近伸直时提前卸掉水平修正，避免垂下手臂时屈伸平面翻转。
        slack = np.linalg.norm(k - p, axis=2) + np.linalg.norm(w - k, axis=2) - np.linalg.norm(w - p, axis=2)
        height *= np.clip(slack / .006, 0., 1.)
        point = (xy[rows] + velocity[rows] * age)[:, None]
        clearance = np.minimum(np.linalg.norm(w[..., :2] - point, axis=2),
                               np.linalg.norm(k[..., :2] - point, axis=2))
        support = np.clip((.36 - clearance) * 2.5, 0., .18)
        pull[rows, ::2] = height * np.minimum(support, np.maximum(0., .8 * segment[rows, ::2]))
    pull *= np.clip((1.14 - distance) / .18, 0., 1.)
    toes = reach[:, 1::2]
    side = np.abs(toes[:, :, 0] * axes[:, 1:] - toes[:, :, 1] * axes[:, :1])
    along = extent[:, 1::2]
    pull[:, 1::2] *= (np.clip((.37 - side) / .16, 0., 1.) *
                      np.clip((along - .10) / .12, 0., 1.) * np.clip((1.05 - distance) / .14, 0., 1.))
    # 每条肢段只取最紧迫的观测。相同强度时按固定感知顺序择一，不让两个方向抵消。
    row, part = np.nonzero(pull > .0002)
    if not len(row):
        return
    weight = pull[row, part]
    order = np.argsort(-weight, kind="stable")
    _, ids = np.unique(own[row[order]] * 4 + part[order], return_index=True)
    choice = order[ids]
    desired[own[row[choice]], part[choice]] = -axes[row[choice]] * weight[choice, None]
    # 即将正迎踏脚时才允许提前收回支撑腿，普通错身仍等待摆动相。
    pinch = np.clip((along - .235) / .08, 0., 1.) * np.clip((.24 - side) / .10, 0., 1.)
    np.maximum.at(urgent, own, pinch * np.clip((.92 - distance) / .12, 0., 1.))


def _relax(drives, world, feet, soles, state, desired, urgent, step):
    """以真实推进时长限速，目标消失后只衰减已有修正，不外推失去视线的人。"""
    limit = np.full(state.shape[:2], 1.2)
    if desired[:, 1::2].any() or state[:, 1::2].any():
        sole = world[:, feet]
        floor = np.asarray([d.position[2] for d in drives])[:, None]
        height = (soles @ sole[:, :, 2, :3, None]).min(axis=2)[:, :, 0] + sole[:, :, 2, 3] - floor
        free = np.maximum(np.clip((height - .004) / .023, 0., 1.), urgent)
        limit[:, 1::2] = .16 + 1.10 * free
    diff = desired - state
    rate = np.minimum(step / .035, limit * step / np.maximum(1.e-9, np.linalg.norm(diff, axis=2)))
    state += diff * np.minimum(rate, 1.)[:, :, None]
    state[np.linalg.norm(state, axis=2) < .0001] = 0.


def fit_chains(rig, world, q, index, chains, offset, forward):
    """按平面或三维偏移求解四肢，保留末端世界朝向、骨长和膝部弯曲侧。"""
    upper, lower, end = chains.T
    p, k, f = (world[index, j, :3, 3] for j in (upper, lower, end))
    # 近乎伸直的腿如果一律收掉两毫米，会在起步第一帧突然屈膝。
    span = np.linalg.norm(k - p, axis=1) + np.linalg.norm(f - k, axis=1)
    old = np.linalg.norm(f - p, axis=1)
    slack = np.minimum(.002, .8 * np.maximum(span - old, 0.))
    # 肘关节穿越完全伸直姿态时，弯曲平面可能翻面。先逐步退回原始动捕，避免腕部跳动。
    arm = ~forward.any(axis=1)
    offset[arm] *= np.minimum(1., slack[arm, None] / .0003)
    target = f.copy()
    target[:, :offset.shape[1]] += offset
    reach = target[:, :2] - p[:, :2]
    limit = np.sqrt(np.maximum(0., (span - slack)**2 - (target[:, 2] - p[:, 2])**2))
    ratio = np.minimum(1., limit / np.maximum(1.e-7, np.linalg.norm(reach, axis=1)))
    target[:, :2] = p[:, :2] + reach * ratio[:, None]
    # 直肢没有可靠的屈伸平面。保留源姿态，避免把数值噪声当作膝肘弯曲方向。
    select = (slack > 1.e-8) & (np.linalg.norm(target - p, axis=1) > .01)
    if not select.any():
        return
    index = index[select]
    upper, lower, end = chains[select].T
    p, k, f, target = (value[select] for value in (p, k, f, target))
    pole = swing(f - p, target - p).apply(k - p)
    axis = unit(target - p)
    transverse = pole - np.sum(pole * axis, axis=1, keepdims=True) * axis
    axis = unit(transverse)
    toward = forward[select] - np.minimum(0., np.sum(axis * forward[select], axis=1, keepdims=True)) * axis
    extra = np.maximum(0., old[select] - np.linalg.norm(target - p, axis=1))
    pole = transverse + .58 * np.sqrt(extra)[:, None] * toward
    bend, tip = elbow_point(p, k, f, target, pole, reserve=slack[select])
    valid = np.linalg.norm(tip - target, axis=1) < .00001
    parent, arm, fore, wrist = (Rotation.from_matrix(world[index, j, :3, :3])
                                for j in (rig.parents[upper], upper, lower, end))
    a = swing(k - p, bend - p) * arm
    b = swing(f - k, tip - bend) * fore
    for j, local in zip((upper, lower, end), (parent.inv() * a, a.inv() * b, b.inv() * wrist)):
        q[index[valid], j[valid]] = local.as_quat()[valid]


def contract(rig, t, q, world, drives, snapshot, age, state, step, soles):
    """在头部朝向计算之后、刚体导出之前，统一修正骨骼和对应的碰撞体。"""
    if snapshot is None and not state.any():
        return
    links = np.asarray([[rig.names.index(side + name) for name in chain]
                        for side in ("L_", "R_") for chain in CHAINS])
    desired = np.zeros_like(state)
    urgent = np.zeros((len(drives), 2))
    if snapshot is not None:
        _reach(drives, world, links, snapshot, age, desired, urgent)
    _relax(drives, world, links[1::2, 2], soles, state, desired, urgent, step)
    rows, columns = np.nonzero(state.any(axis=2))
    if len(rows):
        angles = np.array([drives[i].yaw for i in rows])
        forward = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(rows))])
        forward[columns % 2 == 0] = 0.
        fit_chains(rig, world, q, rows, links[columns], state[rows, columns], forward)
        changed = np.unique(rows)
        world[changed] = rig.world(t[changed], q[changed])
