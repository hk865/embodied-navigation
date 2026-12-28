"""用本人相邻两拍的鞋底支撑区，约束长椅旁取放物品和坐立转身时的脚步。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .close_steps import fit_chains
from .kinematics import blend, unit


@dataclass
class Support:
    """本人的支撑区、末帧腿姿及起身接续时间，供下一拍求解或抢占。"""

    state: tuple
    links: np.ndarray
    pose: np.ndarray
    tail: float


def _offset(state, sole, floor, hip, knee, ankle, drive, active, step, crowd):
    """抵消部分近地滑移。摆动足和已结束的微步逐渐解除约束。"""
    height = sole[..., 2] - floor
    low = height.min(axis=1)
    a = np.linalg.norm(knee - hip, axis=1)
    b = np.linalg.norm(ankle - knee, axis=1)
    straight = ankle - hip

    def flex(distance_squared):
        return np.arccos(np.clip((distance_squared - a*a - b*b) / (2*a*b), -1., 1.))

    angle = flex(np.sum(straight**2, axis=1))
    if state is None:
        state = sole, np.zeros((2, 3)), angle
        if step > 0.:
            # 原地转身时弯曲脚趾可能早已低于地面，切入当拍不能一次抬起整只脚。
            return state
    elif active and drive.action == "chair" and np.array_equal(state[0], sole) and not crowd.any():
        # 受阻暂停时，支撑脚不在场景根已经停住后继续向后滑。
        return state
    prior, old, bend = state
    if not active:
        # 离开座椅后只释放上次偏移，不让普通步态每一次伸膝都生成新的修正。
        reach = np.maximum(1.e-9, np.linalg.norm(old, axis=1))
        fade = np.minimum(1., step * np.maximum(1. / .15, .32 / reach))
        return sole, old * (1. - fade)[:, None], angle
    # 只比较相同支撑顶点。鞋跟与前掌滚动时，取最低九毫米内的邻域，避免顶点硬切换。
    upper = np.maximum(sole[..., 2], prior[..., 2])
    weight = np.maximum(0., .009 + upper.min(axis=1, keepdims=True) - upper)
    travel = (weight[..., None] * (sole - prior)).sum(axis=1) / weight.sum(axis=1, keepdims=True)
    contact = np.clip((.040 - low) / .028, 0., 1.) * np.clip((.19 - ankle[:, 2] + floor) / .08, 0., 1.)
    if drive.action == "chair":
        contact *= np.clip((.78 - drive.elapsed) / .23, 0., 1.)
    # 避让优先，邻人迫近时不能继续将支撑脚留在对方的落脚点附近。
    contact *= np.clip(1. - np.linalg.norm(crowd, axis=1) / .04, 0., 1.)
    shift = old[:, :2] - contact[:, None] * travel[:, :2]
    # 拿包后先小步转向，给下一次后退留出空间。入座时允许重心移到支撑脚之后。
    hold, reach = (.78, .18) if drive.action == "chair" else (.42, .14)
    shift *= np.exp(-step * (contact / hold + (1. - contact) / .16))[:, None]
    shift *= np.minimum(1., reach / np.maximum(1.e-9, np.linalg.norm(shift, axis=1)))[:, None]
    diff = shift - old[:, :2]
    # 两脚同时着地的倒步可更快建立支撑，单脚转身和离开时缓慢释放。
    speed = 1.
    if drive.action == "chair":
        speed += 1.2 * np.clip((.012 - np.abs(low).max()) / .008, 0., 1.)
    rate = np.minimum(1., speed * step / np.maximum(1.e-9, np.linalg.norm(diff, axis=1)))
    shift = old[:, :2] + diff * rate[:, None]
    # 沿骨盆侧轴只允许用掉鞋面之间已有的间隙，保留转身时小腿与鞋边余量。
    left = unit(hip[0, :2] - hip[1, :2])
    gap = (sole[0, :, :2] @ left).min() - (sole[1, :, :2] @ left).max()
    sides = np.stack((left, -left))
    inward = -np.sum(shift * sides, axis=1)
    extra = max(0., inward.sum() - max(0., gap - .035))
    pressure = np.maximum(0., inward)
    shift += extra * sides * pressure[:, None] / max(1.e-8, pressure.sum())
    # 不移动骨盆和拿包的双手。趾尖滚动的刚性鞋体可能先于弯曲的蒙皮碰地。
    lift = np.maximum(0., .001 - low)
    if step > 0.:
        lift = np.clip(lift, old[:, 2] - .28 * step, old[:, 2] + .68 * step)
    target = straight + np.column_stack((shift, lift))
    # 近伸直的膝关节对脚底微小平移非常敏感，先按上一拍屈角限制允许的伸展量。
    limit = np.clip(bend - 6. * step, .60 * angle, angle)
    radius = np.sqrt(np.maximum(0., a*a + b*b + 2*a*b*np.cos(limit) - target[:, 2]**2))
    distance = np.linalg.norm(target[:, :2], axis=1)
    target[:, :2] *= np.minimum(1., radius / np.maximum(distance, 1.e-9))[:, None]
    if step > 0.:
        # 切换时同样限制屈膝增量。只缩减额外抬脚量，不能为了降速把脚压进地面。
        limit = np.maximum(angle, bend + 6. * step)
        reach = np.sqrt(np.maximum(0., a*a + b*b + 2*a*b*np.cos(limit) - np.sum(target[:, :2]**2, axis=1)))
        target[:, 2] = np.maximum(straight[:, 2], np.minimum(-reach, target[:, 2]))
    return sole, target - straight, flex(np.sum(target**2, axis=1))


def plant(states, rig, t, q, world, drives, soles, step, crowd):
    """在已有避碰姿态上求解双腿，物理碰撞体、蒙皮和传感器使用同一个结果。"""
    links = np.array([[rig.names.index(side + key) for key in ("Thigh", "Calf", "Foot")]
                      for side in ("L_", "R_")])
    rows, offsets, pending = [], [], []
    for i, drive in enumerate(drives):
        active = drive.bench_step and (drive.action == "move" or drive.elapsed < 1.1
                                       or drive.duration - drive.elapsed < .5)
        # 起身后的第一步仍处在原坐姿到步态的混合期，换方向也要连续落地。
        old = states.get(i)
        tail = old.tail if old else 0.
        tail = .45 if drive.action == "chair" and active else max(0., tail - step)
        active |= drive.action == "move" and tail > 0.
        if not active and i not in states:
            continue
        hip, knee, foot = world[i, links.T]
        sole = soles[i] @ foot[:, :3, :3].swapaxes(1, 2) + foot[:, None, :3, 3]
        previous = old.state if old else None
        state = _offset(previous, sole, drive.position[2], hip[:, :3, 3], knee[:, :3, 3], foot[:, :3, 3],
                        drive, active, step, crowd[i, 1::2])
        if not active and np.abs(state[1]).max() < .0001:
            states.pop(i, None)
            continue
        pending.append((state, tail))
        rows.append(i)
        offsets.extend(state[1])
    if not rows:
        return
    offsets = np.array(offsets)
    who = np.repeat(rows, 2)
    yaw = np.array([drives[i].yaw for i in who])
    forward = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(len(who))))
    fit_chains(rig, world, q, who, np.tile(links, (len(rows), 1)), offsets, forward)
    chain = links
    if "L_ToeBase" in rig.names:
        # 刚性鞋体把翘起的前掌也当成触地点。抬脚补偿较大时，适度展开趾根，防止整只鞋悬空。
        toes, neutral = ([rig.names.index(side + part) for side in ("L_", "R_")]
                         for part in ("ToeBase", "ToeBaseShareBone"))
        chain = np.column_stack((links, toes))
        lift = offsets.reshape(-1, 2, 3)[:, :, 2]
        w = np.clip((lift - .008) / .03, 0., .8)
        actors = np.asarray(rows)[:, None]
        q[actors, toes] = blend(q[actors, toes], q[actors, neutral], w[..., None])
    half_angle = 4.5 * step  # 每秒九弧度，四元数使用半角。
    for i, (state, tail) in zip(rows, pending):
        legs = q[i, chain]
        if i in states and step > 0.:
            # 急转时膝盖的弯曲平面也会旋转。逐腿沿最短弧衔接，避免在物理短拍产生侧扭。
            prior = states[i].pose
            cosine = np.abs(np.sum(prior * legs, axis=2)).min(axis=1)
            if cosine.min() < np.cos(half_angle):
                angle = np.arccos(np.minimum(1., cosine))
                w = np.minimum(1., half_angle / np.maximum(1.e-8, angle))
                legs = blend(prior, legs, w[:, None, None]).astype(q.dtype)
                q[i, chain] = legs
        states[i] = Support(state, chain, legs, tail)
    world[rows] = rig.world(t[rows], q[rows])
