"""离线复算骨骼、碰撞体与鞋底投影。使用封存局部姿态，完全独立于本轮行为重演。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import Rig


def quantiles(sample):
    x = np.asarray(sample)
    if not x.size:
        return dict(n=0, median=None, p95=None, maximum=None)
    return dict(n=x.size, median=float(np.median(x)), p95=float(np.percentile(x, 95)), maximum=float(x.max()))


def support_pair(vertices, transforms, floor):
    """在连续两帧找同一只鞋上离两帧地面最近的同一顶点，不能用速度最慢的顶点冒充支撑。"""
    v = transforms[:, None, :3] + vertices @ Rotation.from_quat(transforms[:, 3:]).as_matrix().swapaxes(-1, -2)
    h = np.abs(v[:, :, 2] - floor[:, None])
    index = np.argmin(np.maximum(h[:-1], h[1:]), axis=1)
    i = np.arange(len(index))
    shift = np.linalg.norm(v[i+1, index, :2] - v[i, index, :2], axis=1)
    return shift, np.maximum(h[i, index], h[i+1, index])


def gait(frames, director, geometry):
    """全体移动和连续直行分列，未满足近地条件的悬空步单列。"""
    root = frames["root"]
    dt = np.diff(frames["times"])
    v = np.diff(root[:, :, :2], axis=0) / dt[:, None, None]
    speed = np.linalg.norm(v, axis=2)
    move = (speed >= .25) & (speed <= 2.5)
    labels = frames["labels"]
    move &= (labels[1:] == labels[:-1]) & ~np.isin(labels[1:], ("seated", "fallen", "pickup", "place"))
    regular = np.zeros_like(move)
    if len(speed) >= 5:
        # 五个连续曝光间隔内速度向量相差不超过 0.15 米每秒，排除转弯、起步和切换。
        spread = np.linalg.norm(np.stack([v[k:k+len(v)-4] for k in range(5)]) - v[2:-2], axis=-1)
        regular[2:-2] = np.max(spread, axis=0) < .15
    speeds, near = [], []
    for i, actor in enumerate(director["actors"]):
        shoes = []
        for part in ("L_Foot", "R_Foot"):
            limb = frames["bodies"][:, i, director["parts"].index(part)]
            shoes.append(support_pair(geometry[actor["model"]][part], limb, root[:, i, 2]))
        (left, a), (right, b) = shoes
        speeds.append(np.where(a <= b, left, right) / dt)
        near.append(np.minimum(a, b) <= .025)
    speed, valid = np.array(speeds).T, np.array(near).T
    return dict(moving=int(move.sum()), unsupported_pairs=int((move & ~valid).sum()),
                near_ground_speed_mps=quantiles(speed[move & valid]),
                steady_speed_mps=quantiles(speed[move & valid & regular]),
                note="每对连续曝光取两足中同一凸包顶点距地最大值较小者，限两帧均在二点五厘米内。"
                     "鞋底投影速度含足尖滚动与路缘影响，不等于接触传感器测得的滑移。")


def verify_motion(bank, frames, director, geometry):
    """独立对照每幅曝光的全部十六段物理位姿，按人物分批，避免展开整场变换矩阵。"""
    model = director["actors"][0]["model"]
    with np.load(bank / "private" / (model + ".npz"), allow_pickle=False) as table:
        rig = Rig(table)
    t, q = frames["joints_t"], frames["joints_q"]
    if (rig.parts != director["parts"] or t.shape != (*frames["labels"].shape, len(rig.names), 3)
            or q.shape != (*t.shape[:-1], 4) or not np.isfinite(t).all() or not np.isfinite(q).all()):
        raise ValueError("封存关节顺序、长度或数值不符")
    translation, rotation, laces = [], [], []
    tip = [rig.names.index(side + "_Index3") for side in "LR"]
    toe = rig.names.index("L_ToeBase")
    for i in range(t.shape[1]):
        w = rig.world(t[:, i], q[:, i])
        measured = frames["bodies"][:, i]
        fk = w[:, rig.part_ids]
        translation.append(np.linalg.norm(fk[:, :, :3, 3] - measured[:, :, :3], axis=-1))
        a = Rotation.from_matrix(fk[:, :, :3, :3].reshape(-1, 3, 3))
        b = Rotation.from_quat(measured[:, :, 3:].reshape(-1, 4))
        rotation.append(np.rad2deg((a.inv()*b).magnitude()))
        fingers = w[:, :, :3, 3][:, tip]
        distance = np.linalg.norm(fingers - w[:, toe, :3, 3][:, None], axis=-1)
        mask = frames["labels"][:, i] == "shoe"
        for start, end in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            both = np.max(distance[start:end], axis=1)
            laces.append(dict(actor=i, begin_s=float(frames["times"][start]), intervals=int(end-start),
                              min_both_index_to_toe_m=float(both.min()), within_12cm=int((both <= .12).sum())))
    return dict(actor_frames=int(np.prod(t.shape[:2])), joints=len(rig.names), bodies=len(rig.parts),
                translation_m=quantiles(translation), angle_deg=quantiles(rotation), shoe_segments=laces,
                gait=gait(frames, director, geometry))
