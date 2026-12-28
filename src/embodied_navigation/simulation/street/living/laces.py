"""把原双手下蹲的接触段约束到本人鞋面。每种身材在载入时解算一次，不拉伸骨骼。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import blend, unit


def swing(a, b):
    """将两条同侧肢段沿最短弧对齐，保留动捕扭转。"""
    a, b = unit(a), unit(b)
    return Rotation.from_quat(np.column_stack((np.cross(a, b), 1. + np.sum(a * b, axis=1))))


def elbow_point(shoulder, elbow, finger, goal, pole, *, reserve=.002):
    """两段定长关节链相交圆，肘弯朝向指定侧，指端超出臂展时停在可达球内。"""
    axis = unit(goal - shoulder)
    a = np.linalg.norm(elbow - shoulder, axis=1)
    b = np.linalg.norm(finger - elbow, axis=1)
    d = np.clip(np.linalg.norm(goal - shoulder, axis=1), np.abs(a-b)+.004, a+b-reserve)
    h = (a*a - b*b + d*d) / (2*d)
    radius = np.sqrt(np.maximum(0., a*a - h*h))
    transverse = unit(pole - axis * np.sum(pole * axis, axis=1, keepdims=True))
    return shoulder + axis*h[:, None] + transverse*radius[:, None], shoulder + axis*d[:, None]


def reach_arm(rig, world, q, side, tip, aim, pole):
    """绕肩肘转动整条手臂，保留原始扭转与骨长，返回前臂的世界旋转。"""
    upper, lower = (rig.names.index(side + "_" + tag) for tag in ("Upperarm", "Forearm"))
    shoulder, elbow, finger = (world[:, j, :3, 3] for j in (upper, lower, tip))
    mid, end = elbow_point(shoulder, elbow, finger, aim, pole)
    joint = Rotation.from_matrix(world[:, rig.parents[upper], :3, :3])
    a = swing(elbow - shoulder, mid - shoulder) * Rotation.from_matrix(world[:, upper, :3, :3])
    b = swing(finger - elbow, end - mid) * Rotation.from_matrix(world[:, lower, :3, :3])
    q[:, upper], q[:, lower] = (joint.inv() * a).as_quat(), (a.inv() * b).as_quat()
    return b


def lace_clip(rig, pos, quat):
    """下蹲、收手到左脚、交叉和拉紧、起身。按原始动捕速度进出，按停留时间拉伸手部操作。"""
    frames = np.r_[np.arange(27), np.linspace(26., 35., 91)[1:-1], np.arange(35, len(pos))]
    lo, hi = frames.astype(int), np.ceil(frames).astype(int)
    w = (frames - lo)[:, None, None]
    t = pos[lo] * (1. - w) + pos[hi] * w
    q = blend(quat[lo], quat[hi], w)
    hold = np.clip((np.arange(len(t)) - 26.) / 90., 0., 1.)
    reach = np.interp(frames, (12, 28, 34, 51), (0., 1., 1., 0.))
    reach *= reach * (3. - 2. * reach)
    # 腰部前倾并低头，鞋带位置跟随本人的足部，避免把某个身高的手高套给所有人。
    waist = rig.names.index("Waist")
    world = rig.world(t, q)
    # 以髋踝连线为轴让双膝向外，给前臂让出空间。踝关节施加逆旋转，保留原踝姿和鞋底支撑。
    for side, sign in (("L", -1.), ("R", 1.)):
        hip, ankle = (rig.names.index(side + "_" + tag) for tag in ("Thigh", "Foot"))
        axis = unit(world[:, ankle, :3, 3] - world[:, hip, :3, 3])
        pivot = Rotation.from_rotvec(axis * (.50 * sign * reach[:, None]))
        for j, rotation in ((hip, pivot), (ankle, pivot.inv())):
            parent = Rotation.from_matrix(world[:, rig.parents[j], :3, :3])
            q[:, j] = (parent.inv() * rotation * parent * Rotation.from_quat(q[:, j])).as_quat()
    parent = Rotation.from_matrix(world[:, rig.parents[waist], :3, :3])
    q[:, waist] = (parent.inv() * Rotation.from_euler("y", reach[:, None]*.36) * parent *
                   Rotation.from_quat(q[:, waist])).as_quat()
    q[:, rig.neck] = (Rotation.from_quat(q[:, rig.neck]) * Rotation.from_euler("x", reach[:, None]*.32)).as_quat()
    world = rig.world(t, q)
    toe = world[:, rig.names.index("L_ToeBase"), :3, 3]
    margin = np.interp(hold, (0., .28, .38, .50, .59, .70, .82, 1.),
                      (.058, .024, -.012, .048, .025, .022, .085, .062))
    for side, sign in (("L", 1.), ("R", -1.)):
        upper, lower, tip = (rig.names.index(side + "_" + tag) for tag in ("Upperarm", "Forearm", "Index3"))
        shoulder, elbow, finger = (world[:, j, :3, 3] for j in (upper, lower, tip))
        lift = np.interp(hold, (0., .3, .39, .57, .68, .82, 1.), (.03, .0, .036, .0, .022, .041, .021))
        goal = toe + np.column_stack((-.024 + sign * .013 * (1. - hold), sign * margin, .061 + lift))
        aim = finger + (goal - finger) * reach[:, None]
        direction = [.05, -.29, .01] if side == "L" else [.23, .09, .03]
        pole = elbow - shoulder + reach[:, None] * direction
        reach_arm(rig, world, q, side, tip, aim, pole)
        # 臂展临界处会放大毫米级动捕扰动。相邻样本按短弧平滑进出，保留触鞋时刻。
        for _ in range(4):
            arm = q[:, [upper, lower]]
            q[1:-1, [upper, lower]] = blend(arm[1:-1], blend(arm[:-2], arm[2:], .5), .5)
    return t.astype(np.float32), q.astype(np.float32)
