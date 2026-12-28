"""批量解算骨骼、蒙皮关节与刚体的同一份局部姿态，四元数统一为 xyzw。"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..body_collision import PARTS


def unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _sum4(v):
    """四元数固定四项，按原顺序相加并保留尾轴。"""
    return (v[..., 0] + v[..., 1] + v[..., 2] + v[..., 3])[..., None]


def blend(a, b, w):
    """按最短弧在同半球插值并归一化。即使两个源文件用了相反符号也不会翻面。"""
    sign = np.where(_sum4(a * b) < 0, -1.0, 1.0)
    q = a * (1 - w) + b * (sign * w)
    return q / np.sqrt(_sum4(q * q))


def spin(q, radians):
    """批量左乘世界竖直轴旋转。"""
    s, c = np.sin(radians / 2), np.cos(radians / 2)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([c*x - s*y, s*x + c*y, c*z + s*w, c*w - s*z], axis=-1)


def rotate_xy(xy, radians):
    s, c = np.sin(radians), np.cos(radians)
    x, y = np.moveaxis(xy, -1, 0)
    return np.stack([c*x - s*y, s*x + c*y], axis=-1)


def transform_array(matrices):
    """批量变换从列向量形式转为 PhysX 张量的位置与四元数。"""
    r = np.ascontiguousarray(matrices[..., :3, :3]).reshape(-1, 3, 3)
    quat = Rotation.from_matrix(r).as_quat().reshape(matrices.shape[:-2] + (4,))
    return np.concatenate([matrices[..., :3, 3], quat], axis=-1).astype(np.float32)


def heading(xy):
    return np.arctan2(xy[..., 1], xy[..., 0])


class Rig:
    """将相同层级的骨骼组合计算，父子顺序由缓存内实际拓扑决定。"""

    def __init__(self, archive):
        self.joints = archive["joints"]
        self.names = [p.split("/")[-1] for p in self.joints]
        self.parents = archive["parents"].astype(int)
        self.parts = [n for n in self.names if n in PARTS]
        self.part_ids = [self.names.index(n) for n in self.parts]
        self.head = self.names.index("Head")
        self.hip = self.names.index("Hip")
        self.neck = self.names.index("NeckTwist01")
        self.hands = [self.names.index(prefix + "_Mid1") for prefix in ("L", "R")]
        self.arms = {prefix: [i for i, p in enumerate(self.joints) if f"/{prefix}_Clavicle" in p]
                     for prefix in ("L", "R")}
        levels = np.zeros(len(self.parents), dtype=int)
        for i, parent in enumerate(self.parents[1:], 1):
            levels[i] = levels[parent] + 1
        self.groups = [(idx, self.parents[idx]) for k in range(1, int(levels.max()) + 1)
                       for idx in [np.flatnonzero(levels == k)]]

    def world(self, t, q):
        flat = np.ascontiguousarray(q.reshape(-1, 4))
        out = np.zeros((*q.shape[:-1], 4, 4))
        out[..., :3, :3] = Rotation.from_quat(flat).as_matrix().reshape((*q.shape[:-1], 3, 3))
        out[..., :3, 3] = t
        out[..., 3, 3] = 1.
        for children, parents in self.groups:
            out[..., children, :, :] = out[..., parents, :, :] @ out[..., children, :, :]
        return out

    def parent_orientation(self, q, joint):
        """只累计目标关节上游的旋转，不重复解算全部一百零一块骨骼。"""
        chain = []
        i = joint
        while i >= 0:
            chain.append(i)
            i = self.parents[i]
        r = Rotation.from_quat(q[:, chain[-1]])
        for i in reversed(chain[1:-1]):
            r = r * Rotation.from_quat(q[:, i])
        return r

    def direct_gaze(self, t, q, heading_delta, down):
        """将绕世界竖轴的扫视和绕头部自身右轴的俯仰拆分到颈、头。"""
        r = self.parent_orientation(q, self.neck)
        gaze = np.zeros((len(t), 3))
        gaze[:, 2] = heading_delta
        tilt = np.zeros_like(gaze)
        # 参考骨架的局部 +Z 指向前方，+Y 指向头顶。
        tilt[:, 0] = down
        q[:, self.neck] = (r.inv() * Rotation.from_rotvec(gaze * 0.48) * r *
                           Rotation.from_quat(q[:, self.neck]) * Rotation.from_rotvec(tilt * 0.4)).as_quat()
        r = r * Rotation.from_quat(q[:, self.neck])
        i = self.parents[self.head]
        r = r * Rotation.from_quat(q[:, i])
        q[:, self.head] = (r.inv() * Rotation.from_rotvec(gaze * 0.52) * r *
                           Rotation.from_quat(q[:, self.head]) * Rotation.from_rotvec(tilt * 0.6)).as_quat()

    def validate(self, source):
        """对照独立 UsdSkel 解算结果，发现角色换绑、单位或四元数顺序错误就拒绝入库。"""
        if (not np.array_equal(self.joints, source["joints"]) or not np.array_equal(self.parents, source["parents"])
                or not np.allclose(source["scale"], 1) or not np.allclose(source["world"], np.eye(4))):
            raise ValueError("角色骨架顺序、米制变换或缩放不一致")
        errors = []
        for key in ("walk", "fall", "grip"):
            t = source["t_" + key][[0, 9, 18]]
            q = source["q_" + key][[0, 9, 18]]
            expected = source["check_" + key].swapaxes(-2, -1)
            errors.append(float(np.max(np.abs(self.world(t, q) - expected))))
        # 原生缓存为单精度，按米制局部变换给出微米级容差。
        if max(errors) > 1e-5:
            raise ValueError(f"骨骼变换没有复现 USD 解算 {errors}")
        return max(errors)
