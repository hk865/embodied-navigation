"""将连续面残差送入固定提交的退化保护器，并保留独立复核线束。"""

from collections import deque
from dataclasses import dataclass, replace
import importlib.util
import sys

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from map_localization import plane_rows
from surface_adjust import face_normals
from surface_mesh import FirstReturn, load
from visits import prior_files

GUARD_DIGEST = "040c27292a10688eea928565f8c1f0c2991a1e80852f5093fb027761fc953ab6"
ORDER = [3, 4, 5, 0, 1, 2]


def read_guard(checkout):
    """只加载已核对的退化保护文件，复用实验分支当前中端类型。"""
    package = "embodied_navigation.localization_mapping.midterm_map"
    path = checkout/"src"/package.replace(".", "/")/"degeneracy_guard.py"
    if sha256_file(path) != GUARD_DIGEST:
        raise ValueError("请指定实验报告所列退化保护提交的检出目录")
    name = package+".degeneracy_guard"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Matches:
    """首交匹配的残差、雅可比、方差、面片和束时。"""
    jac: np.ndarray
    delta: np.ndarray
    variance: np.ndarray
    tile: np.ndarray
    offset: np.ndarray
    plane_sigma: np.ndarray
    time: np.ndarray


@dataclass(frozen=True)
class Constraint:
    """位姿与共享平面偏置的正规方程分块及先验。"""
    H: np.ndarray
    g: np.ndarray
    ids: np.ndarray
    cross: np.ndarray
    diagonal: np.ndarray
    bias: np.ndarray
    prior: np.ndarray


def linearize(m, selected, analysis, motion=False):
    """保护器只投影测量项。面片偏置与姿态的交叉块用相同的投影，保持信息阵半正定。"""
    j = m.jac[selected]
    if analysis is not None and analysis.is_degenerate:
        scale = np.array([1./analysis.scale_l0_m]*3+[1.]*3)
        v = analysis.observable_basis_Vf
        j = ((j*scale) @ v @ v.T)/scale
    if motion:
        j = np.column_stack([j, j*m.time[selected, None]])
    w, r, a = 1./m.variance[selected], m.delta[selected], m.offset[selected]
    weighted = j.T*w
    ids, first, group = np.unique(m.tile[selected], return_index=True, return_inverse=True)
    cross = np.stack([np.bincount(group, col*a, minlength=len(ids)) for col in weighted])
    h = weighted @ j
    if motion:
        # 允许 100 ms 内有毫米级平移、毫弧度级转动差。该量只是本次扫描的局部扰动。
        h[6:, 6:] += np.diag(1./np.square([.003]*3+[.008]*3))
    return Constraint(h, weighted @ r, ids, cross, np.bincount(group, w*a*a),
                      np.bincount(group, w*a*r), 1./m.plane_sigma[selected][first]**2)


def choose(m, guard, config, previous):
    """将标称一厘米的点面噪声归一为一份观测。保护器阈值作用于归一化信息量。"""
    return guard.dalio_incremental_select(m.jac, m.delta, m.variance/.01**2, config,
                                          prev_degenerate=previous)


def split_guard(analysis):
    """低于常规预算时查询视觉。仅裁去比运动先验还弱的方向，其他方向保留连续先验正则。"""
    # 量纲还原后，一份归一化信息对应 1 cm 噪声。姿态先验沿白化轴约 2.5 cm。
    weak = analysis.eigenvalues < max(1.e-6, analysis.eigenvalues[-1]*.025)
    if analysis.is_degenerate:
        weak |= (np.linalg.norm(analysis.eigenvectors.T @ analysis.weak_basis_Uw, axis=1) > .5)
    null = analysis.eigenvalues < (.01/.025)**2

    def subspace(mask):
        return replace(analysis, weak_basis_Uw=analysis.eigenvectors[:, mask],
                       observable_basis_Vf=analysis.eigenvectors[:, ~mask],
                       is_degenerate=bool(mask.any()))

    return subspace(weak), subspace(null)


class FrozenSurface:
    """为定位提供只读首交查询、点面约束和留出复核。"""
    def __init__(self, source, run, name, original=False):
        folder = run/"models"/name
        meta = load_json(folder/"layers.json")
        root, prior = prior_files(source, name)
        path = prior if original else folder/"physical.npz"
        if original and sha256_file(path) != load_json(folder/"physical.json")["source"]:
            raise ValueError("历史网格与冻结图的三角面索引不匹配")
        if not original and meta["revision"] != name+"-"+sha256_file(path):
            raise ValueError("连续面几何已切换，拒绝混用旧版定位图块")
        if meta["support"] != sha256_file(folder/"support.npz"):
            raise ValueError("局部平面统计与当前冻结图不匹配")
        if meta["layers"] != sha256_file(folder/"layers.npz"):
            raise ValueError("当前光学层与几何图不匹配")
        self.revision = meta["revision"] if not original else name+"-source-"+sha256_file(path)
        self.root = root
        self.bvh = FirstReturn(load(path))
        self.normal = face_normals(self.bvh.mesh)
        self.raw = original
        self.graph = dict(np.load(folder/"support.npz"))
        self.tile = self.graph["tile"]
        self.layers = dict(np.load(folder/"layers.npz"))

    def intersect(self, pose, beams):
        """返回逐束首交面、法向、入射余弦和带符号间隔。"""
        z, face, _ = self.bvh.cast(pose, beams.dirs, beams.origins)
        n = self.normal[face] @ pose[:3, :3]
        cosine = (n*beams.dirs).sum(1)
        gap = beams.distances-z
        return face, n, cosine, gap

    def directions(self, face, n, pose, beams, mode):
        """按冻结图法向制造可复核的退化压力，求解与复核使用同样的几何可见域。"""
        if mode == "floor":
            return (self.normal[face, 2] > .995) & (beams.x @ pose[2, :3] < -.12)
        if mode == "corridor":
            return np.abs(n[:, 0]) < .18
        return True

    def match(self, pose, beams, normal_mode="all", coarse=False):
        """筛选可用首交并按所选法向模型构造逐束线性化项。"""
        face, n, cosine, gap = self.intersect(pose, beams)
        keep = (face >= 0) & (np.abs(cosine) > .2) & (np.abs(gap) <= (.25 if coarse else .13))
        keep &= self.directions(face, n, pose, beams, normal_mode)
        tile = self.tile[face[keep]]
        j = plane_rows(beams.x[keep], n[keep])[:, ORDER]
        delta = (cosine*gap)[keep]
        g = self.graph
        # 局部反光不删激光几何。只依命中、入射角、粗糙度与前后层冲突调节几何权重。
        variance = (.0065**2+(.003/np.abs(cosine[keep]))**2)
        if not self.raw:
            supporting = self.layers["first"][tile]
            variance += np.where(g["use"][tile], g["spread"][tile]**2, .012**2)
            variance *= np.where(supporting, 1., 3.)
        variance += (delta/(3. if coarse else 1.7))**2
        a = -np.einsum("ij,ij->i", g["normal"][tile], self.normal[face[keep]])
        sigma = np.where(g["use"][tile], g["offset_sigma"][tile], .008)
        return Matches(j, delta, variance, tile, a, sigma, beams.relative_time[keep])

    def check(self, pose, beams, normal_mode="all"):
        """分母固定为同一扫中独立的线号。丢失原本可见的观测不能降低代价。"""
        face, n, cosine, gap = self.intersect(pose, beams)
        valid = (face >= 0) & (np.abs(cosine) > .2) & (np.abs(gap) < .18)
        valid &= self.directions(face, n, pose, beams, normal_mode)
        distance = np.abs(cosine*gap)
        cost = np.where(valid, np.minimum(1., (distance/.035)**2), 1.)
        return cost, valid & (distance < .035)


class MapActivation:
    """只提交通过当前复核的变换。延迟路径额外检查三帧一致性。"""

    def __init__(self, policy):
        self.policy = policy
        self.active = np.eye(4)
        self.history = deque(maxlen=3)

    def approved(self, native, correction, applied):
        """按当前实验策略判断是否允许地图校正用于后续关联。"""
        if self.policy == "fixed":
            return False
        if self.policy == "each":
            return applied
        if not applied:
            self.history.clear()
            return False
        self.history.append(correction)
        if len(self.history) < self.history.maxlen:
            return False
        # 在当前机体位置检查差异。世界原点相距较远时，单看变换的平移会放大旋转误差。
        candidates = np.stack(self.history) @ native
        center = candidates[:, :3, 3]
        stable = np.max(np.linalg.norm(center-center[-1], axis=1)) <= .01
        changed = np.linalg.norm(center[-1]-(self.active @ native)[:3, 3]) > .035
        return bool(stable and changed)
