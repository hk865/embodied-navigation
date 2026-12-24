"""冻结连续面的几何校验、逐束首交匹配与可观子空间投影。"""

from dataclasses import dataclass, replace
from pathlib import Path
import importlib.util
import sys

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from ..surface_trust import SurfaceTrust
from .geometry import FirstReturn, face_normals, load, plane_rows
from .graph import bind_surface
from .optics import tile_trust

GUARD_DIGEST = "040c27292a10688eea928565f8c1f0c2991a1e80852f5093fb027761fc953ab6"

ORDER = [3, 4, 5, 0, 1, 2]


def read_guard(source):
    """只加载摘要已核对的保护器文件，兼容早期配置所给的检出根目录。"""
    source = Path(source)
    package = "embodied_navigation.localization_mapping.midterm_map"
    path = source if source.is_file() else source / "src" / package.replace(".", "/") / "degeneracy_guard.py"
    if sha256_file(path) != GUARD_DIGEST:
        raise ValueError("保护器与冻结摘要不符")
    name = package+"._surface_guard_"+GUARD_DIGEST
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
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
    """为定位提供只读首交查询、点面约束和留出复核。

    folder 是同一版本的模型目录。默认用物理网格与首交加速库，
    离线对照可指定已校验先验。射线后端须提供网格、位姿投射与批量首交查询。
    """

    @classmethod
    def from_revision(cls, model, revision, *, raycaster=FirstReturn):
        """按冻结版号选择子目录，拒绝越级路径与几何版本错配。"""
        name, _, digest = revision.rpartition("-")
        if not name or name in (".", "..") or Path(name).name != name or len(digest) != 64:
            raise ValueError("定位图版本必须由地图名和几何摘要组成")
        surface = cls(Path(model) / "models" / name, raycaster=raycaster)
        if surface.revision != revision:
            raise ValueError("定位地图已发生变化")
        return surface

    def __init__(self, folder, *, prior=None, raycaster=FirstReturn):
        folder = Path(folder)
        name = folder.name
        meta = load_json(folder/"layers.json")
        original = prior is not None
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
        self.bvh = raycaster(load(path))
        self.normal = face_normals(self.bvh.mesh)
        self.raw = original
        with np.load(folder/"support.npz") as support:
            self.graph = dict(support)
        self.tile = self.graph["tile"]
        with np.load(folder/"layers.npz") as layers:
            self.layers = dict(layers)
        self.trust = tile_trust(self.layers)

    def trust_for_faces(self, face):
        """按输入束序查询首交可信状态，漏交不会借用末面属性。"""
        indices = np.asarray(face)
        result = np.full(indices.shape, SurfaceTrust.UNKNOWN, dtype=object)
        hit = indices >= 0
        result[hit] = self.trust[self.tile[indices[hit]]]
        result.setflags(write=False)
        return result

    def visual_anchors(self, tiles, origins, points):
        """按宿主及视线首交筛选强约束，返回与候选行对应的只读掩码。"""
        tiles = np.asarray(tiles)
        usable = tiles >= 0
        valid_rows = np.flatnonzero(usable)
        usable[valid_rows] = self.trust[tiles[valid_rows]] == SurfaceTrust.SOLID
        selected = np.flatnonzero(usable)
        if len(selected):
            points = np.asarray(points)
            start = np.broadcast_to(origins, points.shape)[selected]
            scale, face, _ = self.bvh.trace(start, points[selected] - start)
            # 射线以观测点为单位长度。沿用历史首交复核的半个百分点浮点容差。
            usable[selected] = ((self.trust_for_faces(face) == SurfaceTrust.SOLID)
                                & (np.abs(scale - 1.) < .005))
        usable.setflags(write=False)
        return usable

    def bind_tile(self, tile, patch_ids=(), host_frames=(), positions=()):
        """导出同版面元。独立保留物理统计，强视觉外键仅在实体上生效。"""
        trust = self.trust[tile]
        if not trust.can_anchor:
            patch_ids, host_frames, positions = (), (), ()
        return bind_surface(self.revision, tile, self.graph, patch_ids, host_frames, positions, trust=trust)

    def intersect(self, pose, beams):
        """返回逐束首交面、法向、入射余弦和带符号间隔。"""
        z, face, _ = self.bvh.cast(pose, beams.dirs, beams.origins)
        hit = face >= 0
        n = np.zeros_like(beams.dirs, dtype=np.result_type(self.normal, pose))
        n[hit] = self.normal[face[hit]] @ pose[:3, :3]
        cosine = (n*beams.dirs).sum(1)
        gap = beams.distances-z
        return face, n, cosine, gap

    def directions(self, face, n, pose, beams, mode):
        """按冻结图法向制造可复核的退化压力，求解与复核使用同样的几何可见域。"""
        if mode == "floor":
            return (n @ pose[2, :3] > .995) & (beams.x @ pose[2, :3] < -.12)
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
