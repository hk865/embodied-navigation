"""用真实共边构造跨体素连续面，保留独立的平面统计与视觉外键。"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..midterm_map.types import SurfaceElement, VisualPatchRef
from ..semantic_mapping.object_mesh_memory import TriangleMesh
from ..surface_trust import SurfaceTrust
from .geometry import face_normals, unit


def links(faces, size):
    """只连恰有两个三角面共享的边。尖角、仅顶点相接和非流形缝不传播。"""
    edges = faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2)
    key = edges.min(1).astype(np.int64)*size + edges.max(1)
    order = key.argsort()
    start = np.flatnonzero(np.r_[True, np.diff(key[order]) != 0, True])
    pair = start[:-1][np.diff(start) == 2]
    return order[pair]//3, order[pair+1]//3


def partition(size, i, j):
    """按共边邻接关系计算各面元的连通分量编号。"""
    adjacency = coo_matrix((np.ones(len(i), np.uint8), (i, j)), shape=(size, size))
    return connected_components(adjacency, directed=False)[1]


def sums(ids, values, count):
    """按所属面片对标量或向量逐列累加。"""
    if values.ndim == 1:
        return np.bincount(ids, values, minlength=count)
    return np.column_stack([np.bincount(ids, col, minlength=count) for col in values.T])


@dataclass(frozen=True)
class Charts:
    """跨体素面片的连通分区、邻接、面积与局部几何。"""
    tile: np.ndarray
    sheet: np.ndarray
    neighbors: np.ndarray
    area: np.ndarray
    point: np.ndarray
    normal: np.ndarray

    @classmethod
    def build(cls, mesh, pitch=.24, angle=12.):
        """大面只负责关联，法向和不确定度在小面片内估计，避免一张缓弯曲面被拉成平面。"""
        n = face_normals(mesh)
        a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
        x = (a+b+c)/3.
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1)*.5
        i, j = links(mesh.faces, len(mesh.vertices))
        valid = (n[i]*n[j]).sum(1) > np.cos(np.deg2rad(angle))
        i, j = i[valid], j[valid]
        block = np.floor(x/pitch).astype(np.int32)
        same = (block[i] == block[j]).all(1)
        tile = partition(len(n), i[same], j[same])
        count = int(tile.max()+1)
        edges = np.c_[tile[i[~same]], tile[j[~same]]]
        pairs = np.unique(np.sort(edges, axis=1), axis=0)
        sheet = partition(count, *pairs.T)
        mass = sums(tile, area, count)
        normal = unit(sums(tile, area[:, None]*n, count))
        point = sums(tile, area[:, None]*x, count)/np.maximum(mass[:, None], 1.e-12)
        return cls(tile, sheet, pairs, mass, point, normal)


def local_planes(graph, hits, xyz, second, views):
    """激光散布仅用于拟合和形状评估。平面偏置标准差按独立视次限幅，另留配准误差底噪。"""
    count = np.maximum(hits[:, None], 1)
    center = xyz/count
    row, col = np.triu_indices(3)
    scatter = np.zeros((len(hits), 3, 3))
    scatter[:, row, col] = second/count-center[:, row]*center[:, col]
    scatter[:, col, row] = scatter[:, row, col]
    values, basis = np.linalg.eigh(scatter)
    axis = basis[:, :, 0]
    cosine = (axis*graph.normal).sum(1)
    axis[cosine < 0] *= -1
    spread = np.sqrt(np.maximum(values[:, 0], 0))
    use = ((hits >= 12) & (views >= 3) & (values[:, 1] > .018**2) &
           (values[:, 1] > 12*values[:, 0]) & (np.abs(cosine) > .975) & (spread < .012))
    # 相邻帧同源，不把束数视作独立位姿数。此处仅提供保守权重，不作滤波器状态方差。
    offset_sigma = np.sqrt(.003**2 + spread**2/np.clip(views, 1, 6))
    return dict(center=center, scatter=scatter, axis=axis, spread=spread,
                use=use, offset_sigma=offset_sigma)


def incident_locks(mesh, graph, plane):
    """跨折边的顶点和缺合格观测的顶点不动。相邻一环可单独作薄边对照。"""
    v = mesh.vertices
    t, ids = np.repeat(graph.tile, 3), mesh.faces.ravel()
    first = np.full(len(v), len(graph.sheet), np.int32)
    last = np.full(len(v), -1, np.int32)
    np.minimum.at(first, ids, graph.sheet[t])
    np.maximum.at(last, ids, graph.sheet[t])
    fixed = (first != last) | (np.bincount(ids[~plane["use"][t]], minlength=len(v)) > 0)
    return fixed


def continuous_mesh(mesh, graph, plane, border=0):
    """投影到各自激光切平面，在公共顶点合成唯一位移。非平滑边及缺观测边完全锁定。"""
    v = mesh.vertices.astype(np.float64)
    t, ids = np.repeat(graph.tile, 3), mesh.faces.ravel()
    n = plane["axis"][t]
    delta = ((plane["center"][t]-v[ids])*n).sum(1)
    okay = (plane["use"][t]) & (np.abs(delta) < .015)
    fixed = incident_locks(mesh, graph, plane) | (np.bincount(ids[~okay], minlength=len(v)) > 0)
    for _ in range(border):
        fixed[mesh.faces[fixed[mesh.faces].any(1)]] = True
    weight = okay/np.square(plane["offset_sigma"][t])
    correction = sums(ids, (weight*delta)[:, None]*n, len(v))
    correction /= (1/.004**2 + sums(ids, weight, len(v)))[:, None]
    correction[fixed] = 0.
    moved = v+correction
    # 原始网格偶有接近零面积的面，不能用它来决定全图步长。仅锁定会翻折的局部顶点。
    old = face_normals(mesh)
    for _ in range(10):
        proposal = TriangleMesh(moved.astype(np.float32), mesh.faces, mesh.colors_rgb)
        changed = ((moved != v).any(1)[mesh.faces]).any(1)
        fold = changed & ((old*face_normals(proposal)).sum(1) < .8)
        if not fold.any():
            return proposal
        ids = mesh.faces[fold]
        moved[ids] = v[ids]
    raise ArithmeticError("局部锁定不足以消除新折面")


def bind_surface(revision, i, evidence, patch_ids, host_frames, positions, *, trust=SurfaceTrust.UNKNOWN):
    """在独立的冻结子图命名空间内物化一个有观测的面片及其外键，保留原始三维散布。"""
    where = evidence["tile_frames"]
    source = where[where[:, 0] == i, 1]
    if not evidence["use"][i] or not len(source):
        raise ValueError("没有可用激光拟合的面片不能导出定位约束")
    center = evidence["center"][i]
    radius = evidence["radius"][i]
    # 直接绑定与冻结图导出共用同一条准入规则，未知或跨层的图块不能建立强锚。
    trust = SurfaceTrust(trust)
    if not trust.can_anchor:
        patch_ids, host_frames, positions = (), (), ()
    patches = tuple(VisualPatchRef(int(k), int(i), revision, int(f), x)
                    for k, f, x in zip(patch_ids, host_frames, positions, strict=True))
    surface = SurfaceElement(int(i), revision, center, evidence["axis"][i], float(radius),
                             evidence["scatter"][i], int(evidence["hits"][i]), frozen=True,
                             hit_count=len(source), source_frames=tuple(source), trust=trust,
                             visual_point_ids=tuple(p.visual_point_id for p in patches))
    return surface, patches
