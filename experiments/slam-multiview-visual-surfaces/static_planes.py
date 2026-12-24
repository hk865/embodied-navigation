"""静态表面离线消融。体素关联、激光矩和视图在训练前缀结束时冻结。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.ndimage import map_coordinates, minimum_filter

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.localization_mapping.midterm_map.visual_projection import nearest_depth, project_inside

from static_archive import Frame


@dataclass(frozen=True)
class Planes:
    """中心与法向为可替换后验，源点、关联、逐帧充分统计量另存。"""

    center: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True)
class View:
    """用于静态面外观估计的单次训练视角。"""
    frame: Frame
    depth: np.ndarray


def plane_statistics(total: np.ndarray):
    """用每行 N、Σp 和 Σppᵀ 上三角解算中心、协方差及升序特征分解。"""
    ij = np.triu_indices(3)
    mean = total[:, 1:4] / total[:, :1]
    cov = np.empty((len(mean), 3, 3))
    cov[:, ij[0], ij[1]] = total[:, 4:] / total[:, :1] - mean[:, ij[0]] * mean[:, ij[1]]
    cov[:, ij[1], ij[0]] = cov[:, ij[0], ij[1]]
    vals, vecs = np.linalg.eigh(cov)
    return mean, cov, vals, vecs


def lidar_pca(frames: list[Frame], side: float = 0.4):
    """按帧和体素存 N、Σp 和 Σppᵀ 的上三角。不将同一扫描内的多点当作多视角。"""
    xyz = np.concatenate([f.xyz for f in frames])
    seq = np.repeat([f.seq for f in frames], [len(f.xyz) for f in frames])
    voxels, ids = np.unique(np.floor(xyz / side).astype(np.int64), axis=0, return_inverse=True)
    ids = ids.reshape(-1)
    pairs, back = np.unique(np.column_stack((ids, seq)), axis=0, return_inverse=True)
    ij = np.triu_indices(3)
    mono = np.column_stack((np.ones(len(xyz)), xyz, xyz[:, ij[0]] * xyz[:, ij[1]]))
    moments = np.zeros((len(pairs), 10))
    np.add.at(moments, back.reshape(-1), mono)
    total = np.zeros((len(voxels), 10))
    np.add.at(total, pairs[:, 0], moments)
    mean, cov, vals, vecs = plane_statistics(total)
    ok = ((total[:, 0] >= 6) & (vals[:, 1] > 1e-4) & (vals[:, 0] < 0.25 * vals[:, 1])
          & (vals[:, 0] < 0.06**2))
    if not ok.any():
        raise ValueError("训练帧内没有稳定平面")
    index = np.full(len(ok), -1)
    index[ok] = np.arange(ok.sum())
    raw = dict(voxel=voxels, cell_frame=pairs, moments=moments, valid_cells=np.flatnonzero(ok))
    return Planes(mean[ok], vecs[ok, :, 0]), vecs[ok, :, 1:], cov[ok], xyz, index[ids], raw


def training_views(frames: list[Frame], xyz: np.ndarray) -> list[View]:
    """仅用已入账激光作前景遮挡检查，空洞保持无证据。"""
    return [View(f, minimum_filter(nearest_depth(xyz, f.camera, f.cam_from_local, f.gray.shape), size=5))
            for f in frames]


def _visible(view: View, points: np.ndarray):
    f = view.frame
    uv, z, ok = project_inside(points, f.camera, f.cam_from_local, f.gray.shape)
    good = np.flatnonzero(ok)
    u, v = np.rint(uv[good]).astype(int).T
    ok[good] &= z[good] <= view.depth[v, u] + 0.08
    return uv, ok


def _sample(gray: np.ndarray, uv: np.ndarray):
    return map_coordinates(gray, [uv[..., 1], uv[..., 0]], order=1, cval=np.nan)


def refine(base: Planes, basis: np.ndarray, cov: np.ndarray, views: list[View]):
    """七种局部平面假设。所有候选共用同一批像素和视角对，拒收时保留激光后验。"""
    center, n = base.center, base.normal
    # 以激光中心为轴，对两个切向作正负 4° 倾斜，或沿法向移动 1 cm。
    du = np.tan(np.deg2rad(4.0))
    slopes = np.array([[0, 0], [0, 0], [0, 0], [du, 0], [-du, 0], [0, du], [0, -du]])
    shifts = np.array([0, 0.01, -0.01, 0, 0, 0, 0])
    normals = n[:, None] - np.einsum("nij,kj->nki", basis, slopes)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    lidar = np.einsum("nki,nij,nkj->nk", normals, cov, normals) + shifts**2
    offsets = (np.indices((5, 5)).reshape(2, -1).T - 2) * 0.035
    height = shifts[:, None] + slopes @ offsets.T
    patch = (center[:, None, None] + np.einsum("nij,pj->npi", basis, offsets)[:, None]
             + n[:, None, None] * height[None, :, :, None])
    patches = []
    for view in views:
        f = view.frame
        _, visible = _visible(view, center)
        ray = center - inverse_transform(f.cam_from_local)[:3, 3]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        ids = np.flatnonzero(visible & (np.abs((ray * n).sum(axis=-1)) > 0.25))
        blocks = np.zeros(patch.shape[:-1], dtype=np.float32)
        if len(ids):
            uv, _, inside = project_inside(patch[ids].reshape(-1, 3), f.camera, f.cam_from_local, f.gray.shape)
            inside = inside.reshape(len(ids), -1).all(axis=1)
            uv = uv.reshape(len(ids), len(shifts), len(offsets), 2)[inside]
            ids = ids[inside]
            gray = _sample(f.gray, uv)
            gray -= gray.mean(axis=2, keepdims=True)
            # 单个倾斜候选缺像素或失去纹理时，整个视角退出这张面的比较。
            norm = np.linalg.norm(gray, axis=2, keepdims=True)
            blocks[ids] = gray / np.maximum(norm, 1e-8)
            ids = ids[(norm[:, :, 0] >= 5 * np.sqrt(len(offsets))).all(axis=1)]
        valid = np.zeros(len(center), bool)
        valid[ids] = True
        patches.append((ray, valid, blocks))
    pairs = np.zeros(len(n), int)
    visual = np.zeros_like(lidar)
    for (a, va, ga), (b, vb, gb) in combinations(patches, 2):
        mask = va & vb & (np.linalg.norm(a-b, axis=1) >= 0.04) & ((a*b).sum(axis=1) > 0.5)
        pairs[mask] += 1
        visual[mask] += np.minimum(1 - np.sum(ga[mask] * gb[mask], axis=-1), 0.5)
    visual /= np.maximum(1, pairs[:, None])
    # 固定米制先验。不同面元和视角数量不改变相对权重。
    loss = visual + 0.2 * (lidar - lidar[:, :1]) / 0.03**2
    choice = loss.argmin(axis=1)
    choice[pairs < 2] = 0
    selected = np.arange(len(n)), choice
    updated = Planes(center + shifts[choice, None] * n, normals[selected])
    return updated, dict(views_paired=pairs, geometry_mse=lidar, photometric_cost=visual, choice=choice)


def render_samples(camera, cam_from_local: np.ndarray, shape: tuple, xyz: np.ndarray, plane_id: np.ndarray,
           planes: Planes, views: list[View]):
    """只用目标相机模型和位姿渲染。按训练点投影取最近层，未命中像素留空。"""
    uv, z, valid = project_inside(xyz, camera, cam_from_local, shape)
    ids = np.flatnonzero(valid)
    u, v = np.rint(uv[ids]).astype(int).T
    pixels = v * shape[1] + u
    order = np.lexsort((z[ids], pixels))
    first = order[np.r_[True, np.diff(pixels[order]) != 0]] if len(order) else order
    first = first[plane_id[ids[first]] >= 0]
    labels = plane_id[ids[first]]
    local_from_cam = inverse_transform(cam_from_local)
    directions = camera.backproject(u[first], v[first], 1.0) @ local_from_cam[:3, :3].T
    origin = local_from_cam[:3, 3]
    normals = planes.normal[labels]
    cos_z = (directions * normals).sum(axis=1)
    depth = np.divide(((planes.center[labels] - origin) * normals).sum(axis=1), cos_z,
                      out=np.full(len(labels), np.nan), where=np.abs(cos_z) > 0.2)
    keep = (depth > 0) & (np.abs(depth - z[ids[first]]) < 0.15)
    points = origin + directions[keep] * depth[keep, None]
    pixels = pixels[first[keep]]
    colors = np.full((len(views), len(points)), np.nan)
    for i, view in enumerate(views):
        uv, ok = _visible(view, points)
        colors[i, ok] = _sample(view.frame.gray, uv[ok])
    valid = np.isfinite(colors).any(axis=0)
    color = colors[:, valid]
    return pixels[valid], points[valid], color


def latest_color(color: np.ndarray):
    """按时间前后顺序返回每列最后一个可见观测值。"""
    return color[len(color) - 1 - np.isfinite(color[::-1]).argmax(axis=0), np.arange(color.shape[1])]


def render(camera, cam_from_local: np.ndarray, shape: tuple, xyz: np.ndarray, plane_id: np.ndarray,
           planes: Planes, views: list[View]):
    """在同一可见集合比较最近可见视图与全部可见视图的中值。"""
    pixels, _, color = render_samples(camera, cam_from_local, shape, xyz, plane_id, planes, views)
    latest = latest_color(color)
    output = np.full((2, np.prod(shape)), np.nan, dtype=np.float32)
    output[0, pixels] = latest
    output[1, pixels] = np.nanmedian(color, axis=0)
    return output
