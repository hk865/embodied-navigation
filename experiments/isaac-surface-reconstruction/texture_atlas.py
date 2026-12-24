"""把机位共视像素按首交三角形及其重心坐标烘焙为可直接导入仿真的纹理。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from bind_disks import gpu
from observations import Training, read_rgb
from surface_adjust import unit
from surface_mesh import FirstReturn, load


def layout(mesh, spacing):
    """按表面积分配三角图块。每片外留一像素供双线性插值，不跨缝平均。"""
    a, b, c = mesh.vertices[mesh.faces].transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    area2 = np.linalg.norm(normal, axis=1)
    levels = np.array([2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 28, 36], dtype=np.int64)
    n = levels[np.minimum(np.searchsorted(levels, np.sqrt(area2)/spacing), len(levels)-1)]
    width = int(np.ceil(np.sqrt(np.sum((n+3)**2))/128))*128
    origins = np.zeros((len(n), 2), dtype=np.int32)
    y = 0
    for side in levels:
        ids = np.flatnonzero(n == side)
        size = side + 3
        xcount = max(width//size, 1)
        rank = np.arange(len(ids))
        origins[ids] = np.column_stack([(rank % xcount)*size, y+(rank//xcount)*size])
        y += int(np.ceil(len(ids)/xcount))*size
    return origins, n, (y, width), unit(normal)


def samples(bvh, pose, rays, rgb, lookup, normals, width):
    """所有观测均来自当前训练帧。用不同机位的原始像素约束同一套纹理坐标。"""
    depth, face, uv = bvh.cast(pose, rays)
    hit = face >= 0
    ids = torch.as_tensor(face[hit], device="cuda").long()
    target = gpu(rgb.reshape(-1, 3)[hit])/255.
    rows = lookup[ids]
    coords = rows[:, :2] + gpu(uv[hit, 1:])*rows[:, 2:]
    xy = coords.floor().long()
    dx, dy = (coords-xy).unbind(1)
    idx = xy[:, 1]*width + xy[:, 0]
    ray = gpu(rays.reshape(-1, 3)[hit]) @ gpu(pose[:3, :3].T)
    cosine = -(F.normalize(ray, dim=1)*normals[ids]).sum(1)
    visibility = (.05 + torch.maximum(cosine, -.38*cosine).square()) / (1. + gpu(depth[hit]).square())
    coeff = torch.stack([(1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy], 1)
    indices = idx[:, None] + torch.tensor([0, 1, width, width+1], device="cuda")[None]
    return target, visibility, coeff, indices


def update(estimate, accumulator, observation):
    """用新观测及其支持权重更新累计纹理估计。"""
    target, weight, coeff, indices = observation
    if estimate is not None:
        residual = target-(estimate[indices]*coeff[:, :, None]).sum(1)
        weight = weight / (1.+(residual.abs().mean(1)/.12)**2)
        target = residual
    packed = torch.cat([target, torch.ones_like(target[:, :1])], dim=1)
    accumulator.index_add_(0, indices.ravel(), ((coeff*weight[:, None])[:, :, None]*packed[:, None]).reshape(-1, 4))


def finish(mesh, estimate, origin, n, shape, mass):
    """仅在同片内延展边界。无直接采样的图素退回顶点着色，保留观测覆盖率收据。"""
    width = shape[1]
    result = torch.zeros((shape[0]*width, 3), dtype=torch.uint8, device="cuda")
    colors = gpu(mesh.colors_rgb)/255.
    tri = torch.as_tensor(mesh.faces.astype(np.int64), device="cuda")
    covered, total = 0, 0
    for size in np.unique(n):
        x = torch.arange(int(size)+3, device="cuda")
        v, u = torch.meshgrid(x, x, indexing="ij")
        grid = torch.stack([u-1, v-1], dim=-1).reshape(-1, 2)/int(size)
        st = grid.clamp_min(0)
        st = st / st.sum(1, keepdim=True).clamp_min(1)
        uv = torch.cat([1.-st.sum(1, keepdim=True), st], 1)
        interior = (grid.min(1).values >= 0.) & (grid.sum(1) <= 1.00001)
        ids = np.flatnonzero(n == size)
        for start in range(0, len(ids), 6144):
            faces = ids[start:start+6144]
            corners = colors[tri[torch.as_tensor(faces, device="cuda")]]
            base = torch.as_tensor(origin[faces, 0]+origin[faces, 1]*width, device="cuda").long()
            ix = base[:, None] + (v*width+u).ravel()[None, :]
            fallback = uv[None] @ corners
            valid = mass[ix] > 1.e-7
            covered += int(valid[:, interior].sum())
            total += int(interior.sum())*len(faces)
            color = torch.where(valid[:, :, None], estimate[ix], fallback)
            # 将未用到的边带延展到最近位置，限制微分过滤串色。
            border = (st*int(size)).round().long()+1
            border_idx = border[:, 0]+border[:, 1]*(int(size)+3)
            result[ix] = (color[:, border_idx].clamp(0., 1.)*255).round().byte()
    return result.view(*shape, 3).cpu().numpy(), covered, total


def bake(args):
    """依据首交面和重心权重将多视角颜色烘焙到纹理图集。"""
    started = time.perf_counter()
    cv2.setNumThreads(2)
    meta = load_json(args.binding/"binding.json")
    train = Training.open(args.capture, meta["subset"])
    if meta["poses"] != sha256_file(args.poses) or meta["training"] != sha256_file(train.root/"training.json"):
        raise ValueError("纹理输入不匹配")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    poses = train.poses(args.poses)
    mesh = load(args.binding/"painted.npz")
    origin, n, shape, normals = layout(mesh, args.spacing)
    bvh, rays = FirstReturn(mesh), train.rig.rays()
    lookup, normals = gpu(np.column_stack([origin+1, n])), gpu(normals)
    estimate = None
    print("纹理高宽", shape, flush=True)
    for sweep in range(args.sweeps):
        values = torch.zeros((shape[0]*shape[1], 4), device="cuda")
        for key, pose in zip(train.keys, poses):
            rgb = read_rgb(train.root, key)
            update(estimate, values, samples(bvh, pose, rays, rgb, lookup, normals, shape[1]))
        mass = values[:, 3]
        correction = values[:, :3]/mass[:, None].clamp_min(1.e-7)
        estimate = correction if estimate is None else (estimate + 1.35*correction).clamp_(0., 1.)
        torch.cuda.synchronize()
        print("遍数", sweep+1, time.perf_counter()-started, flush=True)
    image, colored, total = finish(mesh, estimate, origin, n, shape, mass)
    uv = origin[:, None, :] + 1.5 + n[:, None, None]*np.array([[0, 0], [1, 0], [0, 1]])
    np.save(out/"uv.npy", (uv/np.array(shape[::-1])).astype(np.float32))
    if not cv2.imwrite(str(out/"atlas.png"), image[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError("纹理写盘失败")
    atomic_write_json(out/"atlas.json", dict(size=list(map(int, shape)), texel=args.spacing, observed=colored, total=total,
                      sweeps=args.sweeps, time_s=time.perf_counter()-started,
                      mesh=sha256_file(args.binding/"painted.npz")), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "binding", "poses", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--sweeps", type=int, default=2)
    bake(parser.parse_args())
