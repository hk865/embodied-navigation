"""从原生多扫射线创建有向局部距离场，不读相机深度。"""

import numpy as np
import torch
import triton
import triton.language as tl

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import estimate_oriented_normals

from observations import read_beams


def laser_samples(train, poses):
    """保留每束的观测方向，多视角联合估计邻域法线并朝各自实际原点定向。"""
    hits, views = [], []
    lo, hi = train.region
    for key, pose in zip(train.keys, poses):
        scan, origins = read_beams(train.root, key)
        world = transform_points(pose, scan)
        mask = ((world > lo) & (world < hi)).all(1)
        pts = world[mask]
        eyes = pose[:3, 3] if origins is None else transform_points(pose, origins[mask])
        views.append(eyes-pts)
        hits.append(pts)
    points = np.concatenate(hits)
    towards = np.concatenate(views)
    normals = estimate_oriented_normals(points, towards, knn=18)
    lengths = np.linalg.norm(towards, axis=1)
    cos = np.einsum("ij,ij->i", normals, towards) / lengths
    return points, normals, cos


@triton.jit
def _splat(hits, numerator, mass, nx, ny, nz, SIDE: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0)
    a = tl.arange(0, B)
    u = tl.load(hits + j*7)
    v = tl.load(hits + j*7+1)
    w = tl.load(hits + j*7+2)
    x = tl.floor(u+.5).to(tl.int32) + (a // (SIDE*SIDE)) - SIDE//2
    y = tl.floor(v+.5).to(tl.int32) + (a // SIDE) % SIDE - SIDE//2
    z = tl.floor(w+.5).to(tl.int32) + a % SIDE - SIDE//2
    valid = (a < SIDE*SIDE*SIDE) & (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < nz)
    dx, dy, dz = x-u, y-v, z-w
    d2 = dx*dx + dy*dy + dz*dz
    sd = dx*tl.load(hits+j*7+3) + dy*tl.load(hits+j*7+4) + dz*tl.load(hits+j*7+5)
    incidence = tl.load(hits+j*7+6)
    weight = (.15 + .85*incidence*incidence) * tl.exp(-.22*d2 - .16*sd*sd)
    q = (weight*4096+.5).to(tl.int32)
    offset = (x*ny+y)*nz+z
    keep = valid & (d2 <= 12.25)
    tl.atomic_add(numerator + offset, (q*sd).to(tl.int32), mask=keep)
    tl.atomic_add(mass + offset, q, mask=keep)


def laser_surface(grid, train, poses):
    """定点累积局部点面距离，消除浮点并行求和顺序对符号的影响。"""
    p, n, q = laser_samples(train, poses)
    hits = np.column_stack(((p-grid.origin)/grid.pitch, n, q))
    coords = torch.as_tensor(hits, dtype=torch.float32, device="cuda").contiguous()
    numerator = torch.zeros(grid.shape, dtype=torch.int32, device="cuda")
    mass = torch.zeros_like(numerator)
    _splat[(len(p),)](coords, numerator, mass, *grid.shape, 7, 512)
    # 大空间按切片回传。保留全局整数场与相同的逐格运算次序，不引入拼块接缝。
    field = np.empty(grid.shape, dtype=np.float32)
    support = np.empty_like(field)
    for start in range(0, grid.shape[0], 32):
        part = slice(start, start+32)
        value = numerator[part].float() * grid.pitch / mass[part].clamp_min(1)
        field[part] = value.cpu().numpy()
        support[part] = mass[part].cpu().numpy()
    support /= 4096
    return field, support
