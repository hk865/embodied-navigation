"""多视角光轴深度融合与有支持的等值面提取。只在八角都有证据的格内生成三角形。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import triton
import triton.language as tl
from skimage.measure import marching_cubes

from embodied_navigation.common.geometry.rigid import inverse_transform


@dataclass(frozen=True)
class Grid:
    """规则采样网格的原点、三轴尺寸和空间步长。"""
    origin: np.ndarray
    shape: tuple[int, int, int]
    pitch: float

    @classmethod
    def make(cls, region, pitch):
        """计算覆盖给定空间范围且含上边界采样点的网格。"""
        lo, hi = region
        return cls(lo, tuple(int(n)+1 for n in np.ceil((hi-lo)/pitch)), pitch)


def extract(grid, field, valid):
    """把未知格排除出提取域，避免沿缺测或空间裁剪边界封口。"""
    mask = valid.copy()
    for axis in range(3):
        a = np.swapaxes(mask, 0, axis)
        a[1:] &= a[:-1].copy()
        a[0] = False
    pts, faces, _, _ = marching_cubes(field, level=0., mask=mask, gradient_direction="descent",
                                      allow_degenerate=False)
    return np.ascontiguousarray(pts*grid.pitch + grid.origin, dtype=np.float32), faces.copy()


def incidence(depth, rig):
    """由可见邻域估计投影余弦。截断边缘处的平面拟合，避免跨深度跳变。"""
    z = cv2.medianBlur(depth, 3)
    mask = np.ones((5, 5), np.uint8)
    span = cv2.dilate(z, mask) - cv2.erode(z, mask)
    dx = cv2.Sobel(z, -1, 1, 0, ksize=5, scale=1./128)
    dy = cv2.Sobel(z, -1, 0, 1, ksize=5, scale=1./128)
    h, w = z.shape
    u = np.arange(w, dtype=np.float32) + (.5 - w*.5)
    v = np.arange(h, dtype=np.float32)[:, None] + (.5 - h*.5)
    length = np.sqrt((rig.focal*dx)**2 + (rig.focal*dy)**2 + (z+u*dx+v*dy)**2)
    dot = np.clip(z / np.maximum(length, .001), .08, 1.25)
    return np.where(span > .026+.004*z*z, .12, dot).astype(np.float32)


def supported_depth(depth, rig):
    """去掉孤立飞点，在深度连续处做局部降噪，保留近处窄结构原测距。"""
    median = cv2.medianBlur(depth, 3)
    sigma = .002 + .00075*depth**2
    close = (np.abs(depth - median) < .006 + 3*sigma) & (depth > 0)
    support = cv2.boxFilter(close.astype(np.float32), -1, (5, 5))
    mean = cv2.boxFilter(depth*close, -1, (5, 5)) / np.maximum(support, 1.e-4)
    smooth = close & (support >= .5) & (np.abs(mean-depth) < 3*sigma)
    z = np.where(smooth, mean, depth)
    valid = close | ((depth > 0.) & (depth < median))
    corrected = np.where(valid, z, 0.)
    q = incidence(np.where(close, z, median), rig)
    return corrected, np.where(close, np.maximum(q, .35), .18).astype(np.float32)


@triton.jit
def _integrate(zstack, cosines, views, sdf, visits,
               ox, oy, oz, pitch, trunc, count, focal, total, ny, nz,
               WIDTH: tl.constexpr, HEIGHT: tl.constexpr, MODE: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    x = ox + pitch*(idx // (ny*nz))
    y = oy + pitch*((idx // nz) % ny)
    z = oz + pitch*(idx % nz)
    mass = tl.full((BLOCK,), 0., tl.float32)
    accum = tl.full((BLOCK,), 0., tl.float32)
    seen = tl.full((BLOCK,), 0, tl.int32)
    for frame in tl.range(0, count):
        t = views + 12*frame
        a = x*tl.load(t) + y*tl.load(t+1) + z*tl.load(t+2) + tl.load(t+3)
        b = x*tl.load(t+4) + y*tl.load(t+5) + z*tl.load(t+6) + tl.load(t+7)
        c = x*tl.load(t+8) + y*tl.load(t+9) + z*tl.load(t+10) + tl.load(t+11)
        scale = focal / tl.maximum(c, .01)
        u = tl.floor(a*scale + .5*WIDTH).to(tl.int32)
        v = tl.floor(b*scale + .5*HEIGHT).to(tl.int32)
        ok = (u >= 0) & (v >= 0) & (u < WIDTH) & (v < HEIGHT) & (c > .12)
        offset = (frame*HEIGHT+v)*WIDTH+u
        d = tl.load(zstack+offset, mask=ok, other=0.)
        gap = d - c
        keep = (d > 0.) & (gap >= -trunc)
        near = keep & (gap <= trunc)
        if MODE != 0:
            q = tl.load(cosines+offset, mask=near, other=0.)
            if MODE == 2:
                weight = tl.where(near, .05+q*q, .035)
                dist = tl.where(near, gap*tl.maximum(.4, q), trunc)
            else:
                precision = 1. / (1. + .375*d*d)
                weight = tl.where(near, (.025+q*q)*precision*precision, .005)
                dist = tl.where(near, gap*tl.maximum(.3, q), trunc)
        else:
            weight = 1.
            dist = tl.minimum(gap, trunc)
        mass += tl.where(keep, weight, 0.)
        accum += tl.where(keep, weight*dist, 0.)
        seen += near.to(tl.int32)
    tl.store(sdf + idx, accum / tl.maximum(mass, 1.e-9), mask=idx < total)
    tl.store(visits + idx, seen, mask=idx < total)


def projective_field(grid, train, poses, seed, mode):
    """统一以米记录距离；均匀对照与角度、距离加权对照共享完全相同的输入。"""
    rule = {"uniform": 0, "weighted": 1, "screened": 2}[mode]
    rig = train.rig
    depths = torch.empty((len(poses), rig.height, rig.width), dtype=torch.float32, device="cuda")
    cosine = torch.empty_like(depths) if rule else depths
    for i, key in enumerate(train.keys):
        z = train.depth(key, seed)
        if rule == 2:
            z, q = supported_depth(z, rig)
            cosine[i].copy_(torch.from_numpy(q))
        elif rule == 1:
            cosine[i].copy_(torch.from_numpy(incidence(z, rig)))
        depths[i].copy_(torch.from_numpy(z))
    views = np.stack([inverse_transform(t)[:3] for t in poses])
    transforms = torch.as_tensor(views, dtype=torch.float32, device="cuda").contiguous()
    field = torch.empty(grid.shape, dtype=torch.float32, device="cuda")
    support = torch.empty(grid.shape, dtype=torch.int16, device="cuda")
    total = field.numel()
    trunc = max(.016, 3.*grid.pitch)
    _integrate[(triton.cdiv(total, 256),)](depths, cosine, transforms, field, support,
                                          *map(float, grid.origin), grid.pitch, trunc, len(poses),
                                          float(rig.focal), total, *grid.shape[1:], rig.width,
                                          rig.height, rule, 256)
    return field.cpu().numpy(), support.cpu().numpy()
