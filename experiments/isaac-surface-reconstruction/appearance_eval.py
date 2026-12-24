"""同一独立机位和同一真值域的彩色网格、初始面元与拟合后 2DGS 评测。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json

from appearance_fit import Disks
from assessment import HeldOut
from bind_disks import gpu
from observations import read_rgb
from surface_mesh import FirstReturn, load, texture_lookup


def luma_similarity(original, rendered, mask):
    """只在共同评价域内统计局部均值和协方差，忽略裁剪域外背景。"""
    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    x = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    y = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY)
    weights = mask.astype(np.float32)
    support = np.maximum(blur(weights), 1.e-6)
    mx, my = blur(x*weights)/support, blur(y*weights)/support
    vx = np.maximum(blur(x*x*weights)/support-mx*mx, 0.)
    vy = np.maximum(blur(y*y*weights)/support-my*my, 0.)
    cov = blur(x*y*weights)/support-mx*my
    return (2*mx*my+.01**2)*(2*cov+.03**2) / ((mx**2+my**2+.01**2)*(vx+vy+.03**2))


class Render:
    """在独立相机上统一读取网格和面元的渲染结果。"""
    def __init__(self, root, variant, rig):
        self.rig = rig
        self.kind = variant
        if variant in ("mesh", "baked"):
            self.bvh = FirstReturn(load(root / "painted.npz"))
            self.rays = rig.rays()
            if variant == "baked":
                self.uv = np.load(root/"baked"/"uv.npy")
                self.atlas = cv2.cvtColor(cv2.imread(str(root/"baked"/"atlas.png")), cv2.COLOR_BGR2RGB)
        else:
            style = "surface" if variant == "initial" else load_json(root/variant/"fit.json")["variant"]
            self.disks = Disks(root, style)
            if variant != "initial":
                self.disks.restore(root/variant/"parameters.npz")
            self.K = gpu(rig.K)

    @torch.no_grad()
    def image(self, pose):
        """从给定位姿渲染本对照臂的图像与深度。"""
        w, h = self.rig.width, self.rig.height
        if self.kind in ("mesh", "baked"):
            z, face, weights = self.bvh.cast(pose, self.rays)
            if self.kind == "mesh":
                color = self.bvh.interpolate(face, weights, self.bvh.mesh.colors_rgb)
            else:
                color = texture_lookup(self.atlas, self.uv, face, weights, (h, w)).astype(np.float32)
            return color.reshape(h, w, 3)/255., z.reshape(h, w), (face >= 0).reshape(h, w).astype(np.float32)
        pixels, alpha = self.disks.draw(gpu(inverse_transform(pose)), self.K, w, h, depth=True)
        img = pixels.cpu().numpy()
        return img[:, :, :3].copy(), img[:, :, 3], alpha[:, :, 0].cpu().numpy()


def quality(held, renderer, output, *, cameras=None):
    """固定评分域。需要连同定位误差一起评分时，只为渲染器替换观测位姿。"""
    total = defaultdict(lambda: np.zeros(6))
    exterior, predicted = 0, 0
    rows = {}
    for key, t in held.poses.items():
        pose = np.array(t)
        truth, groups = held.view(key, pose)
        rgb = read_rgb(held.root, key).astype(np.float32)/255.
        pred, depth, alpha = renderer.image(pose if cameras is None else np.asarray(cameras[key]))
        if not np.isfinite(pred).all() or not np.isfinite(depth).all():
            raise ValueError(f"渲染结果存在非有限值 {key}")
        pred = np.clip(pred, 0., 1.)
        valid = groups["all"]
        hit = alpha >= .5
        mse = ((pred-rgb)**2).mean(2)
        ssim = luma_similarity(rgb, pred, valid)
        accurate = hit & (np.abs(depth-truth) <= .01)
        predicted += int(hit.sum())
        exterior += int((~valid & hit & (truth > 0) & (depth < truth-.03)).sum())
        for name, m in groups.items():
            total[name] += [m.sum(), mse[m].sum(dtype=float), ssim[m].sum(dtype=float),
                            hit[m].sum(), accurate[m].sum(), alpha[m].sum(dtype=float)]
        if output is not None:
            packed = np.dstack([pred[:, :, ::-1], np.clip(alpha, 0., 1.)])
            cv2.imwrite(str(output/(key+".png")), np.rint(packed*255).astype(np.uint8),
                        [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if valid.any():
            rows[key] = dict(count=int(valid.sum()), mse=float(mse[valid].mean()), ssim=float(ssim[valid].mean()),
                             ok10=float(accurate[valid].mean()))
        else:
            rows[key] = dict(count=0, mse=None, ssim=None, ok10=None, reason="outside_region")
    summary = {}
    for name, (count, sq, sim, covered, close, mass) in total.items():
        if count:
            summary[name] = dict(n=int(count), psnr=float(-10*np.log10(max(1.e-12, sq/count))),
                                 similarity=float(sim/count), coverage=float(covered/count),
                                 ok10=float(close/count), alpha=float(mass/count))
    return dict(groups=summary, frames=rows, exterior_false=exterior, predicted=predicted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("binding", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--frames", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(3)
    held = HeldOut(args.capture, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        export = args.out / variant if args.frames else None
        if export:
            export.mkdir()
        metrics = quality(held, Render(args.binding, variant, held.rig), export)
        atomic_write_json(args.out / (variant+".json"), metrics, indent=2)
        print(variant, metrics["groups"]["all"], flush=True)
