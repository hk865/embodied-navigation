"""在固定姿态和固定网格上拟合 2DGS。切平面中心只在原始父面内移动。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from bind_disks import gpu
from observations import Training, read_rgb
from surface_mesh import load
from splat_render import render


class Disks(nn.Module):
    """保存依附父三角形的面元参数，限制中心在父面内移动。"""
    def __init__(self, root, variant):
        super().__init__()
        mesh = load(root/"painted.npz")
        with np.load(root/"disks.npz") as d:
            self.triangles = gpu(mesh.vertices[mesh.faces[d["parent"]]])
            self.bary = gpu(d["bary"]).clamp_min(.0001).log()
            self.quats = gpu(d["quaternion"])
            self.radius = gpu(d["radius"])[:, None]
            self.known = gpu(d["views"] > 0)
            initial = gpu(d["rgb"])
        self.color = nn.Parameter(torch.logit(initial.clamp(.008, .992)))
        self.opacity = nn.Parameter(torch.full_like(self.known, 1.55))
        self.sizes = nn.Parameter(torch.zeros_like(initial[:, :2]))
        self.shift = nn.Parameter(torch.zeros_like(initial))
        self.variant = variant
        self.directional = variant in ("view", "view_range")
        if self.directional:
            self.response = nn.Parameter(torch.zeros((*initial.shape, 3), device="cuda"))

    def parameters_by_role(self):
        """按优化职责分组可学习参数。"""
        groups = [dict(params=[self.color], lr=.075)]
        if self.variant != "color":
            groups.extend([dict(params=[self.opacity], lr=.045), dict(params=[self.sizes], lr=.025),
                           dict(params=[self.shift], lr=.025)])
        if self.directional:
            groups.append(dict(params=[self.response], lr=.021))
        return groups

    def state(self):
        """将参数还原为中心、旋转、尺度和可见支持约束下的不透明度。"""
        coeff = torch.softmax(self.bary + self.shift, dim=1)
        means = (self.triangles * coeff[:, :, None]).sum(1)
        scales = self.radius*torch.exp(.81*torch.tanh(self.sizes))
        scales = torch.cat([scales, self.radius], dim=1)
        return means, self.quats, scales, self.known*self.opacity.sigmoid()

    def draw(self, view, K, width, height, *, depth=False, median=False):
        """按指定相机与分辨率渲染当前面元。"""
        response = self.response if self.directional else None
        return render(view, K, width, height, *self.state(), self.color, response,
                      depth=depth, median=median)

    def penalty(self):
        """计算面元几何与外观偏离先验的正则代价。"""
        cost = .0005*(self.shift**2).mean() + .0004*(self.sizes**2).mean()
        if self.directional:
            cost += .0005*self.response.square().mean()
        return cost

    def save(self, path):
        """将可学习参数从设备转为独立的数组存档。"""
        np.savez(path, **{k: v.detach().cpu().numpy() for k, v in self.named_parameters()})

    def restore(self, path):
        """从参数存档恢复当前面元，保留原有父面绑定。"""
        with torch.no_grad(), np.load(path) as params:
            for key, tensor in self.named_parameters():
                tensor.copy_(gpu(params[key]))


def training_images(train, root, poses):
    """仅使用由初始网格渲染出的轮廓作为拟合范围。低重叠像素不按背景监督。"""
    cameras, frames, depths = [], [], []
    for key, pose in zip(train.keys, poses):
        img = read_rgb(train.root, key)
        predicted = cv2.imread(str(root/"visibility"/(key+".png")), -1)
        mask = (predicted > 0).astype(np.uint8)
        frames.append(np.dstack([img, mask]))
        depths.append(predicted)
        cameras.append(inverse_transform(pose))
    return (torch.as_tensor(np.stack(frames), device="cuda"), gpu(np.stack(cameras)),
            torch.as_tensor(np.stack(depths), device="cuda"))


def train_disks(args):
    """在固定位姿与网格上拟合面元，记录资源消耗与输入摘要。"""
    cv2.setNumThreads(2)
    torch.manual_seed(23)
    rng = np.random.default_rng(23)
    params = load_json(args.binding/"binding.json")
    train = Training.open(args.capture, params["subset"])
    if (params["training"] != sha256_file(train.root/"training.json") or
            params["poses"] != sha256_file(args.poses)):
        raise ValueError("输入或轨迹已改变，需要重新计算可见性")
    directory = args.binding / args.name
    directory.mkdir(exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    model = Disks(args.binding, args.variant)
    optimizer = torch.optim.Adam(model.parameters_by_role(), fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs*len(train.keys), eta_min=.003)
    frames, cameras, depths = training_images(train, args.binding, train.poses(args.poses))
    K = gpu(train.rig.K)
    torch.cuda.synchronize()
    trace = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        costs = []
        for idx in rng.permutation(len(train.keys)):
            model.zero_grad(set_to_none=True)
            rgba = frames[idx].float()
            rgb, mask = rgba[:, :, :3]/255., rgba[:, :, 3:]
            constrain = args.variant in ("range", "view_range")
            render, alpha = model.draw(cameras[idx], K, train.rig.width, train.rig.height, depth=constrain)
            diff = render[:, :, :3]-rgb
            photo = torch.sqrt(diff.square()+.0001) + diff.square()
            body = (photo.mean(2, keepdim=True)+.14*(1.-alpha))
            if constrain:
                gap = render[:, :, 3] - depths[idx].float()*.001
                body += .0075*torch.log1p((gap[:, :, None]/.005)**2)
            loss = ((body*mask + .15*alpha*(1.-mask)).sum() / mask.sum().clamp_min(1000.)
                    + model.penalty())
            loss.backward()
            optimizer.step()
            schedule.step()
            costs.append(loss.detach())
        loss = float(torch.stack(costs).mean())
        if not np.isfinite(loss):
            raise ValueError("外观优化损失出现非有限值")
        report = dict(epoch=epoch+1, loss=loss, seconds=time.perf_counter()-start)
        print(report, flush=True)
        trace.append(report)
    model.save(directory/"parameters.npz")
    atomic_write_json(directory/"fit.json", dict(trace=trace, variant=args.variant, seed=23,
                      n=len(train.keys), peak_bytes=torch.cuda.max_memory_allocated(),
                      initial=sha256_file(args.binding/"disks.npz")), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("binding", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--variant", choices=["color", "surface", "view", "range", "view_range"], default="surface")
    train_disks(parser.parse_args())
