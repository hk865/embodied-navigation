"""已知网格上的视角相关重投影。保留首交几何，用邻近观测恢复反射和纹理。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from appearance_eval import Render, quality
from assessment import HeldOut
from bind_disks import gpu
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from observations import Training, read_rgb


class ViewBank:
    """只缓存训练帧、估计的曝光位姿和网格首交距离。投影时不读目标图像。"""

    def __init__(self, capture, binding, poses):
        meta = load_json(binding/"binding.json")
        if meta["poses"] != sha256_file(poses) or meta["training"] != sha256_file(capture/"training.json"):
            raise ValueError("纹理投影使用的曝光轨迹或观测集与可见性缓存不一致")
        train = Training.open(capture, meta["subset"])
        self.rig = train.rig
        self.poses = train.poses(poses)
        self.data = torch.empty((len(train.keys), 4, train.rig.height, train.rig.width), device="cuda")
        for i, key in enumerate(train.keys):
            image = read_rgb(capture, key)
            depth = cv2.imread(str(binding/"visibility"/(key+".png")), -1)
            # 缓存的距离来自拟合网格。用米作为后续遮挡检验单位。
            self.data[i, :3] = gpu(image.transpose(2, 0, 1))/255.
            self.data[i, 3] = gpu(depth.astype(np.float32))*.001

    def nearby(self, pose, count):
        """按视点距离与视轴夹角联合选择相邻观测。"""
        dist = np.linalg.norm(self.poses[:, :3, 3]-pose[:3, 3], axis=1)
        angle = np.linalg.norm(self.poses[:, :3, 2]-pose[:3, 2], axis=1)
        return np.argsort(dist+1.25*angle)[:count]

    @torch.no_grad()
    def reproject(self, pose, rays, depth, atlas, count):
        """依据首交深度重投影邻近观测，返回颜色和有效支持。"""
        selected = self.nearby(pose, count)
        sources = gpu(self.poses[selected])
        frames = self.data[torch.as_tensor(selected, device="cuda")]
        matrix = gpu(pose)
        camera = self.rig
        scale = gpu([2*camera.focal/camera.width, 2*camera.focal/camera.height])
        origin = matrix[:3, 3]
        view = gpu(rays.reshape(-1, 3)) @ matrix[:3, :3].T
        z = gpu(depth.ravel())
        result = gpu(atlas.reshape(-1, 3))
        support = torch.empty_like(z)
        for start in range(0, len(z), 65536):
            part = slice(start, start+65536)
            xyz = view[part]*z[part, None]
            offset = xyz[None]+(origin-sources[:, :3, 3])[:, None, :]
            local = offset @ sources[:, :3, :3]
            d = local[:, :, 2]
            grid = local[:, :, :2]*scale/d[:, :, None].clamp_min(.1)
            sample = F.grid_sample(frames, grid[:, None], align_corners=False)[:, :, 0].transpose(1, 2)
            # 比较投影点与源视角首交，轮廓处不允许从另一面借色。
            delta = (d-sample[:, :, 3]).abs()
            inside = (grid.abs().amax(2) < .992) & (z[part] > .1) & (d > .1)
            accepted = inside & (delta < .012+d*.009)
            # 分辨率相同的邻近视线更能复现镜面响应。相差过大时退回静态图集。
            direction = (F.normalize(offset, dim=2)-F.normalize(xyz, dim=1)[None]).square().sum(2)
            ratio = (d/z[part].clamp_min(.1)).clamp_min(.01)
            angle = direction/.015 + torch.log(ratio).square()/.36
            weights = torch.where(accepted, torch.exp(-angle)/(1.+(delta/.008).square()), 0.)
            total = weights.sum(0)
            base = .08
            result[part] = (base*result[part]+(weights[:, :, None]*sample[:, :, :3]).sum(0))/(base+total[:, None])
            support[part] = total/(base+total)
        return result.reshape(atlas.shape).cpu().numpy(), support.reshape(depth.shape).cpu().numpy()


class Projected:
    """在已知网格上叠加随视角变化的实拍纹理。"""
    def __init__(self, binding, bank, rig, count):
        self.bank, self.count = bank, count
        self.mesh = Render(binding, "baked", rig)
        self.log = []

    def image(self, pose):
        """返回指定机位的颜色、首交深度和覆盖权重。"""
        atlas, depth, alpha = self.mesh.image(pose)
        image, weights = self.bank.reproject(pose, self.mesh.rays, depth, atlas, self.count)
        self.log.append(dict(supported=int((weights > .5).sum()), pixels=weights.size))
        return image, depth, alpha


def evaluate(capture, binding, poses, output, groups, count, frames):
    """按留出视角组评估重投影纹理的覆盖与图像误差。"""
    started = time.perf_counter()
    cv2.setNumThreads(2)
    bank = ViewBank(capture, binding, poses)
    torch.cuda.synchronize()
    print("训练帧缓存", len(bank.poses), time.perf_counter()-started, flush=True)
    for label in groups:
        folder, source = label.split("=", 1)
        name, sep, camera = source.partition(":")
        held = HeldOut(Path(name), 1)
        render = Projected(binding, bank, held.rig, count)
        path = output/folder
        path.mkdir(exist_ok=False, parents=True)
        start = time.perf_counter()
        cameras = load_json(Path(camera)) if sep else None
        report = quality(held, render, path if frames else None, cameras=cameras)
        report["render"] = dict(count=count, support=render.log, seconds=time.perf_counter()-start,
                                poses=sha256_file(poses), binding=sha256_file(binding/"binding.json"),
                                peak_bytes=torch.cuda.max_memory_allocated(),
                                camera=sha256_file(Path(camera)) if sep else sha256_file(held.root/"withheld.json"))
        atomic_write_json(path/"quality.json", report, indent=2)
        print(folder, report["groups"]["all"], report["render"]["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "binding", "poses", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("groups", nargs="+", help="名称=评分目录，可追加冒号和单独估计的相机位姿文件")
    cli.add_argument("--count", type=int, default=12)
    cli.add_argument("--frames", action="store_true")
    evaluate(**vars(cli.parse_args()))
