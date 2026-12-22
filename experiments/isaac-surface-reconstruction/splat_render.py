"""重放已固化到世界坐标系的表面高斯。需要 CUDA、PyTorch、gsplat、NumPy 和 Pillow。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gsplat.rendering import rasterization_2dgs


def render(view, K, width, height, means, quats, scales, opacity, color, response=None,
           *, depth=False, median=False):
    """拟合与独立重放共用完全相同的光栅化与视角响应。"""
    if response is not None:
        origin = -(view[:3, :3].T @ view[:3, 3])
        direction = torch.nn.functional.normalize(means-origin, dim=1)
        color = color + .65*(response.tanh()*direction[:, None, :]).sum(2)
    result = rasterization_2dgs(means, quats, scales, opacity, color.sigmoid()[None],
                                view[None], K[None], width, height,
                                near_plane=.085, far_plane=55.,
                                render_mode="RGB+ED" if depth else "RGB")
    if median:
        return result[0][0], result[1][0], result[5][0, :, :, 0]
    return result[0][0], result[1][0]


@torch.no_grad()
def replay(folder, key, camera=None):
    """读取世界到相机的变换，支持外部指定相机姿态及针孔模型。"""
    spec = json.loads((camera or (folder/"cameras.json")).read_text(encoding="utf-8"))
    width, height = spec["size"]
    view = torch.as_tensor(spec["views"][key], device="cuda", dtype=torch.float32)
    K = torch.as_tensor(spec["K"], device="cuda", dtype=torch.float32)
    with np.load(folder/"disks.npz", allow_pickle=False) as data:
        params = {name: torch.as_tensor(data[name], device="cuda") for name in data.files}
    pixels, alpha = render(view, K, width, height, **params, depth=True)
    z = pixels[:, :, 3].cpu().numpy()
    packed = torch.cat([pixels[:, :, :3], alpha], dim=2).clamp(0., 1.)
    return np.rint(packed.cpu().numpy()*255.).astype(np.uint8), z


if __name__ == "__main__":
    from PIL import Image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("image", type=Path, help="输出黑底 RGB 图片")
    parser.add_argument("--camera", type=Path, help="包含世界到相机矩阵的 JSON")
    parser.add_argument("--key", default="example")
    parser.add_argument("--depth", type=Path, help="另存期望深度和不透明度到 NPZ")
    args = parser.parse_args()
    rgba, z = replay(args.folder, args.key, args.camera)
    Image.fromarray(rgba[:, :, :3]).save(args.image)
    if args.depth:
        np.savez_compressed(args.depth, expected_depth=z, alpha=rgba[:, :, 3])
