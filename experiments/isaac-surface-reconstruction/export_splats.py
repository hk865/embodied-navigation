"""将已训练面元转换为可独立重放的 2DGS 参数包，保持父三角形与权重源文件不变。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from appearance_fit import Disks
from observations import Rig


@torch.no_grad()
def bake(root, mesh, variant, out, training, poses, example, key):
    """导出可独立重放的面元参数，保留父面和权重来源。"""
    info = load_json(root/"binding.json")
    for field, source in (("mesh", mesh), ("training", training), ("poses", poses)):
        if info[field] != sha256_file(source):
            raise ValueError(f"相机或网格版本不同 {field}")
    fit = load_json(root/variant/"fit.json")
    with np.load(mesh) as src, np.load(root/"painted.npz") as painted:
        if not all(np.array_equal(src[k], painted[k]) for k in ("vertices", "faces")):
            raise ValueError("上色前后几何不同")
    if fit["initial"] != sha256_file(root/"disks.npz"):
        raise ValueError("面元与训练初始化不同")
    out.mkdir(parents=True, exist_ok=False)
    disks = Disks(root, fit["variant"])
    disks.restore(root/variant/"parameters.npz")
    arrays = dict(zip(("means", "quats", "scales", "opacity"), disks.state()))
    arrays["color"] = disks.color
    if disks.directional:
        arrays["response"] = disks.response
    data = {k: v.detach().cpu().numpy() for k, v in arrays.items()}
    np.savez(out/"disks.npz", **data)
    rig = Rig(*load_json(training)["calibration"])
    cameras = load_json(poses)
    cameras["example"] = load_json(example)[key]
    views = {k: inverse_transform(np.array(v)).tolist() for k, v in cameras.items()}
    spec = dict(size=[rig.width, rig.height], K=rig.K.tolist(), views=views,
                held_out_key=key, variant=fit["variant"], count=len(data["means"]),
                binding=sha256_file(root/"binding.json"), weights=sha256_file(root/variant/"parameters.npz"),
                disks=sha256_file(out/"disks.npz"))
    atomic_write_json(out/"cameras.json", spec)
    print(out.name, spec["count"], spec["variant"], spec["disks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binding", "mesh", "training", "poses", "example", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()
    bake(args.binding, args.mesh, args.variant, args.output, args.training, args.poses, args.example, args.key)
