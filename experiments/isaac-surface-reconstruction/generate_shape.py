"""供项目补全适配器串行调用的本地形状推断。输入只包含可见扇区抠出的图片和本地冻结权重。"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from surface_mesh import compact, simplify, save


def generate(args):
    """用本地冻结权重从指定可见图像生成独立形状候选。"""
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    views = load_json(args.selections)["views"]
    names = ["mono"] if args.input == "mono" else [k for k in ("front", "left", "right") if k in views]
    shots = {}
    for name in names:
        path = args.selections.parent/(name+".png")
        if sha256_file(path) != views[name]["file"]:
            raise ValueError(f"输入图像有改动 {name}")
        shots[name] = Image.open(path).convert("RGBA")
    image = shots["mono"] if args.input == "mono" else shots
    mem = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., args.memory*1.e9/mem))
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    weights = args.model/"model.fp16.safetensors"
    cfg = args.model/"config.yaml"
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        str(weights), str(cfg), device="cuda", dtype=torch.float16, use_safetensors=True)
    torch.cuda.synchronize()
    init = time.perf_counter()
    with torch.no_grad():
        obj = pipe(image=image, num_inference_steps=50, octree_resolution=320, num_chunks=8000,
                   output_type="trimesh", generator=torch.manual_seed(args.seed))[0]
    torch.cuda.synchronize()
    end = time.perf_counter()
    mesh = compact(np.asarray(obj.vertices, np.float32), np.asarray(obj.faces, np.int32), 4)
    save(args.output.parent/"original.npz", mesh)
    reduced = simplify(mesh, min(1., 18000./mesh.num_faces)) if mesh.num_faces > 18000 else mesh
    with args.output.open("w", encoding="ascii") as out:
        np.savetxt(out, reduced.vertices, fmt="v %.9f %.9f %.9f")
        np.savetxt(out, reduced.faces+1, fmt="f %d %d %d")
    info = dict(input=args.input, source=sha256_file(args.selections), keys=[views[k]["key"] for k in names],
                seed=args.seed, steps=50, resolution=320, config=sha256_file(cfg), weights=sha256_file(weights),
                span=np.ptp(mesh.vertices, axis=0).tolist(), output=sha256_file(args.output),
                faces=mesh.num_faces, compressed=reduced.num_faces, seconds=end-init, init=init-start,
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    atomic_write_json(args.output.parent/"generation.json", info, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selections", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--input", choices=["mono", "multi"], required=True)
    parser.add_argument("--memory", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    generate(args)
