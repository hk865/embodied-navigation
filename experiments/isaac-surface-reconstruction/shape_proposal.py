"""用本地权重生成独立候选。适配器限制并发，构造几何时没有评价集入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.completion_align import (
    Hunyuan3DCompletionBackend,
)
from surface_mesh import load, save


def infer(args):
    """通过本地适配器串行生成候选，避免并发占用模型资源。"""
    root = args.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    meta = load_json(args.selections)
    if meta["mesh"] != sha256_file(args.measured):
        raise ValueError("前景掩码使用了不同网格")
    cmd = [sys.executable, "-B", str(Path(__file__).with_name("generate_shape.py").resolve()),
           "{image}", "{output_obj}", str(args.model.resolve()), "--input", args.input,
           "--memory", "{vram_budget_gb}", "--seed", str(args.seed)]
    engine = Hunyuan3DCompletionBackend(mode="external_cli", cli_template=cmd, obj_up_axis="Y",
                                      vram_budget_gb=12., timeout_s=1200.)
    measured = load(args.measured)
    try:
        result = engine.complete(observed_points_world=measured.vertices, image_path=args.selections,
                                 work_dir=root)
    except subprocess.CalledProcessError as err:
        (root/"inference.log").write_text((err.stdout or "")+(err.stderr or ""), encoding="utf-8")
        print((err.stderr or "")[-1800:], file=sys.stderr)
        raise
    info = load_json(next(root.glob("completion-*/generation.json")))
    output = root/"canonical.npz"
    save(output, result.canonical_mesh)
    report = dict(backend=result.backend_name, mesh=meta["mesh"], selections=meta,
                  canonical=sha256_file(output), seconds=result.elapsed_s,
                  dimensions=np.asarray(result.estimated_extent_lwh_m).tolist(), inference=info)
    print(report["backend"], args.seed, report["dimensions"], info["peak_reserved"], info["seconds"], flush=True)
    atomic_write_json(root/"proposal.json", report, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "selections", "measured", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--input", choices=["mono", "multi"], required=True)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    infer(args)
