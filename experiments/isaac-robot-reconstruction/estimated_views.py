"""固定场景与评分像素，仅切换渲染相机。测量包含定位误差的端到端复现质量。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from appearance_eval import Render, quality
from assessment import HeldOut
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from pose_eval import trajectory


def score(capture, binding, output, estimates, frames, variant="baked"):
    """在相同留出像素上切换估计位姿，评估渲染的端到端误差。"""
    held = HeldOut(capture, 1)
    renderer = Render(binding, variant, held.rig)
    actual = np.stack(list(held.poses.values()))
    for entry in estimates:
        label, path = entry.split("=", 1)
        cameras = load_json(Path(path))
        dest = output/label
        dest.mkdir(parents=True)
        result = quality(held, renderer, dest if frames else None, cameras=cameras)
        result["poses"] = trajectory(np.stack([cameras[k] for k in held.poses]), actual)
        result["inputs"] = dict(variant=variant, poses=sha256_file(Path(path)), map=sha256_file(binding/"binding.json"),
                                reference=sha256_file(capture/"withheld.json"))
        if variant not in ("mesh", "baked", "initial"):
            result["inputs"]["weights"] = sha256_file(binding/variant/"parameters.npz")
        atomic_write_json(dest/"score.json", result, indent=2)
        g = result["groups"]["all"]
        print(label, round(result["poses"]["anchor_rmse_mm"], 3), round(100*g["ok10"], 3),
              round(g["psnr"], 3), round(g["similarity"], 4), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "binding", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("estimates", nargs="+", help="标签=位姿文件")
    cli.add_argument("--frames", action="store_true")
    cli.add_argument("--variant", default="baked", help="烘焙网格、初始圆盘或已拟合的高斯目录名")
    cv2.setNumThreads(2)
    score(**vars(cli.parse_args()))
