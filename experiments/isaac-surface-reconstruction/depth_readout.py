"""在完全相同的实测视角比较高斯累计深度、透射中值和几何首交。"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json
from appearance_eval import Render
from assessment import HeldOut, scores
from bind_disks import gpu


@torch.no_grad()
def compare(held, renderer):
    """在相同像素比较累计深度、透射中值和几何首交。"""
    summary, count = defaultdict(list), defaultdict(int)
    for key, t in held.poses.items():
        pose = np.asarray(t)
        target, groups = held.view(key, pose)
        render, alpha, median = renderer.disks.draw(gpu(inverse_transform(pose)), renderer.K,
                                                   held.rig.width, held.rig.height, depth=True, median=True)
        valid = alpha[:, :, 0].cpu().numpy() >= .5
        for name, d in (("expected", render[:, :, 3]), ("median", median)):
            z = d.cpu().numpy()
            for section in ("all", "edge", "interior"):
                roi = groups[section]
                label = name+"_"+section
                summary[label].append((z-target)[valid & roi & (z > 0)])
                count[label] += roi.sum()
    return {k: scores(np.concatenate(v), count[k]) for k, v in summary.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("binding", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variants", nargs="+")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    held = HeldOut(args.capture, 1)
    result = {}
    for kind in args.variants:
        row = compare(held, Render(args.binding, kind, held.rig))
        print(kind, {k: round(v["ok10"]*100, 2) for k, v in row.items()}, flush=True)
        result[kind] = row
    atomic_write_json(args.out, result, indent=2)
