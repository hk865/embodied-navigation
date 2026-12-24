"""按视锥、入射方向与遮挡物分解留出雷达束和光轴像素的评价差异。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from assessment import HeldOut, scores
from observations import inside, read_laser
from surface_mesh import FirstReturn, load


def evaluate(capture, mesh):
    """按视锥、入射方向和遮挡拆分激光与深度评测差异。"""
    held = HeldOut(capture, 1)
    index = {v: k.split("/")[2] if k.startswith("/Root/") else "unknown"
             for k, v in load_json(capture/"labels.json").items()}
    bvh = FirstReturn(load(mesh))
    counts = defaultdict(int)
    values = defaultdict(list)
    foreground = Counter()
    total_overlap = 0
    rig = held.rig
    for key, t in held.poses.items():
        pose = np.asarray(t)
        target, groups = held.view(key, pose)
        pts = read_laser(capture, key)
        distance = np.linalg.norm(pts, axis=1)
        roi = inside(transform_points(pose, pts), held.region)
        depth, _, _ = bvh.cast(pose, pts/distance[:, None])
        gap = depth-distance
        ratio = pts[:, 2]/distance
        uv = np.floor(rig.camera.project(pts)).astype(int)
        fov = (ratio > 0.) & (uv >= 0).all(1) & (uv < [rig.width, rig.height]).all(1)
        u, v = np.clip(uv, [0, 0], [rig.width-1, rig.height-1]).T
        image = target[v, u]
        common = fov & (image > 0)
        same = common & (np.abs(image - pts[:, 2]) <= .02)
        total_overlap += int(common.sum())
        large = common & (np.abs(image - pts[:, 2]) > 1.)
        ids = cv2.imread(str(capture / "instances" / (key+".png")), -1)[v[large], u[large]]
        foreground.update(index[x] for x in ids)
        subset = dict(all=roi, fov=roi & fov, outside=roi & ~fov, same=roi & same,
                      discordant=roi & common & ~same, unavailable=roi & fov & ~common,
                      edge=roi & common & groups["edge"][v, u],
                      interior=roi & common & groups["interior"][v, u])
        for name, valid in subset.items():
            counts[name] += valid.sum()
            values[name].append(gap[valid & (depth > 0)])
        counts["axial"] += (roi & fov).sum()
        values["axial"].append((gap*ratio)[roi & fov & (depth > 0)])
    return dict(relative_to_laser={k: scores(np.concatenate(v), counts[k]) for k, v in values.items()},
                projected=total_overlap, over_one_meter=sum(foreground.values()),
                optical_prim_over_one_meter=dict(foreground.most_common()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    result = evaluate(args.capture, args.mesh)
    atomic_write_json(args.out, result, indent=2)
    print({k: (v["n"], round(v["ok10"], 4)) for k, v in result["relative_to_laser"].items()})
    print(result["over_one_meter"], result["projected"], list(result["optical_prim_over_one_meter"].items())[:6])
