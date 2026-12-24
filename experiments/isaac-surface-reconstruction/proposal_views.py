"""仅从指定采集扇区选彩色照片。由实测局部网格的投影形成前景，避免使用仿真标签。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file, load_json
from observations import Training, read_rgb
from surface_mesh import FirstReturn, load


def select(angles, heights, target, center):
    """优先取接近水平同时满足相对视角的机位。相机位置相对物体中心按顺时针计角。"""
    delta = (angles-target+180.) % 360.-180.
    return int(np.argmin(np.square(delta/6.) + np.square((heights-center)/.20)))


def prepare(args):
    """从指定扇区选择实拍图像，并按局部网格投影提取前景。"""
    crop = Training.open(args.subset)
    main = Training.open(args.source)
    details = load_json(args.initial/"model.json")
    if (not set(crop.keys).issubset(main.keys) or list(crop.keys) != details["input_keys"]
            or details["poses"] != sha256_file(args.poses)
            or details["training"] != sha256_file(args.subset/"training.json")
            or load_json(args.mesh.parent/"adjust.json")["source"] != sha256_file(args.initial/"surface.npz")):
        raise ValueError("补全输入与实际拟合帧、几何或轨迹不一致")
    poses = crop.poses(args.poses)
    measured = load(args.mesh)
    index = FirstReturn(measured)
    positions = poses[:, :3, 3]
    center = (measured.vertices.max(0)+measured.vertices.min(0))*.5
    f = poses[:, :2, 2]
    angle = np.degrees(np.arctan2(f[:, 0], -f[:, 1]))
    views = {"mono": 0.}
    if args.layout == "pair":
        views.update(front=45., left=-45.)
    else:
        views.update(front=0., left=-90., right=90.)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for name, direction in views.items():
        i = select(angle, positions[:, 2], direction, center[2]+.22)
        pose, key = poses[i], crop.keys[i]
        image = read_rgb(args.source, key)
        _, faces, _ = index.cast(pose, crop.rig.rays())
        foreground = (faces.reshape(image.shape[:2]) >= 0).astype(np.uint8)
        alpha = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        masked = np.dstack([image[:, :, ::-1]*alpha[:, :, None], alpha*255])
        filename = out/(name+".png")
        if not cv2.imwrite(str(filename), masked):
            raise OSError(filename)
        rows[name] = dict(key=key, angle=float(angle[i]), z=float(positions[i, 2]), mask=int(alpha.sum()),
                          rgb=sha256_file(args.source/"rgb"/(key+".png")), file=sha256_file(filename))
    summary = dict(views=rows, training=details["training"], poses=details["poses"], mesh=sha256_file(args.mesh))
    atomic_write_json(out/"selections.json", summary, indent=2)
    print({k: [v["key"], round(v["angle"], 3), round(v["z"], 3)] for k, v in rows.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "subset", "initial", "mesh", "poses", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--layout", choices=["pair", "triple"], required=True)
    args = parser.parse_args()
    prepare(args)
