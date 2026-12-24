"""按固定区域和选定的传感器证据提取初始网格，主结果保留全部输入索引。"""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file

from fusion import Grid, extract, projective_field
from laser_field import laser_surface
from observations import Training
from surface_mesh import compact, save


def build(args):
    """按指定区域融合传感器证据，提取初始网格并记录输入索引。"""
    cv2.setNumThreads(2)
    started = time.perf_counter()
    train = Training.open(args.capture, args.subset)
    path = args.poses
    poses = train.poses(path)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    grid = Grid.make(train.region, args.pitch)
    if args.sensor == "laser":
        if args.seed is not None:
            raise ValueError("雷达不使用深度图扰动")
        field, support = laser_surface(grid, train, poses)
        valid = support >= .64
    else:
        field, support = projective_field(grid, train, poses, args.seed, args.sensor)
        valid = support >= 2
    pts, faces = extract(grid, field, valid)
    mesh = compact(pts, faces, args.min_faces)
    save(out / "surface.npz", mesh)
    info = dict(sensor=args.sensor, seed=args.seed, subset=args.subset, pitch=grid.pitch,
                min_faces=args.min_faces, grid=grid.shape, input_keys=train.keys, region=train.region.tolist(),
                training=sha256_file(train.root / "training.json"), poses=sha256_file(path),
                support=int(np.count_nonzero(valid)), extracted=int(len(faces)),
                vertices=mesh.num_vertices, faces=mesh.num_faces, time_s=time.perf_counter()-started)
    atomic_write_json(out / "model.json", info, indent=2)
    print(args.sensor, info["faces"], round(info["time_s"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sensor", choices=["laser", "uniform", "weighted", "screened"], required=True)
    parser.add_argument("--pitch", type=float, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--min-faces", type=int, default=16)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--subset", choices=["all", "sparse", "outage"], default="all")
    build(parser.parse_args())
