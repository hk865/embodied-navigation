"""只读台架传感器。以首帧光心为原点，由激光 ICP 与跨帧平面给出全程位姿。"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from laser_support import fit
from map_refine import refine
from observations import read_laser
from pose_loop import register
from reconstruct import build
from separate_layers import assemble
from surface_adjust import refine as adjust_mesh
from visual_support import aggregate


def register_scans(sensors, root):
    """停稳台架没有运动补偿项。估计端既不知道运动指令，也不知道墙面坐标。"""
    index = load_json(sensors/"index.json")
    keys = [k for k in sorted(index["stamps"]) if int(k) % 5 != 3]
    root.mkdir(parents=True)
    for part in ("laser", "rgb"):
        (root/part).symlink_to((sensors/part).resolve())
    atomic_write_json(root/"training.json", dict(keys=keys, calibration=index["calibration"],
                                                 region=[[-11., -4., -5.], [11., 4., 7.]],
                                                 anchor=np.eye(4).tolist()))
    poses, quality = {}, []
    last = None
    pose = np.eye(4)
    for key in keys:
        scan = read_laser(root, key)
        if last is not None:
            step = register(scan, last, np.eye(4), True)
            pose = pose @ step.T_target_source
            quality.append([step.fitness, step.rmse_m])
        poses[key] = pose.tolist()
        last = scan
    atomic_write_json(root/"chain.json", poses)
    atomic_write_json(root/"icp.json", quality)
    print("扫描配准", len(keys), np.min(quality, axis=0), np.max(quality, axis=0), flush=True)
    refine(root, root/"chain.json", root/"planes.json")
    (root/"photo.json").symlink_to("planes.json")


def reconstruct(sensors, out, name):
    """从台架激光配准和共面约束估计位姿及面板几何。"""
    root = out/"input"
    register_scans(sensors, root)
    base = dict(capture=root, poses=root/"planes.json")
    build(SimpleNamespace(**base, out=out/"field", subset="all", pitch=.026,
                          min_faces=12, sensor="laser", seed=None))
    adjust_mesh(SimpleNamespace(**base, source=out/"field", out=out/"fit", ratio=.30,
                                steps=2, stride=4, continuity=1.))
    folder = out/"models"/name
    fit(root, out/"fit"/"refined.npz", folder, name, None)
    aggregate(root, folder, name)
    assemble(out, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("name")
    reconstruct(**vars(parser.parse_args()))
