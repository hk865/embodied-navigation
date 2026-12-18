"""在冻结实扫方向上重新投射虚拟场景。传感器输入与运动标签独立存储。"""
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from embodied_navigation.perception.dynamic_slam_ablation import (
    _ray_aabb_intersect, _ray_static_scene_dist,
)
from prepare import write


def directions(path):
    with path.open("rb") as f:
        for _ in range(40):
            _, x, y, z, n = struct.unpack("<4dI", f.read(36))
            points = np.frombuffer(f.read(n * 24), "<f8").reshape(n, 3) - [x, y, z]
            yield points / np.linalg.norm(points, axis=1)[:, None]


def actor(case, t):
    if case == "wall":
        return [1.8 + .12*t, 2.58, .9], [.26, .16, .9], True
    if case == "cross":
        return [2.4, -2.2 + 1.1*t, .91], [.22, .28, .91], True
    if case == "restart":
        return [2.4, -1.2 + 1.1*max(0., t-1.5), .91], [.22, .28, .91], t > 1.5
    if case == "column":
        return [2.4, -.7, 1.], [.04, .04, 1.], False
    return None


def generate(root, case, seed, jitter, live):
    rng = np.random.default_rng(seed)
    motion_rng = np.random.default_rng(1000+seed)
    token = root / f"{case}_{seed}_{jitter}"
    labels = []
    with token.with_suffix(".bin").open("xb") as f:
        for i, ray in enumerate(live):
            t = i / 10.
            o = np.array([t*.36, 0, 1.2])
            origins = np.broadcast_to(o, ray.shape)
            if case == "weak":
                distance = np.minimum(2.8/np.maximum(abs(ray[:, 1]), 1e-9),
                                      1.2/np.maximum(abs(ray[:, 2]), 1e-9))
            else:
                distance = _ray_static_scene_dist(origins, ray)
            label = np.zeros(len(ray), np.uint8)
            obstacle = actor(case, t)
            if obstacle:
                center, size, moving = obstacle
                size = np.asarray(size)
                hit = _ray_aabb_intersect(origins, ray, center-size, center+size)
                label[hit < distance] = 1 if moving else 2
                distance = np.minimum(hit, distance)
            keep = (.5 < distance) & (distance < 18.)
            distance = distance[keep] + rng.normal(0., .008, keep.sum())
            xyz = ray[keep] * distance[:, None]
            if jitter:
                o += motion_rng.normal(0., .015, 3)
                xyz = Rotation.from_rotvec(motion_rng.normal(0., np.deg2rad(.2), 3)).apply(xyz)
            write(f, t, o, xyz + o)
            labels.extend(label[keep][::2])
    np.array(labels, np.uint8).tofile(token.with_suffix(".labels"))


if __name__ == "__main__":
    data = Path(sys.argv[1])
    front = "--front" in sys.argv[2:]
    destination = (data / "facing" if front else data) / "synthetic"
    destination.mkdir()
    rays = list(directions(data/"real.bin"))
    if front:
        rays = [r * np.array([-1., -1., 1.]) for r in rays]
    for scene in ("static", "wall", "cross", "restart", "column", "weak"):
        for trial in (31, 53, 79):
            for perturbed in (0, 1):
                generate(destination, scene, trial, perturbed, rays)
