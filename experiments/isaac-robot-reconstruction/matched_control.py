"""取相同的实际量程、相机、取帧和首个估计光心，重跑原有逐扫配准与两轮运动修正。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from exposure_scan import prepare
from observations import Training
from plane_feedback import compare
from pose_loop import solve
from robot_stream import write_beams
from sweep_alignment import compensate


def register(dest):
    """先估顺序与回访边，再联合平面和里程计优化。"""
    observations = Training.open(dest)
    report = solve(observations, dest)
    atomic_write_json(dest/"graph.json", report, indent=2)
    print(report, flush=True)
    compare(observations, dest, controls=False)


def estimate(source, dest, sensors=None):
    """两组都不用首帧以后的全局位姿先验。原始组直接从录包按真实外参重建激光束。"""
    info = load_json(source/"training.json")
    clock = load_json(source/"clock.json")
    info["anchor"] = load_json(source/"exposure.json")[info["keys"][0]]
    stamps = {k: [clock["frames"][k][0]]*2 for k in info["keys"]}
    if sensors is None:
        prepare(source, dest, query=False)
    else:
        (dest/"laser").mkdir(parents=True)
        (dest/"rgb").symlink_to((source/"rgb").resolve(strict=True))
        with np.load(source.parent/"stream.npz") as stream:
            camera, offset = stream["T_cb"], stream["lever"]
        sweeps = {}
        for key, (end, _) in stamps.items():
            with np.load(sensors/"raw"/f"{end}.npz") as packet:
                points = packet["xyz"]
                sweeps[key] = [int(packet["start"]), len(points)]
                write_beams(dest/"laser"/(key+".npz"), camera, points, np.broadcast_to(offset, points.shape),
                            None, offset=packet["t"], channel=packet["ring"], raw_index=np.arange(len(points)))
        atomic_write_json(dest/"sweeps.json", sweeps)
    atomic_write_json(dest/"training.json", info)
    atomic_write_json(dest/"stamps.json", stamps)
    register(dest)
    if sensors is not None:
        previous = dest
        for name in ("local", "repeated"):
            current = dest.parent/name
            compensate(dest, previous/"thin.json", current, 13)
            register(current)
            previous = current


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--sensors", type=Path, help="从原始量程开始，不提供 IMU 与 SLAM 的扫内补偿")
    cv2.setNumThreads(3)
    estimate(**vars(cli.parse_args()))
