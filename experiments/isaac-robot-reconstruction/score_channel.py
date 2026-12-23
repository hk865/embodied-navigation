"""独立的物理评分通道。校正随车测距读出轴，保留原始数据，核对同时刻停稳复拍。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from assessment import scores
from observations import Training, read_depth
from render_clock import align, wire_ticks, write_survey
from robot_stream import key, write_beams
from shutter import exposure_pose, convert_depth
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS,
)


def assemble(evaluation, survey, sensors, *, compare_replay=True):
    """把留出测距转到曝光轴。仅已做独立复拍的实验才另算复拍残差。"""
    original = evaluation/"held"
    replay = evaluation/"blend"
    target = evaluation/"synchronized"
    target.mkdir()
    for name in ("training.json", "rgb"):
        (target/name).symlink_to((original/name).resolve())
    for name in ("depth", "laser"):
        (target/name).mkdir()
    training = Training.open(original)
    rays = training.rig.rays()
    with np.load(evaluation/"truth.npz") as truth:
        camera, history = truth["camera"], truth["history"]
    data = dict(np.load(survey/"stream.npz"))
    transforms = camera @ data["T_cb"]
    ends = wire_ticks(data["stamp_ns"])
    ticks = ends+COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS
    check = load_json(replay/"withheld.json") if compare_replay else None
    poses, beams, comparisons = {}, {}, []
    total = 0
    for i in data["test"]:
        k = key(i)
        pose = exposure_pose(camera, i)
        if compare_replay:
            np.testing.assert_allclose(pose, check[k], rtol=0., atol=1.e-10)
        z = convert_depth(read_depth(original, k), rays, pose, camera[i])
        if not cv2.imwrite(str(target/"depth"/(k+".png")), np.rint(z*1000.).astype(np.uint16)):
            raise OSError(f"深度写入失败 {k}")
        if compare_replay:
            reference = read_depth(replay, k)
            total += int((reference > 0).sum())
            mask = (reference > 0) & (z > 0)
            comparisons.append(z[mask]-reference[mask])
        with np.load(sensors/"raw"/f"{ends[i]}.npz") as raw:
            sweep = align(raw, i, ticks, transforms, data["lever"], history @ data["T_cb"])
        write_beams(target/"laser"/(k+".npz"), data["T_cb"], sweep.points_lidar, sweep.ray_origins_lidar)
        beams[k] = camera[i].tolist()
        poses[k] = pose.tolist()
    atomic_write_json(target/"config.json", dict(instances=False, laser_poses="beam_poses.json"))
    atomic_write_json(target/"withheld.json", poses)
    atomic_write_json(target/"beam_poses.json", beams)
    if compare_replay:
        metrics = scores(np.concatenate(comparisons), total)
        atomic_write_json(target/"replay.json", metrics, indent=2)
        print(metrics)


def reference_control(evaluation, survey, sensors):
    """位姿来源的隔离上界。沿用实收的原始量程，只替换渲染关键点位姿。"""
    with np.load(evaluation/"truth.npz") as truth:
        camera, history = truth["camera"], truth["history"]
    data = dict(np.load(survey/"stream.npz"))
    ends = wire_ticks(data["stamp_ns"])
    write_survey(sensors, survey/"trajectory", evaluation/"ideal", "reference_knots", data, ends,
                 COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS, camera @ data["T_cb"], history @ data["T_cb"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "survey", "sensors"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--control", action="store_true")
    args = vars(cli.parse_args())
    operation = reference_control if args.pop("control") else assemble
    operation(**args)
