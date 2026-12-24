"""只用估计位姿、测得 IMU 与扫描证书重算 RTX 的观测时刻。在原生输出之外做仿真专项对照。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import load_json, atomic_write_json
from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS

from embodied_navigation.localization_mapping.continuous_surface.inertial import (
    advance_imu,
    zero_end_speed_offset,
    at_render_knots,
)
from embodied_navigation.localization_mapping.continuous_surface.observations import align, exposure_pose, wire_ticks

from robot_stream import key, table, write_beams
from inertial_support import smooth_motion
from initial_motion import before_first

__all__ = (
    "advance_imu", "align", "at_render_knots", "build", "wire_ticks", "write_survey",
    "zero_end_speed_offset",
)


def build(sensors, survey, out, stage, subset, clock, initial):
    """按选定时钟重算估计位姿与逐束观测的对应。"""
    data = dict(np.load(survey/"stream.npz"))
    ends = wire_ticks(data["stamp_ns"])
    phase = COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS if clock != "header" else 0
    poses = data[stage]
    if phase:
        with np.load(sensors/"imu.npz") as imu:
            poses = at_render_knots(ends, poses, imu["stamp_ns"], imu["samples"], phase)
            if clock == "inertial":
                poses = smooth_motion(ends+phase, poses, imu["stamp_ns"], imu["samples"])
    history = None
    if initial == "imu":
        with np.load(sensors/"imu.npz") as imu:
            history = before_first(ends+phase, poses, imu["stamp_ns"], imu["samples"])
    write_survey(sensors, survey/subset, out, stage, data, ends, phase, poses, history)


def write_survey(sensors, train, out, stage, data, ends, phase, poses, history=None):
    """保存指定阶段的射线、位姿与建图帧索引。"""
    ticks = ends+phase
    keys = load_json(train/"training.json")["keys"]
    indices = np.array(list(map(int, keys)))
    out.mkdir(parents=True, exist_ok=False)
    for name in ("training.json", "rgb"):
        (out/name).symlink_to((train/name).resolve())
    (out/"laser").mkdir()
    cameras = poses @ np.linalg.inv(data["T_cb"])
    atomic_write_json(out/"camera.json", table(indices, cameras))
    sequence = cameras if history is None else np.concatenate([history @ np.linalg.inv(data["T_cb"]), cameras])
    begin = len(sequence)-len(cameras)
    images = {key(i): exposure_pose(sequence, begin+i).tolist() for i in indices} if phase else table(indices, cameras)
    atomic_write_json(out/"exposure.json", images)
    np.savez(out/"path.npz", poses=poses, ticks=ticks, camera=cameras, indices=indices,
             history=sequence[:begin])
    rays, rows = 0, {}
    for i in indices:
        with np.load(sensors/"raw"/f"{ends[i]}.npz") as raw:
            scan = align(raw, i, ticks, poses, data["lever"], history)
            write_beams(out/"laser"/(key(i)+".npz"), data["T_cb"], scan.points_lidar, scan.ray_origins_lidar,
                        dt_ns=scan.point_time_offsets_ns.astype(np.int32), raw_index=scan.source_indices.astype(np.int32),
                        channel=raw["ring"], stamp_ns=ticks[i], image_ns=data["image_ns"][i])
            rays += scan.source_count
            rows[key(i)] = [int(ends[i]), int(ticks[i]), scan.source_count]
    atomic_write_json(out/"clock.json", dict(phase_ns=phase, prefix=begin, frames=rows, rays=rays, source=stage), indent=2)
    print(stage, phase, len(rows), rays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sensors", "survey", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--stage", default="final", choices=["lio", "post", "online", "final"])
    parser.add_argument("--subset", default="trajectory")
    parser.add_argument("--clock", choices=["render", "header", "inertial"], default="render")
    parser.add_argument("--initial", choices=["stationary", "imu"], default="imu")
    build(**vars(parser.parse_args()))
