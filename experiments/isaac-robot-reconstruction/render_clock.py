"""只用估计位姿、测得 IMU 与扫描证书重算 RTX 的观测时刻。在原生输出之外做仿真专项对照。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json, atomic_write_json
from embodied_navigation.localization_mapping.midterm_map.ray_alignment import deskew_sensor_frame
from embodied_navigation.localization_mapping.midterm_map.types import RawRayFrame
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_PERIOD_NS, COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS,
)
from robot_stream import key, table, write_beams
from inertial_support import IMU_PERIOD_NS, smooth_motion
from initial_motion import before_first, initial_speed
from shutter import exposure_pose


def advance_imu(pose, velocity, force, dt, increment):
    """按实际物理步末的比力做半隐式积分，就地更新姿态、速度和位置。"""
    pose[:3, :3] = pose[:3, :3] @ increment
    velocity += (pose[:3, :3] @ force-[0., 0., 9.81])*dt
    pose[:3, 3] += velocity*dt


def zero_end_speed_offset(end_rotation, first, begin, imu, imu_times, steps, inc):
    """回代到前一时刻，给出末速度为零时沿时间正向的位移取负值。"""
    offset = np.zeros(3)
    r = end_rotation
    for j in range(begin, first, -1):
        acc = r @ imu[j, 3:] - [0., 0., 9.81]
        offset += acc*steps[j]*((imu_times[j-1]-imu_times[first])*1.e-9)
        r = r @ inc[j].T
    return offset


def at_render_knots(times, body, imu_times, imu, phase):
    """将每个原生状态向前传播至下一渲染位姿关键点。用上一段的位移与比力积分反求末速度。

    该采集器记录 5 毫秒物理步末的 IMU，时间戳有微秒级的浮点舍入。
    区间两端都取最邻近物理步，按相邻实测时间积分，首个窗口用后一个状态反求起步速度。
    """
    if len(times) < 2:
        raise ValueError("首段速度估计需要两个状态")
    query = np.r_[times, times+phase]
    after = np.clip(np.searchsorted(imu_times, query), 1, len(imu)-1)
    nearest = after - (query-imu_times[after-1] < imu_times[after]-query)
    if (np.any(np.abs(imu_times[nearest]-query) >= IMU_PERIOD_NS//2) or
            np.any(np.abs(np.diff(imu_times[nearest.min():nearest.max()+1])-IMU_PERIOD_NS) >= IMU_PERIOD_NS//2)):
        raise ValueError("IMU 缺少覆盖渲染位姿的物理步")
    base, exposure = np.split(nearest, 2)
    out = body.copy()
    steps = np.diff(imu_times, prepend=imu_times[0])*1.e-9
    inc = Rotation.from_rotvec(imu[:, :3]*steps[:, None]).as_matrix()
    forward = slice(base[0]+1, base[1]+1)
    velocity = initial_speed(body, imu[forward], steps[forward], inc[forward])
    for i, (begin, end) in enumerate(zip(base, exposure)):
        if i:
            first = base[i-1]
            velocity = zero_end_speed_offset(body[i, :3, :3], first, begin, imu, imu_times, steps, inc)
            velocity += body[i, :3, 3] - body[i-1, :3, 3]
            velocity /= (imu_times[begin]-imu_times[first])*1.e-9
        for j in range(begin+1, end+1):
            advance_imu(out[i], velocity, imu[j, 3:], steps[j], inc[j])
    return out


def align(raw, i, ticks, poses, lever, history=None):
    """把相邻渲染步之间的原始束只补偿一次，保留原始索引。"""
    if "ray_source" in raw:
        raise ValueError("需要原始扫描，不能二次去畸变")
    if int(raw["frame_start"])-int(raw["start"]) != COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS:
        raise ValueError("本次扫描证书的坐标相位与实验配置不同")
    t = int(ticks[i])
    xyz = raw["xyz"]
    offsets = raw["t"].astype(np.int64) + int(raw["start"]) - t
    sensor = RawRayFrame(frame_id=i, stamp_ns=t, submap_id="robot", T_odom_body=poses[i],
                         T_body_lidar=np.eye(4), points_lidar=xyz, ray_origins_lidar=lever,
                         point_time_offsets_ns=offsets,
                         source_count=len(xyz), source_indices=np.arange(len(xyz)))
    knots = [(int(ticks[j])/1.e9, poses[j]) for j in range(max(0, i-2), i+1)]
    if i < 2 and history is not None:
        first = int(ticks[0])
        knots = [((first-j*COMPLETE_SCAN_PERIOD_NS)/1.e9, history[-j]) for j in range(2-i, 0, -1)] + knots
    # 只有显式静止起步对照才允许常值延拓。其余缺测由逐束对齐器拒绝。
    if i < 2 and history is None and knots[0][0] > (t + int(offsets.min()))/1.e9:
        knots.insert(0, (int(raw["start"])/1.e9, poses[0]))
    return deskew_sensor_frame(sensor, Se3Trajectory(knots))


def wire_ticks(times):
    """从记录的传输时刻恢复各扫的结束时钟。"""
    # 仿真整数采样周期与前端浮点秒反算的消息戳可能相差一纳秒。
    period = COMPLETE_SCAN_PERIOD_NS
    ends = (times+period//2)//period*period
    if np.any(np.abs(ends-times) > 1) or np.any(np.diff(ends) != period):
        raise ValueError("连续周期的扫描与原生输出不匹配")
    return ends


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
