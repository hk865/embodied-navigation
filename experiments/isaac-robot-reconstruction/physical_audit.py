"""单独审计物理回环、配对时刻与估计精度。输出评分机位和隔离的参考位姿对照。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.rigid import inverse_transform, pose_from_xyz_yaw
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.evaluation import load_truth_stream
from pose_eval import trajectory
from robot_stream import STAGES, key, table, measured_poses
from render_clock import wire_ticks
from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_PERIOD_NS


def rows(path):
    """按记录顺序逐行读取采集事件。"""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def compare(estimate, target):
    """用毫米统计估计位置相对参考位置的误差。"""
    diff = np.linalg.norm(estimate[:, :3, 3]-target[:, :3, 3], axis=1)
    delta = estimate[:, :3, :3] @ target[:, :3, :3].transpose(0, 2, 1)
    angle = np.degrees(Rotation.from_matrix(delta).magnitude())
    return dict(rms_mm=float(np.sqrt(np.mean(diff**2))*1.e3),
                p95_mm=float(np.percentile(diff, 95)*1.e3), max_mm=float(diff.max()*1.e3),
                rms_deg=float(np.sqrt(np.mean(angle**2))), p95_deg=float(np.percentile(angle, 95)))


def physical_summary(capture, base, body):
    """逐物理步检查机身接触和倾斜。平移行程在 10 Hz 时间轴上统计，保留静止时步态。"""
    stream = list(rows(capture / "truth_scoring_stream.jsonl"))
    v = np.array([x["velocity"] for x in stream])
    speed = np.linalg.norm(v[:, :2], axis=1)
    touch = np.array([x["contacts"][0] for x in stream])
    angles = Rotation.from_quat([np.roll(x["quat_wxyz"], -1) for x in stream])
    tilt = np.arccos(np.clip(angles.as_matrix()[:, 2, 2], -1., 1.))
    delta = base[0, :3, :3].T @ base[-1, :3, :3]
    return dict(samples=len(stream), peak_horizontal_mps=float(speed.max()),
                p95_horizontal_mps=float(np.percentile(speed, 95)),
                mean_above_point_one_mps=float(speed[speed>.1].mean()),
                moving_s=float((speed>.1).sum()*.005), body_contact_ticks=int((touch != 0).sum()),
                peak_tilt_deg=float(np.degrees(tilt.max())),
                travel_xy_m=float(np.linalg.norm(np.diff(base[:, :2, 3], axis=0), axis=1).sum()),
                base_return_m=float(np.linalg.norm(base[-1, :3, 3]-base[0, :3, 3])),
                imu_return_m=float(np.linalg.norm(body[-1, :3, 3]-body[0, :3, 3])),
                yaw_change_deg=float(Rotation.from_matrix(delta).as_euler("xyz", degrees=True)[2]))


def verify_packets(capture, sensors):
    """核对采集端与解包端的扫描覆盖并返回扫描数。"""
    scans = load_json(sensors/"scans.json")
    expected = list(rows(capture/"rtx_lidar_frames.jsonl"))
    if len(scans) != len(expected):
        raise ValueError("录包与发布的扫描数不一致")
    for i, (packet, ref) in enumerate(zip(scans, expected)):
        cert = ref["complete_scan_certificate"]
        if not (packet["stamp"] == packet["start"] == ref["stamp_ns"] and
                packet["end"] == cert["source_end_ns"] and
                packet["session"] == cert["session_id"] and
                packet["native_frame"] == cert["native_frame_id"] and
                packet["seq"] == cert["sequence"] == i+1 and
                packet["points"] == ref["points"] and packet["sha256"] == ref["point_sha256"]):
            raise ValueError(f"扫描 {i+1} 源帧证书或点载荷不一致")
    return len(scans)


def inspect(mission, sensors, survey, out, phase):
    """从独立参考通道审计回环、配对时刻和位姿误差。"""
    c = mission/"capture"
    out.mkdir(parents=True, exist_ok=True)
    dat = dict(np.load(survey/"stream.npz"))
    mount = load_json(sensors/"mount.json")
    T_bc = inverse_transform(dat["T_cb"])
    T_bi = pose_from_xyz_yaw(mount["imu_translation_in_base"])
    np.testing.assert_allclose((T_bi @ T_bc)[:3, 3], mount["camera_translation_in_base"], atol=1.e-9)
    stamps = dat["stamp_ns"] * 1.e-9
    gt = load_truth_stream(c/"truth_scoring_stream.jsonl")
    base = gt.interpolate(stamps)
    body = base @ T_bi
    anchor = dat["post"][0] @ inverse_transform(body[0])
    truth = anchor @ body
    for stage, source in (("lio", "aft_mapped_to_init"), ("online", "corrected_odometry")):
        if stage not in dat:
            dat[stage] = measured_poses(sensors, source, dat["stamp_ns"])
    rates = {stage: trajectory(dat[stage], truth) for stage in STAGES}
    rates["keyframes"] = trajectory(dat["final"][dat["kf"]], truth[dat["kf"]])
    physical = physical_summary(c, base, body)
    frames = list(rows(c/"camera_render_pose.jsonl"))
    index = {round(r["rgb_source_s"]*1.e9): r for r in frames}
    if len(index) != len(frames):
        raise ValueError("发现重复相机时刻")
    used = [index[i] for i in dat["image_ns"]]
    lag = Counter(round((r["physics_s"]-r["rgb_source_s"])*1000) for r in used)
    render = np.array([r["renderer_camera_world_matrix"] for r in used]).transpose(0, 2, 1)
    camera = render @ np.diag([1., -1., -1., 1.])
    compare_pose = {}
    for shift in (0., .005, .010, phase):
        reference = gt.interpolate(stamps+shift) @ T_bi @ T_bc
        compare_pose[f"{shift:.6f}"] = compare(camera, reference)
    camera = anchor @ camera
    valid = [key(i) for i in dat["test"]]
    hold = out/"held"
    hold.mkdir(exist_ok=True)
    has_archive = (survey/"test"/"laser").is_dir()
    atomic_write_json(hold/"config.json", dict(instances=False, laser_poses="beam_poses.json" if has_archive else None))
    atomic_write_json(hold/"withheld.json", table(dat["test"], camera))
    if has_archive:
        atomic_write_json(hold/"beam_poses.json", table(dat["test"], truth @ T_bc))
    shared = ("training.json", "rgb", "laser") if has_archive else ("training.json", "rgb")
    for name in shared:
        if not (hold/name).exists():
            (hold/name).symlink_to((survey/"test"/name).resolve())
    (hold/"depth").mkdir(exist_ok=True)
    for i, name in zip(dat["test"], valid):
        src = c/"reference_depth"/f'{dat["image_ns"][i]}.png'
        if not (hold/"depth"/(name+".png")).exists():
            (hold/"depth"/(name+".png")).symlink_to(src.resolve(strict=True))
    control = out/"control"
    control.mkdir(exist_ok=True)
    for name in shared:
        if not (control/name).exists():
            (control/name).symlink_to((survey/"trajectory"/name).resolve())
    atomic_write_json(control/"reference.json", table(dat["train"], truth @ T_bc))
    before = (round(dat["image_ns"][0]/COMPLETE_SCAN_PERIOD_NS)-np.array([2, 1]))*COMPLETE_SCAN_PERIOD_NS
    previous_index = dict(zip(wire_ticks(np.array(list(index))), index.values()))
    previous = np.array([previous_index[i]["renderer_camera_world_matrix"] for i in before]).transpose(0, 2, 1)
    history = anchor @ previous @ np.diag([1., -1., -1., 1.])
    np.savez(out/"truth.npz", anchor=anchor, body=truth, camera=camera, history=history)
    result = dict(scans_checked=verify_packets(c, sensors), physical=physical, poses=rates,
                  camera=compare_pose, source_to_read_delay_ms=dict(lag), anchor=anchor.tolist())
    atomic_write_json(out/"audit.json", result, indent=2)
    for name, metric in rates.items():
        print(name, *(round(metric[k], 4) for k in ("anchor_rmse_mm","aligned_rmse_mm","anchor_deg")))
    print(physical, compare_pose)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mission", "sensors", "survey", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--phase", type=float, default=.015)
    inspect(**vars(p.parse_args()))
