"""把实际导航表现、同戳几何修正和传播到控制时刻的贡献分别统计。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.localization_mapping.backend.evaluation import load_truth_stream
from physical_audit import rows
from score_drive import moving_selection, summary
from score_feedback import position_mm


def reference_counts(journal):
    """一条局部轨迹可能出现在多个控制周期。按进程、轨迹编号和起始时刻去重。"""
    unique = defaultdict(set)
    for item in journal:
        p = item["provenance"]
        unique[item["seq"]].add((p["scan_process_id"], p["trajectory_id"], tuple(p["trajectory_start_time"])))
    return {k: len(v) for k, v in unique.items()}


def motion_effects(indices, track, times, moving, actual):
    """只取本次高频预测所用的那一对锚点。两个低频位置仅作保持原值的同输入对照。"""
    selected = times[moving]
    match = np.searchsorted(indices[:, 0], selected)
    np.testing.assert_array_equal(indices[match, 0], selected)
    np.testing.assert_array_equal(indices[match, 1], indices[match, 2])
    old = indices[match, 1]
    metrics = {}
    for name in ("post", "anchor", "inertial", "tracking"):
        poses = track[name][old if name in ("post", "anchor") else match]
        metrics[name] = summary(position_mm(poses, actual[moving]))
    return metrics


def axes_mm(positions, actual, moving):
    """按实际水平运动方向分解估计误差，避免把直行时延和侧向误差混为一谈。"""
    delta = np.diff(actual[:, :2, 3], axis=0)[moving[1:]]
    along = delta / np.linalg.norm(delta, axis=1, keepdims=True)
    error = (positions[moving]-actual[moving, :3, 3])*1000.
    return dict(along=summary(np.abs((error[:, :2]*along).sum(1))),
                lateral=summary(np.abs(along[:, 0]*error[:, 1]-along[:, 1]*error[:, 0])),
                vertical=summary(np.abs(error[:, 2])), xy=summary(np.linalg.norm(error[:, :2], axis=1)))


def braking(nav, events, sim, phase, actual, positions):
    """每个到达航点取首次进入制动时的一次控制采样。失败和取消不计。"""
    goals = {q["seq"]: np.array(q["goal_xyz_m"])[:2] for q in events if q["event"] == "waypoint_reached"}
    result = []
    for seg in nav["segments"]:
        if seg["seq"] not in goals:
            continue
        i = np.flatnonzero((sim >= seg["begin"]) & (sim < seg["end"]) & (phase == "brake"))[0]
        goal = goals[seg["seq"]]
        result.append(dict(seq=seg["seq"], estimate_mm=float(1000*np.linalg.norm(positions[i, :2]-goal)),
                           actual_mm=float(1000*np.linalg.norm(actual[i, :2, 3]-goal)), end_mm=seg["xy_mm"]))
    return result


def effects(mission, out):
    """区分真实控制表现、同戳几何校正和高频传播的贡献。"""
    nav = load_json(out/"navigation.json")
    target = mission/"capture"
    counts = reference_counts(rows(target/"interactive"/"planner_provenance.jsonl"))
    times = defaultdict(float)
    segments = []
    for row in nav["segments"]:
        if row["task"] != "goto":
            continue
        for key, value in row["seconds"].items():
            times[key] += value
        segments.append(dict(seq=row["seq"], local_paths=counts.get(row["seq"], 0),
                             elapsed=row["elapsed_s"], result=row["end_reason"]))
    yaw = nav["by_phase"].get("yaw", 0)
    result = dict(paths=sum(counts.values()), phases_s=dict(times), goals=segments,
                  yaw_stale=nav["checks"].get("rotation_space_stale", 0)/yaw if yaw else None)
    rec = [q for q in rows(target/"interactive_waypoint_control.jsonl") if q.get("aligned_position_xyz_m") is not None]
    sim = np.array([q["current_sim_s"] for q in rec])
    phase = np.array([q["phase"] for q in rec])
    task = np.isin(phase, ("cruise", "planning", "brake"))
    positions = np.asarray([q["aligned_position_xyz_m"] for q in rec])
    truth = load_truth_stream(target/"truth_scoring_stream.jsonl")
    lever = pose_from_xyz_yaw(load_json(out/"sensors"/"mount.json")["imu_translation_in_base"])
    origin = np.asarray(load_json(out/"scoring"/"audit.json")["anchor"])
    actual = origin @ truth.interpolate(sim) @ lever
    moving = moving_selection(actual, sim, task)
    result["axes_mm"] = axes_mm(positions, actual, moving)
    result["brake"] = braking(nav, rows(target/"interactive"/"receipts.jsonl"), sim, phase, actual, positions)
    result["goal_ticks"] = int(task.sum())
    result["goal_duplicates"] = sum(r["reason"] == "fresh_duplicate_odometry" for r, active in zip(rec, task) if active)
    if nav["control"] in ("inertial", "tracking"):
        stamps = np.rint([q["odom_stamp_s"]*1.e9 for q in rec]).astype(np.int64)
        clocks = np.load(mission/"surface"/"indices.npy")
        data = {}
        with np.load(out/"survey"/"stream.npz") as stream:
            for name in ("post", "anchor"):
                data[name] = stream[name]
        for name in ("inertial", "tracking"):
            with np.load(out/"sensors"/(name+".npz")) as stream:
                np.testing.assert_array_equal(stream["stamp_ns"], clocks[:, 0])
                data[name] = stream["poses"]
        error = motion_effects(clocks, data, stamps, moving, actual)
        for name, metric in ((nav["control"], nav["timing"]), (nav["timing"]["peer"]["topic"], nav["timing"]["peer"])):
            np.testing.assert_allclose(metric["moving_mm"]["rms"], error[name]["rms"], rtol=0., atol=1.e-9)
        result["paired_mm"] = error
    atomic_write_json(out/"effects.json", result, indent=2)
    print(mission.name, result["paths"], dict(times), {k: round(v["rms"], 3) for k, v in result.get("paired_mm", {}).items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mission", type=Path)
    cli.add_argument("out", type=Path)
    effects(**vars(cli.parse_args()))
