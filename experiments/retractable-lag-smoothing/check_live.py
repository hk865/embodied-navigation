"""核验 Dynamic01 在线窗口的两路位姿、传感器时序和离线冻结线性化结果。"""

import argparse
import json
from pathlib import Path
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import numpy as np
import rosbag2_py
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.baseline_benchmark import evaluate_tum_against_gt
from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages, window_centers
from score import checked_input


POST = "/post_vio_odometry"
CURRENT = "/dynanav/slam/lag_current"
CENTER = "/dynanav/slam/lag_center"
TOPICS = {POST: Odometry, CURRENT: PoseStamped, CENTER: PoseStamped}


def read_poses(bag):
    """按消息头的整数纳秒逐帧比较，禁止以邻近配对、排序或去重掩盖缺帧。"""
    stamps = {key: [] for key in TOPICS}
    poses = {key: [] for key in TOPICS}
    for topic, ns, msg in read_messages(bag, TOPICS):
        if msg.header.frame_id != "camera_init":
            raise ValueError(f"{topic} 未使用 camera_init 坐标系")
        pose = msg.pose.pose if topic == POST else msg.pose
        p, q = pose.position, pose.orientation
        stamps[topic].append(ns)
        poses[topic].append([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
    t = stamps[POST]
    if len(t) != 1747 or stamps[CURRENT] != t:
        raise ValueError("当前输出必须逐帧覆盖 1747 个原始视觉后验")
    if stamps[CENTER] != t[3:-3] or stamps[CENTER] != window_centers(t):
        raise ValueError("延迟输出必须且只能覆盖 1741 个完整七帧窗口的中心")
    return np.asarray(t), {key: np.asarray(value) for key, value in poses.items()}


def quantiles(values):
    return dict(zip(("min", "p50", "p95", "max"), np.percentile(values, [0, 50, 95, 100]).tolist()))


def arrival_audit(bag):
    """补读录包接收时钟。跨话题到达顺序只提供辅助证据，不能等同节点发布时刻。"""
    arrival = {key: [] for key in TOPICS}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(TOPICS)))
    while reader.has_next():
        topic, _, ns = reader.read_next()
        arrival[topic].append(ns)
    reader.close()
    center = np.asarray(arrival[CENTER])
    audit = {}
    early = np.ones(len(center), dtype=bool)
    for key in (POST, CURRENT):
        times = np.asarray(arrival[key])
        delta_ms = (center - times[6:]) * 1e-6
        audit[key] = dict(center_minus_seventh_ms=quantiles(delta_ms),
                          center_received_first=int(np.sum(delta_ms < 0)))
        early &= center < times[5:-1]
    audit["before_both_sixth_frames"] = int(early.sum())
    return audit


def compare(path, stamps, values):
    """未对齐世界系下的逐帧差值，四元数符号翻转视为同一姿态。"""
    t, xyz = checked_input(path)
    if len(t) != len(stamps) or any(a * 10**9 != int(b) for a, b in zip(t, stamps)):
        raise ValueError(f"{path.name} 的采集时刻与在线输出不同")
    offline = Rotation.from_quat(np.loadtxt(path, usecols=(4, 5, 6, 7)))
    relative = offline.inv() * Rotation.from_quat(values[:, 3:])
    return dict(position_m=quantiles(np.linalg.norm(values[:, :3] - xyz, axis=1)),
                rotation_deg=quantiles(np.rad2deg(relative.magnitude())))


def check_live(capture, reference, truth, calibration, output):
    bag = capture / "output"
    t, poses = read_poses(bag)
    receipt = arrival_audit(bag)
    streams = {
        "post_current": (t, poses[POST], "reference_current"),
        "post_center": (t[3:-3], poses[POST][3:-3], "reference_delayed"),
        "lag_current": (t, poses[CURRENT], "joint_current"),
        "lag_center": (t[3:-3], poses[CENTER], "joint_delayed"),
    }
    comparisons = {}
    for name, (times, values, offline) in streams.items():
        if not np.isfinite(values).all() or np.any(np.linalg.norm(values[:, 3:], axis=1) < 1e-12):
            raise ValueError(f"{name} 存在非法位姿")
        comparisons[name + "_vs_" + offline] = compare(reference / f"{offline}.tum", times, values)

    output.mkdir(parents=True, exist_ok=False)
    as_of = time.time_ns()
    scores, summary = {}, {}
    for name, (times, values, offline) in streams.items():
        # 保留整数纳秒和完整位置精度，避免普通六位小数导出掩盖重算误差。
        path = output / f"{name}.tum"
        np.savetxt(path, np.column_stack((times // 10**9, times % 10**9, values)),
                   fmt="%d.%09d" + " %.17g" * 7)
        for label, source in ((name, path), (offline, reference / f"{offline}.tum")):
            # 固定滞后输出及离线参照不归入实时里程计榜单。
            stage = "causal_online" if label in ("post_current", "lag_current") else "unknown"
            rec = evaluate_tum_against_gt(source, truth, dataset="M3DGR_Dynamic01", algo=label,
                                          trajectory_type=stage, scoring_protocol="strict",
                                          calibration_path=calibration, scoring_as_of_ns=as_of)
            if rec["status"] not in {"ok", "diverged"} or rec["matched_poses"] != len(times):
                raise ValueError(f"{label} 严格评分未覆盖共同时间区间，状态为 {rec['status']}")
            scores[label] = rec
            summary[label] = dict(status=rec["status"], ate_3d_rmse_mm=rec["umeyama_se3"]["ate_3d_rmse_mm"],
                                  rpe_1m_rmse_mm=rec["rpe_se3"]["1m"]["trans_rmse_mm"])

    report = dict(current=len(t), center=len(t) - 6, center_wait_ms=quantiles((t[6:] - t[3:-3]) * 1e-6),
                  arrivals=receipt, comparisons=comparisons, summary=summary, scores=scores)
    (output / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "scores"}, indent=2))
    if receipt["before_both_sixth_frames"]:
        raise ValueError("中心消息早于两路第六帧的接收时刻，需复核整帧级时序异常")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "reference", "truth", "calibration", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    check_live(**vars(parser.parse_args()))
