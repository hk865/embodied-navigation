"""从前端回放包导出同输入的可见性对照，并按独立标定评价在线轨迹。"""
from __future__ import annotations

import json
from pathlib import Path
import re
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from .baseline_benchmark import evaluate_tum_against_gt, save_tum_trajectory
from .keyframes import voxel_downsample


def read_messages(bag, topics):
    """只解码指定消息，保留传感器时戳。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    last = {}
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        msg = deserialize_message(raw, topics[topic])
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if topic in last and ns <= last[topic]:
            raise ValueError(f"{topic} 时戳重复或回退，无法唯一配对 {ns}")
        last[topic] = ns
        yield topic, ns, msg


def window_centers(stamps):
    """按完整七帧窗口核验中心时戳，不跨越前端会重置的断流。"""
    centers = []
    begin = 0
    for i, stamp in enumerate(stamps):
        if i and stamp - stamps[i - 1] > 500_000_000:
            begin = i
        if i - begin >= 6:
            centers.append(stamps[i - 3])
    return centers


def replay_mask_summary(log: str):
    """防止截断录包或未加载掩码的前端被当成有效二次回放。"""
    lines = [line for line in log.splitlines() if "[REPLAY_MASK]" in line]
    if len(lines) != 1:
        raise ValueError("需要唯一的二次回放掩码收据")
    fields = dict(re.findall(r"(\w+)=([0-9.]+)", lines[0].split("[REPLAY_MASK]")[1]))
    totals = {k: int(fields[k]) for k in ("frames", "used", "affected", "labels", "removed",
                                         "misses", "ambiguous")}
    if (totals["frames"] != totals["used"] or totals["removed"] == 0
            or totals["labels"] != totals["removed"] + totals["misses"] + totals["ambiguous"]):
        raise ValueError("二次回放未完整消费掩码或无有效剔除")
    return dict(**totals, rms_mm=float(fields["rms_mm"]))


def evaluate_replay(capture: Path, output: Path, truth: Path, calibration: Path,
                    export_scans: bool, require_window: bool = False):
    """使用 LIO 同戳姿态求激光原点，VIO 后验独立送交轨迹评测。"""
    import yaml
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py.point_cloud2 import read_points_numpy

    output.mkdir(parents=True, exist_ok=True)
    params = yaml.safe_load((capture / "frontend.yaml").read_text())["/**"]["ros__parameters"]
    lever = np.asarray(params["extrin_calib"]["extrinsic_T"])
    bag = capture / "output"
    lio, vio = "/aft_mapped_to_init", "/post_vio_odometry"
    origins, poses = {}, {}
    for topic, stamp, msg in read_messages(bag, {lio: Odometry, vio: Odometry}):
        if msg.header.frame_id != params["publish"]["odom_frame"]:
            raise ValueError(f"{topic} 坐标系与冻结配置不一致")
        pose = msg.pose.pose
        p, q = pose.position, pose.orientation
        xyz = np.array([p.x, p.y, p.z])
        quat = [q.x, q.y, q.z, q.w]
        if topic == lio:
            origins[stamp] = xyz + Rotation.from_quat(quat).apply(lever)
        else:
            poses[stamp] = [*xyz, *quat]
    stamps = sorted(poses)
    traj = np.array([poses[t] for t in stamps])
    tum = save_tum_trajectory(output / "frontend.tum", np.array(stamps) * 1e-9, traj[:, :3], traj[:, 3:])
    # 首遍的双向窗口使用未来三帧，评测不可将第二遍标为因果在线或全局后端。
    second_pass = bool(params.get("replay", {}).get("dynamic_lidar_labels"))
    scores = evaluate_tum_against_gt(tum, truth, dataset="M3DGR_Dynamic01",
                                     algo="filtered_livo_replay" if second_pass else "live_frontend",
                                     trajectory_type="unknown" if second_pass else "causal_online",
                                     scoring_protocol="strict",
                                     calibration_path=calibration)
    if second_pass:
        scores["observation_protocol"] = "offline_two_pass"
        scores["replay_mask"] = replay_mask_summary((capture / "frontend.log").read_text())
    if export_scans:
        count = dropped = n_points = 0
        with (output / "scans.bin").open("wb") as stream:
            for _, stamp, msg in read_messages(bag, {"/cloud_registered_full": PointCloud2}):
                if stamp not in origins:
                    dropped += 1
                    continue
                if msg.header.frame_id != params["publish"]["odom_frame"]:
                    raise ValueError("导航点云坐标系与里程计不一致")
                xyz = read_points_numpy(msg, field_names=["x", "y", "z"], skip_nans=True)
                reduced = voxel_downsample(xyz.astype(float), 0.1, use_cpp=False)
                stream.write(struct.pack("<q3dI", stamp, *origins[stamp], len(reduced)))
                stream.write(reduced.astype("<f4").tobytes())
                count += 1
                n_points += len(reduced)
        scores["export"] = dict(frames=count, points=n_points, missing_lio=dropped)
        if dropped or count != len(origins):
            raise ValueError("点云与激光位姿未一一配对")
    scores["lio_frames"] = len(origins)
    if require_window:
        lidar = list(origins)
        # 本回放启用同步视觉，若末尾只有激光帧，它仍暂存在等待配对的队列中。
        centers = window_centers(lidar if lidar[-1] in poses else lidar[:-1])
        if not centers:
            raise ValueError("未形成完整窗口")
        for name in ("confirmed_cloud", "window_dynamic", "verified_surfaces"):
            points, times = [], []
            topic = "/dynanav/slam/" + name
            for _, stamp, msg in read_messages(bag, {topic: PointCloud2}):
                if stamp not in origins or msg.header.frame_id != params["publish"]["odom_frame"]:
                    raise ValueError(f"{topic} 与激光位姿配对失败")
                times.append(stamp)
                points.append(msg.width * msg.height)
                if name == "verified_surfaces":
                    views = read_points_numpy(msg, field_names=["intensity"]).ravel()
                    if not np.isin(views, np.arange(5)).all():
                        raise ValueError("表面纹理计数越界")
                    textured = int(np.count_nonzero(views))
            if not times or (name != "verified_surfaces" and times != centers):
                raise ValueError(f"{topic} 时序不完整，收到 {len(times)} 帧，预期中心帧 {len(centers)}")
            scores[name] = dict(frames=len(points), first_ns=times[0], last_ns=times[-1])
            if name == "verified_surfaces":
                scores[name].update(last_surfaces=points[-1], last_textured=textured)
            else:
                scores[name].update(points=sum(points))
    (output / "metrics.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n")
    return scores
