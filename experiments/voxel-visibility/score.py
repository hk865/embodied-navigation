"""核验 Dynamic01 各臂回放覆盖、逐帧匹配冲突及严格在线轨迹误差。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import yaml

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    evaluate_tum_against_gt, save_tum_trajectory,
)

LIO = "/aft_mapped_to_init"
VIO = "/post_vio_odometry"
CLOUDS = {"/cloud_effected": "rows", "/dynanav/slam/dynamic_cloud": "dynamic"}
COUNTS = ("rows", "used", "conflict", "dynamic", "retired", "evicted")
TIMES = ("split_ms", "lio_ms")


def read_capture(capture):
    """按采集时间读取，先在整数纳秒域核对，再转 TUM 所需的浮点秒。"""
    import rosbag2_py
    from nav_msgs.msg import Odometry
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    frames = yaml.safe_load((capture / "frontend.yaml").read_text())["/**"]["ros__parameters"]["publish"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(capture / "output"), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    topics = {LIO: Odometry, VIO: Odometry, **dict.fromkeys(CLOUDS, PointCloud2)}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    streams = {topic: {} for topic in topics}
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        msg = deserialize_message(raw, topics[topic])
        ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        stream = streams[topic]
        if stream and ns <= next(reversed(stream)):
            raise ValueError(f"{topic} 时戳重复或回退 {ns}")
        if msg.header.frame_id != frames["odom_frame"]:
            raise ValueError(f"{topic} 世界坐标系与配置不一致")
        if topic in CLOUDS:
            stream[ns] = msg.width * msg.height
        else:
            if msg.child_frame_id != frames["child_frame"]:
                raise ValueError(f"{topic} 机体坐标系与配置不一致")
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            stream[ns] = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
    return streams


def trace(path):
    """点面行与动态标签的交集由前端按同一源索引求出。"""
    rows = {}
    with path.open() as log:
        for line in log:
            _, marker, values = line.partition("[VOXEL_VIS]")
            if not marker:
                continue
            fields = dict(re.findall(r"(\w+)=(\S+)", values))
            ns = int(fields["stamp_ns"])
            row = {k: int(fields[k]) for k in COUNTS}
            row.update({k: float(fields[k]) for k in TIMES})
            if ns in rows or not 0 <= row["conflict"] <= min(row["used"], row["dynamic"]) or row["used"] > row["rows"]:
                raise ValueError(f"前端逐帧记录重复或计数矛盾 {ns}")
            if not all(np.isfinite(v) and v >= 0 for v in row.values()):
                raise ValueError(f"前端计数或耗时非法 {ns}")
            rows[ns] = row
    return rows


def verify(streams, rows):
    """整包固定 1748 个激光时刻，最后一个时刻没有视觉后验。"""
    stamps = list(streams[LIO])
    if len(stamps) != 1748 or list(streams[VIO]) != stamps[:-1]:
        raise ValueError(f"激光与视觉时戳不符合整包预期，收到 {len(stamps)} 和 {len(streams[VIO])} 帧")
    for topic in (LIO, VIO):
        poses = np.asarray(list(streams[topic].values()))
        if not np.isfinite(poses).all() or np.any(np.linalg.norm(poses[:, 3:], axis=1) < 1e-12):
            raise ValueError(f"{topic} 含非有限位姿或无效四元数")
    if list(rows) != stamps:
        raise ValueError(f"诊断记录与激光时戳不一致，收到 {len(rows)} 帧")
    for topic, key in CLOUDS.items():
        if list(streams[topic]) != stamps:
            raise ValueError(f"{topic} 与激光时戳不一致，收到 {len(streams[topic])} 帧")
        for ns, size in streams[topic].items():
            if rows[ns][key] != size:
                raise ValueError(f"{topic} 点数与前端统计不一致 {ns}")
    return stamps


def trajectory(track, output, truth, calibration, as_of):
    """与原七帧实验共享 TUM 导出精度及严格的在线评分器。"""
    poses = np.array(list(track.values()))
    path = save_tum_trajectory(output / "frontend.tum", np.array(list(track)) * 1e-9,
                               poses[:, :3], poses[:, 3:])
    rec = evaluate_tum_against_gt(
        path, truth, dataset="M3DGR_Dynamic01", algo="live_frontend",
        trajectory_type="causal_online", scoring_protocol="strict",
        calibration_path=calibration, scoring_as_of_ns=as_of,
    )
    if rec["status"] not in {"ok", "diverged"} or rec["matched_poses"] != len(track):
        raise ValueError(f"真值未完整配对，状态 {rec['status']}，匹配数 {rec.get('matched_poses')}")
    metrics = json.loads(json.dumps(rec), parse_constant=lambda _: None)
    atomic_write_json(output / "metrics.json", metrics, ensure_ascii=False, indent=2, allow_nan=False)
    rpe = metrics["rpe_se3"]["1m"]
    return dict(status=metrics["status"], matched=metrics["matched_poses"],
                ate_mm=metrics["umeyama_se3"]["ate_3d_rmse_mm"],
                rpe_1m_mm=rpe["trans_rmse_mm"], rpe_pairs=rpe["pair_count"],
                time_coverage_pct=metrics["time_coverage_pct"], path_coverage_pct=metrics["path_coverage_pct"])


def summarize(rows, output):
    with (output / "frames.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["stamp_ns", *COUNTS, *TIMES])
        writer.writeheader()
        for ns, row in rows.items():
            writer.writerow(dict(stamp_ns=ns, **row))
    data = {k: sum(row[k] for row in rows.values()) for k in COUNTS}
    data["conflict_frames"] = sum(row["conflict"] > 0 for row in rows.values())
    for key in ("used", "dynamic"):
        data[f"conflict_over_{key}_pct"] = 100 * data["conflict"] / data[key] if data[key] else None
    for key in TIMES:
        values = np.array([row[key] for row in rows.values()])
        data[key] = dict(mean=float(values.mean()), median=float(np.median(values)), p95=float(np.percentile(values, 95)))
    return data


def compare(runs, truth, calibration, output):
    as_of = time.time_ns()
    arms = {}
    if output.exists() or len(set(p.name for p in runs)) != len(runs):
        raise ValueError("汇总文件须为新路径，各运行目录末级名称须唯一")
    for run in runs:
        capture = run / "capture"
        config = {name: sha256_file(capture / name) for name in ("frontend.yaml", "camera.yaml")}
        streams = read_capture(capture)
        rows = trace(capture / "frontend.log")
        stamps = verify(streams, rows)
        if not arms:
            reference, frozen = stamps, config
        elif stamps != reference or config != frozen:
            raise ValueError(f"{run.name} 与首组采集时戳或配置不一致")
        target = output.parent / run.name
        target.mkdir(parents=True, exist_ok=False)
        arms[run.name] = dict(**trajectory(streams[VIO], target, truth, calibration, as_of),
                              **summarize(rows, target))
    result = dict(arms=arms, config_sha256=frozen, scoring_as_of_ns=as_of,
                  truth_sha256=sha256_file(truth), calibration_sha256=sha256_file(calibration),
                  frames=dict(lio=len(reference), vio=len(reference)-1, first_ns=reference[0], last_ns=reference[-1],
                              lio_sha256=hashlib.sha256(np.asarray(reference, dtype="<i8").tobytes()).hexdigest()))
    atomic_write_json(output, result, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("truth", "calibration", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True, nargs="+")
    compare(**vars(parser.parse_args()))
