#!/usr/bin/env python3
"""从 Isaac DynaNav stage1 冻结 ROS2 MCAP 中抽取轻量化基准数据、真值与已有锚点轨迹。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

# 允许在脚本独立运行时导入包内模块
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    load_truth_jsonl_as_tum,
    save_tum_trajectory,
)


def _stamp_sec(msg) -> float:
    return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9


def _stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def main() -> int:
    parser = argparse.ArgumentParser(description="预处理 Isaac DynaNav 两层楼数据集")
    parser.add_argument("--bag-dir", type=Path, required=True, help="源 ROS2 MCAP 目录")
    parser.add_argument("--truth-jsonl", type=Path, required=True, help="200 Hz truth_scoring_stream.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="输出缓存目录")
    parser.add_argument("--truth-stride", type=int, default=4, help="真值下采样步长（200Hz/4=50Hz）")
    parser.add_argument("--save-images", action="store_true", help="是否导出 camera 灰度图像序列供 ORB-SLAM3/OpenVINS 使用")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    anchors_dir = out_dir / "anchors"
    anchors_dir.mkdir(parents=True, exist_ok=True)

    # 1. 先载入真值全量数据（待读取 bag 时间窗后裁切至传感器覆盖区间）
    gt_t, gt_p, gt_q = load_truth_jsonl_as_tum(args.truth_jsonl)
    stride = max(1, int(args.truth_stride))
    gt_t_s, gt_p_s, gt_q_s = gt_t[::stride], gt_p[::stride], gt_q[::stride]

    # 2. 过滤写精简传感器 MCAP（只保留 LiDAR + IMU + CameraInfo + Clock，启用 zstd 块压缩）
    mcap_out = out_dir / "sensors_lio_mcap"
    if mcap_out.exists():
        import shutil
        shutil.rmtree(mcap_out)

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(args.bag_dir), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topics_info = reader.get_all_topics_and_types()
    type_map = {t.name: t.type for t in topics_info}

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(mcap_out), storage_id="mcap"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    keep_sensor_topics = {"/dynanav/lidar_rtx", "/dynanav/imu", "/dynanav/camera_info", "/clock"}
    for info in topics_info:
        if info.name in keep_sensor_topics:
            writer.create_topic(info)

    odom_cls = get_message("nav_msgs/msg/Odometry")
    imu_cls = get_message("sensor_msgs/msg/Imu")
    img_cls = get_message("sensor_msgs/msg/Image") if args.save_images else None

    odom_topics = {
        "/dynanav/rtx_livo/aft_mapped_to_init": "fast_livo2_frontend.tum",
        "/dynanav/rtx_livo/post_vio_odometry": "fast_livo2_post_vio.tum",
        "/dynanav/backend/corrected_odometry": "dynanav_backend_online.tum",
    }
    odom_buf: dict[str, list[tuple[float, list[float], list[float]]]] = {k: [] for k in odom_topics}

    imu_norms: list[float] = []
    imu_csv_lines: list[str] = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]
    rgb_dir = out_dir / "orbslam3" / "cam0" / "data"
    rgb_csv_lines: list[str] = ["#timestamp [ns],filename"]
    if args.save_images:
        rgb_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    first_stamp: dict[str, float] = {}
    last_stamp: dict[str, float] = {}

    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        counts[topic] = counts.get(topic, 0) + 1

        if topic in keep_sensor_topics:
            writer.write(topic, data, t_ns)

        if topic == "/dynanav/imu":
            msg = deserialize_message(data, imu_cls)
            st = _stamp_sec(msg)
            st_ns = _stamp_ns(msg)
            first_stamp.setdefault(topic, st)
            last_stamp[topic] = st
            a = msg.linear_acceleration
            w = msg.angular_velocity
            if len(imu_norms) < 300:
                imu_norms.append(float(np.linalg.norm([a.x, a.y, a.z])))
            if args.save_images:
                imu_csv_lines.append(f"{st_ns},{w.x:.9f},{w.y:.9f},{w.z:.9f},{a.x:.9f},{a.y:.9f},{a.z:.9f}")

        elif topic == "/dynanav/lidar_rtx" and topic not in first_stamp:
            pc_msg = deserialize_message(data, get_message(type_map[topic]))
            first_stamp[topic] = _stamp_sec(pc_msg)

        elif args.save_images and topic == "/dynanav/camera":
            img_msg = deserialize_message(data, img_cls)
            st = _stamp_sec(img_msg)
            st_ns = _stamp_ns(img_msg)
            first_stamp.setdefault(topic, st)
            last_stamp[topic] = st
            arr = np.frombuffer(bytes(img_msg.data), dtype=np.uint8).reshape(img_msg.height, img_msg.width, -1)
            if arr.shape[2] == 3:
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            else:
                gray = arr[:, :, 0]
            fname = f"{st_ns}.png"
            cv2.imwrite(str(rgb_dir / fname), gray)
            rgb_csv_lines.append(f"{st_ns},{fname}")

        elif topic in odom_topics:
            msg = deserialize_message(data, odom_cls)
            st = _stamp_sec(msg)
            first_stamp.setdefault(topic, st)
            last_stamp[topic] = st
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            odom_buf[topic].append((st, [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]))

    del writer

    # 按传感器实际时间戳区间裁切真值并写出 gt.tum
    if first_stamp and last_stamp:
        t0 = min(first_stamp.values()) - 0.5
        t1 = max(last_stamp.values()) + 0.5
        mask = (gt_t_s >= t0) & (gt_t_s <= t1)
        gt_t_s, gt_p_s, gt_q_s = gt_t_s[mask], gt_p_s[mask], gt_q_s[mask]
    save_tum_trajectory(out_dir / "gt.tum", gt_t_s, gt_p_s, gt_q_s)

    for topic, fname in odom_topics.items():
        rows = odom_buf[topic]
        if rows:
            t_arr = np.array([r[0] for r in rows], dtype=np.float64)
            p_arr = np.array([r[1] for r in rows], dtype=np.float64)
            q_arr = np.array([r[2] for r in rows], dtype=np.float64)
            save_tum_trajectory(anchors_dir / fname, t_arr, p_arr, q_arr)

    if args.save_images:
        imu_csv = out_dir / "orbslam3" / "imu0" / "data.csv"
        imu_csv.parent.mkdir(parents=True, exist_ok=True)
        imu_csv.write_text("\n".join(imu_csv_lines) + "\n", encoding="utf-8")
        cam_csv = out_dir / "orbslam3" / "cam0" / "data.csv"
        cam_csv.write_text("\n".join(rgb_csv_lines) + "\n", encoding="utf-8")

    audit = {
        "dataset": "Isaac_TwoFloor_Explore",
        "gt_poses": int(len(gt_t_s)),
        "gt_time_range_s": [float(gt_t_s[0]), float(gt_t_s[-1])],
        "imu_first300_acc_norm_mean_mps2": float(np.mean(imu_norms)) if imu_norms else None,
        "imu_unit_detected": "m/s^2" if imu_norms and np.mean(imu_norms) > 5.0 else "g_or_other",
        "topic_counts": counts,
        "first_stamp_s": first_stamp,
        "last_stamp_s": last_stamp,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
