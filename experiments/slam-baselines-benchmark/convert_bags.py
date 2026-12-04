#!/usr/bin/env python3
"""利用 rosbags 在 ROS1 .bag 与 ROS2 MCAP 之间转换标准化传感器数据集（在 slam-bench-glim-kiss 容器中运行）。"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.rosbag1 import Writer as Ros1Writer
from rosbags.rosbag2 import StoragePlugin, Writer as Ros2Writer
from rosbags.typesys import Stores, get_typestore


def _ros1_m3dgr_to_mcap(bag_path: Path, mcap_dir: Path) -> None:
    """将 M3DGR 标准 ROS1 bag 中的 PointCloud2 + SI-IMU 转为 ROS2 MCAP（供 GLIM 与 KISS-ICP）。"""
    if mcap_dir.exists():
        shutil.rmtree(mcap_dir)

    src_store = get_typestore(Stores.ROS1_NOETIC)
    dst_store = get_typestore(Stores.ROS2_JAZZY)
    want_topics = {"/livox/mid360/points", "/livox/mid360/imu_mps2"}

    # ROS2 JAZZY 下的等价消息类型（去掉 ROS1 遗留的 seq 头部自动适配）
    msgtype_map = {
        "sensor_msgs/msg/PointCloud2": dst_store.types["sensor_msgs/msg/PointCloud2"],
        "sensor_msgs/msg/Imu": dst_store.types["sensor_msgs/msg/Imu"],
    }
    Time = dst_store.types["builtin_interfaces/msg/Time"]
    Header = dst_store.types["std_msgs/msg/Header"]
    PointField = dst_store.types["sensor_msgs/msg/PointField"]
    Vector3 = dst_store.types["geometry_msgs/msg/Vector3"]
    Quaternion = dst_store.types["geometry_msgs/msg/Quaternion"]
    PointCloud2 = dst_store.types["sensor_msgs/msg/PointCloud2"]
    Imu = dst_store.types["sensor_msgs/msg/Imu"]

    with AnyReader([bag_path], default_typestore=src_store) as reader, Ros2Writer(
        mcap_dir, version=9, storage_plugin=StoragePlugin.MCAP
    ) as writer:
        conns = {}
        for c in reader.connections:
            if c.topic in want_topics:
                conns[c.topic] = writer.add_connection(c.topic, c.msgtype, typestore=dst_store)
        for conn, ts_ns, rawdata in reader.messages():
            if conn.topic not in conns:
                continue
            msg = reader.deserialize(rawdata, conn.msgtype)
            hdr = Header(
                stamp=Time(sec=int(msg.header.stamp.sec), nanosec=int(msg.header.stamp.nanosec)),
                frame_id=str(msg.header.frame_id),
            )
            if conn.msgtype == "sensor_msgs/msg/Imu":
                out_msg = Imu(
                    header=hdr,
                    orientation=Quaternion(
                        x=float(msg.orientation.x),
                        y=float(msg.orientation.y),
                        z=float(msg.orientation.z),
                        w=float(msg.orientation.w),
                    ),
                    orientation_covariance=np.asarray(msg.orientation_covariance, dtype=np.float64),
                    angular_velocity=Vector3(
                        x=float(msg.angular_velocity.x),
                        y=float(msg.angular_velocity.y),
                        z=float(msg.angular_velocity.z),
                    ),
                    angular_velocity_covariance=np.asarray(msg.angular_velocity_covariance, dtype=np.float64),
                    linear_acceleration=Vector3(
                        x=float(msg.linear_acceleration.x),
                        y=float(msg.linear_acceleration.y),
                        z=float(msg.linear_acceleration.z),
                    ),
                    linear_acceleration_covariance=np.asarray(msg.linear_acceleration_covariance, dtype=np.float64),
                )
            elif conn.msgtype == "sensor_msgs/msg/PointCloud2":
                out_msg = PointCloud2(
                    header=hdr,
                    height=int(msg.height),
                    width=int(msg.width),
                    fields=[
                        PointField(name=f.name, offset=int(f.offset), datatype=int(f.datatype), count=int(f.count))
                        for f in msg.fields
                    ],
                    is_bigendian=bool(msg.is_bigendian),
                    point_step=int(msg.point_step),
                    row_step=int(msg.row_step),
                    data=np.asarray(msg.data, dtype=np.uint8),
                    is_dense=bool(msg.is_dense),
                )
            else:
                continue
            writer.write(conns[conn.topic], ts_ns, dst_store.serialize_cdr(out_msg, conn.msgtype))


def _isaac_mcap_to_ros1(cache_dir: Path, out_bag: Path) -> None:
    """将 Isaac sensors_lio_mcap 中的 PointCloud2 与 IMU 写入压缩 ROS1 bag（无 cv2 依赖）。"""
    mcap_dir = cache_dir / "sensors_lio_mcap"
    src_store = get_typestore(Stores.ROS2_JAZZY)
    dst_store = get_typestore(Stores.ROS1_NOETIC)

    Time = dst_store.types["builtin_interfaces/msg/Time"]
    Header = dst_store.types["std_msgs/msg/Header"]
    PointField = dst_store.types["sensor_msgs/msg/PointField"]
    Vector3 = dst_store.types["geometry_msgs/msg/Vector3"]
    Quaternion = dst_store.types["geometry_msgs/msg/Quaternion"]
    PointCloud2 = dst_store.types["sensor_msgs/msg/PointCloud2"]
    Imu = dst_store.types["sensor_msgs/msg/Imu"]

    if out_bag.exists():
        out_bag.unlink()

    writer = Ros1Writer(out_bag)
    with AnyReader([mcap_dir], default_typestore=src_store) as reader, writer:
        c_pc = writer.add_connection("/dynanav/lidar_rtx", "sensor_msgs/msg/PointCloud2", typestore=dst_store)
        c_imu = writer.add_connection("/dynanav/imu", "sensor_msgs/msg/Imu", typestore=dst_store)

        seq_pc = seq_imu = 0
        for conn, ts_ns, rawdata in reader.messages():
            if conn.topic == "/dynanav/imu":
                msg = reader.deserialize(rawdata, conn.msgtype)
                t_hdr_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                hdr = Header(
                    seq=seq_imu,
                    stamp=Time(sec=int(msg.header.stamp.sec), nanosec=int(msg.header.stamp.nanosec)),
                    frame_id=str(msg.header.frame_id),
                )
                seq_imu += 1
                out_msg = Imu(
                    header=hdr,
                    orientation=Quaternion(
                        x=float(msg.orientation.x),
                        y=float(msg.orientation.y),
                        z=float(msg.orientation.z),
                        w=float(msg.orientation.w),
                    ),
                    orientation_covariance=np.asarray(msg.orientation_covariance, dtype=np.float64),
                    angular_velocity=Vector3(
                        x=float(msg.angular_velocity.x),
                        y=float(msg.angular_velocity.y),
                        z=float(msg.angular_velocity.z),
                    ),
                    angular_velocity_covariance=np.asarray(msg.angular_velocity_covariance, dtype=np.float64),
                    linear_acceleration=Vector3(
                        x=float(msg.linear_acceleration.x),
                        y=float(msg.linear_acceleration.y),
                        z=float(msg.linear_acceleration.z),
                    ),
                    linear_acceleration_covariance=np.asarray(msg.linear_acceleration_covariance, dtype=np.float64),
                )
                writer.write(c_imu, t_hdr_ns, dst_store.serialize_ros1(out_msg, "sensor_msgs/msg/Imu"))

            elif conn.topic == "/dynanav/lidar_rtx":
                msg = reader.deserialize(rawdata, conn.msgtype)
                t_hdr_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
                hdr = Header(
                    seq=seq_pc,
                    stamp=Time(sec=int(msg.header.stamp.sec), nanosec=int(msg.header.stamp.nanosec)),
                    frame_id=str(msg.header.frame_id),
                )
                seq_pc += 1
                out_msg = PointCloud2(
                    header=hdr,
                    height=int(msg.height),
                    width=int(msg.width),
                    fields=[
                        PointField(name=f.name, offset=int(f.offset), datatype=int(f.datatype), count=int(f.count))
                        for f in msg.fields
                    ],
                    is_bigendian=bool(msg.is_bigendian),
                    point_step=int(msg.point_step),
                    row_step=int(msg.row_step),
                    data=np.asarray(msg.data, dtype=np.uint8),
                    is_dense=bool(msg.is_dense),
                )
                writer.write(c_pc, t_hdr_ns, dst_store.serialize_ros1(out_msg, "sensor_msgs/msg/PointCloud2"))


def main() -> int:
    parser = argparse.ArgumentParser(description="ROS1/ROS2 标准化 bag 互转工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("m3dgr-to-mcap")
    p1.add_argument("--ros1-bag", type=Path, required=True)
    p1.add_argument("--out-mcap-dir", type=Path, required=True)

    p2 = sub.add_parser("isaac-to-ros1")
    p2.add_argument("--cache-dir", type=Path, required=True)
    p2.add_argument("--out-bag", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "m3dgr-to-mcap":
        _ros1_m3dgr_to_mcap(args.ros1_bag, args.out_mcap_dir)
    else:
        _isaac_mcap_to_ros1(args.cache_dir, args.out_bag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
