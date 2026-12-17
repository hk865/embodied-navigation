"""只导出回放输入的三路传感器消息，并顺序复读核验 MCAP。"""
import argparse
from collections import Counter
import heapq
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField

from dataset import images, imu, scans


IMU, CLOUD, IMAGE = "/os1/imu", "/os1/points", "/office/color"
TYPES = {IMU: Imu, CLOUD: PointCloud2, IMAGE: Image}
SWEEP = 100_000_000
# 严格按照 replay.cpp 的 24 字节布局，包含强度占位和末尾三字节对齐。
POINT = np.dtype(dict(names=["xyz", "t", "ring"], formats=[("<f4", 3), "<u4", "u1"],
                      offsets=[0, 16, 20], itemsize=24))


def header(msg, ns):
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 1_000_000_000)
    return msg


def imu_stream(root):
    for ns, w, a in imu(root):
        msg = header(Imu(), ns)
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = w.tolist()
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = a.tolist()
        yield ns, IMU, msg


def camera_stream(root):
    for ns, path in images(root):
        if not path.resolve().is_relative_to((root/"images").resolve()) or path.suffix != ".jpg":
            raise ValueError(f"图像路径不在采集目录内 {path}")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"图像解码失败 {path}")
        msg = header(Image(), ns)
        msg.height, msg.width = frame.shape[:2]
        msg.step = frame.strides[0]
        msg.encoding = "bgr8"
        msg.data = frame.tobytes()
        yield ns, IMAGE, msg


def cloud_stream(root, limit):
    for ns, pts in islice(scans(root), limit):
        if np.any(pts["ch"] >= 32) or np.any(pts["ns"] >= SWEEP):
            raise ValueError(f"线号或束时越界 {ns}")
        data = np.zeros(len(pts), dtype=POINT)
        data["xyz"], data["t"], data["ring"] = pts["xyz"], pts["ns"], pts["ch"]
        msg = header(PointCloud2(), ns)
        msg.height, msg.width = 1, len(pts)
        msg.is_dense = True
        msg.point_step, msg.row_step = POINT.itemsize, data.nbytes
        fields = ("x", "y", "z", "intensity", "t", "ring")
        types = (PointField.FLOAT32,)*4 + (PointField.UINT32, PointField.UINT8)
        msg.fields = [PointField(name=name, count=1, datatype=typ, offset=4*i)
                      for i, (name, typ) in enumerate(zip(fields, types))]
        msg.data = data.tobytes()
        yield ns + SWEEP, CLOUD, msg


def ordered(root, limit):
    """并列先发 IMU，再发整扫，最后发图像。末圈同一时刻的图像仍要保留。"""
    last, count, until = -1, 0, None
    streams = imu_stream(root), cloud_stream(root, limit), camera_stream(root)
    for ns, topic, msg in heapq.merge(*streams, key=lambda item: item[0]):
        if until is not None and ns > until:
            break
        if ns < last:
            raise ValueError(f"输入顺序倒退 {topic}")
        last = ns
        if topic == CLOUD:
            count += 1
            if count == limit:
                until = ns
        yield ns, topic, msg


def verify_metadata(output, read_count):
    """本机 Jazzy 的单文件计数会重复累计，核实容器和总数后仅同步侧车分项。"""
    io = rosbag2_py.MetadataIo()
    meta = io.read_metadata(str(output))
    files = meta.files
    if len(files) != 1 or meta.message_count != read_count:
        raise RuntimeError("包元数据与复读总数不一致")
    path = output/files[0].path
    if rosbag2_py.Info().read_metadata(str(path), "mcap").message_count != read_count:
        raise RuntimeError("容器消息数与复读总数不一致")
    if files[0].message_count != read_count:
        files[0].message_count = read_count
        meta.files = files
        io.write_metadata(str(output), meta)
        if io.read_metadata(str(output)).files[0].message_count != read_count:
            raise RuntimeError("文件消息计数未同步")


def export(root, output, limit):
    # 沿用 prepare_isaac_ros2.py 的 Jazzy 顺序读写入口，始终创建新目录。
    store = rosbag2_py.StorageOptions(uri=str(output), storage_id="mcap")
    converter = rosbag2_py.ConverterOptions("cdr", "cdr")
    writer = rosbag2_py.SequentialWriter()
    writer.open(store, converter)
    try:
        for i, (topic, kind) in enumerate(TYPES.items(), 1):
            writer.create_topic(rosbag2_py.TopicMetadata(
                id=i, name=topic, type="sensor_msgs/msg/" + kind.__name__, serialization_format="cdr"))
        for ns, topic, msg in ordered(root, limit):
            writer.write(topic, serialize_message(msg), ns)
    finally:
        writer.close()
    reader = rosbag2_py.SequentialReader()
    reader.open(store, converter)
    counts = Counter()
    for ns, topic, msg in ordered(root, limit):
        name, raw, stamp = reader.read_next()
        if (name, stamp) != (topic, ns) or deserialize_message(raw, TYPES[topic]) != msg:
            raise RuntimeError(f"回读消息不一致 {topic} {ns}")
        counts[topic] += 1
    if reader.has_next() or set(counts) != set(TYPES):
        raise RuntimeError(f"回读通道缺失或存在额外消息 {counts}")
    verify_metadata(output, counts.total())
    print(json.dumps(dict(verified=True, counts=counts, limit_scans=limit)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit-scans", type=int)
    args = parser.parse_args()
    if args.limit_scans is not None and args.limit_scans < 1:
        parser.error("--limit-scans 必须为正数")
    data = (Path(os.environ["PROJECT_DATA_ROOT"])/"embodied-navigation").resolve()
    dest = args.output.resolve()
    if dest.exists() or not dest.is_relative_to(data/"runs") or not dest.parent.is_dir():
        parser.error("请传入数据卷 runs 下的全新包名，父目录须已存在")
    mount = subprocess.check_output(["findmnt", "-T", str(dest.parent), "-no", "TARGET"], text=True).strip()
    if mount in ("/", "/home") or shutil.disk_usage(dest.parent).free < 80 * 2**30:
        parser.error("请核对挂载与 80 GiB 余量")
    export(args.input, dest, args.limit_scans)
