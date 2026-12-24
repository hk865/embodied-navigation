"""只拆 ROS 录包，不访问模拟真值。按消息头时刻导出实际送入前端的传感器与在线轨迹。"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from embodied_navigation.common.geometry.rigid import pose_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_TOPIC, OUSTER_DTYPE
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns


def open_recording(bag, topics=()):
    """按白名单读取 MCAP，保留原始序列化消息。"""
    import rosbag2_py

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("", ""))
    if topics:
        reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    return reader


def arrivals(bag, topics=()):
    """同时保留记录端时钟，供因果回放核对异步到达次序。"""
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = open_recording(bag, topics)
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if not topics or t.name in topics}
    while reader.has_next():
        topic, data, received = reader.read_next()
        yield topic, deserialize_message(data, types[topic]), received


def messages(bag, topics=()):
    """按录包次序迭代指定话题的消息。"""
    for topic, message, _ in arrivals(bag, topics):
        yield topic, message


def installation(result, out):
    """从收据白名单提取固定安装几何。"""
    mount = load_json(result)["sensor_installation"]
    if mount["lidar"]["published_frame"] != "go2_imu":
        raise ValueError("当前适配器读取以 IMU 为坐标原点的 RTX 消息")
    fields = {k: mount[k] for k in ("imu_translation_in_base", "camera_translation_in_base",
                                   "camera_intrinsics", "camera_optical_R_from_IMU",
                                   "camera_optical_translation_from_IMU")}
    fields["lidar_translation_in_IMU"] = mount["lidar"]["lidar_translation_in_IMU"]
    atomic_write_json(out / "mount.json", fields, indent=2)


def raw_packet(msg):
    """保留未做运动补偿的 IMU 坐标端点、束时、线号和原始强度。"""
    if msg.cloud.point_step != OUSTER_DTYPE.itemsize or msg.cloud.is_bigendian:
        raise ValueError("不支持的原始雷达布局")
    packet = np.frombuffer(msg.cloud.data, dtype=OUSTER_DTYPE)
    xyz = np.column_stack([packet[k] for k in ("x", "y", "z")])
    return dict(xyz=xyz, t=packet["t"], ring=packet["ring"], intensity=packet["intensity"],
                start=msg.source_start_ns, end=msg.source_end_ns, frame_start=msg.coordinate_frame_start_ns)


def unpack_scan(msg, dest):
    """按源扫描结束时间归档完整逐束观测。"""
    np.savez(dest / f"{msg.source_end_ns}.npz", **raw_packet(msg))


def imu_sample(msg):
    """按角速度、线加速度的顺序取出六轴测量。"""
    g, a = msg.angular_velocity, msg.linear_acceleration
    return [g.x, g.y, g.z, a.x, a.y, a.z]


def rgb_pixels(msg):
    """将原始三通道图像缓冲区解释为彩色像素数组。"""
    if msg.encoding != "rgb8" or msg.step != msg.width*3:
        raise ValueError(f"unexpected RGB format: {msg.encoding}, step={msg.step}")
    return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)


def pose_input(message):
    """原生里程计在离线和回调侧共用同一四元数归一化及坐标约定。"""
    p, q = message.pose.pose.position, message.pose.pose.orientation
    return pose_transform([p.x, p.y, p.z], [q.w, q.x, q.y, q.z])


def extract(bag, out, *, image_stamps=None, scan_ends=None):
    """复核所有原始扫描，可按事先选定的时刻物化图像和束，避免逐帧复制整包。"""
    from nav_msgs.msg import Odometry

    rgb = out / "rgb"
    rgb.mkdir(parents=True)
    (out/"raw").mkdir()
    stamps = defaultdict(list)
    imu, scans, odom, calibrations = [], [], defaultdict(list), set()
    for topic, msg in messages(bag):
        if topic == "/clock" or topic == "/dynanav/backend/status":
            continue
        stamp = message_stamp_ns(msg.cloud if topic == COMPLETE_SCAN_TOPIC else msg)
        stamps[topic].append(stamp)
        if topic == COMPLETE_SCAN_TOPIC:
            if scan_ends is None or msg.source_end_ns in scan_ends:
                unpack_scan(msg, out/"raw")
            scans.append(dict(stamp=stamp, seq=msg.sequence, session=msg.session_id,
                              start=msg.source_start_ns, end=msg.source_end_ns,
                              native_frame=msg.native_frame_id, points=msg.cloud.width,
                              sha256=sha256(msg.cloud.data).hexdigest()))
        elif topic == "/dynanav/camera":
            if image_stamps is None or stamp in image_stamps:
                pixels = rgb_pixels(msg)
                Image.fromarray(pixels).save(rgb / f"{stamp}.png", compress_level=1)
        elif topic == "/dynanav/camera_info":
            calibrations.add((msg.width, msg.height, *map(float, msg.k)))
        elif topic == "/dynanav/imu":
            imu.append(imu_sample(msg))
        elif isinstance(msg, Odometry):
            odom[topic].append(pose_input(msg))
    for topic, poses in odom.items():
        np.savez(out / (topic.split("/")[-1]+".npz"),
                 stamp_ns=np.asarray(stamps[topic], dtype=np.int64), poses=np.stack(poses))
    np.savez(out / "imu.npz", stamp_ns=np.asarray(stamps["/dynanav/imu"], dtype=np.int64),
             samples=np.asarray(imu))
    atomic_write_json(out / "scans.json", scans)
    result = {"intrinsics": sorted(calibrations), "topics": {}}
    for topic, times in stamps.items():
        gaps = np.diff(times)
        result["topics"][topic] = dict(count=len(times), first=times[0], last=times[-1],
                                       duplicated=len(times)-len(set(times)), backwards=int((gaps < 0).sum()),
                                       max_gap_ns=int(gaps.max(initial=0)))
    atomic_write_json(out / "recording.json", result, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    extract(args.bag, args.out)
    installation(args.result, args.out)
