"""直接将 M3DGR 原始 ROS1 消息重排并转换为三路 FAST-LIVO2 输入。"""

from __future__ import annotations

import heapq
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .livo_recording import (
    MESSAGE_TYPES, lidar_fields, ouster_points, publish_mcap, read_mcap, ros_message, summarize,
)


# 输出只具有定位输入权限。对齐深度、动捕和相机 IMU 不参与转换。
_SOURCE = ("/livox/mid360/imu", "/livox/mid360/lidar", "/camera/color/image_raw/compressed")
_TARGET = ("/livox/mid360/imu_mps2", "/livox/mid360/points", "/camera/color/image_raw")
_LIVOX = np.dtype([
    ("t", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ("reflectivity", "u1"), ("tag", "u1"), ("ring", "u1"),
])


def livox_samples(raw: bytes, offset: int):
    """解析已核对消息定义的紧凑点数组，保留每点纳秒时差和原始行号。"""
    base, count, actual = struct.unpack_from("<QI4xI", raw, offset)
    offset += 20
    if count != actual or len(raw)-offset != count * _LIVOX.itemsize or not count:
        raise ValueError("invalid Livox point count")
    return np.frombuffer(raw, _LIVOX, offset=offset), base


def timed_points(raw: bytes, offset: int):
    source, base = livox_samples(raw, offset)
    return ouster_points(source, source["reflectivity"]), base


def ordered_records(messages, audit):
    """按传感器时钟发布，保留原记录时钟差。各通道头时钟须递增。"""
    seen, last, heap = Counter(), {}, []
    for conn, bag_ns, raw in messages:
        key = _SOURCE.index(conn.topic)
        seq, sec, ns, length = struct.unpack_from("<4I", raw)
        stamp = sec * 10**9 + ns
        if key in last and (seq != last[key][0]+1 or stamp <= last[key][1]):
            raise ValueError(f"sequence gap or timestamp reversal: {conn.topic} {seq}")
        last[key] = (seq, stamp)
        audit["record_delay_ns"][key].append(bag_ns - stamp)
        seen[key] += 1
        if key == 2 and (seen[key]-1) % 3:
            continue
        heapq.heappush(heap, (stamp, key, raw, 16+length))
        # 每路的最新头时钟给出下一条消息的下界。相同头时钟时让惯性和激光先于相机。
        if len(last) == len(_SOURCE):
            limit = min(pair[1] for pair in last.values())
            while heap and heap[0][0] <= limit:
                yield heapq.heappop(heap)
    while heap:
        yield heapq.heappop(heap)
    audit["source_count"] = {_SOURCE[i]: seen[i] for i in range(3)}


def source_records(source: Path, audit):
    """复现历史缓存的 ROS1 单位转换、逐点布局与相机步长，直接生成 ROS2 CDR。"""
    import cv2
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    one, two = get_typestore(Stores.ROS1_NOETIC), get_typestore(Stores.ROS2_JAZZY)
    fields = lidar_fields(two)
    audit["record_delay_ns"] = defaultdict(list)
    stats = defaultdict(list)
    with Reader(source) as bag:
        channels = [c for c in bag.connections if c.topic in _SOURCE]
        if Counter(c.topic for c in channels) != Counter(_SOURCE):
            raise ValueError("missing or duplicate source channel")
        if next(c.digest for c in channels if c.topic == _SOURCE[1]) != "e4d6829bdfe657cb6c21a746c86b21a6":
            raise ValueError("unsupported Livox CustomMsg schema")
        for stamp, key, raw, offset in ordered_records(bag.messages(connections=channels), audit):
            if key == 0:
                msg = one.deserialize_ros1(raw, MESSAGE_TYPES[0])
                a = msg.linear_acceleration
                norms = stats["acceleration_raw"]
                norms.append(float(np.linalg.norm([a.x, a.y, a.z])))
                if not np.isfinite(norms[-1]) or np.mean(norms[:20]) >= 5.0:
                    raise ValueError("expected acceleration in g")
                a.x *= 9.80665
                a.y *= 9.80665
                a.z *= 9.80665
            elif key == 1:
                points, base = timed_points(raw, offset)
                stats["timebase_minus_stamp_ns"].append(base-stamp)
                stats["points"].append(len(points))
                stats["max_offset_ns"].append(int(points["t"].max()))
                stats["offset_inversions"].append(int((points["t"][1:] < points["t"][:-1]).sum()))
                t = two.types["builtin_interfaces/msg/Time"](*divmod(stamp, 10**9))
                header = two.types["std_msgs/msg/Header"](t, raw[16:offset].decode())
                msg = ros_message(two, header, fields, points)
            else:
                img = one.deserialize_ros1(raw, "sensor_msgs/msg/CompressedImage")
                bgr = cv2.imdecode(img.data, cv2.IMREAD_COLOR)
                if bgr is None or bgr.shape != (480, 640, 3):
                    raise ValueError("unexpected image dimensions")
                msg = two.types[MESSAGE_TYPES[key]](img.header, 480, 640, "bgr8", 0, 1920, bgr.ravel())
            yield _TARGET[key], bytes(two.serialize_cdr(msg, MESSAGE_TYPES[key])), stamp
        for conn in channels:
            if audit["source_count"][conn.topic] != conn.msgcount:
                raise ValueError("missing source records")
    for i, values in audit.pop("record_delay_ns").items():
        stats["delay_ns_" + _SOURCE[i]] = values
    audit["ranges"] = {k: {"min": min(v), "max": max(v), "mean": float(np.mean(v))}
                       for k, v in stats.items()}


def convert(source: Path, output: Path, reference: Path | None = None):
    """写入独立目录，逐条摘要回读成功后才开放正式路径。"""
    output.mkdir(parents=True, exist_ok=False)
    audit = dict(source=source.name)
    records = source_records(source, audit)
    if reference:
        audit["comparison"] = summarize(records, _TARGET, reference=read_mcap(reference, _TARGET))
    else:
        audit.update(publish_mcap(output, _TARGET, records))
    (output/"channels.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit.get("comparison", audit.get("write"))))
