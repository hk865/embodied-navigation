"""FAST-LIVO2 三通道 ROS2 MCAP 的一致性检查与独立发布目录。"""

from __future__ import annotations

import hashlib
import struct
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MESSAGE_TYPES = ("sensor_msgs/msg/Imu", "sensor_msgs/msg/PointCloud2", "sensor_msgs/msg/Image")
_FIELDS = [
    ("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 12, 7),
    ("t", 16, 6), ("reflectivity", 20, 4), ("ring", 22, 2), ("ambient", 24, 4), ("range", 28, 6),
]
_OUSTER = np.dtype({
    "names": [f[0] for f in _FIELDS], "offsets": [f[1] for f in _FIELDS],
    "formats": ["<f4"] * 4 + ["<u4", "<u2", "u1", "<u2", "<u4"], "itemsize": 32,
})


def lidar_fields(store):
    return [store.types["sensor_msgs/msg/PointField"](name, off, kind, 1)
            for name, off, kind in _FIELDS]


def ouster_points(source, intensity):
    """保持源点顺序，按 OusterPointXYZIRT 明确零填充和字段宽度。"""
    out = np.zeros(len(source), _OUSTER)
    for field in ("x", "y", "z", "t", "ring"):
        out[field] = source[field]
    out["intensity"] = intensity
    out["reflectivity"] = np.clip(intensity, 0, 65535)
    sq = sum(np.square(source[axis], dtype=np.float64) for axis in "xyz")
    if not np.isfinite(sq).all() or not np.isfinite(intensity).all():
        raise ValueError("non-finite lidar coordinate or intensity")
    out["range"] = np.minimum(np.sqrt(sq)*1000., 4e9)
    return out


def ros_message(store, header, fields, points):
    return store.types[MESSAGE_TYPES[1]](header, 1, len(points), fields, False, 32,
                                  points.nbytes, points.view(np.uint8), True)


def summarize(records, topics, writer=None, reference=None):
    """按顺序逐条比较时间戳和字节，图像旧缓存的 CDR 字段间填充字节单列。"""
    digest, counts, padding = hashlib.sha256(), Counter(), Counter()
    times = defaultdict(list)
    latest = -1
    for topic, raw, ts in records:
        if ts < latest or (times[topic] and ts <= times[topic][-1]):
            raise ValueError(f"record timestamp reversal: {topic} at {ts}")
        latest = ts
        index = topics.index(topic)
        sec, ns = struct.unpack_from("<II", raw, 4)
        if sec * 10**9 + ns != ts:
            raise ValueError(f"header/record mismatch: {topic} at {ts}")
        digest.update(struct.pack("<qBI", ts, index, len(raw)))
        digest.update(raw)
        counts[topic] += 1
        times[topic].append(ts)
        if writer is not None:
            writer.write(topic, raw, ts)
        if reference is not None:
            item = next(reference, None)
            if item is None:
                raise ValueError("reference ended before input")
            old_topic, expected, old_stamp = item
            if old_topic != topic or old_stamp != ts:
                raise ValueError(f"record order mismatch: {topic} at {ts}")
            if len(raw) != len(expected):
                raise ValueError(f"CDR length mismatch: {topic} at {ts}")
            if raw != expected:
                diffs = np.flatnonzero(np.frombuffer(raw, "u1") != np.frombuffer(expected, "u1"))
                if (index != 2 or raw[16:43] != b"camera_color_optical_frame\0"
                        or raw[56:61] != b"bgr8\0" or not set(diffs).issubset({43, 62, 63})):
                    raise ValueError(f"CDR mismatch: {topic} at {ts}, offsets {diffs[:15]}")
                padding.update(map(int, diffs))
    if reference is not None and next(reference, None) is not None:
        raise ValueError("unmatched end of reference")
    return dict(counts=dict(counts), sha256=digest.hexdigest(), padding=dict(padding),
                stamps_ns={k: [v[0], v[-1]] for k, v in times.items()})


def read_mcap(directory, expected):
    """按联合前端使用的 rosbag2 接口回读，拒绝额外通道。"""
    import rosbag2_py as ros

    reader = ros.SequentialReader()
    reader.open(ros.StorageOptions(uri=str(directory), storage_id="mcap"), ros.ConverterOptions("", ""))
    topics = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topics != dict(zip(expected, MESSAGE_TYPES)):
        raise ValueError(f"unexpected MCAP topic list: {topics}")
    while reader.has_next():
        yield reader.read_next()


def publish_mcap(output, topics, records):
    """将 CDR 记录写到独立暂存目录。读回的所有记录与输入一致才能交付。"""
    import rosbag2_py as ros

    path = Path(output) / "sensors_livo_10hz_mcap"
    tmp = Path(output) / "staging"
    if path.exists() or tmp.exists():
        raise FileExistsError(output)
    writer = ros.SequentialWriter()
    writer.open(ros.StorageOptions(uri=str(tmp), storage_id="mcap"), ros.ConverterOptions("cdr", "cdr"))
    for i, topic in enumerate(topics):
        writer.create_topic(ros.TopicMetadata(id=i, name=topic, type=MESSAGE_TYPES[i], serialization_format="cdr"))
    start = summarize(records, topics, writer=writer)
    del writer
    end = summarize(read_mcap(tmp, topics), topics)
    if end != start:
        raise ValueError("MCAP round-trip digest mismatch")
    tmp.rename(path)
    return {"write": start, "read": end}
