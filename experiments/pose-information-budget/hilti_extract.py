"""只读提取 Hilti 2022 exp18，使用 ROS1 完整数据块生成按扫描索引的连续点缓存。"""

import argparse
import hashlib
import json
import os
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.rosbag1.reader import (
    Header,
    RecordType,
    decompressors,
    read_bytes,
    read_uint32,
)
from rosbags.typesys import Stores, get_typestore

IMU = "/alphasense/imu"
LIDAR = "/hesai/pandar"
MARKER = "/Point_name"
CLOUD = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "timestamp", "ring"],
        "formats": ["<f4"] * 4 + ["<f8", "<u2"],
        "offsets": [0, 4, 8, 16, 24, 32],
        "itemsize": 48,
    }
)
POINT = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("t", "<u4"),
        ("ring", "<u2"),
    ]
)
NS = 1_000_000_000


def records(stream, stop):
    """固定开读时的字节上限，允许前缀模式停在未传完的记录之前。"""
    while stream.tell() + 4 <= stop:
        start = stream.tell()
        length = read_uint32(stream)
        if start + length + 8 > stop:
            return
        stream.seek(start)
        header = Header.read(stream)
        size = read_uint32(stream)
        if stream.tell() + size > stop:
            return
        yield header, read_bytes(stream, size)


def messages(stream, info):
    """物理顺序读取，避免不完整下载依赖尾索引。完整压缩块内的损坏仍然报错。"""
    if stream.readline() != b"#ROSBAG V2.0\n":
        raise ValueError("不是 ROS1 bag v2")
    bag = Header.read(stream, RecordType.BAGHEADER)
    read_bytes(stream, read_uint32(stream))
    index = bag.get_uint64("index_pos")
    info.update(
        index_pos=index, declared_chunks=bag.get_uint32("chunk_count"), chunks=0
    )
    topics = {}
    for header, data in records(stream, min(index, info["source_bytes"])):
        if header.get_uint8("op") == RecordType.IDXDATA:
            continue
        if header.get_uint8("op") != RecordType.CHUNK:
            raise ValueError("未知的外层记录")
        block = BytesIO(decompressors[header.get_string("compression")](data))
        size = header.get_uint32("size")
        if block.getbuffer().nbytes != size:
            raise ValueError("解压后的块长度不符")
        for inner, raw in records(block, size):
            conn = inner.get_uint32("conn")
            if inner.get_uint8("op") == RecordType.CONNECTION:
                topics[conn] = inner.get_string("topic")
            elif inner.get_uint8("op") == RecordType.MSGDATA:
                yield topics[conn], inner.get_time("time"), raw
            else:
                raise ValueError("未知的块内记录")
        if block.tell() != size:
            raise ValueError("压缩块内部记录不完整")
        info["chunks"] += 1
        info["last_chunk_end"] = stream.tell()


def decode_cloud(msg):
    """点时间是绝对秒，以整数秒拆分后计算相对纳秒，保留原始点序。"""
    expected = [
        (n, CLOUD.fields[n][1], kind, 1)
        for n, kind in zip(CLOUD.names, [7, 7, 7, 7, 8, 4])
    ]
    fields = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
    if (
        msg.is_bigendian
        or msg.height != 1
        or msg.point_step != CLOUD.itemsize
        or fields != expected
        or msg.width == 0
        or msg.row_step != msg.width * msg.point_step
        or msg.row_step != len(msg.data)
    ):
        raise ValueError("Pandar 点布局变化")
    src = np.frombuffer(msg.data, dtype=CLOUD)
    ts = msg.header.stamp
    dt = np.rint((src["timestamp"] - ts.sec) * NS) - ts.nanosec
    if not np.isfinite(dt).all() or dt.min() < 0 or dt.max() > np.iinfo(np.uint32).max:
        raise ValueError(f"逐点时间超出非负纳秒范围，扫描序号 {msg.header.seq}")
    if np.any(np.diff(dt) < 0):
        raise ValueError(f"原始点序的时间回退，扫描序号 {msg.header.seq}")
    out = np.empty(msg.width, dtype=POINT)
    for field in ("x", "y", "z", "intensity", "ring"):
        out[field] = src[field]
    out["t"] = dt
    return out


def xyz(vector):
    return vector.x, vector.y, vector.z


def extract(stream, dest, info):
    store = get_typestore(Stores.ROS1_NOETIC)
    scans, imu, gyro, accel, offsets = [], [], [], [], [0]
    starts, ends, markers = [], [], []
    counts = Counter()
    frames = {}
    with (dest / "points.bin").open("xb") as output:
        for topic, stamp, raw in messages(stream, info):
            counts[topic] += 1
            if topic == MARKER:
                markers.append(
                    [stamp, store.deserialize_ros1(raw, "std_msgs/msg/String").data]
                )
            if topic not in (IMU, LIDAR):
                continue
            kind = (
                "sensor_msgs/msg/Imu" if topic == IMU else "sensor_msgs/msg/PointCloud2"
            )
            msg = store.deserialize_ros1(raw, kind)
            ts = msg.header.stamp
            if ts.sec * NS + ts.nanosec != stamp:
                raise ValueError(f"{topic} 记录时间与传感器时间不符")
            if frames.setdefault(topic, msg.header.frame_id) != msg.header.frame_id:
                raise ValueError(f"{topic} 坐标系发生变化")
            if topic == IMU:
                imu.append(stamp)
                gyro.append(xyz(msg.angular_velocity))
                accel.append(xyz(msg.linear_acceleration))
            else:
                points = decode_cloud(msg)
                scans.append(stamp)
                starts.append(int(points["t"][0]))
                ends.append(int(points["t"][-1]))
                offsets.append(offsets[-1] + len(points))
                points.tofile(output)
    if len(imu) < 2 or len(scans) < 2:
        raise ValueError("完整块尚不足两帧")
    for name, stamps in (("imu", imu), ("scan", scans)):
        ticks = np.diff(stamps)
        if ticks.min() <= 0:
            raise ValueError(f"{name} 消息顺序非严格递增")
        info[name] = {
            "n": len(stamps),
            "first": stamps[0],
            "last": stamps[-1],
            "step_ns": [int(x) for x in np.percentile(ticks, [0, 50, 100])],
        }
    if not np.isfinite((gyro, accel)).all():
        raise ValueError("IMU 样本存在非有限值")
    covered = np.flatnonzero(
        (np.asarray(scans) + starts >= imu[0]) & (np.asarray(scans) + ends <= imu[-1])
    )
    info.update(
        counts=dict(counts),
        frames=frames,
        points=offsets[-1],
        point_dtype=POINT.descr,
        start_offset_ns=[min(starts), max(starts)],
        end_offset_ns=[min(ends), max(ends)],
        covered_scans=len(covered),
        markers=markers,
    )
    np.savez(
        dest / "frames.npz",
        scan_ns=np.asarray(scans, dtype="<i8"),
        offsets=np.asarray(offsets, dtype="<i8"),
        imu_ns=np.asarray(imu, dtype="<i8"),
        gyro=np.asarray(gyro),
        accel=np.asarray(accel),
        first_dt_ns=np.asarray(starts),
        last_dt_ns=np.asarray(ends),
        covered=covered,
    )


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--prefix", action="store_true", help="仅核验已传完的完整块，禁止作为全长结果"
    )
    args = parser.parse_args()
    if args.dest.exists():
        parser.error("输出目录已存在，请使用新目录")
    staging = args.dest.with_name(args.dest.name + ".building")
    expected = Counter()
    if not args.prefix:
        with Reader(args.bag) as reader:
            for conn in reader.connections:
                expected[conn.topic] += conn.msgcount
    staging.mkdir(parents=True)
    info = {
        "source": args.bag.name,
        "prefix": args.prefix,
        "converter_sha256": digest(Path(__file__)),
    }
    with args.bag.open("rb") as stream:
        info["source_bytes"] = os.fstat(stream.fileno()).st_size
        extract(stream, staging, info)
    if not args.prefix and (
        info["chunks"] != info["declared_chunks"] or info["counts"] != expected
    ):
        raise ValueError("块计数或各话题计数与 ROS1 尾索引不符")
    if not args.prefix:
        info["bag_sha256"] = digest(args.bag)
    info["sha256"] = {
        name: digest(staging / name) for name in ("points.bin", "frames.npz")
    }
    receipt = json.dumps(info, ensure_ascii=False, indent=2)
    (staging / "manifest.json").write_text(receipt + "\n", encoding="utf-8")
    staging.rename(args.dest)
    print(receipt)


if __name__ == "__main__":
    main()
