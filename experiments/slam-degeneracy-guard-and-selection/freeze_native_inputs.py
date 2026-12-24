#!/usr/bin/env python3
"""从 ROS1 原包冻结三臂共用的定时点云和 IMU，保留传感器绝对时钟。"""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from eval_local_degeneracy import iter_bag_messages

RAW = np.dtype([("t", "<u4"), ("xyz", "<f4", 3), ("intensity", "u1"), ("tag", "u1"), ("ring", "u1")])
TIMED = np.dtype([("xyz", "<f4", 3), ("intensity", "<f4"), ("t", "<u4"), ("ring", "u1"), ("pad", "u1", 3)])


def freeze(bag: Path, target: Path) -> None:
    """写入既有 Ouster 定时点接口所需的字段，保留每点纳秒偏移与线号。"""
    if bag.name not in {"Corridor02.bag", "Dynamic03.bag", "degenerate_seq_00.bag"}:
        raise ValueError("仅支持本次标定的三个序列")
    mid = bag.name != "degenerate_seq_00.bag"
    prefix = "/livox/mid360" if mid else "/livox"
    lidar, imu = prefix + "/lidar", prefix + "/imu"
    target.mkdir(parents=True)
    times, inertial = [], []
    with (target / "clouds.bin").open("xb") as stream:
        for topic, payload in iter_bag_messages(bag, {lidar, imu}):
            sec, ns, size = struct.unpack_from("<III", payload, 4)
            stamp = sec * 10**9 + ns
            pos = 16 + size
            if topic == imu:
                gyro = struct.unpack_from("<3d", payload, pos + 13 * 8)
                acc = struct.unpack_from("<3d", payload, pos + 25 * 8)
                inertial.append((stamp, *gyro, *acc))
                continue
            count, length = struct.unpack_from("<I4xI", payload, pos + 8)
            if count != length or len(payload) != pos + 20 + count * RAW.itemsize:
                raise ValueError(f"点数与载荷不一致 {stamp}")
            raw = np.frombuffer(payload, RAW, count, pos + 20)
            cloud = np.zeros(count, TIMED)
            for name in ("xyz", "intensity", "t", "ring"):
                cloud[name] = raw[name]
            stream.write(struct.pack("<QI", stamp, count))
            stream.write(cloud.tobytes())
            times.append(stamp)
    if not inertial or not times or np.any(np.diff(times) <= 0):
        raise ValueError("输入话题缺失或扫描时间倒序")
    # 传感器记录顺序可能受传输抖动影响，按 IMU 消息头排序并保留原始数值。
    inertial.sort(key=lambda x: x[0])
    norms = np.linalg.norm(np.array(inertial)[:, 4:], axis=1)
    mean = float(np.median(norms))
    # MID360 以重力为单位，室外序列已使用米每二次方秒。
    scale = 9.81 if mid else 1.0
    if not 7 < mean * scale < 13:
        raise ValueError(f"加速度模长中位数 {mean} 与预期的重力单位不符")
    with (target / "imu.bin").open("xb") as stream:
        for stamp, x, y, z, a, b, c in inertial:
            stream.write(struct.pack("<Q6d", stamp, x, y, z, a * scale, b * scale, c * scale))
    receipt = dict(bag=str(bag.resolve()), lidar=lidar, imu=imu, scans=len(times), imu_samples=len(inertial),
                   start_ns=times[0], end_ns=times[-1], median_acc_raw=mean, imu_scale=scale,
                   max_scan_gap_s=float(np.max(np.diff(times)) * 1e-9), sha256={})
    for path in (bag, target / "clouds.bin", target / "imu.bin"):
        with path.open("rb") as stream:
            receipt["sha256"][path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    text = json.dumps(receipt, indent=2, ensure_ascii=False)
    (target / "inputs.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.bag, args.output)
