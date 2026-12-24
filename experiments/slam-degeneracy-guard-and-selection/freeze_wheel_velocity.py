#!/usr/bin/env python3
"""从 Corridor02 的轮速计冻结因果纵向速度观测，不读取里程计位姿。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from eval_local_degeneracy import iter_bag_messages
from m3dgr_geometry import T_BL


def wheel_geometry(calibration: Path) -> tuple[np.ndarray, float]:
    """由标定表第 1.5、1.6、1.8 节求惯导中的前进轴和轮系横向杆臂长度。"""
    document = calibration.read_text(encoding="utf-8")
    camera = re.search(r"`camera_imu` → `mid360` \| `\[(.*?)\]` \| `\[(.*?)\]`", document)
    wheel = re.search(r"body_T_wheel:.*?data:\s*\[(.*?)\]", document, re.DOTALL)
    if not camera or not wheel:
        raise ValueError("缺少相机惯导至激光或轮速计至相机惯导标定")
    rotation = np.fromstring(camera[2], sep=",").reshape(3, 3)
    translation = np.fromstring(camera[1], sep=",").reshape(3) + T_BL
    camera_wheel = np.fromstring(wheel[1], sep=",").reshape(4, 4)
    body_wheel = rotation @ camera_wheel[:3, :3]
    wheel_origin = rotation @ camera_wheel[:3, 3] + translation
    axis = body_wheel[:, 0]
    return axis / np.linalg.norm(axis), float(abs(body_wheel[:, 1] @ wheel_origin))


def decode_wheel(payload: memoryview) -> tuple[int, float, float, float]:
    """按 ROS1 nav_msgs/Odometry 布局只解码消息头、纵向轮速、偏航率和速度方差。"""
    sec, ns, size = struct.unpack_from("<3I", payload, 4)
    child_size = struct.unpack_from("<I", payload, 16 + size)[0]
    child = 20 + size
    if bytes(payload[16:16 + size]) != b"odom_combined" or bytes(payload[child:child + child_size]) != b"base_footprint":
        raise ValueError("轮式里程计坐标系与标定不一致")
    # 越过 7 个位姿分量和 36 个位姿协方差元素，直接取子坐标系中发布的速度。
    speed, yaw_rate, variance = struct.unpack_from("<d32xdd", payload, child + child_size + 43 * 8)
    if not np.isfinite([speed, yaw_rate, variance]).all() or variance < 0:
        raise ValueError("轮速、偏航率或纵向方差无效")
    return sec * 10**9 + ns, speed, yaw_rate, variance


def speed_sigma(variance: float, yaw_rate: float, lateral_arm: float) -> float:
    """采用运动时标称方差下限，转弯时将未校验横向杆臂引起的可能误差合入标准差。"""
    # 静止时发布的 1e-9 会让一个标量观测几乎锁死速度；运动档方差为 1e-3。
    return math.hypot(math.sqrt(max(variance, 1e-3)), lateral_arm * yaw_rate)


def freeze_wheel(bag: Path, calibration: Path, target: Path) -> dict:
    """逐条读写可用轮速；不做平滑、前视、重排或位置差分。"""
    if bag.name != "Corridor02.bag":
        raise ValueError("轮式先验只适用于已核对的 Corridor02")
    axis, lateral_arm = wheel_geometry(calibration)
    records = []
    target.mkdir(parents=True, exist_ok=True)
    with (target / "proprio.txt").open("x", encoding="utf-8") as stream:
        for _, payload in iter_bag_messages(bag, {"/odom"}):
            stamp, speed, yaw_rate, variance = decode_wheel(payload)
            if records and stamp <= records[-1][0]:
                raise ValueError("轮速时间戳未严格递增")
            sigma = speed_sigma(variance, yaw_rate, lateral_arm)
            sec, ns = divmod(stamp, 10**9)
            components = " ".join(f"{value:.12g}" for value in speed * axis)
            stream.write(f"{sec}.{ns:09d} {components} {sigma:.12g}\n")
            records.append((stamp, speed, yaw_rate, variance, sigma))
    if len(records) < 2:
        raise ValueError("轮速计消息不足")
    with (target / "forward.txt").open("x", encoding="utf-8") as stream:
        np.savetxt(stream, axis[None, :], fmt="%.15g")
    stamps, speed, yaw, variance, sigma = map(np.asarray, zip(*records))
    receipt = {
        "source": str(bag.resolve()), "topic": "/odom", "type": "nav_msgs/Odometry",
        "calibration": str(calibration.resolve()), "clock": "ROS header.stamp",
        "measurement": "base_footprint twist.linear.x (m/s)", "axes": 1,
        "forward_mid360_imu": axis.tolist(), "lateral_arm_m": lateral_arm,
        "sigma_mps": "hypot(sqrt(max(twist.covariance[0], 0.001)), lateral_arm_m * twist.angular.z)",
        "notes": "只约束前进轴，横向与垂向未知。未使用标定中可疑的长杆臂修正均值，转弯时增大标准差。",
        "samples": len(stamps), "start_ns": int(stamps[0]), "end_ns": int(stamps[-1]),
        "max_gap_s": float(np.max(np.diff(stamps)) * 1e-9),
        "speed_min_max_mps": [float(speed.min()), float(speed.max())],
        "yaw_rate_min_max_radps": [float(yaw.min()), float(yaw.max())],
        "source_variance_m2ps2": np.unique(variance).tolist(),
        "sigma_min_median_max_mps": np.quantile(sigma, [0, 0.5, 1]).tolist(),
        "sha256": {}, "status": "complete",
    }
    for source in (bag, calibration, Path(__file__), target / "proprio.txt", target / "forward.txt"):
        with source.open("rb") as stream:
            receipt["sha256"][source.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    with (target / "proprio.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return receipt


def main() -> None:
    """从显式给出的数据包和外参冻结同输入对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_wheel(args.bag, args.calibration, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
