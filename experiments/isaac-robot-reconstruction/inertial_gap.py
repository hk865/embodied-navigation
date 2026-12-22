"""用同包 /clock 确认单个 IMU 丢帧，单独派生插值对照，保留原始传感器记录。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from inertial_support import IMU_PERIOD_NS
from read_recording import messages


def interpolate_one(clock, stamps, samples):
    """要求实收时戳和物理时钟逐个相等，仅允许内部一处孤立缺样。"""
    # 录包可能同时丢时钟、重复、跨代、从运动中途开始，均不能推测丢失的物理步。
    if (len(clock) != len(stamps)+1 or len(stamps) != len(samples) or
            np.any(np.abs(np.diff(clock) - IMU_PERIOD_NS) >= IMU_PERIOD_NS//2)):
        raise ValueError("需要连续物理时钟和恰好一个 IMU 缺样")
    missing = np.flatnonzero(clock[:-1] != stamps)
    if not len(missing) or missing[0] == 0:
        raise ValueError("不能外推首尾 IMU")
    i = int(missing[0])
    if not np.array_equal(clock[i+1:], stamps[i:]):
        raise ValueError("IMU 与物理时钟未逐点配对")
    ratio = (clock[i]-clock[i-1]) / (clock[i+1]-clock[i-1])
    value = (1.-ratio)*samples[i-1]+ratio*samples[i]
    return np.insert(samples, i, value, axis=0), i


def derive(bag, sensors, output):
    """只读 /clock 和已解包的六轴测量。修复标识与源文件摘要随输出保存。"""
    from rclpy.time import Time

    clock = np.fromiter((Time.from_msg(m.clock).nanoseconds for _, m in messages(bag, ("/clock",))),
                        dtype=np.int64)
    with np.load(sensors/"imu.npz") as imu:
        values, i = interpolate_one(clock, imu["stamp_ns"], imu["samples"])
    output.mkdir(parents=True)
    for name in ("raw", "rgb", "scans.json", "recording.json", "mount.json", "post_vio_odometry.npz"):
        (output/name).symlink_to((sensors/name).resolve(strict=True))
    np.savez(output/"imu.npz", stamp_ns=clock, samples=values, interpolated_index=i)
    receipt = dict(method="linear_between_measured_neighbours", index=i, stamps_ns=clock[i-1:i+2].tolist(),
                   interpolated=values[i].tolist(), original_samples=len(clock)-1,
                   source=sha256_file(sensors/"imu.npz"), derived=sha256_file(output/"imu.npz"))
    atomic_write_json(output/"interpolation.json", receipt, indent=2)
    print(receipt)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bag", "sensors", "output"):
        cli.add_argument(name, type=Path)
    derive(**vars(cli.parse_args()))
