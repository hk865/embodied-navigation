"""按原始纳秒时钟导出独立 IMU，不能将真值插入预积分。"""
import argparse
from pathlib import Path
import struct

from sensor_msgs.msg import Imu

from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages


def export_imu(source, target):
    """记录时间、三轴角速度及三轴比力，首尾零阶保持由预积分入口负责。"""
    count = 0
    with target.open("xb") as stream:
        for _, stamp, msg in read_messages(source, {"/livox/mid360/imu_mps2": Imu}):
            w, a = msg.angular_velocity, msg.linear_acceleration
            stream.write(struct.pack("<q6d", stamp, w.x, w.y, w.z, a.x, a.y, a.z))
            count += 1
    if not count:
        raise ValueError("原始包没有 IMU 样本")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(export_imu(args.bag, args.output))
