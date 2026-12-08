#!/usr/bin/env python3
"""ROS1 实时订阅 nav_msgs/Odometry 并导出标准 8 列 TUM 轨迹文件的轻量工具。"""

from __future__ import annotations

import argparse
from pathlib import Path

import rospy
from nav_msgs.msg import Odometry


def main() -> int:
    parser = argparse.ArgumentParser(description="订阅 Odometry 话题并写出 TUM 轨迹")
    parser.add_argument("--topic", required=True, help="Odometry 话题名称")
    parser.add_argument("--output", required=True, type=Path, help="输出 TUM 文件路径")
    args, _ = parser.parse_known_args()

    rospy.init_node("odom_tum_recorder", anonymous=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    handle = args.output.open("w", encoding="utf-8")
    count = [0]

    def _cb(msg: Odometry) -> None:
        t = float(msg.header.stamp.secs) + float(msg.header.stamp.nsecs) * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        handle.write(
            f"{t:.9f} {p.x:.6f} {p.y:.6f} {p.z:.6f} "
            f"{q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n"
        )
        count[0] += 1
        if count[0] % 50 == 0:
            handle.flush()

    rospy.Subscriber(args.topic, Odometry, _cb, queue_size=1000)
    rospy.loginfo(f"[odom_tum_recorder] listening on {args.topic} -> {args.output}")
    try:
        rospy.spin()
    finally:
        handle.flush()
        handle.close()
        rospy.loginfo(f"[odom_tum_recorder] saved {count[0]} poses to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
