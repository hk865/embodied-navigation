#!/usr/bin/env python3
"""在 ROS1 Noetic 容器内将 orbslam3/cam0 相机图像按时间归并进已有的 ROS1 LIO bag，生成完整 sensors.bag。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import rosbag
import rospy
from cv_bridge import CvBridge
from std_msgs.msg import Header


def main() -> int:
    parser = argparse.ArgumentParser(description="将 cam0 图像归并到 Isaac ROS1 bag")
    parser.add_argument("--in-bag", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-bag", type=Path, required=True)
    args = parser.parse_args()

    cam_rows: list[tuple[int, Path]] = []
    cam_csv = args.cache_dir / "orbslam3" / "cam0" / "data.csv"
    cam_dir = args.cache_dir / "orbslam3" / "cam0" / "data"
    with cam_csv.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            cam_rows.append((int(row[0]), cam_dir / row[1]))

    bridge = CvBridge()
    cam_idx = 0

    with rosbag.Bag(str(args.in_bag), "r") as in_bag, rosbag.Bag(str(args.out_bag), "w", compression="lz4") as out_bag:
        def _flush_cams_until(limit_ns: int) -> None:
            nonlocal cam_idx
            while cam_idx < len(cam_rows) and cam_rows[cam_idx][0] <= limit_ns:
                t_ns, img_path = cam_rows[cam_idx]
                cam_idx += 1
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                stamp = rospy.Time(secs=t_ns // 1_000_000_000, nsecs=t_ns % 1_000_000_000)
                msg = bridge.cv2_to_imgmsg(img, encoding="mono8")
                msg.header = Header(stamp=stamp, frame_id="go2_camera_optical")
                out_bag.write("/dynanav/camera", msg, stamp)

        for topic, msg, t in in_bag.read_messages():
            t_ns = int(t.secs) * 1_000_000_000 + int(t.nsecs)
            _flush_cams_until(t_ns)
            out_bag.write(topic, msg, t)
        _flush_cams_until(1 << 62)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
