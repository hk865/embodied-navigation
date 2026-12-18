"""从前端未订阅的深度通道提取定步长留出视角。"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore


def extract(path, output):
    store = get_typestore(Stores.ROS1_NOETIC)
    times, depths = [], []
    with Reader(path) as reader:
        channels = [c for c in reader.connections
                    if c.topic == "/camera/aligned_depth_to_color/image_raw/compressedDepth"]
        if not channels:
            raise ValueError("depth channel missing")
        for i, (conn, _, raw) in enumerate(reader.messages(connections=channels)):
            if i % 15:
                continue
            msg = store.deserialize_ros1(raw, conn.msgtype)
            if not msg.format.startswith("16UC1; compressedDepth"):
                raise ValueError(msg.format)
            frame = cv2.imdecode(msg.data[12:], cv2.IMREAD_UNCHANGED)
            if frame is None or frame.dtype != np.uint16 or frame.shape != (480, 640):
                raise ValueError("unexpected depth format")
            t = msg.header.stamp
            times.append(t.sec + 1e-9 * t.nanosec)
            depths.append(frame)
    np.savez_compressed(output, time=times, depth=depths)
    print(path.name, i + 1, len(times), times[0], times[-1], np.median(np.diff(times)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    options = cli.parse_args()
    extract(options.source, options.output)
