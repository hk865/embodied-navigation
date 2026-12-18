"""从原始包抽取等时间间隔的静态截面材料，不读取外部里程计、导航解或真值。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

RGB = "/camera/color/image_raw/compressed"
DEPTH = "/camera/aligned_depth_to_color/image_raw/compressedDepth"
SCAN = "/livox/mid360/lidar"


def extract(path, target):
    store = get_typestore(Stores.ROS1_NOETIC)
    cv2.setNumThreads(1)
    with Reader(path) as r:
        channels = {c.topic: c for c in r.connections if c.topic in (RGB, DEPTH, SCAN)}
        custom = channels[SCAN]
        store.register(get_types_from_msg(custom.msgdef.data, custom.msgtype))
        ns = np.linspace(r.start_time, r.end_time, 65, dtype=np.int64)[1::2]
        for i, t in enumerate(ns):
            group = {k: {} for k in (RGB, DEPTH, SCAN)}
            for c, _, raw in r.messages(connections=channels.values(), start=int(t)-300000000,
                                        stop=int(t)+300000000):
                msg = store.deserialize_ros1(raw, c.msgtype)
                stamp = msg.header.stamp
                group[c.topic][stamp.sec * 10**9 + stamp.nanosec] = msg
            pairs = group[RGB].keys() & group[DEPTH].keys()
            if not pairs or not group[SCAN]:
                print(path.stem, i, "unpaired")
                continue
            cam = min(pairs, key=lambda x: (abs(x - int(t)), x))
            scan = min(group[SCAN], key=lambda x: abs(x + 50000000 - cam))
            if abs(scan + 50000000 - cam) > 60000000:
                print(path.stem, i, "clock")
                continue
            color, depth = group[RGB][cam], group[DEPTH][cam]
            assert "16UC1" in depth.format
            gray = cv2.imdecode(color.data, cv2.IMREAD_GRAYSCALE)
            z = cv2.imdecode(depth.data[12:], cv2.IMREAD_UNCHANGED)
            assert gray.shape == z.shape == (480, 640) and z.dtype == np.uint16
            p = np.asarray([(v.x, v.y, v.z) for v in group[SCAN][scan].points])
            ok = np.isfinite(p).all(axis=1) & (np.linalg.norm(p, axis=1) > 0.5)
            np.savez_compressed(target / f"{path.stem}_{i:02}.npz", gray=gray, z=z,
                                lidar=p[ok], stamps=[int(t), cam, scan])
            print(path.stem, i, cam, scan, len(p), ok.sum(), (z > 0).mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    args.target.mkdir()
    for scene in ("Corridor02", "Dynamic03"):
        extract(args.source / (scene + ".bag"), args.target)
