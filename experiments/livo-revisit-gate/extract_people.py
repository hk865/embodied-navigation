"""对齐前端实际 RGB 与独立深度图，核对原始 JPEG 和输入像素。"""
from pathlib import Path
import hashlib
import json
import struct
import sys

import cv2
import numpy as np
import rosbag2_py as bag
from rclpy.serialization import deserialize_message
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore
from sensor_msgs.msg import Image


def stamp_ns(msg):
    stamp = msg.header.stamp
    return stamp.sec*10**9 + stamp.nanosec


def read_color(path):
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(path), storage_id="mcap"), bag.ConverterOptions("", ""))
    reader.set_filter(bag.StorageFilter(topics=["/camera/color/image_raw"]))
    colors, digest = {}, hashlib.sha256()
    index = 0
    while reader.has_next():
        _, payload, record = reader.read_next()
        digest.update(struct.pack("<qI", record, len(payload)))
        digest.update(payload)
        if index % 5 == 0:
            image = deserialize_message(payload, Image)
            t = stamp_ns(image)
            if t in colors or image.encoding != "bgr8" or image.step != image.width*3:
                raise ValueError("RGB format")
            colors[t] = np.frombuffer(image.data, np.uint8).reshape(image.height, image.width, 3)
        index += 1
    return colors, index, digest.hexdigest()


def pair(source, colors):
    store = get_typestore(Stores.ROS1_NOETIC)
    verified, depths = set(), {}
    with Reader(source) as r:
        channels = [c for c in r.connections if c.topic in {
            "/camera/color/image_raw/compressed", "/camera/aligned_depth_to_color/image_raw/compressedDepth"
        }]
        if len(channels) != 2:
            raise ValueError("raw image channels")
        for c, _, payload in r.messages(connections=channels):
            msg = store.deserialize_ros1(payload, c.msgtype)
            t = stamp_ns(msg)
            if c.topic.endswith("compressedDepth"):
                if t in depths or not msg.format.startswith("16UC1; compressedDepth"):
                    raise ValueError("depth format")
                depths[t] = msg.data
            elif t in colors:
                if t in verified or not np.array_equal(cv2.imdecode(msg.data, 1), colors[t]):
                    raise ValueError("image mismatch")
                verified.add(t)
    if len(verified) != len(colors):
        raise ValueError("missing RGB frames")
    keys = np.asarray(sorted(depths), dtype=np.int64)
    rgb_ns = np.asarray(sorted(colors), dtype=np.int64)
    d_ns, images = [], []
    for t in rgb_ns:
        dt = int(keys[np.argmin(np.abs(keys-t))])
        depth = cv2.imdecode(depths[dt][12:], cv2.IMREAD_UNCHANGED)
        if depth is None or depth.shape != colors[t].shape[:2] or depth.dtype != np.uint16:
            raise ValueError("depth decode")
        d_ns.append(dt)
        images.append(depth)
    return rgb_ns, np.asarray(d_ns, dtype=np.int64), images


def prepare(data, output, sequence):
    topic = data / f"cache/slam_baselines/M3DGR_{sequence}/sensors_livo_10hz_mcap"
    raw = data.parent / f"SLAM/M3DGR/{sequence}.bag"
    colors, count, digest = read_color(topic)
    rgb_ns, d_ns, images = pair(raw, colors)
    np.save(output / f"{sequence}.bgr.npy", np.stack([colors[t] for t in rgb_ns]))
    np.savez_compressed(output / f"{sequence}.aligned.npz", rgb_ns=rgb_ns, depth_ns=d_ns, depth=images)
    meta = dict(dataset=sequence, source="mcap", full_rgb_cdr_sha256=digest,
                image_count=count, selected=len(colors), raw_verified=len(rgb_ns),
                different_stamp=int(np.sum(rgb_ns!=d_ns)), max_gap_ns=int(np.max(abs(rgb_ns-d_ns))),
                rejected_gap=int(np.sum(abs(rgb_ns-d_ns)>20_000_000)))
    (output / f"{sequence}.source.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
