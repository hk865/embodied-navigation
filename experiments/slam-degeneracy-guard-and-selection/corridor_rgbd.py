"""长廊实验共用的原始彩色和对齐深度消息解码。"""

from pathlib import Path
import struct

import numpy as np

from eval_local_degeneracy import iter_bag_messages

LIDAR = "/livox/mid360/lidar"
COLOR = "/camera/color/image_raw/compressed"
DEPTH = "/camera/aligned_depth_to_color/image_raw/compressedDepth"


def compressed_images(path: Path, topics):
    """流式给出消息头时间与压缩图像体，激光话题只用于取得采样原点。"""
    for topic, payload in iter_bag_messages(path, topics):
        _, sec, ns, size = struct.unpack_from("<IIII", payload)
        stamp = sec * 1_000_000_000 + ns
        if topic == LIDAR:
            yield stamp, topic, None
        else:
            offset = 24 + size + struct.unpack_from("<I", payload, 16 + size)[0]
            yield stamp, topic, payload[offset:]


def decode_pair(pair):
    """解码彩色图和同戳压缩深度图，并验证对应相机标定。"""
    import cv2

    gray = cv2.imdecode(np.frombuffer(pair[COLOR], np.uint8), cv2.IMREAD_GRAYSCALE)
    depth = cv2.imdecode(np.frombuffer(pair[DEPTH][12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if gray is None or depth is None or gray.shape != (480, 640) or depth.shape != gray.shape:
        raise ValueError("图像解码失败或尺寸不符合 D435i 标定")
    return gray, depth
