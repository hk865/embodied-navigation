"""将未补偿运动的原始激光直接投影至同期 RGB-D，检查测量约定。"""

from __future__ import annotations

from collections import Counter, deque
import struct

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.perception.m3dgr_stream import timed_points
from .corridor_reference import _calibration, _DEPTH, _LASERS


def nearest_returns(xyz, camera, shape):
    """把同像素的前后回波压到最近可见光轴深度，返回原下标。"""
    height, width = shape
    rows = np.flatnonzero((xyz[:, 2] >= .5) & (xyz[:, 2] <= 6.))
    uv = np.rint(camera.project(xyz[rows])).astype(np.int32)
    u, v = uv.T
    keep = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    rows, uv = rows[keep], uv[keep]
    pixels = uv[:, 1] * width + uv[:, 0]
    order = np.lexsort((xyz[rows, 2], pixels))
    visible = order[np.flatnonzero(np.diff(pixels[order], prepend=-1))]
    return rows[visible], uv[visible]


def _measure(scan, base, frame, raw, camera, mount):
    import cv2

    depth = cv2.imdecode(raw[12:], cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != (480, 640) or depth.dtype != np.uint16:
        raise ValueError("unsupported depth frame")
    local = np.column_stack([scan[k] for k in "xyz"])
    xyz = local @ mount[:3, :3].T + mount[:3, 3]
    rows, uv = nearest_returns(xyz, camera, depth.shape)
    u, v = uv.T
    ref = depth[v, u].astype(float) * .001
    valid = (ref >= .5) & (ref <= 6.)
    window = np.ones((5, 5), np.uint8)
    high = cv2.dilate(depth, window)[v, u]
    low = cv2.erode(depth, window)[v, u]
    flat = (low >= 500) & (high <= 6000) & ((high - low) <= 80)
    flat &= (u >= 2) & (u < 638) & (v >= 2) & (v < 478)
    dt_ms = (base + scan["t"][rows].astype(np.int64) - frame) / 1e6
    residual = xyz[rows, 2] - ref
    return len(rows), np.column_stack((residual, dt_ms, ref, flat))[valid].astype(np.float32)


def _summarize(points):
    if not len(points):
        return dict(n=0)
    err, dt, _, _ = points.T
    return dict(n=len(points), abs_p50_p90_p95_m=np.percentile(np.abs(err), [50, 90, 95]).tolist(),
                signed_p50_m=float(np.median(err)), hit_10cm_fraction=float(np.mean(np.abs(err) <= .1)),
                more_than_20cm_in_front_fraction=float(np.mean(err < -.2)),
                more_than_20cm_behind_fraction=float(np.mean(err > .2)),
                dt_p05_p50_p95_ms=np.percentile(dt, [5, 50, 95]).tolist())


def _statistics(matches):
    views = [match[-1] for match in matches]
    errors = np.vstack(views)
    flat, close = errors[:, 3] > 0, np.abs(errors[:, 1]) <= 15
    medians = [float(np.median(np.abs(view[:, 0]))) for view in views if len(view)]
    if not medians:
        return dict(sweeps=len(matches), usable_sweeps=0)
    return dict(sweeps=len(matches), usable_sweeps=len(medians), pixels=sum(v[2] for v in matches),
                frame_abs_median_p10_p50_p90_m=np.percentile(medians, [10, 50, 90]).tolist(),
                frame_dt_range_ms=np.percentile([v[1] for v in matches], [0, 50, 100]).tolist(),
                all=_summarize(errors), smooth=_summarize(errors[flat]),
                near_time=_summarize(errors[close]), smooth_near_time=_summarize(errors[flat & close]),
                depth_below_2m=_summarize(errors[errors[:, 2] < 2.]),
                depth_2_to_4m=_summarize(errors[(errors[:, 2] >= 2.) & (errors[:, 2] < 4.)]),
                depth_4_to_6m=_summarize(errors[errors[:, 2] >= 4.]))


def audit_projection(bag, calibration):
    """先按原始扫序固定采样，再用最近的原始深度帧比较，不读任何估计位姿。"""
    import cv2
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    cv2.setNumThreads(1)
    store = get_typestore(Stores.ROS1_NOETIC)
    intrinsics, mounts = _calibration(calibration)
    camera = PinholeCamera(intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2])
    matched = {topic: [] for topic in _LASERS}
    clocks = {topic: [] for topic in _LASERS}
    counters = Counter()
    pending = deque()
    depth = deque(maxlen=32)

    def process(last=False):
        while pending and depth and (last or pending[0][1] <= depth[-1][0]):
            topic, center, base, scan = pending.popleft()
            frame, raw = min(depth, key=lambda pair: abs(pair[0] - center))
            if abs(frame - center) > 100_000_000:
                raise ValueError("no synchronous depth near scan")
            mount = mounts[_LASERS.index(topic)]
            pixels, data = _measure(scan, base, frame, raw, camera, mount)
            matched[topic].append((center, (frame-center)/1e6, pixels, data))

    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic in (*_LASERS, _DEPTH)]
        if len(channels) != 3 or len({c.topic for c in channels}) != 3:
            raise ValueError("missing or duplicate comparison channel")
        for c, _, raw in reader.messages(connections=channels):
            if c.topic == _DEPTH:
                image = store.deserialize_ros1(raw, c.msgtype)
                if image.format != "16UC1; compressedDepth":
                    raise ValueError("unexpected depth image type")
                stamp = image.header.stamp
                depth.append((stamp.sec * 10**9 + stamp.nanosec, image.data))
            elif counters[c.topic] % 10 == 0:
                # Avia 消息里的 timebase 是设备时钟，必须用 ROS 头戳配对。
                _, sec, ns, size = struct.unpack_from("<4I", raw)
                base = sec * 10**9 + ns
                scan, device = timed_points(raw, 16 + size)
                clocks[c.topic].append(device - base)
                pending.append((c.topic, base + round(float(np.median(scan["t"]))), base, scan))
            counters[c.topic] += 1
            process()
        process(last=True)
    return dict(sequence=bag.stem, counts=dict(counters), motion_compensation=False,
                device_minus_header_ns={t: [min(v), max(v)] for t, v in clocks.items()},
                results={topic: _statistics(values) for topic, values in matched.items()})
