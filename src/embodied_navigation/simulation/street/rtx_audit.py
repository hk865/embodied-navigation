"""离线对账原生 Go2 传感器录包与生产端日志，严禁将对账目录用作观测输入。"""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from embodied_navigation.common.time import float32_sensor_time_tolerance
from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns


CLOCK = "/clock"
IMU = "/dynanav/imu"
RGB = "/dynanav/camera"
DEPTH = "/dynanav/depth"
INFO = "/dynanav/camera_info"
LIDAR = "/dynanav/lidar_rtx"
SCAN = LIDAR + "/complete_scan"
NAMESPACE = "/dynanav/rtx_livo"
LIO_CLOUD = NAMESPACE + "/cloud_registered_full"
LIO_ODOMETRY = NAMESPACE + "/aft_mapped_to_init"
POST_VIO = NAMESPACE + "/post_vio_odometry"
POST_STATUS = POST_VIO + "_status"


def compare_stamps(recorded, expected, period_ns):
    """同时检查首尾缺帧、包内乱序、重复与源头时钟间隔。"""
    missing = Counter(expected) - Counter(recorded)
    extra = Counter(recorded) - Counter(expected)
    # 发布端惯导时钟是单精度秒。仅对周期检查使用原生量化容差，包与源仍逐条精确比对。
    offsets = [abs(t - (expected[0] + i * period_ns)) for i, t in enumerate(expected)]
    gaps = sum(error > float32_sensor_time_tolerance(t / 1e9) * 1e9
               for error, t in zip(offsets, expected))
    return dict(expected=len(expected), received=len(recorded), source_period_ns=period_ns,
                first_ns=recorded[0] if recorded else None, last_ns=recorded[-1] if recorded else None,
                missing=sum(missing.values()), missing_examples_ns=list(missing)[:5],
                extra=sum(extra.values()), source_period_errors=gaps, max_grid_offset_ns=max(offsets, default=None),
                out_of_order=sum(b < a for a, b in zip(recorded, recorded[1:])),
                exact=bool(expected) and expected == recorded and gaps == 0)


def mcap_inventory(path, digest=sha256_file):
    """从实际分片重读长度和摘要，不能只对比两份历史收据。"""
    return {p.name: dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(path.glob("*.mcap"))}


def source_rows(path, *, object_pairs_hook=None):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=object_pairs_hook)


def _source(capture):
    imu = [round(item["time"] * 1e9) for item in source_rows(capture / "imu_stream.jsonl")]
    images = list(source_rows(capture / "camera_frames.jsonl"))
    camera = [round(item["published_time"] * 1e9) for item in images]
    lidar = list(source_rows(capture / "rtx_lidar_frames.jsonl"))
    stamps = [row["stamp_ns"] for row in lidar]
    expected = {IMU: imu, CLOCK: imu, RGB: camera, INFO: camera, LIDAR: stamps, SCAN: stamps}
    if load_json(capture / "experiment.json").get("rtx_camera_depth") is True:
        expected[DEPTH] = camera
    return expected, dict(zip(stamps, lidar)), dict(zip(camera, images))


def payload_problem(name, payload):
    """源端与录包可能同为空载。单列全黑图、空扫描与尺寸异常，不把校验和相等当成有效观测。"""
    if name == RGB:
        if not payload.data or len(payload.data) != payload.step * payload.height:
            return "invalid_rgb_size"
        if not np.frombuffer(payload.data, dtype=np.uint8).any():
            return "black_rgb"
    elif name == DEPTH:
        if (payload.header.frame_id != "go2_camera_optical" or payload.encoding != "32FC1"
                or payload.is_bigendian or payload.step != payload.width * 4
                or (payload.height, payload.width) != (512, 512) or len(payload.data) != payload.step * payload.height):
            return "invalid_depth_format"
        z = np.frombuffer(payload.data, dtype="<f4")
        if not (np.isfinite(z) & (z > 0)).any():
            return "empty_depth"
    elif name in (SCAN, LIDAR):
        if not payload.data or not payload.width or not payload.height:
            return "empty_scan" if name == SCAN else "empty_cloud"
        if len(payload.data) != payload.row_step * payload.height:
            return "invalid_cloud_size"
    return None


def audit_native_bag(bag: Path, capture: Path):
    """按消息头与源端逐帧散列核验，MCAP 的写入墙钟仅供诊断。"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    expected, packets, images = _source(capture)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {topic.name: get_message(topic.type) for topic in reader.get_all_topics_and_types()
             if topic.name in expected}
    actual = {topic: [] for topic in expected}
    bad_data = Counter()
    unexpected = Counter()
    while reader.has_next():
        name, data, _ = reader.read_next()
        if name not in expected:
            unexpected[name] += 1
            continue
        msg = deserialize_message(data, types[name])
        if name == CLOCK:
            actual[name].append(msg.clock.sec * 10**9 + msg.clock.nanosec)
            continue
        payload = msg.cloud if name == SCAN else msg
        issue = payload_problem(name, payload)
        if issue:
            bad_data[issue] += 1
        stamp = message_stamp_ns(payload)
        actual[name].append(stamp)
        if DEPTH in expected and name in (RGB, DEPTH):
            row = images.get(stamp, {})
            key = "rgb_sha256" if name == RGB else "depth_sha256"
            if row.get("depth_backprojection_enabled") is not False or sha256(payload.data).hexdigest() != row.get(key):
                bad_data[name] += 1
        if name in (SCAN, LIDAR):
            packet = packets.get(stamp)
            if not packet or sha256(payload.data).hexdigest() != packet["point_sha256"]:
                bad_data[name] += 1
            if name == SCAN and packet:
                cert = packet["complete_scan_certificate"]
                if not cert or not msg.scan_complete or not msg.accumulate_outputs or any(
                        getattr(msg, key) != value for key, value in cert.items()):
                    bad_data["certificate"] += 1
    stats = {name: compare_stamps(actual[name], values, 5_000_000 if name in (CLOCK, IMU) else 100_000_000)
             for name, values in expected.items()}
    files = mcap_inventory(bag)
    result = load_json(capture / "result.json")
    totals = result["published"]
    totals_match = (totals["rtx_lidar"] == totals["rtx_complete_scan"] == len(packets) and
                    totals["rgb"] == len(expected[RGB]) and totals["imu"] == len(expected[IMU]))
    return dict(files=files, stamps=stats, unexpected_topics=dict(unexpected), payload_errors=dict(bad_data),
                totals_match=totals_match, complete=bool(files) and totals_match and not unexpected and
                not bad_data and all(row["exact"] for row in stats.values()))
