"""在隔离 ROS 域内按录制顺序发布激光和 IMU，只记录在线里程计。"""

import argparse
import hashlib
import json
import os
import signal
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

_RECORD = struct.Struct("<qBI")
_LIVOX = np.dtype([("t", "<u4"), ("xyz", "<f4", 3), ("reflect", "u1"), ("tag", "u1"), ("line", "u1")])
_CLOUD = np.dtype([("xyz", "<f4", 3), ("intensity", "<f4"), ("t", "<u4"), ("ring", "u1"), ("pad", "u1", 3)])


def livox_points(raw):
    """读取已核验的 Livox 小端 CDR，保留逐点原始纳秒时间和线号。"""
    if len(raw) < 16 or raw[:4] != b"\0\1\0\0":
        raise ValueError("expected little-endian CDR")
    sec, ns, size = struct.unpack_from("<iII", raw, 4)
    off = 4 + ((12 + size + 7) // 8) * 8
    if ns >= 10**9 or not size or off + 20 > len(raw) or raw[15 + size] != 0:
        raise ValueError("bad Livox header")
    count, number = struct.unpack_from("<I4xI", raw, off + 8)
    if not count or count != number or len(raw) != off + 20 + count * 20 - 1:
        raise ValueError("unexpected Livox CustomMsg layout")
    pts = np.ndarray((count,), _LIVOX, buffer=raw, offset=off + 20, strides=(20,))
    out = np.zeros(count, _CLOUD)
    out["xyz"], out["intensity"], out["t"], out["ring"] = pts["xyz"], pts["reflect"], pts["t"], pts["line"]
    return sec, ns, raw[16 : 15 + size].decode(), out


def encode_cloud(sec, ns, frame, points):
    """按仓内两套前端支持的定时点云格式发布。"""
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import PointCloud2, PointField

    cloud = PointCloud2(height=1, width=len(points), point_step=points.itemsize, row_step=points.nbytes)
    cloud.header.stamp.sec, cloud.header.stamp.nanosec, cloud.header.frame_id = sec, ns, frame
    cloud.fields = [
        PointField(name=n, offset=4 * i, datatype=t, count=1)
        for i, (n, t) in enumerate(zip(("x", "y", "z", "intensity", "t", "ring"), (7, 7, 7, 7, 6, 2)))
    ]
    cloud.data.frombytes(points.tobytes())
    # Fast CDR 不初始化结构对齐字节。仅清零这些填充，保证跨进程发布流可逐字节对账。
    raw = bytearray(serialize_message(cloud))

    def align(pos):
        end = (pos + 3) & ~3
        raw[pos:end] = bytes(end - pos)
        return end

    pos = align(16 + len(frame.encode()) + 1) + 12
    for field in cloud.fields:
        pos = align(pos + 4 + len(field.name) + 1)
        pos = align(pos + 5) + 4
    align(pos + 1)
    return bytes(raw)


def timed_cloud(raw):
    # 两个前端的入口有单包容量限制，将其按索引五取一的操作前移。
    sec, ns, frame, points = livox_points(raw)
    return encode_cloud(sec, ns, frame, points[::5])


def hilti_stream(folder):
    """在扫描末点时刻交付完整扫描，消息头仍用采集起点。"""
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Imu

    with np.load(folder / "frames.npz") as archive:
        frames = dict(archive)
    raw = np.memmap(
        folder / "points.bin",
        mode="r",
        dtype=[("xyz", "<f4", 3), ("intensity", "<f4"), ("t", "<u4"), ("ring", "<u2")],
    )
    if frames["offsets"][-1] != len(raw) or np.any(raw["ring"] > 31):
        raise ValueError("unexpected PandarXT-32 data")
    j = 0
    imu = Imu()
    imu.header.frame_id = "imu"
    imu.orientation_covariance[0] = -1.0

    def through(end):
        nonlocal j
        while j < len(frames["imu_ns"]) and frames["imu_ns"][j] <= end:
            t = int(frames["imu_ns"][j])
            imu.header.stamp.sec, imu.header.stamp.nanosec = divmod(t, 10**9)
            for key, vec in [("gyro", imu.angular_velocity), ("accel", imu.linear_acceleration)]:
                vec.x, vec.y, vec.z = frames[key][j].tolist()
            yield t, 0, serialize_message(imu)
            j += 1

    for i in frames["covered"]:
        stamp = int(frames["scan_ns"][i])
        end = stamp + int(frames["last_dt_ns"][i])
        # 交付顺序由传感器时间确定，末点之后的 IMU 自然触发本次扫描解算。
        yield from through(end)
        take = raw[frames["offsets"][i] : frames["offsets"][i + 1] : 5]
        cloud = np.zeros(len(take), _CLOUD)
        for attr in ("xyz", "ring", "t", "intensity"):
            cloud[attr] = take[attr]
        yield end, 1, encode_cloud(*divmod(stamp, 10**9), "pandar", cloud)
    # 仅送出原始尾部，绝不外推。
    yield from through(frames["imu_ns"][-1])


def mars_stream(cache):
    with (cache / "messages.cdr").open("rb") as stream:
        if stream.readline(24) != b"MARSLVIG_CDR_1\n":
            raise ValueError("invalid cache")
        while header := stream.read(_RECORD.size):
            stamp, idx, length = _RECORD.unpack(header)
            if idx == 2:
                stream.seek(length, 1)
                continue
            raw = stream.read(length)
            if len(raw) != length or idx not in (0, 1):
                raise ValueError("truncated or unknown record")
            yield stamp, idx, timed_cloud(raw) if idx else raw


def m3dgr_stream(bag, topics):
    import rosbag2_py as ros

    reader = ros.SequentialReader()
    reader.open(ros.StorageOptions(uri=str(bag), storage_id="mcap"), ros.ConverterOptions("", ""))
    reader.set_filter(ros.StorageFilter(topics=topics))
    while reader.has_next():
        topic, raw, stamp = reader.read_next()
        yield stamp, topics.index(topic), raw


def configuration(args):
    cfg = yaml.safe_load(args.template.read_text())
    p = cfg["/**"]["ros__parameters"]
    p["unified_map"].pop("observation_stream_path", None)
    p["unified_map"].update(
        selection_enabled=args.arm != "C4",
        max_selected=args.points,
        max_selected_surfaces=args.surfaces,
        min_marginal_gain=args.gain,
        max_slots_per_voxel=args.slots,
    )
    if args.dataset == "mars":
        cal = yaml.safe_load(args.calibration.read_text())["/**"]["ros__parameters"]
        for key in ("extrin_calib", "imu", "time_offset", "lio", "local_map", "uav"):
            p[key] = cal[key]
        p["common"].update(imu_topic="/mars/imu", lid_topic="/mars/points")
        p["preprocess"].update(lidar_type=3, point_filter_num=1, scan_line=6, blind=0.8)
        p["unified_map"]["local_window_radius_m"] = 150.0
    elif args.dataset == "hilti":
        from scipy.spatial.transform import Rotation

        cal = yaml.safe_load(args.calibration.read_text())["sensors"]["PandarXT-32"]
        if cal["parent"] != "imu":
            raise ValueError("unexpected calibration parent")
        ext = cal["extrinsics"]
        p["extrin_calib"]["extrinsic_T"] = ext["translation"]
        p["extrin_calib"]["extrinsic_R"] = (
            Rotation.from_quat(ext["quaternion"]).as_matrix().ravel().tolist()
        )
        p["common"].update(imu_topic="/alphasense/imu", lid_topic="/hesai/points")
        p["preprocess"].update(lidar_type=3, point_filter_num=1, scan_line=32, blind=0.5)
    p["common"].update(img_en=0, allow_lio_only=True, allow_ouster_lidar=True, use_gps=False)
    return cfg


def replay(args):
    import rclpy
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, PointCloud2

    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    cfg = configuration(args)
    cfgpath = work / "frontend.yaml"
    cfgpath.write_text(yaml.safe_dump(cfg, sort_keys=False))
    p = cfg["/**"]["ros__parameters"]
    topics = [p["common"]["imu_topic"], p["common"]["lid_topic"]]
    exe = args.install / (
        "fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping"
        if args.arm == "A"
        else "live_frontend_ros/lib/live_frontend_ros/live_frontend_mapping"
    )
    rclpy.init(args=[])
    node = rclpy.create_node("budget_replay")
    pubs = [node.create_publisher(cls, name, 100) for cls, name in zip((Imu, PointCloud2), topics)]
    pose = []

    def record(msg):
        t, v = msg.header.stamp, msg.pose.pose
        a, b = v.position, v.orientation
        pose.append(
            f"{t.sec}.{t.nanosec:09} " + " ".join(f"{x:.12g}" for x in (a.x, a.y, a.z, b.x, b.y, b.z, b.w))
        )

    sub = node.create_subscription(Odometry, "/aft_mapped_to_init", record, 512)
    stream = {"mars": mars_stream, "hilti": hilti_stream, "m3dgr": lambda path: m3dgr_stream(path, topics)}[
        args.dataset
    ](args.input)
    digest = hashlib.sha256()
    n = [0, 0]
    first = last = None
    lag = []

    def spin_until(deadline):
        while (left := deadline - time.monotonic()) > 0:
            if proc.poll() is not None:
                raise RuntimeError(f"frontend exited {proc.returncode}")
            rclpy.spin_once(node, timeout_sec=min(left, 0.05))

    with (work / "frontend.log").open("w") as log:
        proc = subprocess.Popen(
            [
                str(exe),
                "--ros-args",
                "--params-file",
                str(cfgpath),
                "--log-level",
                "observation_budget:=DEBUG",
            ],
            cwd=work,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        complete = False
        try:
            deadline = time.monotonic() + 18
            while not (
                all(x.get_subscription_count() == 1 for x in pubs) and sub.get_publisher_count() == 1
            ):
                if time.monotonic() > deadline:
                    raise RuntimeError("endpoint discovery failed")
                spin_until(time.monotonic() + 0.1)
            spin_until(time.monotonic() + 0.4)
            for stamp, idx, raw in stream:
                if first is None:
                    first, start = stamp, time.monotonic()
                if stamp - first >= round(args.duration * 1e9):
                    break
                # 仅改变首扫两侧的墙钟间隔，保留消息、原时戳、相对顺序和后续回放速度。
                edge = idx == 1 and not n[1] and args.first_scan_spacing_ms > 0
                if edge:
                    start += args.first_scan_spacing_ms * 1e-3
                target = start + (stamp - first) * 1e-9 / args.rate
                spin_until(target)
                lag.append(time.monotonic() - target)
                pubs[idx].publish(raw)
                if edge:
                    start = max(start, time.monotonic() - (stamp - first) * 1e-9 / args.rate)
                    start += args.first_scan_spacing_ms * 1e-3
                digest.update(_RECORD.pack(stamp, idx, len(raw)))
                digest.update(raw)
                n[idx] += 1
                last = stamp
            spin_until(time.monotonic() + 2.0)
            complete = bool(pose) and n[0] > 0 and n[1] > 0
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            node.destroy_node()
            rclpy.shutdown()
            (work / "poses.tum").write_text("".join(x + "\n" for x in pose))
            receipt = {
                "branch": "exp/pose-information-budget",
                "parent": "66c3291",
                "args": vars(args),
                "binary": exe,
                "config": cfgpath,
                "topics": topics,
                "status": proc.returncode,
                # 该项只表示已发送计划区间、存在有效输出且正常退出。覆盖率另计。
                "complete_input_and_output": complete and proc.returncode == 0,
                "sent_imu_lidar": n,
                "published_stream_sha256": digest.hexdigest(),
                "recorded_poses": len(pose),
                "record_ns": [first, last],
                "max_send_delay_s": max(lag, default=None),
                "truth_input": False,
                "cpu": sorted(os.sched_getaffinity(0)),
                "domain": os.getenv("ROS_DOMAIN_ID"),
            }
            (work / "receipt.json").write_text(json.dumps(receipt, indent=2, default=str))
            print(json.dumps(receipt, default=str))
        if not complete or proc.returncode:
            raise RuntimeError("incomplete run, inspect receipt and log")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("install", "input", "template", "output"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=("mars", "m3dgr", "hilti"))
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--arm", required=True, choices=("A", "B", "C1", "C2", "C3", "C4", "slots"))
    parser.add_argument("--points", type=int, default=320)
    parser.add_argument("--surfaces", type=int, default=64)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--gain", type=float, default=1e-4)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--rate", type=float, default=0.8)
    parser.add_argument("--first-scan-spacing-ms", type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.first_scan_spacing_ms) or args.first_scan_spacing_ms < 0:
        parser.error("first scan spacing must be finite and nonnegative")
    if args.dataset != "m3dgr" and args.calibration is None:
        parser.error("--calibration required for mars and hilti")
    if args.rate <= 0 or args.duration <= 0 or not np.isfinite([args.rate, args.duration]).all():
        parser.error("rate and duration must be positive and finite")
    replay(args)
