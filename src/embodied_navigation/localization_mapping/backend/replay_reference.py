"""只读原传感器和参考记录，复核真值时钟、评分点及留出点的互斥性。"""

from __future__ import annotations

from decimal import Decimal
import json

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.perception.hilti_stream import heldout_indices, rectification
from embodied_navigation.perception.livo_recording import MESSAGE_TYPES, read_mcap
from .evaluation import TruthTrajectory


def _text_clock_ns(path):
    """用十进制直接还原时间，避免大纪元在浮点秒中相减的舍入误差。"""
    lines = path.read_text().splitlines()
    stamps = (int(Decimal(line.split()[0]) * 10**9) for line in lines if line.strip() and not line.startswith("#"))
    return np.fromiter(stamps, dtype=np.int64)


def _vectors(values):
    return [values.x, values.y, values.z]


def _history(stamps, measurements, query):
    integrated = cumulative_trapezoid(measurements, x=stamps, axis=0, initial=0.)
    sums = np.stack([np.interp(query, stamps, values) for values in integrated.T], axis=1)
    return np.diff(sums, axis=0)


def _timing(poses, raw, mount, camera):
    """对齐陀螺仪的角增量以诊断时间约定。假设短间隔内旋转交换，结果不回填外参。"""
    timeline = np.arange(max(poses[0, 0], raw[0, 0], camera[0, 0]) + 0.2,
                         min(poses[-1, 0], raw[-1, 0], camera[-1, 0]) - 0.2, 0.2)
    truth = TruthTrajectory(poses[:, 0], poses[:, 1:4], Rotation.from_quat(poses[:, 4:]))
    attitude = Rotation.from_matrix(truth.interpolate(timeline)[:, :3, :3])
    truth_delta = (attitude[:-1].inv() * attitude[1:]).as_rotvec() @ mount.T
    cam_delta = _history(camera[:, 0], camera[:, 1:], timeline)
    out = {}
    for shift in (-100, -50, -20, 0, 20, 50, 100):
        increment = _history(raw[:, 0], raw[:, 1:], timeline + shift * 0.001)
        values = {}
        for key, observed in [("vrpn", truth_delta), ("camera_imu", cam_delta)]:
            delta = increment - observed
            centered = delta - delta.mean(axis=0)
            values[key] = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
        out[str(shift)] = values
    return dict(timestep_s=0.2, intervals=len(timeline)-1, centered_rmse_rad_by_query_shift_ms=out)


def audit_dynamic(bag, reference, calibration, mount_path, cache_truth=None):
    """检查动捕原包与文本的关系，保留历史用于评分的外参来源。"""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    vrpn = "/vrpn_client_node/UGV/pose"
    mid, camera = "/livox/mid360/imu", "/camera/imu"
    poses, imu, times = [], {mid: [], camera: []}, []
    store = get_typestore(Stores.ROS1_NOETIC)
    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic in (vrpn, mid, camera)]
        for c, t, b in reader.messages(connections=channels):
            msg = store.deserialize_ros1(b, c.msgtype)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if c.topic == vrpn:
                times.append([t, stamp])
                poses.append([*_vectors(msg.pose.position), *_vectors(msg.pose.orientation), msg.pose.orientation.w])
            else:
                imu[c.topic].append([stamp / 1e9, *_vectors(msg.angular_velocity)])
    truth = np.loadtxt(reference)
    times = np.asarray(times)
    dt = np.diff(truth[:, 0])
    if truth.shape != (len(times), 8) or dt.min() <= 0:
        raise ValueError("unexpected ground truth count or order")
    cached_equal = None if cache_truth is None else np.array_equal(np.loadtxt(cache_truth), truth)
    row = next(s for s in calibration.read_text().splitlines() if s.startswith("| `camera_imu` → `mid360` |"))
    cam_to_mid = np.array(json.loads(row.split("|")[3].strip().strip("`"))).reshape(3, 3)
    camera_data = np.asarray(imu[camera])
    camera_data[:, 1:] = camera_data[:, 1:] @ cam_to_mid.T
    mount = json.loads(mount_path.read_text())
    timing = _timing(truth, np.asarray(imu[mid]), np.array(mount["T_sensor_body"])[:3, :3], camera_data)
    return dict(sequence=bag.stem, rows=len(times), dt_s=np.percentile(dt, [0, 50, 99, 100]).tolist(),
                gap_above_20ms=int((dt > .02).sum()), cached_equal=cached_equal,
                max_abs_pose_difference=float(np.abs(truth[:, 1:] - poses).max()),
                max_abs_header_minus_text_ns=int(np.abs(times[:, 1] - _text_clock_ns(reference)).max()),
                record_minus_header_ns=np.percentile(times[:, 0] - times[:, 1], [0, 50, 100]).tolist(),
                calibration_sha256=sha256_file(mount_path), fit_truth_matches=(
                    sha256_file(reference) == mount["calibration_truth_sha256"]), timing=timing)


def control_geometry(dense, control, lever):
    """稀疏标记经过杆臂变换，只比较有稠密参考支撑的位置，不作外推。"""
    times = dense[:, 0]
    indices = np.searchsorted(times, control[:, 0])
    clipped = np.clip(indices, 1, len(times) - 1)
    gaps = times[clipped] - times[clipped - 1]
    valid = ((control[:, 0] >= times[0]) & (control[:, 0] <= times[-1]) & (gaps <= 0.15))
    truth = TruthTrajectory(times, dense[:, 1:4], Rotation.from_quat(dense[:, 4:]))
    poses = truth.interpolate(control[valid, 0])
    tip = poses[:, :3, 3] + poses[:, :3, :3] @ lever
    survey = control[valid, 1:4]
    return dict(supported=valid.tolist(), brackets_s=gaps[valid].tolist(), lever_m=lever.tolist(),
                tip_minus_reference_m=(tip - survey).tolist(),
                imu_minus_reference_m=(poses[:, :3, 3] - survey).tolist(),
                control_distances_m=np.linalg.norm(np.diff(control[:, 1:4], axis=0), axis=1).tolist(),
                supported_tip_distances_m=np.linalg.norm(np.diff(tip, axis=0), axis=1).tolist())


def _check_cloud(points, t_ns, idx, frames, held, msg):
    scan = frames["covered"][idx]
    expected_ns = frames["scan_ns"][scan]
    if (held["scan_index"][idx] != scan or held["scan_ns"][idx] != expected_ns
            or t_ns != expected_ns or msg.point_step != 32):
        raise ValueError("scan index, time or width mismatch")
    source = points[frames["offsets"][scan]:frames["offsets"][scan + 1]]
    data = msg.data.tobytes()
    for name, offset, fmt in (("x", 0, "<f4"), ("y", 4, "<f4"), ("z", 8, "<f4"),
                              ("intensity", 12, "<f4"), ("t", 16, "<u4"), ("ring", 22, "u1")):
        observed = np.ndarray(msg.width, dtype=fmt, buffer=data, offset=offset, strides=(32,))
        if not np.array_equal(observed, source[name][::5]):
            raise ValueError(f"inconsistent replay field {name}")
    sel = slice(*held["offsets"][idx:idx+2])
    rows = held["index"][sel]
    if not np.array_equal(rows, heldout_indices(len(source))) or not np.all(rows % 5):
        raise ValueError("unexpected held-out index or point also used as input")
    observed = source[rows]
    if (not np.array_equal(held["xyz"][sel], np.column_stack([observed[k] for k in "xyz"]))
            or not np.array_equal(held["dt_ns"][sel], observed["t"])
            or not np.array_equal(held["ring"][sel], observed["ring"])):
        raise ValueError("held-out coordinates, timing or laser ring mismatch")


def _check_hilti_mcap(output, channels, frames, held, points):
    from rosbags.typesys import Stores, get_typestore

    store = get_typestore(Stores.ROS2_JAZZY)
    imu, lidar, camera = channels
    i = j = count = 0
    image_times = []
    for topic, data, ts in read_mcap(output / "sensors_livo_10hz_mcap", channels):
        msg = store.deserialize_cdr(data, MESSAGE_TYPES[channels.index(topic)])
        if topic == imu:
            if (ts != frames["imu_ns"][i] or not np.array_equal(_vectors(msg.angular_velocity), frames["gyro"][i])
                    or not np.array_equal(_vectors(msg.linear_acceleration), frames["accel"][i])):
                raise ValueError("IMU replay does not match raw IMU")
            i += 1
        elif topic == lidar:
            _check_cloud(points, ts, j, frames, held, msg)
            j += 1
            count += msg.width
        elif topic == camera:
            if (msg.height, msg.width, msg.encoding, msg.step) != (480, 640, "bgr8", 1920):
                raise ValueError("unexpected image layout")
            image_times.append(ts)
    if i != len(frames["imu_ns"]) or j != len(held["scan_ns"]):
        raise ValueError("incomplete IMU or laser records")
    return np.array(image_times), count


def audit_hilti(cache, output, calibration):
    """逐扫比较原始索引、输入 CDR 和留出几何，核对视觉外参及时钟。"""
    import yaml

    meta = json.loads((cache / "manifest.json").read_text())
    frames = dict(np.load(cache / "frames.npz"))
    points = np.memmap(cache / "points.bin", mode="r",
                       dtype=np.dtype([tuple(item) for item in meta["point_dtype"]]))
    held = dict(np.load(output / "heldout.npz"))
    cfg = yaml.safe_load((output / "frontend.yaml").read_text())["/**"]["ros__parameters"]
    channels = [cfg["common"][k] for k in ("imu_topic", "lid_topic", "img_topic")]
    images, input_count = _check_hilti_mcap(output, channels, frames, held, points)
    cam = yaml.safe_load((calibration / "calib_3_cam0-1-camchain-imucam.yaml").read_text())["cam0"]
    lidar = yaml.safe_load((calibration / "lidar_calibration.yaml").read_text())["sensors"]
    lever = np.asarray(lidar["measurement_tip"]["extrinsics"]["translation"])
    cfg_ext = cfg["extrin_calib"]
    r_ci = np.array(cfg_ext["Rcl"]).reshape(3, 3) @ np.array(cfg_ext["extrinsic_R"]).reshape(3, 3).T
    p_ci = cfg_ext["Pcl"] - r_ci @ cfg_ext["extrinsic_T"]
    recovered = np.column_stack((r_ci, p_ci))
    diff = float(np.max(np.abs(recovered - np.array(cam["T_cam_imu"])[:3])))
    corrected = images + round(1e9 * cfg["time_offset"]["img_time_offset"])
    prev = np.searchsorted(held["scan_ns"], corrected, side="right") - 1
    scan_time = held["scan_ns"] + frames["last_dt_ns"][held["scan_index"]]
    within = (prev >= 0) & (corrected <= scan_time[prev])
    imu_crossings = np.searchsorted(frames["imu_ns"], corrected) - np.searchsorted(frames["imu_ns"], images)
    dense, controls = np.loadtxt(output / "gt.tum"), np.loadtxt(output / "control.tum")
    ids, stamps = zip(*[(name, ts) for ts, name in meta["markers"]])
    dt = np.diff(dense[:, 0])
    return dict(frontend_points=input_count, heldout_points=len(held["index"]),
                heldout_ring_counts=np.bincount(held["ring"]).tolist(), disjoint_original_indices=True,
                raw_time_and_geometry_match=True, image_count=len(images),
                rectified_source_bounds=[[float(x.min()), float(x.max())] for x in rectification(cam)],
                recovered_T_CI_max_abs_error=diff, corrected_images_in_sweep=int(within.sum()),
                corrected_images_outside_sweep=np.flatnonzero(~within).tolist(),
                crossed_imu_records_after_correction=int(imu_crossings.sum()),
                first_corrected_relative_to_first_scan_ms=float((corrected[0]-held["scan_ns"][0])/1e6),
                corrected_in_sweep_ms=np.percentile((corrected[within]-held["scan_ns"][prev[within]])/1e6,
                                                    [0, 50, 100]).tolist(),
                reference_count=len(dense), reference_span_s=float(dense[-1, 0] - dense[0, 0]),
                gaps_above_150ms=int((dt > .15).sum()), max_gap_s=float(dt.max()),
                tail_after_reference_s=float(held["scan_ns"][-1] / 1e9 - dense[-1, 0]),
                labels=ids, control_minus_label_ns=(_text_clock_ns(output / "control.tum") - stamps).tolist(),
                control_geometry=control_geometry(dense, controls, lever))


def _local_enu(lla):
    """把 WGS84 经纬高换成相对第一个记录的东、北、天坐标，单位米。"""
    lat, lon = np.deg2rad(lla[:, :2]).T
    h = lla[:, 2]
    flattening = 1 / 298.257223563
    ecc2 = flattening * (2. - flattening)
    radius = 6378137. / np.sqrt(1. - ecc2*np.sin(lat)**2)
    xy = (radius+h) * np.cos(lat)
    ecef = np.column_stack((xy*np.cos(lon), xy*np.sin(lon), (radius*(1.-ecc2)+h)*np.sin(lat)))
    a, b = lat[0], lon[0]
    axes = np.array([[-np.sin(b), np.cos(b), 0.],
                     [-np.sin(a)*np.cos(b), -np.sin(a)*np.sin(b), np.cos(a)],
                     [np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)]])
    return (ecef-ecef[0]) @ axes.T


def audit_outdoor(bag, truth_path, cache):
    """核实动态室外参考的原包通道、坐标和缓存整理规则。"""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    topic = "/mavros/global_position/raw/fix"
    store = get_typestore(Stores.ROS1_NOETIC)
    positions, stamps, status, variance = [], [], [], []
    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic == topic]
        for c, _, raw in reader.messages(connections=channels):
            fix = store.deserialize_ros1(raw, c.msgtype)
            positions.append([fix.latitude, fix.longitude, fix.altitude])
            stamps.append(fix.header.stamp.sec*10**9+fix.header.stamp.nanosec)
            status.append(fix.status.status)
            variance.append(fix.position_covariance[0])
    data = np.loadtxt(truth_path)
    ticks, ids = np.unique(data[:, 0], return_index=True)
    enu = _local_enu(np.asarray(positions))
    unique, freq = np.unique(status, return_counts=True)
    return dict(topic=topic, raw_rows=len(data), distinct_timestamps=len(ticks),
                adjacent_reversals=int(np.sum(np.diff(data[:, 0]) < 0)),
                max_gap_s=float(np.max(np.diff(ticks))),
                max_abs_header_minus_text_ns=int(np.max(np.abs(_text_clock_ns(truth_path)-stamps))),
                local_enu_minus_text_max_abs_m=np.max(np.abs(enu-data[:, 1:4]), axis=0).tolist(),
                status_counts={int(k): int(v) for k, v in zip(unique, freq)},
                covariance_xx_m2=np.percentile(variance, [0, 50, 100]).tolist(),
                identity_quaternions=bool(np.all(data[:, 4:] == [0., 0., 0., 1.])),
                cache_equal_to_sorted_first_per_timestamp=np.array_equal(data[ids], np.loadtxt(cache)))
