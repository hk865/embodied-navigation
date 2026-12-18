"""用 Hilti-Oxford 已核验的原始点缓存和原包构建独立评分的前端输入。"""

from __future__ import annotations

import heapq
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import sha256_file
from .livo_recording import MESSAGE_TYPES, lidar_fields, ouster_points, publish_mcap, ros_message


_TOPICS = ("/alphasense/imu", "/hesai/points", "/alphasense/cam0/image_rect")
_SIZE = (640, 480)
_RECTIFIED = np.array([[350., 0., 319.5], [0., 350., 239.5], [0., 0., 1.]])


def mounting(cam, laser):
    """按 T_AB 把 B 系点变到 A 系，输出前端所需的 T_IL 和 T_CL。"""
    if laser["parent"] != "imu":
        raise ValueError("unexpected Pandar parent frame")
    mount = laser["extrinsics"]
    t_il = np.eye(4)
    t_il[:3, :3] = Rotation.from_quat(mount["quaternion"]).as_matrix()
    t_il[:3, 3] = mount["translation"]
    t_cl = np.asarray(cam["T_cam_imu"]) @ t_il
    return dict(extrinsic_R=t_il[:3, :3].ravel().tolist(), extrinsic_T=t_il[:3, 3].tolist(),
                Rcl=t_cl[:3, :3].ravel().tolist(), Pcl=t_cl[:3, 3].tolist())


def rectification(cam):
    """保持 cam0 光轴，将原始等距成像整流成零畸变针孔。"""
    import cv2

    if (cam["distortion_model"] != "equidistant" or cam["camera_model"] != "pinhole"
            or cam["resolution"] != [720, 540]):
        raise ValueError("unsupported Alphasense cam0 calibration")
    fx, fy, cx, cy = cam["intrinsics"]
    source = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    maps = cv2.fisheye.initUndistortRectifyMap(
        source, np.asarray(cam["distortion_coeffs"]), np.eye(3), _RECTIFIED, _SIZE, cv2.CV_32FC1)
    for indices, extent in zip(maps, cam["resolution"]):
        if not (0 <= indices.min() <= indices.max() < extent - 1):
            raise ValueError("rectified image would include missing pixels")
    return maps


def frontend(template, calibration, output):
    """从同组 FAST-LIVO2 基准配置只替换实验所需的采集参数。"""
    import yaml

    cam = yaml.safe_load((calibration / "calib_3_cam0-1-camchain-imucam.yaml").read_text())["cam0"]
    laser = yaml.safe_load((calibration / "lidar_calibration.yaml").read_text())["sensors"]["PandarXT-32"]
    cfg = yaml.safe_load((template / "frontend.yaml").read_text())
    params = cfg["/**"]["ros__parameters"]
    params["unified_map"].pop("observation_stream_path", None)
    params["common"].update(imu_topic=_TOPICS[0], lid_topic=_TOPICS[1], img_topic=_TOPICS[2])
    params["time_offset"].update(img_time_offset=cam["timeshift_cam_imu"],
                                 imu_time_offset=0., exposure_time_init=0.)
    params["extrin_calib"] = mounting(cam, laser)
    params["preprocess"].update(scan_line=32, point_filter_num=1, lidar_type=3, hilti_en=False)
    params["publish"].update(base_frame="imu_sensor_frame", child_frame="imu_sensor_frame")
    params["evo"]["seq_name"] = "hilti_corridor"
    intrinsics = yaml.safe_load((template / "camera.yaml").read_text())
    intrinsics["/**"]["ros__parameters"].update(
        cam_model="Pinhole", cam_width=_SIZE[0], cam_height=_SIZE[1], scale=1.,
        cam_fx=float(_RECTIFIED[0, 0]), cam_fy=float(_RECTIFIED[1, 1]),
        cam_cx=float(_RECTIFIED[0, 2]), cam_cy=float(_RECTIFIED[1, 2]),
        cam_d0=0., cam_d1=0., cam_d2=0., cam_d3=0.)
    for name, values in (("frontend.yaml", cfg), ("camera.yaml", intrinsics)):
        (output / name).write_text(yaml.safe_dump(values, sort_keys=False))
    shutil.copyfile(template / "transport.xml", output / "transport.xml")
    return cam


def camera_imu(bag, cam, two, expected):
    """直接读包保留原始时钟，四帧取一。校时只在前端执行。"""
    import cv2
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import get_typestore, Stores

    cv2.setNumThreads(1)
    one = get_typestore(Stores.ROS1_NOETIC)
    maps = rectification(cam)
    counts = {_TOPICS[0]: 0, cam["rostopic"]: 0}
    with Reader(bag) as reader:
        channels = [c for c in reader.connections if c.topic in counts]
        if {c.topic for c in channels} != counts.keys():
            raise ValueError("missing IMU or cam0 channel")
        for conn, ts, raw in reader.messages(connections=channels):
            idx = counts[conn.topic]
            counts[conn.topic] += 1
            if conn.topic == _TOPICS[0]:
                msg = one.deserialize_ros1(raw, conn.msgtype)
                slot = 0
            elif idx % 4 == 0:
                img = one.deserialize_ros1(raw, conn.msgtype)
                if (img.width, img.height, img.encoding, img.step) != (720, 540, "mono8", 720):
                    raise ValueError("unexpected camera layout")
                gray = cv2.remap(img.data.reshape(540, 720), *maps, cv2.INTER_LINEAR)
                data = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).ravel()
                slot = 2
                msg = two.types[MESSAGE_TYPES[slot]](img.header, _SIZE[1], _SIZE[0],
                                                     "bgr8", 0, 3 * _SIZE[0], data)
            else:
                continue
            yield _TOPICS[slot], bytes(two.serialize_cdr(msg, MESSAGE_TYPES[slot])), ts
    if any(n != expected[k] for k, n in counts.items()):
        raise ValueError("sensor count mismatch")


def heldout_indices(count):
    """使用原始扫内下标抽样，不与前端的每五取一重合。"""
    indices = np.arange(2, count, 19, dtype=np.int32)
    return indices[indices % 5 != 0]


def lidar(cache, metadata, output, two):
    """保留完整扫描相对时间，将留出点独立写到评分文件。"""
    fields = lidar_fields(two)
    frames = dict(np.load(cache / "frames.npz"))
    points = np.memmap(cache / "points.bin", mode="r",
                       dtype=np.dtype([tuple(it) for it in metadata["point_dtype"]]))
    covered = frames["covered"]
    offsets = frames["offsets"]
    if len(points) != offsets[-1] or len(covered) != metadata["covered_scans"]:
        raise ValueError("unexpected point cache size")
    samples, indices = [], []
    for index in covered:
        ts = int(frames["scan_ns"][index])
        time = two.types["builtin_interfaces/msg/Time"](*divmod(ts, 10**9))
        header = two.types["std_msgs/msg/Header"](time, metadata["frames"]["/hesai/pandar"])
        scan = points[offsets[index]:offsets[index + 1]]
        if (scan["ring"].max() >= 32 or not np.isfinite(scan["intensity"]).all()
                or not all(np.isfinite(scan[axis]).all() for axis in "xyz")):
            raise ValueError(f"invalid laser scan: {index}")
        subset = scan[::5]
        packed = ouster_points(subset, subset["intensity"])
        cloud = ros_message(two, header, fields, packed)
        ids = heldout_indices(len(scan))
        samples.append(scan[ids])
        indices.append(ids)
        yield _TOPICS[1], bytes(two.serialize_cdr(cloud, MESSAGE_TYPES[1])), ts
    saved = np.concatenate(samples)
    xyz = np.column_stack([saved[name] for name in "xyz"])
    np.savez_compressed(output / "heldout.npz", scan_ns=frames["scan_ns"][covered],
                        scan_index=covered.astype(np.int32), xyz=xyz, dt_ns=saved["t"],
                        offsets=np.cumsum([0] + list(map(len, samples)), dtype=np.int64),
                        index=np.concatenate(indices), ring=saved["ring"].astype(np.uint8))


def prepare(bag: Path, cache: Path, calibration: Path, template: Path, output: Path):
    """发布三类传感器，逐帧核验后单独生成两个评分文件。"""
    from rosbags.typesys import get_typestore, Stores

    output.mkdir(parents=True, exist_ok=True)
    for path in ["frontend.yaml", "heldout.npz", "staging", "sensors_livo_10hz_mcap", "gt.tum", "control.tum"]:
        if (output / path).exists():
            raise FileExistsError(output / path)
    meta = json.loads((cache / "manifest.json").read_text())
    if meta["prefix"] or sha256_file(bag) != meta["bag_sha256"]:
        raise ValueError("expected full original ROS1 bag")
    for name in ("points.bin", "frames.npz"):
        if sha256_file(cache / name) != meta["sha256"][name]:
            raise ValueError(f"changed cache: {name}")
    cam = frontend(template, calibration, output)
    two = get_typestore(Stores.ROS2_JAZZY)
    records = heapq.merge(camera_imu(bag, cam, two, meta["counts"]),
                          lidar(cache, meta, output, two), key=lambda record: record[2])
    report = publish_mcap(output, _TOPICS, records)
    shutil.copyfile(bag.with_name(bag.stem + "_imu.txt"), output / "gt.tum")
    controls = bag.with_name(bag.stem + "_imu_3dof.txt").read_text().splitlines()
    (output / "control.tum").write_text("".join(line + "\n" for line in controls if not line.startswith("#")))
    report["source"] = dict(bag=meta["bag_sha256"], cache=meta["sha256"])
    report["calibration"] = {p.name: sha256_file(p) for p in calibration.glob("*.yaml")}
    (output / "channels.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
