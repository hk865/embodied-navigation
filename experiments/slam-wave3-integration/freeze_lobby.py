"""将大厅行走的三路 MCAP 观测冻结为原生回放流，独立复制评分轨迹。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import struct
import subprocess

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py
from sensor_msgs.msg import Image, Imu, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
import yaml

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.simulation.dynanav.capture.lidar import OUSTER_DTYPE
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns


CHANNELS = {"/os1/imu": "I", "/os1/points": "O", "/office/color": "C"}
TYPES = {"I": Imu, "O": PointCloud2, "C": Image}


def measurement(kind, raw, calib):
    """按消息头恢复测量时刻。整扫在末束到齐后可用，保留扫描起始时刻与原始束时。"""
    msg = deserialize_message(raw, TYPES[kind])
    stamp = message_stamp_ns(msg)
    if kind == "I":
        a, w = msg.linear_acceleration, msg.angular_velocity
        return stamp, stamp, struct.pack("<6d", a.x, a.y, a.z, w.x, w.y, w.z)
    if kind == "C":
        if (msg.encoding != "bgr8" or msg.step != 3 * msg.width
                or (msg.width, msg.height) != (calib["width"], calib["height"])):
            raise ValueError(f"相机编码或尺寸与大厅标定不符 {stamp}")
        bgr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return stamp, stamp, struct.pack("<II", msg.width, msg.height) + gray.tobytes()

    raw_points = read_points(msg)
    if not len(raw_points) or len(raw_points) != msg.width * msg.height:
        raise ValueError(f"激光回波数量不符 {stamp}")
    # 原包只含六个字段。补齐原生输入的辅助通道，保持并列束时的相对顺序。
    points = np.zeros(len(raw_points), dtype=OUSTER_DTYPE)
    order = np.argsort(raw_points["t"], kind="stable")
    for name in ("x", "y", "z", "intensity", "t", "ring"):
        points[name] = raw_points[name][order]
    return stamp + int(points["t"][-1]), stamp, points.tobytes()


def freeze_stream(bag, output, calib):
    """一次读取短序列，在可用时刻排序后写出，核对三路消息数与严格单调性。"""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    meta = reader.get_metadata()
    expected = {CHANNELS[it.topic_metadata.name]: it.message_count for it in meta.topics_with_message_count}
    rows = []
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        kind = CHANNELS[topic]
        available, stamp, payload = measurement(kind, raw, calib)
        rows.append((available, kind, stamp, payload))
    counts = Counter(item[1] for item in rows)
    if set(counts) != set(TYPES) or counts != expected or len(rows) != meta.message_count:
        raise ValueError("大厅三路观测不完整")
    first, last = {}, {}
    points = 0
    with output.open("xb") as stream:
        for _, kind, stamp, payload in sorted(rows, key=lambda row: row[:3]):
            if stamp <= last.get(kind, 0):
                raise ValueError(f"时间戳回退或重复 {kind} {stamp}")
            first.setdefault(kind, stamp)
            last[kind] = stamp
            if kind == "O":
                points += len(payload) // OUSTER_DTYPE.itemsize
            stream.write(struct.pack("<cQI", kind.encode(), stamp, len(payload)))
            stream.write(payload)
    return dict(source_counts=expected, counts=counts, points=points, first_ns=first, last_ns=last,
                input_sha256=sha256_file(output))


def configuration(template, calib):
    """与既有大厅前端保持同一传感器和外参，移除旧实验控制项，由各臂独立启用。"""
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    params = config["/**"]["ros__parameters"]
    del params["experiment"], params["midterm_dynamic"]
    params["common"]["same_pair_vio_handoff"] = True
    extrinsic = params["extrin_calib"]
    mount = np.asarray(calib["imu_T_lidar"]).reshape(4, 4)
    if (calib["lens"] != "pinhole" or calib["distortion"][4] != 0
            or any(extrinsic[k] != calib[k] for k in ("Rcl", "Pcl"))
            or extrinsic["extrinsic_R"] != mount[:3, :3].ravel().tolist()
            or extrinsic["extrinsic_T"] != mount[:3, 3].tolist()):
        raise ValueError("历史大厅配置与相机、惯导或雷达标定不一致")
    params.update(cam_model="Pinhole", scale=1.0)
    params.update({"cam_" + k: calib[k] for k in ("width", "height", "fx", "fy", "cx", "cy")})
    params.update({f"cam_d{i}": val for i, val in enumerate(calib["distortion"][:4])})
    return config


def main():
    """核对原始清单并将输入、配置和真值分别归档至新的运行子目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="项目数据卷的 runs 目录")
    parser.add_argument("output", type=Path, help="新运行目录，将在其下创建 lobby-walk")
    args = parser.parse_args()
    source = args.runs / "livo-isaac-walk/20261217-moving"
    template = args.runs / "slam-adaptive-observation-window/step4_closed_loop/lobby_walk/Both/params.yaml"
    declared = load_json(source / "manifest.json")["sha256"]

    def checked(name):
        """只使用与采集收据一致的原始材料。"""
        path = source / name
        if sha256_file(path) != declared[name]:
            raise ValueError(f"原始文件摘要不符 {name}")
        return path

    bag = checked("lobby-walk/lobby-walk_0.mcap")
    checked("lobby-walk/metadata.yaml")
    calibration = checked("input/lobby-walk/calib.json")
    calib = load_json(calibration)
    config = configuration(template, calib)
    out = args.output / "lobby-walk"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    receipt = freeze_stream(bag.parent, out / "input.bin", calib)
    # 评分数据在估计器输入完全封存之后才读取，不向定位过程引入标签或真值。
    truth = checked("input/lobby-walk/truth.tum")
    shutil.copyfile(truth, out / "truth.tum")
    receipt.update(
        source=str(bag.relative_to(args.runs)), source_sha256=sha256_file(bag),
        channels=CHANNELS, camera_stride=1, camera="大厅针孔相机，BGR8 转灰度",
        imu="仿真 IMU，m/s²、rad/s", stamp="仿真纳秒，整扫以末束排序，以首束标记",
        reference="世界系机体指令轨迹，秒、米、四元数 xyzw，仅用于评分",
        gt_rows=len(np.loadtxt(out / "truth.tum")), truth_source_sha256=sha256_file(truth),
        template=str(template.relative_to(args.runs)), template_sha256=sha256_file(template),
        calibration_sha256=sha256_file(calibration), config_sha256=sha256_file(out / "config.yaml"),
        converter_sha256=sha256_file(__file__), branch=subprocess.check_output(
            ["git", "branch", "--show-current"], text=True).strip(),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        changes=subprocess.check_output(["git", "status", "--porcelain", "-uall"], text=True),
        backup="可由原 MCAP、真值、标定及配置模板重建", status="complete",
    )
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False, indent=2)
    print(receipt["counts"], receipt["points"], receipt["input_sha256"])


if __name__ == "__main__":
    main()
