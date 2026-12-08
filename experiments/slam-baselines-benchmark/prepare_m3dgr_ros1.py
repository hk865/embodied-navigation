#!/usr/bin/env python3
"""在 ROS1 Noetic 容器内预处理 M3DGR 数据集（Dynamic01 / Dynamic03），产出统一传感器与真值缓存。"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import cv2
import numpy as np
import rosbag
import rospy
from cv_bridge import CvBridge
from livox_ros_driver.msg import CustomMsg as LivoxV1Msg, CustomPoint as LivoxV1Point
from sensor_msgs.msg import CameraInfo, Imu, PointCloud2, PointField

G_M_S2 = 9.80665

# M3DGR D435i RGB 内参（来自官方 calibration.md）
CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FX = 607.79772949218
CAM_FY = 607.83526613281
CAM_CX = 328.79772949218
CAM_CY = 245.53321838378


def _make_camera_info(header) -> CameraInfo:
    msg = CameraInfo()
    msg.header = header
    msg.header.frame_id = "camera_color_optical_frame"
    msg.width = CAM_WIDTH
    msg.height = CAM_HEIGHT
    msg.distortion_model = "plumb_bob"
    msg.D = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.K = [CAM_FX, 0.0, CAM_CX, 0.0, CAM_FY, CAM_CY, 0.0, 0.0, 1.0]
    msg.R = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.P = [CAM_FX, 0.0, CAM_CX, 0.0, 0.0, CAM_FY, CAM_CY, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


def _convert_mid360_to_v1_and_ouster_pc2(msg) -> tuple[LivoxV1Msg, PointCloud2]:
    """将 livox_ros_driver2/CustomMsg 同时转换为 livox v1 CustomMsg 与 Ouster 格式 PointCloud2。"""
    v1 = LivoxV1Msg()
    v1.header = msg.header
    v1.timebase = msg.timebase
    v1.point_num = msg.point_num
    v1.lidar_id = msg.lidar_id
    v1.rsvd = list(msg.rsvd)

    pts_v1 = []
    # 兼容 FAST_LIO / VoxelMap / ig_lio 的 OusterPointXYZIRT（步长 32 字节）
    # x(0,f4), y(4,f4), z(8,f4), intensity(16,f4), t(20,u4), reflectivity(24,u2), ring(26,u1), ambient(28,u2), range(30? -> 用标准32字节: 0,4,8,12,16,20,22,24,28)
    buf = bytearray()
    for p in msg.points:
        pv1 = LivoxV1Point()
        pv1.offset_time = p.offset_time
        pv1.x = p.x
        pv1.y = p.y
        pv1.z = p.z
        pv1.reflectivity = p.reflectivity
        pv1.tag = p.tag
        pv1.line = p.line
        pts_v1.append(pv1)

        rng_mm = int(min(max(np.linalg.norm([p.x, p.y, p.z]) * 1000.0, 0.0), 4e9))
        # 字段严格匹配 OusterPointXYZIRT: x,y,z,intensity(f32 @0,4,8,12), t(u32 @16), reflectivity(u16 @20), ring(u8 @22), ambient(u16 @24), range(u32 @28)
        buf.extend(
            struct.pack(
                "<ffffIHBxH2xI",
                float(p.x),
                float(p.y),
                float(p.z),
                float(p.reflectivity),
                int(p.offset_time),
                int(p.reflectivity),
                int(p.line) & 0xFF,
                0,
                rng_mm,
            )
        )
    v1.points = pts_v1

    pc2 = PointCloud2()
    pc2.header = msg.header
    pc2.height = 1
    pc2.width = len(msg.points)
    pc2.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="t", offset=16, datatype=PointField.UINT32, count=1),
        PointField(name="reflectivity", offset=20, datatype=PointField.UINT16, count=1),
        PointField(name="ring", offset=22, datatype=PointField.UINT8, count=1),
        PointField(name="ambient", offset=24, datatype=PointField.UINT16, count=1),
        PointField(name="range", offset=28, datatype=PointField.UINT32, count=1),
    ]
    pc2.is_bigendian = False
    pc2.point_step = 32
    pc2.row_step = 32 * pc2.width
    pc2.is_dense = True
    pc2.data = bytes(buf)
    return v1, pc2


def _decode_compressed_depth(data: bytes) -> np.ndarray | None:
    """解码 ROS1 compressedDepth 消息（剥离 12 字节 ConfigHeader 后读取 16UC1）。"""
    if len(data) <= 12:
        return None
    raw_png = data[12:]
    arr = np.frombuffer(raw_png, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        # 兼容部分文件 header 长度不同的情况，查找 PNG 魔数 \x89PNG
        idx = data.find(b"\x89PNG")
        if idx >= 0:
            arr = np.frombuffer(data[idx:], dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    return img


def _stamp_ns(stamp) -> int:
    return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)


def _export_gt_tum(gt_txt: Path, out_tum: Path) -> tuple[int, list[float], float]:
    rows = np.loadtxt(gt_txt, dtype=np.float64)
    if rows.ndim == 1:
        rows = rows[None, :]
    order = np.argsort(rows[:, 0], kind="mergesort")
    rows = rows[order]
    _, uniq_idx = np.unique(rows[:, 0], return_index=True)
    rows = rows[np.sort(uniq_idx)]
    path_m = float(np.sum(np.linalg.norm(np.diff(rows[:, 1:4], axis=0), axis=1)))
    with out_tum.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r[0]:.9f} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f} {r[5]:.6f} {r[6]:.6f} {r[7]:.6f}\n")
    return len(rows), [float(rows[0, 0]), float(rows[-1, 0])], path_m


def main() -> int:
    parser = argparse.ArgumentParser(description="预处理 M3DGR ROS1 bag 并生成多格式评测缓存")
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--gt-txt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_n, gt_range, gt_path_m = _export_gt_tum(args.gt_txt, out_dir / "gt.tum")

    orb_rgb_dir = out_dir / "orbslam3" / "cam0" / "data"
    orb_dep_dir = out_dir / "orbslam3" / "depth0" / "data"
    orb_imu_dir = out_dir / "orbslam3" / "imu0"
    orb_rgb_dir.mkdir(parents=True, exist_ok=True)
    orb_dep_dir.mkdir(parents=True, exist_ok=True)
    orb_imu_dir.mkdir(parents=True, exist_ok=True)

    rgb_csv = ["#timestamp [ns],filename"]
    dep_csv = ["#timestamp [ns],filename"]
    imu_csv = ["#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]"]

    bridge = CvBridge()
    mid_imu_norms: list[float] = []
    cam_imu_norms: list[float] = []
    counts: dict[str, int] = {}

    out_bag_path = out_dir / "sensors.bag"
    in_bag = rosbag.Bag(str(args.bag), "r")
    out_bag = rosbag.Bag(str(out_bag_path), "w", compression="lz4")

    want_topics = {
        "/livox/mid360/lidar",
        "/livox/mid360/imu",
        "/camera/imu",
        "/camera/color/image_raw/compressed",
        "/camera/aligned_depth_to_color/image_raw/compressedDepth",
    }

    try:
        for topic, msg, t in in_bag.read_messages(topics=list(want_topics)):
            counts[topic] = counts.get(topic, 0) + 1
            if topic == "/livox/mid360/lidar":
                v1, pc2 = _convert_mid360_to_v1_and_ouster_pc2(msg)
                out_bag.write("/livox/mid360/lidar_custom_v1", v1, msg.header.stamp)
                out_bag.write("/livox/mid360/points", pc2, msg.header.stamp)
            elif topic == "/livox/mid360/imu":
                if len(mid_imu_norms) < 300:
                    a = msg.linear_acceleration
                    mid_imu_norms.append(float(np.linalg.norm([a.x, a.y, a.z])))
                out_bag.write("/livox/mid360/imu", msg, msg.header.stamp)
                # 若原始为 g 单位，另输出 m/s^2 标准话题供 GLIM / IG-LIO 使用
                imu_si = Imu()
                imu_si.header = msg.header
                imu_si.orientation = msg.orientation
                imu_si.orientation_covariance = msg.orientation_covariance
                imu_si.angular_velocity = msg.angular_velocity
                imu_si.angular_velocity_covariance = msg.angular_velocity_covariance
                imu_si.linear_acceleration_covariance = msg.linear_acceleration_covariance
                scale = G_M_S2 if (mid_imu_norms and np.mean(mid_imu_norms[: min(20, len(mid_imu_norms))]) < 5.0) else 1.0
                imu_si.linear_acceleration.x = msg.linear_acceleration.x * scale
                imu_si.linear_acceleration.y = msg.linear_acceleration.y * scale
                imu_si.linear_acceleration.z = msg.linear_acceleration.z * scale
                out_bag.write("/livox/mid360/imu_mps2", imu_si, msg.header.stamp)
            elif topic == "/camera/imu":
                a = msg.linear_acceleration
                w = msg.angular_velocity
                if len(cam_imu_norms) < 300:
                    cam_imu_norms.append(float(np.linalg.norm([a.x, a.y, a.z])))
                out_bag.write("/camera/imu", msg, msg.header.stamp)
                st_ns = _stamp_ns(msg.header.stamp)
                imu_csv.append(f"{st_ns},{w.x:.9f},{w.y:.9f},{w.z:.9f},{a.x:.9f},{a.y:.9f},{a.z:.9f}")
            elif topic == "/camera/color/image_raw/compressed":
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                img_msg = bridge.cv2_to_imgmsg(bgr, encoding="bgr8")
                img_msg.header = msg.header
                out_bag.write("/camera/color/image_raw", img_msg, msg.header.stamp)
                out_bag.write("/camera/color/camera_info", _make_camera_info(msg.header), msg.header.stamp)
                st_ns = _stamp_ns(msg.header.stamp)
                fname = f"{st_ns}.png"
                cv2.imwrite(str(orb_rgb_dir / fname), bgr)
                rgb_csv.append(f"{st_ns},{fname}")
            elif topic == "/camera/aligned_depth_to_color/image_raw/compressedDepth":
                dep = _decode_compressed_depth(bytes(msg.data))
                if dep is None:
                    continue
                st_ns = _stamp_ns(msg.header.stamp)
                fname = f"{st_ns}.png"
                cv2.imwrite(str(orb_dep_dir / fname), dep)
                dep_csv.append(f"{st_ns},{fname}")
    finally:
        in_bag.close()
        out_bag.close()

    (out_dir / "orbslam3" / "cam0" / "data.csv").write_text("\n".join(rgb_csv) + "\n", encoding="utf-8")
    (out_dir / "orbslam3" / "depth0" / "data.csv").write_text("\n".join(dep_csv) + "\n", encoding="utf-8")
    (orb_imu_dir / "data.csv").write_text("\n".join(imu_csv) + "\n", encoding="utf-8")

    audit = {
        "dataset": args.dataset,
        "gt_poses": gt_n,
        "gt_time_range_s": gt_range,
        "gt_path_m": gt_path_m,
        "mid360_imu_acc_norm_mean": float(np.mean(mid_imu_norms)) if mid_imu_norms else None,
        "camera_imu_acc_norm_mean": float(np.mean(cam_imu_norms)) if cam_imu_norms else None,
        "topic_counts": counts,
    }
    (out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
