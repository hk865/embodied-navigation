"""将冻结外参与历史里程计对齐的动态实扫转为统一的算子输入。"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import rosbag2_py as bag
import yaml
from rclpy.serialization import deserialize_message
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points


def prepare(data, run):
    source = data / "cache/slam_baselines/M3DGR_Dynamic03/sensors_mcap"
    base = data / "runs/unified-map-live-frontend/m3dgr_d03/baseline_fast_livo2_livo"
    calib = base / "frontend.yaml"
    pose = base / "aft_mapped_to_init.tum"
    ext = yaml.safe_load(calib.read_text())["/**"]["ros__parameters"]["extrin_calib"]
    transforms = np.loadtxt(pose)
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(source), storage_id="mcap"), bag.ConverterOptions("", ""))
    topic = "/livox/mid360/points"
    reader.set_filter(bag.StorageFilter(topics=[topic]))
    frames, digest = [], hashlib.sha256()
    with (run / "clouds.bin").open("xb") as output:
        for index in range(960):
            _, raw, record_ns = reader.read_next()
            if index < 800:
                continue
            digest.update(raw)
            cloud = deserialize_message(raw, PointCloud2)
            stamp = cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec
            scan = read_points(cloud)
            xyz = np.stack([scan[a] for a in "xyz"], axis=1).astype(float)
            keep = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) >= 0.5)
            t = (stamp + 0.5 * float(scan["t"].max())) * 1e-9
            current = transforms[np.abs(transforms[:, 0] - t).argmin()]
            imu = xyz[keep] @ np.reshape(ext["extrinsic_R"], (3, 3)).T + ext["extrinsic_T"]
            world = Rotation.from_quat(current[4:]).apply(imu) + current[1:4]
            output.write(struct.pack("<I", len(world)))
            output.write(world.astype("<f8").tobytes())
            key = (world / 0.5).astype(np.float32)
            fast = np.trunc(np.where(key < 0, key - 1, key))
            mismatch = (fast != np.floor(world / 0.5)).any(axis=1)
            frames.append(dict(index=index, stamp_ns=stamp, record_ns=record_ns,
                               end_offset_ns=int(scan["t"].max()), raw=len(xyz), kept=len(world),
                               key_delta=int(mismatch.sum()), pose_dt_s=current[0] - t))
    files = {str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (source / "metadata.yaml", calib, pose, run / "clouds.bin")}
    inputs = dict(source=str(source.relative_to(data)), topic=topic, raw_sha256=digest.hexdigest(),
                  files=files, extrinsics=ext, frames=frames, coordinate="T_WI(mid-nearest) T_IL p",
                  ground_truth=None, units="m/ns", deskew=False)
    (run / "inputs.json").write_text(json.dumps(inputs, indent=2))
    print("frames", len(frames), "kept", sum(f["kept"] for f in frames),
          "key_delta", sum(f["key_delta"] for f in frames),
          "max_pose_dt", max(abs(f["pose_dt_s"]) for f in frames))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
