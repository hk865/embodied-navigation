"""从已冻结的串行回放中读取首发位姿、相机、激光观测和局部地图。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file as digest


SEQUENCES = ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18")
MAX_SKEW = 0.002


def record(path, value):
    atomic_write_json(path, value, ensure_ascii=False, indent=2, allow_nan=False)


def nearest(x, q):
    """在有序的一维时轴选最近样本，距离相同则选较早的样本。"""
    right = np.searchsorted(x, q).clip(1, len(x)-1)
    return right - (np.abs(q - x[right-1]) <= np.abs(x[right] - q))


def aligned_index(axis, q, cutoff):
    """相机标定时钟完成对齐后，不借未来图像补洞，容许微秒级数值舍入。"""
    idx = nearest(axis, q)
    ok = (np.abs(q - axis[idx]) <= MAX_SKEW) & (axis[idx] <= cutoff + 1e-6)
    return np.where(ok, idx, -1)


def read_receipt(folder):
    if folder.parent.name not in SEQUENCES or folder.name != "00O":
        raise ValueError(f"仅限已登记的开发序列 {folder}")
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["arm"] != "00O" or not receipt["complete"]:
        raise ValueError(f"回放未完成或分组不符 {folder}")
    for name, key in (("camera.yaml", "calib"), ("frontend.yaml", "frontend"),
                      ("aft_mapped_to_init.tum", "aft_mapped_to_init")):
        expected = receipt[key] if key != "aft_mapped_to_init" else receipt[key]["sha256"]
        if digest(folder / name) != expected:
            raise ValueError(f"输入与收据不符 {name}")
    return receipt


def cache_images(folder, output):
    """仅对原相机话题解码，按消息头时刻加相机偏移缓存灰度图。"""
    import cv2
    import rosbag2_py as bag
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image
    from livo_research.map_query import config

    start = perf_counter()
    receipt = read_receipt(folder)
    cfg = config(folder)
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    topic, offset = cfg["common"]["img_topic"], cfg["time_offset"]["img_time_offset"]
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=receipt["data"], storage_id="mcap"), bag.ConverterOptions("", ""))
    reader.set_filter(bag.StorageFilter(topics=[topic]))
    images = np.lib.format.open_memmap(output / "gray.npy", "w+", np.uint8,
                                       shape=(receipt["input"]["image"], 480, 640))
    stamps, image_hash = [], hashlib.sha256()
    while reader.has_next():
        _, raw, _ = reader.read_next()
        image_hash.update(raw)
        msg = deserialize_message(raw, Image)
        if (msg.encoding, msg.width, msg.height, msg.step) != ("bgr8", 640, 480, 1920):
            raise ValueError("相机图像格式改变")
        frame = np.frombuffer(msg.data, np.uint8).reshape(480, 640, 3)
        images[len(stamps)] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t = msg.header.stamp
        stamps.append(t.sec + 1e-9 * t.nanosec + offset)
    images.flush()
    if len(stamps) != len(images) or np.any(np.diff(stamps) <= 0):
        raise ValueError("图像数量或时序与收据不符")
    np.save(output / "time.npy", stamps)
    axis = np.array(stamps)
    pose = np.loadtxt(folder / "aft_mapped_to_init.tum", usecols=0)
    idx = aligned_index(axis, pose, pose[-1])
    info = dict(mcap=receipt["data"], topic=topic, offset_s=offset, input_sha256=image_hash.hexdigest(),
                receipt_sha256=digest(folder / "receipt.json"), n=len(stamps), poses=len(pose),
                matched=int(sum(idx >= 0)), seconds=perf_counter() - start,
                max_matched_skew_us=float(np.max(np.abs(axis[idx[idx >= 0]] - pose[idx >= 0]))) * 1e6,
                files={k: digest(output / k) for k in ("time.npy", "gray.npy")})
    record(output / "cache.json", info)
    return info


class EchoArchive:
    """原回放每帧全部降采样回波，含未参与匹配和未写图点。"""

    def __init__(self, path):
        self.data = np.memmap(path, np.uint8, "r")
        times, part = [], []
        k = 0
        while k < self.data.nbytes:
            t, n = struct.unpack_from("<dI", self.data, k)
            times.append(t)
            part.append((k+12, n))
            k += 12 + n * 16
        if k != self.data.nbytes or np.any(np.diff(times) <= 0):
            raise ValueError("回波文件截断或时序异常")
        self.times, self.part = np.array(times), part

    def __getitem__(self, index):
        offset, n = self.part[index]
        return np.frombuffer(self.data, "<f4", n*4, offset).reshape(n, 4)[:, :3]


@dataclass(frozen=True)
class Observation:
    stamp: float
    origin: np.ndarray
    laser: np.ndarray
    world_to_camera: np.ndarray
    camera: PinholeCamera
    image: np.ndarray
    points: np.ndarray

    def optical(self, xyz):
        return (xyz - self.origin) @ self.world_to_camera.T


class Sequence:
    """相机和激光共用该时刻首发位姿，复用联合组的地图与相机解码。"""

    def __init__(self, folder: Path, cache: Path):
        import yaml
        from livo_research.map_query import config, snapshots
        from livo_research.metrics import camera_poses

        self.folder = folder
        self.receipt = read_receipt(folder)
        info = json.loads((cache / "cache.json").read_text())
        if info["receipt_sha256"] != digest(folder / "receipt.json"):
            raise ValueError("相机缓存来自不同的回放")
        if any(digest(cache / k) != v for k, v in info["files"].items()):
            raise ValueError("图像或时轴缓存的摘要与收据不符")
        cam = yaml.safe_load((folder / "camera.yaml").read_text())["/**"]["ros__parameters"]
        if (cam["cam_model"] != "Pinhole" or cam["scale"] != 1 or
                any(cam[f"cam_d{i}"] for i in range(4))):
            raise ValueError("需要未缩放、无畸变的针孔相机")
        self.images = np.load(cache / "gray.npy", mmap_mode="r")
        self.image_times = np.load(cache / "time.npy")
        self.echoes = EchoArchive(folder / "updates.bin")
        self.trace = trace = np.loadtxt(folder / "aft_mapped_to_init.tum")
        self.times = trace[:, 0]
        if not np.allclose(self.times, self.echoes.times, atol=1e-6, rtol=0):
            raise ValueError("激光首发与更新点未对齐")
        self.image_index = aligned_index(self.image_times, self.times, self.times[-1])
        f, c, poses = camera_poses(folder, {"first": trace}, self.times)
        ok, self.origins, rotations = poses["first"]
        if not np.all(ok):
            raise ValueError("激光首发自身时刻插值不可用")
        self.rotation = np.linalg.inv(rotations)
        self.camera = PinholeCamera(*f, *c)
        lever = config(folder)["extrin_calib"]["extrinsic_T"]
        self.lasers = trace[:, 1:4] + Rotation.from_quat(trace[:, 4:8]).apply(lever)
        self.maps = list(snapshots(folder / "planes.bin"))
        info = np.loadtxt(folder / "laser.csv", skiprows=1, delimiter=",")
        if not np.allclose(self.times, info[:, 0], atol=1e-6, rtol=0):
            raise ValueError("激光信息矩阵时刻不一致")
        self.strength = np.divide(info[:, -6], info[:, -1],
                                  out=np.full(len(info), np.nan), where=info[:, -1] > 0)

    def observe(self, index, cutoff):
        i = self.image_index[index]
        if i < 0 or max(self.image_times[i], self.times[index]) > cutoff + 1e-6:
            return None
        return Observation(self.times[index], self.origins[index], self.lasers[index],
                           self.rotation[index], self.camera, self.images[i], self.echoes[index])
