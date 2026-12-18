"""为地图与全部激光更新构造只读、有时间索引的帧视图。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from struct import Struct

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    load_tum_trajectory, quats_xyzw_to_matrices,
)

DEVELOPMENT = ("Dynamic01", "Dynamic03", "Corridor02", "Hilti_Exp18")
OFFSETS = np.r_[np.arange(-6, 0), np.arange(1, 13)] * 0.5
HEADER = Struct("<dI")
UPDATE = np.dtype([("xyz", "<f4", (3,)), ("flags", "<u4")])
PLANE = np.dtype(("<f4", (12,)))


def nearest(time, target):
    """返回最近索引，等距时用较早帧。"""
    after = np.clip(np.searchsorted(time, target), 0, len(time)-1)
    before = np.maximum(0, after-1)
    return np.where(np.abs(target-time[before]) <= np.abs(time[after]-target), before, after)


class Series:
    """索引可变长二进制记录，按需访问，不把所有点装入内存。"""

    def __init__(self, path, dtype):
        self.data = np.memmap(path, mode="r", dtype="u1")
        self.dtype = dtype
        cursor = 0
        frames = []
        while cursor < self.data.nbytes:
            stamp, count = HEADER.unpack_from(self.data, cursor)
            cursor += HEADER.size
            frames.append((stamp, cursor, count))
            cursor += count*dtype.itemsize
        self.time, self.starts, self.counts = map(np.array, zip(*frames))
        if (cursor != self.data.nbytes or not np.isfinite(self.time).all()
                or (np.diff(self.time) <= 0).any()):
            raise ValueError(f"二进制帧时间无效或文件不完整 {path}")

    def __getitem__(self, index):
        return np.frombuffer(self.data, self.dtype, self.counts[index], self.starts[index])


def fingerprint(planes, mode="exact"):
    """每面一个不变长字节串，避免用行号或浮点近邻误判同一版本。"""
    if mode == "box":
        planes = planes[:, 6:10]
    elif mode == "rounded":
        centers = np.rint(planes[:, :6].astype(float)*1000).astype("<i4")
        planes = np.column_stack((centers, planes[:, 6:10].view("<i4")))
    return np.ascontiguousarray(planes).view(f"V{4*planes.shape[1]}").reshape(-1)


def schedule(time, sample):
    """采样一律由参考轨迹的快照时轴生成。"""
    if sample == "all":
        return time[(time >= time[0]+3) & (time <= time[-1]-6)]
    portion = np.arange(1, 10)/10 if sample == "deciles" else (np.arange(9)+.5)/9
    return time[nearest(time, time[0]+portion*(time[-1]-time[0]))]


class Replay:
    """只接受带全量激光记录、完整首发轨迹和冻结外参的回放。"""

    def __init__(self, folder: Path):
        import yaml

        self.folder = folder
        self.receipt = load_json(folder/"receipt.json")
        if (not self.receipt["complete"] or self.receipt["config"]["map_stride"] != 1
                or self.receipt["code"] != 0 or self.receipt["board"] != 0):
            raise ValueError(f"回放未完整记录 {folder}")
        self.cfg = yaml.safe_load((folder/"frontend.yaml").read_text())["/**"]["ros__parameters"]
        if self.cfg["experiment"] != self.receipt["config"]:
            raise ValueError(f"冻结配置与收据不符 {folder}")
        self.maps = Series(folder/"planes.bin", PLANE)
        self.scans = Series(folder/"updates.bin", UPDATE)
        laser = np.loadtxt(folder/"laser.csv", delimiter=",", skiprows=1, usecols=(0, 1), ndmin=2)
        if (not np.array_equal(laser[:, 1], self.scans.counts)
                or np.max(np.abs(laser[:, 0]-self.scans.time)) > 1.e-6):
            raise ValueError(f"激光逐帧时间或点数不符 {folder}")
        t, p, q = load_tum_trajectory(folder/"aft_mapped_to_init.tum")
        self.extrinsic = np.asarray(self.cfg["extrin_calib"]["extrinsic_T"])
        self.imu = p
        self.lidar = p + quats_xyzw_to_matrices(q) @ self.extrinsic
        if len(t) != len(self.scans.time) or np.max(np.abs(self.scans.time-t)) > .001:
            raise ValueError(f"首发轨迹与更新帧错位 {folder}")
        self.map_scan = nearest(self.scans.time, self.maps.time)
        if np.max(np.abs(self.scans.time[self.map_scan]-self.maps.time)) > .001:
            raise ValueError(f"地图与更新帧错位 {folder}")
        self.map_delta = np.abs(self.scans.time[self.map_scan]-self.maps.time).max()
        self.pose_delta = np.abs(t-self.scans.time).max()
        self.keys = lru_cache(maxsize=12)(self._keys)

    def _keys(self, index, mode):
        return set(fingerprint(self.maps[index], mode).tolist())

    def exists(self, planes, index, mode="exact"):
        keys = self.keys(int(index), mode)
        return np.fromiter(map(keys.__contains__, fingerprint(planes, mode).tolist()), bool, len(planes))

    def identity(self):
        """记录可复核的文件摘要及同输入、同核、初始状态条件。"""
        files = ("receipt.json", "planes.bin", "updates.bin", "aft_mapped_to_init.tum",
                 "post_vio_odometry.tum", "frontend.yaml", "windows.csv", "laser.csv", "camera.yaml")
        digest = {name: sha256_file(self.folder/name) for name in files}
        for name in ("aft_mapped_to_init", "post_vio_odometry"):
            if digest[name+".tum"] != self.receipt[name]["sha256"]:
                raise ValueError(f"回放轨迹与收据不符 {self.folder} {name}")
        for file, key in (("windows.csv", "windows"), ("frontend.yaml", "frontend"), ("camera.yaml", "calib")):
            if digest[file] != self.receipt[key]:
                raise ValueError(f"收据不符 {self.folder/file}")
        flags = self.receipt["cpu"]
        cpu = "P" if max(flags) < 8 else "E" if min(flags) >= 8 else "mixed"
        return dict(folder=str(self.folder), receipt=self.receipt, sha256=digest, cpu=cpu,
                    transform=self.cfg["extrin_calib"], map_count=len(self.maps.time),
                    update_count=len(self.scans.time), points=int(self.scans.counts.sum()),
                    leaves=int(self.maps.counts.sum()), map_delta_s=float(self.map_delta),
                    pose_delta_s=float(self.pose_delta),
                    init=(self.folder/"aft_mapped_to_init.tum").read_text().splitlines()[0])
