"""固定输入的二进制随机访问和单调时间箱，保留激光提交与原始行的对应。"""

from __future__ import annotations

import struct
from functools import lru_cache

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import (
    load_tum_trajectory, quats_xyzw_to_matrices,
)
from .visibility import Scan, normalize


class FrameIndex:
    """只索引帧头，按需读取快照或整帧更新；与顺序读取的渲染器交叉核对。"""

    def __init__(self, path, width):
        self.path = path
        self.width = width
        raw = []
        size = path.stat().st_size
        with path.open("rb") as stream:
            while stream.tell() < size:
                stamp, count = struct.unpack("<dI", stream.read(12))
                raw.append((stamp, stream.tell(), count))
                stream.seek(width * 4 * count, 1)
            if stream.tell() != size:
                raise ValueError(f"truncated frame: {path}")
        self.rows = raw
        self.times = np.array([item[0] for item in raw])
        if not np.isfinite(self.times).all() or (np.diff(self.times) <= 0).any():
            raise ValueError(f"invalid time order: {path}")

    def read(self, index):
        _, offset, n = self.rows[index]
        return np.fromfile(self.path, "<f4", count=n * self.width, offset=offset).reshape(n, self.width)


def sample_indices(times, start, count=24):
    """左开右闭分箱，拒绝用相邻箱的重复观测填空。"""
    edges = start + np.arange(count + 1) * 0.25
    indices = np.searchsorted(times, edges, side="right")
    if not (np.diff(indices) > 0).all():
        raise ValueError("empty observation bin")
    return indices[1:] - 1


def select_frames(times, updates):
    valid = np.flatnonzero((times >= updates[0] + 6) & (times <= updates[-1] - 6))
    return np.rint(np.linspace(valid[0], valid[-1], 33)).astype(int)


class Recording:
    """直读 00O，更新记录与 TUM 按序逐项对时，不需要插值或未来状态。"""

    def __init__(self, folder):
        import yaml

        self.folder = folder
        receipt = load_json(folder / "receipt.json")
        tum, config = folder / "aft_mapped_to_init.tum", folder / "frontend.yaml"
        if not (receipt["complete"] and receipt["code"] == 0 and receipt["arm"] == "00O"
                and receipt["aft_mapped_to_init"]["sha256"] == sha256_file(tum)
                and receipt["frontend"] == sha256_file(config)):
            raise ValueError(f"input differs from receipt: {folder}")
        self.planes = FrameIndex(folder / "planes.bin", 12)
        self.updates = FrameIndex(folder / "updates.bin", 4)
        times, xyz, rotations = load_tum_trajectory(tum)
        if (times.shape != self.updates.times.shape
                or np.max(np.abs(times - self.updates.times)) > 1e-6
                or not np.isin(self.planes.times, self.updates.times).all()):
            raise ValueError("laser/update/snapshot time mismatch")
        params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
        self.translation = np.array(params["extrin_calib"]["extrinsic_T"])
        self.origins = xyz + quats_xyzw_to_matrices(rotations) @ self.translation
        self.speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.diff(times)
        bad = np.flatnonzero(self.speed > 10)
        self.unstable = float(times[bad[0] + 1]) if len(bad) else None
        self.selection = select_frames(self.planes.times, self.updates.times)
        self.scan = lru_cache(maxsize=72)(self._scan)

    def _scan(self, index):
        # 第四列按位存标志，三维坐标保留所有点，不按是否实际入图裁剪。
        points = self.updates.read(index)[:, :3]
        return Scan(self.updates.times[index], self.origins[index], points)

    def snapshot(self, frame):
        stamp = self.planes.times[frame]
        origin = self.origins[self.updates.times.searchsorted(stamp)]
        raw = self.planes.read(frame)
        planes = normalize(raw)
        r = np.linalg.norm(planes[:, :3] - origin, axis=1)
        rows = np.flatnonzero((r >= 1) & (r <= 6) & (np.abs(planes[:, 5]) < 0.8))
        return stamp, origin, rows, raw[rows], planes[rows]

    def window(self, start):
        return [self.scan(i) for i in sample_indices(self.updates.times, start)]

    def local_points(self, stamp):
        a, b = self.updates.times.searchsorted([stamp - 0.5, stamp], side="right")
        return np.vstack([self.scan(i).points for i in range(a, b)])
