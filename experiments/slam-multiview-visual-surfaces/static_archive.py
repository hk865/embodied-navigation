"""只读指定的真实观测流。字段布局取自历史 surface_observation.cpp 和 observation_eval.py。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import inverse_transform, pose_transform, transform_points
from embodied_navigation.common.runtime_io import load_json, sha256_file
from embodied_navigation.localization_mapping.backend.baseline_benchmark import load_tum_trajectory
from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory


_HEADER = struct.Struct("<QQq7d7d4dBBQdd")
_POINT = np.dtype([("id", "<u8"), ("local", "<f8", 3), ("world", "<f8", 3), ("static", "u1")])
_REFERENCE = "reference_imu_in_slam_world.tum"
_STREAM = "observations.umcobs"


@dataclass(frozen=True)
class Frame:
    """同一时刻的观测、位姿及关联图像索引。"""
    seq: int
    stamp: int
    admitted: bool
    camera: PinholeCamera
    cam_from_local: np.ndarray
    xyz: np.ndarray
    gray: np.ndarray


def _index(data: np.memmap):
    """只接收已核对全文件摘要的单一格式。跳过历史表面编号、视觉块和语义。"""
    if data[:12].tobytes() != b"UMCOBS01\x02\x00\x00\x00":
        raise ValueError("观测流版本不匹配")
    frames = []
    pos = 12

    def count():
        nonlocal pos
        n, = struct.unpack_from("<I", data, pos)
        pos += 4
        return n

    while data[pos:pos+4].tobytes() == b"UFRM":
        pos += 4
        header = _HEADER.unpack_from(data, pos)
        pos += _HEADER.size
        if (header[0] != len(frames) + 1 or header[21] != 1 or header[23] != 1
                or (frames and frames[-1][0][2] >= header[2])):
            raise ValueError("扫描序号、时刻、图像或标定不一致")
        n = count()
        points = np.frombuffer(data, _POINT, n, pos)
        pos += n * _POINT.itemsize
        size = count()
        pos += 84 * size
        for _ in range(count()):
            pos += 233
            size = count()
            pos += 4 * size
        for width in (18, 8):
            size = count()
            pos += width * size
        w, h = struct.unpack_from("<ii", data, pos)
        pos += 8
        if (h, w) != (240, 320):
            raise ValueError("历史灰度图尺寸不一致")
        image = np.frombuffer(data, "<f4", w*h, pos).reshape(h, w)
        frames.append((header, points, image))
        pos += w*h*4
    if data[pos:].tobytes() != struct.pack("<4sQ", b"UEOF", len(frames)):
        raise ValueError("流尾或声明帧数不匹配")
    return frames


class Archive:
    """使用外部给定的固定相对位姿。归档中的全局点和全局面元关联不参与估计。"""

    def __init__(self, path: Path):
        receipt = load_json(path / "run_manifest.json")
        self.hashes = {name: sha256_file(path / name) for name in (
            _STREAM, _REFERENCE, "camera.yaml", "frontend.frozen.yaml", "observations.umcobs.summary.json",
            "run_manifest.json", "metrics.json",
        )}
        for name in (_STREAM, "camera.yaml", "frontend.frozen.yaml", "observations.umcobs.summary.json"):
            if self.hashes[name] != receipt["files"][name]["sha256"]:
                raise ValueError(f"存档与采集收据不符 {name}")
        self.records = _index(np.memmap(path / _STREAM, dtype="u1", mode="r"))
        if len(self.records) != load_json(path / "observations.umcobs.summary.json")["frames_committed"]:
            raise ValueError("实际帧数不符合采集收据")
        t, pos, quat = load_tum_trajectory(path / _REFERENCE)
        truth = TruthTrajectory(t, pos, Rotation.from_quat(quat))
        self.poses = truth.interpolate(np.array([row[0][2] for row in self.records]) / 1e9)
        # 只在第一训练帧恢复相机到惯导的固定关系。留出帧不读取视觉里程计后验。
        h = self.records[0][0]
        self.extrinsic = pose_transform(h[10:13], h[13:17]) @ pose_transform(h[3:6], h[6:10])
        self.camera = PinholeCamera(*h[17:21])

    def frame(self, seq: int, anchor: int) -> Frame:
        """消除参考轨迹的全局刚体配准，仅保留相对第一训练帧的变换。"""
        h, points, gray = self.records[seq-1]
        relative = inverse_transform(self.poses[anchor-1]) @ self.poses[seq-1]
        xyz = transform_points(relative, points["local"][points["static"] == 1])
        return Frame(seq, h[2], bool(h[22]), self.camera, self.extrinsic @ inverse_transform(relative), xyz, gray)
