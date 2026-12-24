"""按原生视觉后里程计到达时刻触发。传给求解器的窗口只含已经收到的实测量。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS, COMPLETE_SCAN_PERIOD_NS,
)
from inertial_support import IMU_PERIOD_NS
from observations import beam_measurements
from render_clock import align, at_render_knots, wire_ticks
from shutter import exposure_pose
from visits import VISITS

PHASE = COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS


@dataclass(frozen=True)
class Rays:
    """同一批回波的端点、逐束原点、方向、距离、源索引和束时信息。"""
    x: np.ndarray
    origins: np.ndarray
    dirs: np.ndarray
    distances: np.ndarray
    source_indices: np.ndarray
    relative_time: np.ndarray
    ring: np.ndarray

    def warp(self, slope):
        """按相对于里程计时刻的束时施加一次线性速度误差修正，端点与杆臂同动。"""
        from scipy.spatial.transform import Rotation
        time = self.relative_time[:, None]
        r = Rotation.from_rotvec(time*slope[:3])
        t = time*slope[3:]
        return Rays(r.apply(self.x)+t, r.apply(self.origins)+t, r.apply(self.dirs),
                    self.distances, self.source_indices, self.relative_time, self.ring)

    def select(self, where):
        """按同一索引裁取全部逐束字段，保持原包中的回波对应关系。"""
        return Rays(*(getattr(self, k)[where] for k in self.__annotations__))


@dataclass(frozen=True)
class Observation:
    """视觉后时刻已到达的观测，包含分离的拟合束与复核束或缺测原因。"""
    stamp_ns: int
    native: np.ndarray
    T_body_camera: np.ndarray
    image: Path | np.ndarray | None
    train: Rays | None
    check: Rays | None
    reason: str
    max_event: int
    event: int

    def grayscale(self):
        """将内存中的彩色图或文件中的图像统一为灰度观测，缺图时返回空值。"""
        if isinstance(self.image, np.ndarray):
            return cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        return cv2.imread(str(self.image), cv2.IMREAD_GRAYSCALE) if self.image else None


def packet_before(events, stamp, cutoff):
    """仅关联已抵达的同戳数据。时钟浮点秒往返可能差一纳秒。"""
    prefix = events[:np.searchsorted(events[:, 2], cutoff, side="right")]
    j = np.searchsorted(prefix[:, 0], stamp-1)
    if j < len(prefix) and abs(int(prefix[j, 0])-stamp) <= 1:
        return prefix[j]
    return None


def recent_ticks(stamps):
    """断帧后等待连续原生结点重新覆盖扫描。其他时钟错误仍由上游证书核对。"""
    times = np.asarray(stamps, np.int64)
    if (np.diff(times) > COMPLETE_SCAN_PERIOD_NS+2).any():
        return None
    return wire_ticks(times)


def causal_knots(times, body, imu_clock, imu, event):
    """四个原生状态给三个渲染时刻。舍弃需后帧初始化速度的首结点，不向未来补样。"""
    prefix = imu_clock[:np.searchsorted(imu_clock[:, 2], event, side="right")]
    a, b = np.searchsorted(prefix[:, 0], [times[0]-IMU_PERIOD_NS//2, times[-1]+PHASE+IMU_PERIOD_NS//2])
    stamps = prefix[a:b, 0]
    count = (int(times[-1]-times[0])+PHASE)//IMU_PERIOD_NS+1
    if len(stamps) != count or (np.abs(np.diff(stamps)-IMU_PERIOD_NS) >= IMU_PERIOD_NS//2).any():
        return None, -1
    knots = at_render_knots(times, body, stamps, imu[a:b], PHASE)
    return knots, int(prefix[b-1, 2])


def sample_scan(packet, times, knots, native, lever, seed, budget):
    """留出整条线束复核，采样先于去畸变，观测仍保留完整扫描中的行号。"""
    rng = np.random.default_rng(seed)
    ring = packet["ring"]
    check = ring % 4 == seed % 4
    train_ids = np.flatnonzero(~check)
    check_ids = np.flatnonzero(check)
    idx = rng.choice(train_ids, min(len(train_ids), budget), replace=False)
    extra = rng.choice(check_ids, min(len(check_ids), budget//3), replace=False)
    ids = np.r_[idx, extra]
    subset = {k: packet[k] for k in ("frame_start", "start", "ray_source") if k in packet}
    subset.update(xyz=packet["xyz"][ids], t=packet["t"][ids])
    obs = align(subset, len(times)-1, times+PHASE, knots, lever)
    transform = inverse_transform(native) @ knots[-1]
    x = transform_points(transform, obs.points_lidar)
    o = transform_points(transform, obs.ray_origins_lidar)
    time = (obs.point_time_offsets_ns+PHASE)/COMPLETE_SCAN_PERIOD_NS
    source = ids[obs.source_indices]
    rays = Rays(x, o, *beam_measurements(x, o), source, time, ring[source])
    return rays.select(slice(len(idx))), rays.select(slice(len(idx), None))


def installation(mount):
    """从安装记录提取相机到机体的变换、激光杆臂和相机内参。"""
    camera = np.eye(4)
    camera[:3, :3] = mount["camera_optical_R_from_IMU"]
    camera[:3, 3] = mount["camera_optical_translation_from_IMU"]
    return (inverse_transform(camera), np.asarray(mount["lidar_translation_in_IMU"]),
            np.asarray(mount["camera_intrinsics"]))


class RecordedStream:
    """文件只存储输入流。求解器每次调用只收到单个 Observation。"""

    def __init__(self, source, run, visit):
        self.root = source/VISITS[visit]/"sensors"
        self.clock = dict(np.load(run/"streams"/visit/"arrivals.npz"))
        for rows in self.clock.values():
            if np.any(np.diff(rows[:, [0, 2]], axis=0) <= 0):
                raise ValueError("输入 topic 内出现乱序或重复，先恢复记录端事件顺序")
        with np.load(self.root/"post_vio_odometry.npz") as native:
            np.testing.assert_array_equal(native["stamp_ns"], self.clock["post"][:, 0])
            self.body = native["poses"]
        with np.load(self.root/"imu.npz") as imu:
            np.testing.assert_array_equal(imu["stamp_ns"], self.clock["imu"][:, 0])
            self.imu = imu["samples"]
        mount = load_json(self.root/"mount.json")
        self.T_body_camera, self.lever, self.intrinsics = installation(mount)

    def frame(self, i, budget):
        """按事件到达次序构造指定帧的观测，并限制参与求解的光束数。"""
        stamp, _, event = map(int, self.clock["post"][i])
        native = self.body[i]
        empty = Observation(stamp, native, self.T_body_camera, None, None, None, "initial", -1, event)
        if i < 3:
            return empty
        span = slice(i-3, i+1)
        times = recent_ticks(self.clock["post"][span, 0])
        if times is None:
            return Observation(stamp, native, self.T_body_camera, None, None, None, "gap", -1, event)
        knots, latest = causal_knots(times, self.body[span], self.clock["imu"], self.imu, event)
        if knots is None:
            return Observation(stamp, native, self.T_body_camera, None, None, None, "imu", -1, event)
        end = int(times[-1])
        optical = exposure_pose(knots @ self.T_body_camera, 3)
        extrinsic = inverse_transform(native) @ optical
        photo = packet_before(self.clock["camera"], end, event)
        image = None
        if photo is not None:
            latest = max(latest, int(photo[2]))
            image = self.root/"rgb"/f"{photo[0]}.png"
        if not budget:
            return Observation(stamp, native, extrinsic, image, None, None, "prediction", latest, event)
        scan = packet_before(self.clock["laser"], end, event)
        if scan is None:
            return Observation(stamp, native, extrinsic, image, None, None, "scan", latest, event)
        latest = max(latest, int(scan[2]))
        with np.load(self.root/"raw"/f"{end}.npz") as packet:
            fit, check = sample_scan(packet, times, knots, native, self.lever, i, budget)
        return Observation(stamp, native, extrinsic, image, fit, check, "ready", latest, event)
