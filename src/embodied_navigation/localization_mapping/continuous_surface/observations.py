"""按实际到达次序配对整扫、曝光与惯性观测，按线号独立留出复核束。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.perception.dynamic_lidar_filter import Se3Trajectory
from embodied_navigation.simulation.dynanav.capture.lidar import (
    COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS, COMPLETE_SCAN_PERIOD_NS,
)
from ..midterm_map.ray_alignment import deskew_sensor_frame
from ..midterm_map.types import RawRayFrame
from .geometry import beam_measurements
from .inertial import IMU_PERIOD_NS, at_render_knots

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
        import cv2

        if isinstance(self.image, np.ndarray):
            return cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        return cv2.imread(str(self.image), cv2.IMREAD_GRAYSCALE) if self.image else None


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
    held_out = check[source]
    return rays.select(~held_out), rays.select(held_out)


def installation(mount):
    """从安装记录提取相机到机体的变换、激光杆臂和相机内参。"""
    camera = np.eye(4)
    camera[:3, :3] = mount["camera_optical_R_from_IMU"]
    camera[:3, 3] = mount["camera_optical_translation_from_IMU"]
    return (inverse_transform(camera), np.asarray(mount["lidar_translation_in_IMU"]),
            np.asarray(mount["camera_intrinsics"]))


def align(raw, i, ticks, poses, lever, history=None):
    """把相邻渲染步之间的原始束只补偿一次，保留原始索引。"""
    if "ray_source" in raw:
        raise ValueError("需要原始扫描，不能二次去畸变")
    if int(raw["frame_start"])-int(raw["start"]) != COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS:
        raise ValueError("本次扫描证书的坐标相位与实验配置不同")
    t = int(ticks[i])
    xyz = raw["xyz"]
    offsets = raw["t"].astype(np.int64) + int(raw["start"]) - t
    sensor = RawRayFrame(frame_id=i, stamp_ns=t, submap_id="robot", T_odom_body=poses[i],
                         T_body_lidar=np.eye(4), points_lidar=xyz, ray_origins_lidar=lever,
                         point_time_offsets_ns=offsets,
                         source_count=len(xyz), source_indices=np.arange(len(xyz)))
    knots = [(int(ticks[j])/1.e9, poses[j]) for j in range(max(0, i-2), i+1)]
    if i < 2 and history is not None:
        first = int(ticks[0])
        knots = [((first-j*COMPLETE_SCAN_PERIOD_NS)/1.e9, history[-j]) for j in range(2-i, 0, -1)] + knots
    # 只有显式静止起步对照才允许常值延拓。其余缺测由逐束对齐器拒绝。
    if i < 2 and history is None and knots[0][0] > (t + int(offsets.min()))/1.e9:
        knots.insert(0, (int(raw["start"])/1.e9, poses[0]))
    return deskew_sensor_frame(sensor, Se3Trajectory(knots))


def wire_ticks(times):
    """从记录的传输时刻恢复各扫的结束时钟。"""
    # 仿真整数采样周期与前端浮点秒反算的消息戳可能相差一纳秒。
    period = COMPLETE_SCAN_PERIOD_NS
    ends = (times+period//2)//period*period
    if np.any(np.abs(ends-times) > 1) or np.any(np.diff(ends) != period):
        raise ValueError("连续周期的扫描与原生输出不匹配")
    return ends


def exposure_pose(poses, i):
    """本次同频相机和雷达按原生渲染关键点插值。第一个静止窗口向前常值延拓。"""
    if not i:
        return poses[0]
    weight = 1-COMPLETE_SCAN_COORD_FRAME_START_PHASE_NS/COMPLETE_SCAN_PERIOD_NS
    # 接近单位旋转时也保持恒角速率，避免长焦远墙上积累可测的像素误差。
    pair = poses[i-1:i+1]
    pose = (1.-weight)*pair[0] + weight*pair[1]
    pose[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(pair[:, :3, :3]))(weight).as_matrix()
    return pose
