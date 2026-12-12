"""Habitat 传感器执行边界：只传白名单 RGB-D 图像、相机标定和离散原语。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from types import MappingProxyType, SimpleNamespace
from typing import Callable, Mapping, Optional, Protocol

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.tools.observation_views import SURROUND_VIEW_SPECS
from embodied_navigation.common.geometry import pose_from_xyz_yaw
from embodied_navigation.common.geometry.rigid import quaternion_xyzw_from_matrix
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration, RGBDOdometry
from embodied_navigation.planning.exploration.habitat.geometry import mem_to_hab


_MOTION_DESCRIPTIONS = {
    "navigate_to": (
        "向实测目标前进。可传持久 object_id、前沿 F*、楼梯 S*、记忆排名 M*，或本集局部坐标系中的米制 "
        "[x,y,z]。执行器按 RGB-D 观测逐步检查支撑与净空，并返回实际进展。"
    ),
    "traverse_stairs": (
        "按 up 或 down 接近观测到的楼梯，可传附近入口 xy。每个离散动作前重新检查扫掠区；"
        "确认方向、高度变化和平台支撑后才报告抵达。"
    ),
    "goto_pixel": (
        "按指定观测帧的像素 [x,y]、实测深度和相机标定求本集局部目标，保留目标表面的退让距离。"
        "执行器使用 RGB-D 局部里程和离散原语接近站位。"
    ),
}


def sensor_tool_pairs(pairs):
    """把公共导航工具的动作说明绑定到本臂，保留参数、能力和处理函数。"""
    return [(replace(spec, description=_MOTION_DESCRIPTIONS[spec.name]) if spec.name in _MOTION_DESCRIPTIONS
             else spec, handler) for spec, handler in pairs]


@dataclass(frozen=True)
class SensorCapture(Mapping):
    images: Mapping[str, np.ndarray]
    observed_ns: Optional[int]
    clock_id: Optional[str]

    def __iter__(self):
        return iter(self.images)

    def __getitem__(self, key):
        return self.images[key]

    def __len__(self):
        return len(self.images)


class SensorActionPort(Protocol):
    def observe(self) -> Mapping[str, np.ndarray]: ...
    def perform(self, action: str) -> Mapping[str, np.ndarray]: ...


@dataclass(frozen=True)
class RGBDPort:
    observe: Callable[[], Mapping[str, np.ndarray]]
    perform: Callable[[str], Mapping[str, np.ndarray]]


def sensor_action_port(observe, step, *, surround=False, surround_depth=True, atomic=None, stamp=None):
    """先筛选 UUID 再复制图像；物理宿主与计分器由外层独占。"""
    views = SURROUND_VIEW_SPECS if surround else SURROUND_VIEW_SPECS[:1]
    keys = tuple(key for view in views for key in (view.color_uuid, view.depth_uuid)
                 if view.name == "front" or surround_depth or key == view.color_uuid)

    def select(observation, raw=None):
        images = {}
        for key in keys:
            value = observation.get(key)
            if value is not None:
                image = np.array(value, copy=True)
                image.setflags(write=False)
                images[key] = image
        observed_ns = getattr(observation, "observed_ns", None)
        clock_id = getattr(observation, "clock_id", None)
        if stamp is not None:
            observed_ns, clock_id = stamp(raw)
        return SensorCapture(MappingProxyType(images), observed_ns, clock_id)

    def perform(action):
        if action not in ("move_forward", "turn_left", "turn_right"):
            raise ValueError("unsupported discrete action")
        return atomic(lambda raw: select(step(raw, action), raw)) if atomic else select(step(action))

    read = (lambda: atomic(lambda raw: select(observe(raw), raw))) if atomic else (lambda: select(observe()))
    return RGBDPort(read, perform)


def body_from_optical(calibration, yaw_offset_deg):
    mount = pose_from_xyz_yaw((0., 0., 0.), math.radians(yaw_offset_deg))
    return mount @ np.asarray(calibration.T_body_camera)


def habitat_camera_mount(calibration, yaw_offset_deg=0.):
    """将前左上机体与右下前光轴转换为 Habitat 的右上后安装坐标。"""
    T = body_from_optical(calibration, yaw_offset_deg)
    local_from_body = np.array(((0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)))
    rotation = local_from_body @ T[:3, :3] @ np.diag([1., -1., -1.])
    return local_from_body @ T[:3, 3], rotation


def policy_projection(images, hfov_deg):
    """以冻结安装中心重采样到现有工具的 90° 针孔画布，视野外像素留空。"""
    if hfov_deg == 90.:
        return images
    scale = 1. / math.tan(math.radians(hfov_deg) / 2.)
    projected = {}
    for key, image in images.items():
        height, width = image.shape[:2]
        x = np.rint((np.arange(width) - (width-1)/2.) * scale + (width-1)/2.).astype(int)
        y = np.rint((np.arange(height) - (height-1)/2.) * scale + (height-1)/2.).astype(int)
        out = np.zeros_like(image)
        ix, iy = np.flatnonzero((x >= 0) & (x < width)), np.flatnonzero((y >= 0) & (y < height))
        out[np.ix_(iy, ix)] = image[np.ix_(y[iy], x[ix])]
        out.setflags(write=False)
        projected[key] = out
    return MappingProxyType(projected)


class SensorEpisode:
    """每个会话独占观测与里程计，传感器位姿由估计轨迹复合冻结外参得到。"""

    def __init__(self, port: SensorActionPort, *, calibration=DepthCalibration(), radius_m=0.2):
        self.port = port
        self.odometry = RGBDOdometry(calibration)
        self.radius_m = max(float(radius_m), float(np.linalg.norm(np.asarray(calibration.T_body_camera)[:2, 3])))
        self.observation = {}
        self.sequence = 0

    def _capture(self, observation, prior):
        self.sequence += 1
        self.observation = observation
        self.policy_images = policy_projection(observation, self.odometry.calibration.hfov_deg)
        self.odometry.update(self.sequence, observation["color_sensor"], observation["depth_sensor"], prior)

    def reset(self):
        self.odometry.reset()
        self.sequence = 0
        self._capture(self.port.observe(), None)

    def advance(self, action, prior):
        self._capture(self.port.perform(action), prior)

    def agent_pose(self):
        matrix = self.odometry.T_episode_body
        xyz = list(map(float, matrix[:3, 3]))
        return xyz, math.atan2(matrix[1, 0], matrix[0, 0]), np.array(mem_to_hab(xyz))

    def sensor_poses(self):
        # 旧的像素投影入口收 Habitat 系相机位姿；此处仅变换坐标轴。
        hab_from_mem = np.array(((1., 0., 0.), (0., 0., 1.), (0., -1., 0.)))
        graphics_from_optical = np.diag([1., -1., -1.])
        result = {}
        for view in SURROUND_VIEW_SPECS:
            if view.depth_uuid not in self.observation:
                continue
            T = self.optical_pose(view)
            xyzw = quaternion_xyzw_from_matrix(hab_from_mem @ T[:3, :3] @ graphics_from_optical)
            result[view.depth_uuid] = (mem_to_hab(T[:3, 3]), tuple(xyzw[[3, 0, 1, 2]]))
        return result

    def optical_pose(self, view):
        return self.odometry.T_episode_body @ body_from_optical(self.odometry.calibration, view.yaw_offset_deg)


class SensorWorldDaemon(HabitatWorldDaemon):
    """复用记忆和工具服务，仅向其提供估计位姿、配置规格和白名单图像。"""

    def __init__(self, *, episode, **kwargs):
        self.episode = episode
        self._ingested_image = None
        self._receipt = None
        self._vision_targets = set()
        spec = SimpleNamespace(agent_config=SimpleNamespace(radius=episode.radius_m))
        super().__init__(sim=SimpleNamespace(agents=(spec,)), **kwargs)

    def ingest_sensor_frame(self, **kwargs):
        if not self.episode.odometry.tracking:
            xyz, yaw, _ = self.episode.agent_pose()
            return dict(robot_mem=xyz, yaw_deg=math.degrees(yaw), keyframe_id=None, zone_id=None,
                        region_label="unknown", zone_changed=False, observation_id=None,
                        ingested_views=(), tracking_status="lost")
        target = kwargs.get("active_target", "")
        if self._ingested_image is self.episode.observation:
            if kwargs.get("run_baseline_vision") and target and target not in self._vision_targets:
                self.run_contrastive_vision([target], active_target=target)
                self._vision_targets.add(target)
            return dict(self._receipt)
        self._receipt = super().ingest_sensor_frame(**kwargs)
        self._ingested_image = self.episode.observation
        self._vision_targets = {target} if kwargs.get("run_baseline_vision") else set()
        return dict(self._receipt)

    def reset_world(self, **kwargs):
        super().reset_world(**kwargs)
        self._ingested_image = None

    def read_observation(self):
        return self.episode.policy_images

    def sensor_poses(self):
        return self.episode.sensor_poses()

    def agent_pose(self):
        return self.episode.agent_pose()
