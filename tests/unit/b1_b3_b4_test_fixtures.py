"""B1 + B3 + B4 整合单测共用夹具与桩对象（非 test_ 命名，供拆分单测共用）。"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import fcntl
import gzip
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner import HabitatAgentRunner
from embodied_navigation.agent.prompts import build_vlm_region_summarizer
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    EmbodiedAgentRuntime,
    PrefixStableContextManager,
    StrictIngestParityError,
    ToolCall,
    ToolSpec,
    TurnUsage,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    backproject_bearing_depth_to_body_xyz,
    backproject_pixel_3d,
    build_agent_tools,
    measure_detection_foreground_depth_m,
    replay_run_directory,
    resolve_ingest_and_surround_modes,
)
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    _VLM_KEYFRAME_WHITELIST,
    _VLM_OBJECT_WHITELIST,
    handle_observe_landmark,
    handle_query_world,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.semantic_mapping import (
    EDGE_APPEARANCE_CROSS_VIEW,
    CausalMemoryLedger,
    DeferredScanDiscovery,
    HierarchicalMemoryStore,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    RegionArchiveEntry,
    TreeGraphRetriever,
    backproject_depth_16bit_to_points,
    extract_rgbd_surface_voxels,
)
from embodied_navigation.planning.exploration.habitat_memory_runner.occupancy_grid import (
    DepthOccupancyGrid,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    DoorwayEdge,
    StairEdge,
    KeyframeSceneGraph,
)
from embodied_navigation.perception.vision_tools import GroundedDetection, VisionDetection, ground_mask_with_depth


def _hab_yaw_quat(yaw_hab_rad: float) -> tuple[float, float, float, float]:
    """构造绕 Habitat +Y 轴旋转的 (w, x, y, z) 四元数。"""
    half = 0.5 * float(yaw_hab_rad)
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _se3_zup(xyz: tuple[float, float, float], yaw_rad: float = 0.0) -> np.ndarray:
    """构造 Z-up 刚体 SE(3) 变换矩阵。"""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    mat = np.eye(4, dtype=np.float64)
    mat[0, 0], mat[0, 1] = c, -s
    mat[1, 0], mat[1, 1] = s, c
    mat[:3, 3] = list(xyz)
    return mat


class _DummyCamState:
    def __init__(self, position: tuple[float, float, float], rotation_wxyz: tuple[float, float, float, float]) -> None:
        self.position = np.asarray(position, dtype=np.float32)
        self.rotation = _QuatObj(*rotation_wxyz)


class _QuatObj:
    def __init__(self, w: float, x: float, y: float, z: float) -> None:
        self.w, self.x, self.y, self.z = float(w), float(x), float(y), float(z)


class _AgentStateObj:
    def __init__(
        self,
        pos: tuple[float, float, float],
        rot_wxyz: tuple[float, float, float, float],
        sensor_states: dict[str, _DummyCamState] | None = None,
    ) -> None:
        self.position = np.asarray(pos, dtype=np.float32)
        self.rotation = _QuatObj(*rot_wxyz)
        if sensor_states is not None:
            self.sensor_states = sensor_states


class _SurroundDummyAgent:
    def __init__(self, *, use_sensor_states: bool = True) -> None:
        self.pos_hab: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.yaw_hab_rad: float = 0.0
        self.use_sensor_states = use_sensor_states

    def get_state(self) -> _AgentStateObj:
        q_agent = _hab_yaw_quat(self.yaw_hab_rad)
        sensor_states: dict[str, _DummyCamState] | None = None
        if self.use_sensor_states:
            cam_pos = (self.pos_hab[0], self.pos_hab[1] + 0.88, self.pos_hab[2])
            sensor_states = {
                "depth_sensor": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + 0.0)),
                "depth_right": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad - math.pi / 2.0)),
                "depth_back": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + math.pi)),
                "depth_left": _DummyCamState(cam_pos, _hab_yaw_quat(self.yaw_hab_rad + math.pi / 2.0)),
            }
        return _AgentStateObj(self.pos_hab, q_agent, sensor_states=sensor_states)


class _SurroundDummySim:
    """提供四向 64x64 RGB-D 传感器观测的纯 CPU 仿真桩。"""

    def __init__(self, *, use_sensor_states: bool = True) -> None:
        self.agents = [_SurroundDummyAgent(use_sensor_states=use_sensor_states)]
        self.obs: dict[str, np.ndarray] = {}
        for c_key, d_key, fill_rgb, center_depth in (
            ("color_sensor", "depth_sensor", (20, 40, 200), 2.0),
            ("color_right", "depth_right", (200, 30, 30), 1.5),
            ("color_back", "depth_back", (30, 200, 30), 2.5),
            ("color_left", "depth_left", (220, 220, 30), 3.0),
        ):
            rgb = np.zeros((64, 64, 3), dtype=np.uint8)
            rgb[:, :] = fill_rgb
            depth = np.full((64, 64), 4.5, dtype=np.float32)
            # 在画面正中心构造一块目标深度块（u=28..36, v=28..36）
            depth[26:38, 26:38] = float(center_depth)
            self.obs[c_key] = rgb
            self.obs[d_key] = depth

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.obs.items()}


class _TrackingVisionClient:
    """按画面主色调区分不同视角语义与外观特征向量，并统计 embed_image 调用次数。"""

    def __init__(self, *, detect_on_blue: bool = True, detect_on_red: bool = True, detect_on_green: bool = True, detect_on_yellow: bool = True) -> None:
        self.embed_image_calls = 0
        self.segment_calls = 0
        self.detect_flags = {
            "blue": detect_on_blue,
            "red": detect_on_red,
            "green": detect_on_green,
            "yellow": detect_on_yellow,
        }

    def health(self) -> dict[str, object]:
        return {"ok": True, "backend": "sam3", "embed_model": "siglip-b4-test"}

    @staticmethod
    def _load_arr(image: object) -> np.ndarray:
        if isinstance(image, np.ndarray):
            return image
        from PIL import Image

        with Image.open(image) as im:  # type: ignore[arg-type]
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def _classify_color(self, arr: np.ndarray) -> str:
        mean_rgb = arr.reshape(-1, 3).mean(axis=0)
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])
        if b > 150 and r < 80:
            return "blue"
        if r > 150 and g < 80:
            return "red"
        if g > 150 and r < 80:
            return "green"
        return "yellow"

    def embed_text(self, text: str) -> tuple[float, ...]:
        t = text.lower()
        if "chair" in t:
            return (0.0, 1.0, 0.0, 0.0)
        if "couch" in t:
            return (0.0, 0.0, 1.0, 0.0)
        if "bed" in t:
            return (0.0, 0.0, 0.0, 1.0)
        return (1.0, 0.0, 0.0, 0.0)

    def embed_image(self, image: object) -> tuple[float, ...]:
        self.embed_image_calls += 1
        arr = self._load_arr(image)
        color = self._classify_color(arr)
        mapping = {
            "blue": (1.0, 0.0, 0.0, 0.0),
            "red": (0.0, 1.0, 0.0, 0.0),   # right 视角的“chair”外观
            "green": (0.0, 0.0, 1.0, 0.0), # back 视角的“couch”外观
            "yellow": (0.0, 0.0, 0.0, 1.0),# left 视角的“bed”外观
        }
        return mapping[color]

    def segment_text(self, image: object, prompts: list[str], **kwargs: object) -> list[VisionDetection]:
        self.segment_calls += 1
        arr = self._load_arr(image)
        color = self._classify_color(arr)
        if not self.detect_flags.get(color, False):
            return []
        label_by_color = {
            "blue": "table",
            "red": "chair",
            "green": "couch",
            "yellow": "bed",
        }
        lbl = label_by_color[color]
        if prompts and lbl not in [p.lower() for p in prompts]:
            return []
        h, w = int(arr.shape[0]), int(arr.shape[1])
        mask = np.zeros((h, w), dtype=bool)
        r0, r1 = min(h, 26), min(h, 38)
        c0, c1 = min(w, 26), min(w, 38)
        if r1 > r0 and c1 > c0:
            mask[r0:r1, c0:c1] = True
        return [
            VisionDetection(
                label=lbl,
                score=0.92,
                box_xyxy=(26.0, 26.0, 38.0, 38.0),
                mask=mask,
                embedding=self.embed_image(arr) if kwargs.get("include_crop_embeddings") else None,
                backend="sam3",
            )
        ]



__all__ = [
    "AssistantTurn", "CausalMemoryLedger", "DeferredScanDiscovery", "DepthOccupancyGrid",
    "DoorwayEdge", "EDGE_APPEARANCE_CROSS_VIEW", "EmbodiedAgentRuntime", "GroundedDetection",
    "HabitatAgentRunner", "HabitatWorldDaemon", "HierarchicalMemoryStore", "HybridSceneStore",
    "ImmutableObservation", "InstanceObservationLink", "KeyframeSceneGraph", "LlmClientConfig",
    "ObjectNavFinishVerifier", "ObservationFrameStore", "Path", "PrefixStableContextManager",
    "RegionArchiveEntry", "StairEdge", "StrictIngestParityError", "ToolCall", "ToolSpec",
    "TreeGraphRetriever", "TurnUsage", "VisionDetection", "_AgentStateObj", "_DummyCamState",
    "_QuatObj", "_SurroundDummyAgent", "_SurroundDummySim",
    "_ToolContext", "_TrackingVisionClient", "_VLM_KEYFRAME_WHITELIST", "_VLM_OBJECT_WHITELIST",
    "_hab_yaw_quat", "_se3_zup", "backproject_bearing_depth_to_body_xyz",
    "backproject_depth_16bit_to_points", "backproject_pixel_3d", "build_agent_tools",
    "build_vlm_region_summarizer", "copy", "extract_rgbd_surface_voxels", "fcntl",
    "ground_mask_with_depth", "gzip", "handle_observe_landmark", "handle_query_world",
    "importlib", "json", "math", "measure_detection_foreground_depth_m", "np",
    "nullcontext", "official", "os", "patch", "replay_run_directory",
    "resolve_ingest_and_surround_modes", "tempfile", "unittest",
]
