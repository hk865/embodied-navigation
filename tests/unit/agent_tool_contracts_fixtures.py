"""具身工具契约测试共用的仿真替身、守护进程替身与工具构造基类。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from embodied_navigation.agent.contracts import LandmarkFrame
from embodied_navigation.agent.tools import build_agent_tools
from embodied_navigation.localization_mapping.semantic_mapping import (
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    TextureKeyframeSelector,
)
from embodied_navigation.perception.vision_tools import GroundedDetection
from embodied_navigation.planning.exploration.habitat import DepthOccupancyGrid


class FakeSensorSim:
    """最小确定性仿真替身：提供可定制深度/RGB 与位姿状态。"""

    def __init__(self, *, depth_val: float = 2.0, img_size: int = 64) -> None:
        self.pos_hab = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        # 单位四元数对应 Habitat -Z 朝向，在记忆坐标系中为 +Y（yaw = +90°）；
        # 此处使用绕 +Y 旋转 -90° 的四元数，使机器人沿记忆 +X 方向（yaw = 0°）正视目标。
        c45 = math.cos(-math.pi / 4.0)
        s45 = math.sin(-math.pi / 4.0)
        self.rot_wxyz = (c45, 0.0, s45, 0.0)
        self.depth_arr = np.full((img_size, img_size), float(depth_val), dtype=np.float32)
        self.color_arr = np.full((img_size, img_size, 3), 120, dtype=np.uint8)
        self._agent = SimpleNamespace(get_state=self._get_state)
        self.agents = [self._agent]

    def _get_state(self) -> SimpleNamespace:
        w, x, y, z = self.rot_wxyz
        return SimpleNamespace(
            position=self.pos_hab.copy(),
            rotation=SimpleNamespace(w=w, x=x, y=y, z=z),
        )

    def get_sensor_observations(self) -> dict[str, np.ndarray]:
        return {
            "color_sensor": self.color_arr.copy(),
            "depth_sensor": self.depth_arr.copy(),
            "color_right": self.color_arr.copy(),
            "depth_right": self.depth_arr.copy(),
            "color_back": self.color_arr.copy(),
            "depth_back": self.depth_arr.copy(),
            "color_left": self.color_arr.copy(),
            "depth_left": self.depth_arr.copy(),
        }


class InMemoryWorld:
    """轻量工具契约测试 daemon，具备真实 HierarchicalMemoryStore 与 RegionMemory。"""

    def capture_landmark_frame(self):
        return LandmarkFrame(
            self.current_kf_id, self.read_observation()["depth_sensor"],
            "fake_depth_raycast", "fake_world",
        )

    def read_observation(self):
        return self.sim.get_sensor_observations()

    def sensor_poses(self):
        from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
        return capture_sensor_poses(self.sim)

    def __init__(self, output_dir: Path | None = None, *, depth_val: float = 2.0) -> None:
        self.output_dir = Path(output_dir) if output_dir is not None else Path(".")
        self.frames_dir = self.output_dir / "frames"
        if output_dir is not None:
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.sim = FakeSensorSim(depth_val=depth_val)
        self.stop_radius_m = 1.8
        self.memory_backend = "legacy"
        self.approach_profile = "standard"
        self.ingest_views = "front"
        self.vision_client = None
        self.vision_ok = False
        self.vision_backend = "sam3"
        self.vision_has_seg = True
        self.vision_has_embed = False
        self.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=1.8)
        self.memory.graph.add_keyframe("kf_0001", np.eye(4, dtype=np.float64), rgb_path=str(self.frames_dir / "kf1.png"))
        self.occ_grid = DepthOccupancyGrid(resolution_m=0.10, body_width_m=0.40)
        # 在机器人周边填入开阔自由格，使 is_within_observed_map 覆盖测试航点
        cells = self.occ_grid._grid_for(0.0)
        for ix in range(-60, 80):
            for iy in range(-60, 60):
                cells[(ix, iy)] = 0
        self.texture_selector = TextureKeyframeSelector()
        self.region_memory = GlobalRegionMemory(self.memory, self.texture_selector)
        self.current_kf_id: str | None = "kf_0001"
        self.current_raw_rgb_path: Path | None = None
        self.current_vis_rgb_path: Path | None = None
        self.current_zone_id: str | None = "Z1"
        self.current_detections: list[GroundedDetection] = []
        self.total_refutations = 0
        self.pose_xyz = [0.0, 0.0, 0.0]
        self.yaw_rad = 0.0
        self._emitted_rank_bindings: dict[str, dict[str, object]] = {}
        self._emitted_object_coords: dict[str, list[float]] = {}

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        return list(self.pose_xyz), float(self.yaw_rad), np.zeros(3, dtype=np.float64)

    def is_within_observed_map(self, goal_mem, *, max_margin_m: float = 1.2) -> bool:
        del max_margin_m
        return abs(float(goal_mem[0])) <= 12.0 and abs(float(goal_mem[1])) <= 12.0

    def current_candidates(self, target_label: str) -> list[dict[str, object]]:
        m_cands = self.memory.memory_goal_candidates(
            self.pose_xyz,
            target_label=target_label,
            standoff_m=0.5,
            max_candidates=3,
        )
        return [
            {
                "id": c["id"],
                "kind": c["kind"],
                "xy": c["xy"],
                "z": c["z"],
                "dist_m": c["dist_m"],
                "label": c["label"],
                "object_id": c["object_id"],
                "obs": c.get("observation_count", 1),
            }
            for c in m_cands
        ]

    def ingest_sensor_frame(
        self,
        *,
        force_keyframe: bool = False,
        run_baseline_vision: bool = False,
        active_target: str = "",
    ) -> dict[str, object]:
        del force_keyframe, run_baseline_vision, active_target
        return {
            "robot_mem": [round(v, 3) for v in self.pose_xyz],
            "yaw_deg": round(math.degrees(self.yaw_rad), 1),
            "zone_id": self.current_zone_id or "Z1",
            "region_label": "living_room",
            "zone_changed": False,
            "keyframe_id": self.current_kf_id,
        }

    def deferred_scan_keyframes(self, query: str, top_keyframes, *, max_kfs: int = 2):
        del query, top_keyframes, max_kfs
        return [], []

    def render_floorplan_if_needed(self, target_label: str, *, force: bool = False):
        del target_label, force
        return None


class AgentToolContractsBase(unittest.TestCase):
    """提供工具集合构造辅助的测试基类。"""

    def _build_tools(
        self,
        daemon: InMemoryWorld,
        *,
        target: str = "refrigerator",
        step_goal_fn=None,
        step_primitives_fn=None,
        turn_step_deg: float = 30.0,
    ) -> dict[str, object]:
        """构建完整工具处理器字典与工具规范字典。"""
        tools = build_agent_tools(
            daemon=daemon,
            active_target_getter=lambda: target,
            step_goal_fn=step_goal_fn
            or (lambda g: {"status": "completed", "reason": "waypoint_reached", "traveled_m": 0.5, "primitives": 2}),
            step_primitives_fn=step_primitives_fn
            or (lambda a, c: {"status": "completed", "action": a, "primitives": int(c), "traveled_m": 0.0 if "turn" in a else 0.25 * c}),
            turn_step_deg=turn_step_deg,
        )
        return {
            "specs": {sp.name: sp for sp, _ in tools},
            "handlers": {sp.name: fn for sp, fn in tools},
        }
