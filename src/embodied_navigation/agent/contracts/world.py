"""跨平台具身工具的传感、动作、记忆和运行周期接口。"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from embodied_navigation.perception.vision_tools import VisionDetection


if TYPE_CHECKING:
    from embodied_navigation.localization_mapping.semantic_mapping import GlobalRegionMemory, KeyframeSceneGraph
    from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import ObjectNode
    from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.types import AttemptRecord, ObjectEvidenceMeta
    from embodied_navigation.planning.exploration.habitat import DepthOccupancyGrid


@runtime_checkable
class SensorPerceptionPort(Protocol):
    def read_observation(self) -> Mapping[str, Any] | None: ...


@runtime_checkable
class LocomotionActuatorPort(Protocol):
    def submit_goto(self, goal_xyz: Sequence[float]) -> dict[str, Any]: ...


@runtime_checkable
class PlaybookActuatorPort(Protocol):
    """支持有界战术预案机动的执行器可选接口。"""

    def submit_maneuver(
        self,
        playbook_id: str,
        *,
        body_forward_mps: float = 0.0,
        body_lateral_mps: float = 0.0,
        yaw_rate_rps: float = 0.0,
        duration_s: float = 0.0,
        reverse: bool = False,
    ) -> dict[str, Any]:
        """向底层执行器提交一条有界速度与时长的战术机动预案。"""
        ...


@runtime_checkable
class SpatialMemoryPort(Protocol):
    @property
    def graph(self) -> KeyframeSceneGraph: ...

    @property
    def map_revision(self) -> int: ...

    def allocate_step_seq(self) -> int: ...

    def object_metadata(self, object_id: str) -> ObjectEvidenceMeta | None: ...

    def support_z_for_object(self, obj: ObjectNode) -> float: ...

    def is_object_refuted_for_query(
        self, obj: ObjectNode, meta: ObjectEvidenceMeta | None, query_label: str | None = None,
    ) -> bool: ...

    def match_blacklist(self, goal_xyz: Sequence[float]) -> list[AttemptRecord]: ...

    def record_attempt(
        self, action: str, goal_xyz: Sequence[float], outcome: str, *,
        reason: str = "", keyframe_id: str | None = None, blocks_location: bool | None = None,
    ) -> AttemptRecord: ...

    def update_object_belief(
        self, object_id: str, *, status: str, new_label: str | None = None, note: str = "",
    ) -> dict[str, Any]: ...

    def add_or_fuse_object_with_status(
        self, label: str, keyframe_id: str, local_xyz: Sequence[float], *,
        confidence: float, producer: str, range_source: str, evidence_frame: str | None,
        local_extent_xyz: Sequence[float], attributes: Sequence[str], evidence_stamp_s: float,
    ) -> tuple[ObjectNode, str]: ...

    def coarse_to_fine_search(
        self, query: str, *, robot_xyz: Sequence[float] | None,
        query_embedding: Sequence[float] | None, top_k_objects: int,
        top_k_keyframes: int, max_l3_images: int,
    ) -> dict[str, Any]: ...

    def memory_goal_candidates(
        self, robot_xyz: Sequence[float], *, target_label: str, standoff_m: float,
        max_candidates: int, approach_xy: Callable | None = None,
    ) -> list[dict[str, Any]]: ...

    def l0_global_topology(self) -> dict[str, Any]: ...

    def filter_candidates(
        self, candidates: Iterable[dict[str, Any]], *, default_z: float = 0.0
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]: ...


@runtime_checkable
class EpisodeHostPort(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class VisionBackend(Protocol):
    """对当前输入图像实施分割，生成图像或文本嵌入供检索及表面检测使用。"""

    def health(self) -> dict[str, Any]: ...

    def segment_text(
        self, rgb: np.ndarray | str | Path, prompts: Sequence[str], *,
        score_threshold: float = 0.25, max_detections: int = 12,
        include_masks: bool = True, include_crop_embeddings: bool = False,
    ) -> list[VisionDetection]: ...

    def embed_image(self, rgb: np.ndarray | str | Path) -> Sequence[float] | None: ...

    def embed_text(self, text: str) -> Sequence[float] | None: ...


@runtime_checkable
class VisionProvider(VisionBackend, Protocol):
    def measure_surface(
        self, depth_m: np.ndarray | None, detection: Any, **camera: Any,
    ) -> tuple[float | None, float | None]: ...


class CameraPerceptionPort(SensorPerceptionPort, Protocol):
    def read_observation(self) -> Mapping[str, Any]: ...

    def sensor_poses(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class LandmarkFrame:
    """深度与标定属于同一来源帧，锚点变换映射到指定关键帧。"""

    keyframe_id: str
    depth_m: np.ndarray
    range_source: str
    evidence_frame: str
    intrinsics: np.ndarray | None = None
    body_from_camera: np.ndarray | None = None
    anchor_from_body: np.ndarray | None = None


@dataclass(frozen=True)
class MissingLandmarkFrame:
    """记录平台无法交付对齐观测的原因。"""

    reason: str


@runtime_checkable
class LandmarkLedgerPort(Protocol):
    def record_landmark_to_causal_ledger(
        self, object_id: str, *, keyframe_id: str, label: str,
        local_xyz: Sequence[float], extent_xyz: Sequence[float], confidence: float,
    ) -> None: ...


@runtime_checkable
class MemoryWorldPort(CameraPerceptionPort, Protocol):
    """工具从同一个坐标系读取当前观测、空间记忆及证据文件。"""

    output_dir: Path
    frames_dir: Path
    @property
    def memory(self) -> SpatialMemoryPort: ...

    occ_grid: DepthOccupancyGrid
    region_memory: GlobalRegionMemory
    current_zone_id: str | None
    stop_radius_m: float
    ingest_views: str
    total_refutations: int
    current_kf_id: str | None
    current_raw_rgb_path: Path | None
    current_vis_rgb_path: Path | None
    current_detections: Sequence[Any]
    vision_client: VisionBackend | None
    vision_backend: str
    vision_has_embed: bool
    vision_has_seg: bool

    def capture_landmark_frame(self) -> LandmarkFrame | MissingLandmarkFrame: ...

    def agent_pose(self) -> tuple[Sequence[float], float, Any]: ...

    def current_candidates(self, target_label: str) -> list[dict[str, Any]]: ...

    def run_contrastive_vision(
        self, prompts: Sequence[str], *, active_target: str, mode: str,
    ) -> tuple[list[Any], Path | None]: ...

    def deferred_scan_keyframes(
        self, query: str, top_keyframes: Sequence[dict[str, Any]], *,
        max_kfs: int, **prefix: int,
    ) -> tuple[list[dict[str, Any]], list[str]]: ...

    def is_within_observed_map(self, goal_mem: Sequence[float], *, max_margin_m: float) -> bool: ...

    def ingest_sensor_frame(
        self, *, force_keyframe: bool, run_baseline_vision: bool, active_target: str,
    ) -> dict[str, Any]: ...

    def render_floorplan_if_needed(self, target_label: str, *, force: bool) -> Path | None: ...


@dataclass(frozen=True)
class WaypointActuator:
    """将同步步进函数接到与异步邮箱相同的航点提交接口。"""

    step_goal: Callable[[Sequence[float]], dict[str, Any]]

    def submit_goto(self, goal_xyz: Sequence[float]) -> dict[str, Any]:
        return self.step_goal(goal_xyz)
