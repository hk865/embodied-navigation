"""自更新 Habitat-Sim WorldDaemon，负责将传感器数据桥接至分层空间记忆与因果账本。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from importlib import import_module
import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.contracts.world import LandmarkFrame, MissingLandmarkFrame, VisionBackend
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools import (
    format_agent_candidates as _format_agent_candidates,
)
from embodied_navigation.agent.tools.embodied_tools.layout import bind_layout_planner
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    abort_candidate_rank_snapshot as _abort_candidate_rank_snapshot,
    commit_candidate_rank_snapshot as _commit_candidate_rank_snapshot,
    freeze_candidate_rank_snapshot as _freeze_candidate_rank_snapshot,
    record_emitted_rank_bindings as _record_emitted_rank_bindings,
)
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    StrictIngestParityError,
    SurroundViewSpec,
    current_layout, layout_attachments, render_layout_map,
    measure_box_foreground_body_xyz,
    normalize_approach_profile,
    normalize_ingest_views,
    normalize_memory_backend,
)
from embodied_navigation.common.geometry import quaternion_matrix, wrap_angle
from embodied_navigation.localization_mapping.semantic_mapping import (
    ROOM_PROTOTYPE_PROMPTS,
    CausalMemoryLedger,
    DeferredScanDiscovery,
    GlobalRegionMemory,
    HierarchicalMemoryStore,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    KeyframeSceneGraph,
    ReasoningPrior,
    RegionArchiveEntry,
    TextureKeyframeSelector,
    TreeGraphRetriever,
    extract_rgbd_surface_voxels,
    load_depth_16bit_png,
    save_depth_16bit_png,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import SnapshotKey
from embodied_navigation.localization_mapping.semantic_mapping.layout.rgbd_evidence import make_rgbd_capture
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import LayoutHistory
from embodied_navigation.localization_mapping.semantic_mapping.core import validate_rigid_pose
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_match_score,
    label_strict_match,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    original_standoff_projection,
    project_object_xy,
    viewpoint_standoff_m,
)
from embodied_navigation.perception.vision_tools import (
    GroundedDetection,
    VisionToolClient,
    build_vision_prompts,
    ground_detections_with_depth,
    render_visual_enhancement_overlay,
)
from embodied_navigation.planning.exploration.habitat import (
    DepthOccupancyGrid,
    hab_quat_to_mem_yaw,
    hab_to_mem,
    pose_matrix_zup,
)


# 兼容再导出：保持拆分前 habitat_daemon 模块的完整导入面
from .habitat_daemon_ingest import (
    ObservationIngestService,
    MotionFrameIndex,
)
from .habitat_daemon_causal import MemoryViewCoordinator, UNSET

_pose_matrix_zup = pose_matrix_zup


@dataclass
class WorldEventClock:
    """在同一回合内给观测和增量事件排序，并分配跨来源的证据链接序号。"""

    ledger_ns: int = 0
    delta_ns: int = 0
    link_sequence: int = 0


@dataclass
class _RoomPrototypeEmbeddings:
    lock: threading.Lock = field(default_factory=threading.Lock)
    vectors: dict[str, tuple[float, ...]] = field(default_factory=dict)


_room_cache_lock = threading.Lock()
_room_cache: dict[tuple[str, str, tuple[tuple[str, str], ...]], _RoomPrototypeEmbeddings] = {}


class HabitatLayoutExecutor:
    """将完整路线绑定到非特权离散步进器，每个原语前复核当前几何。"""

    def __init__(self, world, stepper):
        self.world = world
        self.stepper = stepper

    def execute_route(self, route):
        next_action = import_module("embodied_navigation.planning.local_trajectory").next_action
        key = SnapshotKey.from_key(route.snapshot_key)
        stepper = self.stepper
        episode = stepper.episode
        observed_path = [tuple(map(float, episode.odometry.T_episode_body[:3, 3]))]
        receipt = dict(route_id=route.route_id, primitives=0, traveled_m=0., status="failed")
        bounds = route.valid_interval_ns
        points = route.waypoints_xyz
        if (route.status not in ("reachable", "approach_only") or not points
                or tuple(points[0]) != tuple(route.start_pose) or tuple(points[-1]) != tuple(route.goal_pose)):
            return dict(receipt, reason="invalid_route")
        def check_quote():
            view = current_layout(self.world)
            if view is None or view.snapshot_key != key:
                return "stale", "route_snapshot_changed"
            if not episode.odometry.tracking:
                return "unknown", "localization_lost"
            clock = view.source_snapshot.clock_id
            capture = getattr(episode, "observation", None)
            if clock == "monotonic":
                now = time.monotonic_ns()
            elif clock == getattr(capture, "clock_id", None):
                now = getattr(capture, "observed_ns", None)
            elif bounds[1] is None:
                now = key.as_of_ns
            else:
                now = None
            if now is None:
                return "unknown", "route_clock_unavailable"
            if now < bounds[0] or (bounds[1] is not None and now > bounds[1]):
                return "stale", "route_interval_expired"
            return None

        def finish(status, reason):
            xyz = episode.odometry.T_episode_body[:3, 3]
            result = dict(receipt, status=status, reason=reason, robot_xyz=list(map(float, xyz)))
            if reason == "route_snapshot_changed":
                result["observed_path_xyz"] = observed_path
            return result

        invalid = check_quote()
        if invalid:
            return finish(*invalid)
        view = current_layout(self.world)
        pose = episode.odometry.T_episode_body
        if math.dist(pose[:3, 3], route.start_pose) > view.source_snapshot.voxel_m / 2:
            return finish("stale", "route_pose_changed")
        budget = stepper.budget
        allowance = max(0, int(budget["max_prim_budget"]) - int(budget["primitives_used"]))
        profile = stepper.follower.profile
        # 半步精度可区分门的近远侧站位，并允许相邻路线格共享一个可达位置。
        profile = replace(profile, goal_radius_m=min(profile.goal_radius_m, profile.forward_m / 2))
        for goal in points[1:]:
            while True:
                invalid = check_quote()
                if invalid:
                    return finish(*invalid)
                pose = episode.odometry.T_episode_body.copy()
                choice = next_action(pose, goal, profile, stepper.sweep)
                if choice.action == "wait":
                    if choice.reason != "waypoint_reached":
                        return finish("unknown" if choice.reason == "unknown" else "blocked", choice.reason)
                    break
                if receipt["primitives"] >= allowance:
                    return finish("partial" if receipt["primitives"] else "failed", "primitive_budget_exhausted")

                def revalidate(start, end, action):
                    nonlocal invalid
                    verdict = stepper.revalidate(start, end, action)
                    invalid = check_quote()
                    return invalid[1] if invalid else verdict

                self.world.begin_action()
                outcome = stepper.follower.follow(
                    episode, stepper.sweep, 1, primitive=choice.action, revalidate=revalidate,
                )
                steps = int(outcome["primitives"])
                traveled = float(outcome["traveled_m"])
                budget["primitives_used"] += steps
                budget["estimated_traveled_m"] = budget.get("estimated_traveled_m", 0.) + traveled
                receipt["primitives"] += steps
                receipt["traveled_m"] += traveled
                if steps and episode.odometry.tracking:
                    observed_path.append(tuple(map(float, episode.odometry.T_episode_body[:3, 3])))
                if invalid:
                    return finish(*invalid)
                if outcome["status"] != "completed" or steps != 1:
                    return finish("partial" if receipt["primitives"] else outcome["status"], outcome["reason"])
                if np.allclose(episode.odometry.T_episode_body, pose, rtol=0, atol=1e-8):
                    return finish("failed", "no_odometry_progress")
        return finish("reached", "waypoint_reached")


class HabitatWorldDaemon:
    """自更新 Habitat 感知、占据栅格、表面可见性关键帧及全局区域档案管理器。"""

    def __init__(
        self,
        *,
        sim: Any,
        output_dir: Path,
        stop_radius_m: float = 1.8,
        vision_client: VisionBackend | None = None,
        project_waypoint: Callable = project_object_xy,
        vision_enhance_overlay: bool = True,
        vision_score_threshold: float = 0.25,
        vision_fuse_threshold: float = 0.35,
        vision_max_prompts: int = 5,
        memory_backend: str = "legacy",
        ingest_views: str = "front",
        approach_profile: str = "standard",
        strict_ingest_parity: bool = False,
        map_source=None,
        layout_port=None,
        layout_planner=None,
        layout_executor=None,
        layout_footprint=None,
        capture_consumer=None,
        region_summarizer_fn: Callable[
            [RegionArchiveEntry, Sequence[str]], tuple[str | None, str | None] | None
        ]
        | None = None,
    ) -> None:
        self.observations = ObservationIngestService(self, project_waypoint)
        self.memory_views = MemoryViewCoordinator(self)
        self.sim = sim
        self._owns_layout_source = map_source is None and layout_port is None
        self._configured_layout_planner = layout_planner
        self._capture_clock = None
        self.rgbd_capture = None
        episode = getattr(self, "episode", None)
        raw = getattr(episode, "observation", None)
        if self._owns_layout_source and (episode is None or raw):
            self._capture_clock = getattr(raw, "clock_id", None) or "monotonic"
            self.rgbd_capture = make_rgbd_capture(self.observations.capture_session, self._capture_clock)
        if self.rgbd_capture is not None:
            map_source = self.rgbd_capture
        self.layout_port = layout_port if layout_port is not None else LayoutHistory(map_source)
        self.layout_planner = bind_layout_planner(map_source, layout_footprint, layout_planner)
        self.layout_executor = layout_executor
        self.layout_footprint = layout_footprint
        self.capture_consumer = capture_consumer
        self._last_floorplan_key = None
        self.output_dir = Path(output_dir)
        self.frames_dir = self.output_dir / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.stop_radius_m = float(stop_radius_m)
        self.memory_backend = normalize_memory_backend(memory_backend)
        self.ingest_views = normalize_ingest_views(ingest_views)
        self.approach_profile = normalize_approach_profile(approach_profile)
        self.strict_ingest_parity = bool(strict_ingest_parity)

        self.vision_client = vision_client
        self.vision_health: dict[str, Any] = (
            vision_client.health()
            if vision_client is not None
            else {"ok": False, "backend": "none", "embed_model": ""}
        )
        self.vision_ok = bool(self.vision_health.get("ok"))
        self.vision_backend = str(self.vision_health.get("backend", "none"))
        self.vision_has_seg = self.vision_ok and self.vision_backend != "none"
        self.vision_has_embed = self.vision_ok and bool(
            str(self.vision_health.get("embed_model", "")).strip()
        )
        self.vision_enhance_overlay = bool(vision_enhance_overlay)
        self.vision_score_threshold = float(vision_score_threshold)
        self.vision_fuse_threshold = float(vision_fuse_threshold)
        self.vision_max_prompts = max(1, int(vision_max_prompts))
        self.region_summarizer_fn = region_summarizer_fn

        self.memory = HierarchicalMemoryStore(
            KeyframeSceneGraph(), default_stop_radius_m=self.stop_radius_m
        )
        def read_rig(raw_sim: Any):
            agent_cfg = getattr(raw_sim.agents[0], "agent_config", None)
            radius = getattr(agent_cfg, "radius", None)
            width = 2.0 * float(radius) if radius is not None else 0.40
            specs = getattr(agent_cfg, "sensor_specifications", ())
            try:
                specs = iter(specs)
            except TypeError:
                specs = ()
            hfov = {sp.uuid: float(sp.hfov) for sp in specs if "depth" in sp.uuid and hasattr(sp, "hfov")}
            return width, hfov

        self.body_width_m, self.depth_hfov = sim.run_atomic(read_rig) if hasattr(sim, "run_atomic") else read_rig(sim)
        self.occ_grid = DepthOccupancyGrid(body_width_m=self.body_width_m)
        self.causal_ledger = CausalMemoryLedger()
        self.pose_revision: int = 0
        self.tree_retriever: TreeGraphRetriever | None = (
            TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
        )
        self.events = WorldEventClock()
        self.observed_ingest_view_names: set[str] = set()
        self.missing_ingest_view_names: set[str] = set()
        self.incomplete_surround_frames: int = 0
        self.depth_scale_m_per_unit: float = 0.001
        self.feature_model_ver: str = (
            str(self.vision_health.get("embed_model", "")).strip()
            or str(self.vision_backend or "none")
        )
        self.vision_request = 0
        self.action_epoch: int = 0
        self.active_target = ""
        self.latest_disambiguated_target = ""
        self.texture_selector = TextureKeyframeSelector()
        self.region_memory = GlobalRegionMemory(self.memory, self.texture_selector)
        self._init_room_prototypes()
        self.motion_index: list[MotionFrameIndex] = []

        self.current_kf_id: str | None = None
        self.current_raw_rgb_path: Path | None = None
        self.current_depth_path: Path | None = None
        self.current_vis_rgb_path: Path | None = None
        self.current_floorplan_path: Path | None = None
        self.current_zone_id: str | None = None
        self.current_detections: list[GroundedDetection] = []
        self.keyframe_depth_paths: dict[str, Path] = {}
        self.latest_disambiguated_ok: bool = False
        self.latest_disambiguated_kf: str | None = None

        self._subtask_belief_revision_log: list[dict[str, Any]] = []
        self._last_floorplan_xyz: np.ndarray | None = None
        self._last_floorplan_zone: str | None = None

        self.total_vision_dets = 0
        self.total_vision_fused = 0
        self.total_deferred_hits = 0
        self.total_refutations = 0
        self.total_vlm_region_summaries = 0
        self.total_tree_queries = 0
        self.total_tree_fallbacks = 0
        self.total_tree_candidate_queries = 0
        # 记录已返回给模型的动态槽位 M* 到持久 object_id 与世界坐标映射，按子任务隔离并支持批级冻结/提交
        self._emitted_rank_bindings: dict[str, dict[str, Any]] = {}
        self._emitted_object_coords: dict[str, list[float]] = {}
        self._frozen_rank_bindings: dict[str, dict[str, Any]] | None = None
        self._frozen_object_coords: dict[str, list[float]] | None = None
        self._pending_rank_bindings: dict[str, dict[str, Any]] | None = None
        self._pending_object_coords: dict[str, list[float]] | None = None
        self._rank_binding_subtask_key: str | None = None
        self._map_seq = 0
        self._prior_seq = 0

    def sync_object_belief_to_causal_ledger(
        self,
        object_id: str,
        *,
        status: str,
        new_label: str | None = None,
        note: str = "",
        event_id: str | None = None,
        source_revision: int | None = None,
        event_ns: int | None = None,
    ) -> bool:
        return self.memory_views.sync_object_belief_to_causal_ledger(
            object_id,
            status=status,
            new_label=new_label,
            note=note,
            event_id=event_id,
            source_revision=source_revision,
            event_ns=event_ns,
        )

    def _causal_prefix_bounds(
        self,
        *,
        as_of_ns: Any = UNSET,
        pose_revision: Any = UNSET,
    ) -> tuple[int, int]:
        return self.memory_views._causal_prefix_bounds(as_of_ns=as_of_ns, pose_revision=pose_revision)

    def _current_topology_sig(self) -> tuple[Any, ...]:
        return self.memory_views._current_topology_sig()

    @property
    def hybrid_store(self) -> HybridSceneStore | None:
        return self.memory_views.hybrid_store

    def sync_tree_graph_retriever(
        self,
        *,
        as_of_ns: Any = UNSET,
        pose_revision: Any = UNSET,
        rebuild_hybrid: bool = False,
    ) -> dict[str, int]:
        return self.memory_views.sync_tree_graph_retriever(
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            rebuild_hybrid=rebuild_hybrid,
        )

    def reproject_pose_revision(
        self,
        submap_poses: Mapping[str, np.ndarray],
        *,
        pose_revision: int,
        published_ns: int | None = None,
        non_rigid_local_updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.memory_views.reproject_pose_revision(
            submap_poses,
            pose_revision=pose_revision,
            published_ns=published_ns,
            non_rigid_local_updates=non_rigid_local_updates,
        )

    def query_world_memory(
        self,
        query: str,
        *,
        robot_xyz: Sequence[float] | None = None,
        query_embedding: Sequence[float] | None = None,
        region_hints: Sequence[str] = (),
        floor_hints: Sequence[str] = (),
        target_description: str | None = None,
        top_k_objects: int = 5,
        top_k_keyframes: int = 3,
        max_l3_images: int = 2,
        as_of_ns: Any = UNSET,
        pose_revision: Any = UNSET,
        object_id: str | None = None,
        relation_subject_ids: Sequence[str] = (),
    ) -> dict[str, Any]:
        return self.memory_views.query_world_memory(
            query,
            robot_xyz=robot_xyz,
            query_embedding=query_embedding,
            region_hints=region_hints,
            floor_hints=floor_hints,
            relation_subject_ids=relation_subject_ids,
            target_description=target_description,
            top_k_objects=top_k_objects,
            top_k_keyframes=top_k_keyframes,
            max_l3_images=max_l3_images,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            object_id=object_id,
        )

    def deferred_scan_keyframes(
        self,
        query: str,
        top_keyframes: Sequence[dict[str, Any]],
        *,
        max_kfs: int = 2,
        as_of_ns: Any = UNSET,
        pose_revision: Any = UNSET,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        return self.memory_views.deferred_scan_keyframes(
            query,
            top_keyframes,
            max_kfs=max_kfs,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
        )

    def causal_prefix_query(
        self,
        *,
        as_of_ns: Any = UNSET,
        pose_revision: Any = UNSET,
        label: str | None = None,
    ) -> dict[str, Any]:
        return self.memory_views.causal_prefix_query(as_of_ns=as_of_ns, pose_revision=pose_revision, label=label)

    def _resolve_view_pose_mem(
        self,
        view_spec: SurroundViewSpec,
        robot_mem: Sequence[float],
        yaw_rad: float,
        sensor_poses: Mapping[str, Any] | None,
    ) -> tuple[
        tuple[float, float, float],
        float,
        float,
        np.ndarray,
        np.ndarray,
        bool,
    ]:
        return self.observations._resolve_view_pose_mem(view_spec, robot_mem, yaw_rad, sensor_poses)

    def record_landmark_to_causal_ledger(
        self,
        object_id: str,
        *,
        keyframe_id: str,
        label: str,
        local_xyz: Sequence[float],
        extent_xyz: Sequence[float],
        confidence: float = 0.8,
    ) -> None:
        return self.observations.record_landmark_to_causal_ledger(
            object_id,
            keyframe_id=keyframe_id,
            label=label,
            local_xyz=local_xyz,
            extent_xyz=extent_xyz,
            confidence=confidence,
        )

    _build_camera_K = staticmethod(ObservationIngestService._build_camera_K)

    def ingest_sensor_frame(
        self,
        *,
        force_keyframe: bool = False,
        run_baseline_vision: bool = False,
        active_target: str = "",
        capture_id: str | None = None,
    ) -> dict[str, Any]:
        return self.observations.ingest_sensor_frame(
            capture_id=capture_id,
            force_keyframe=force_keyframe,
            run_baseline_vision=run_baseline_vision,
            active_target=active_target,
        )

    def _precise_approach_xy(self):
        return self.observations._precise_approach_xy()

    def _tree_graph_goal_candidates(
        self, target_label: str, robot_mem: Sequence[float], target_description: str | None = None
    ) -> list[dict[str, Any]]:
        return self.observations._tree_graph_goal_candidates(target_label, robot_mem, target_description)

    def capture_landmark_frame(self) -> LandmarkFrame | MissingLandmarkFrame:
        return self.observations.capture_landmark_frame()

    def run_contrastive_vision(
        self,
        prompts: Sequence[str],
        *,
        active_target: str = "",
        mode: str = "disambiguate",
    ) -> tuple[list[GroundedDetection], Path | None]:
        return self.observations.run_contrastive_vision(prompts, active_target=active_target, mode=mode)

    def _init_room_prototypes(self) -> None:
        if self.vision_client is None or not self.vision_has_embed:
            return
        prompts = tuple(ROOM_PROTOTYPE_PROMPTS.items())
        entry = _RoomPrototypeEmbeddings()
        endpoint = getattr(self.vision_client, "base_url", None)
        if endpoint:
            key = (endpoint, self.vision_health["embed_model"], prompts)
            with _room_cache_lock:
                entry = _room_cache.setdefault(key, entry)
        with entry.lock:
            for room_type, prompt in prompts:
                if room_type not in entry.vectors:
                    vec = self.vision_client.embed_text(prompt)
                    if vec is not None:
                        entry.vectors[room_type] = tuple(vec)
            if entry.vectors:
                self.region_memory.set_prototype_embeddings(entry.vectors)

    def is_within_observed_map(
        self, goal_mem: Sequence[float], *, max_margin_m: float = 1.2
    ) -> bool:
        """当且仅当 ``goal_mem`` 位于已观测栅格内部或相邻栅格（含楼梯连通楼层）时返回 True。"""
        rx, ry, rz = float(goal_mem[0]), float(goal_mem[1]), float(goal_mem[2])
        cell_margin = max(1, int(math.ceil(float(max_margin_m) / self.occ_grid.resolution_m)))
        gx, gy = self.occ_grid._to_cell(rx, ry)
        fk = self.occ_grid._floor_key(rz)
        for dfk in (0, -1, 1, -2, 2):
            grid = self.occ_grid._grids.get(fk + dfk)
            if not grid:
                continue
            for dx in range(-cell_margin, cell_margin + 1):
                for dy in range(-cell_margin, cell_margin + 1):
                    if (gx + dx, gy + dy) in grid:
                        return True
        return False

    @staticmethod
    def event_ns_for_step_seq(step_seq: int) -> int:
        """将存储临界区单调分配的 step_seq 确定性映射为纳秒级因果时间戳（不依赖投递顺序）。"""
        seq_val = int(step_seq)
        if seq_val <= 0:
            raise ValueError(f"step_seq must be positive, got {step_seq!r}")
        return seq_val * 1_000_000_000

    @property
    def _submap_poses_world(self):
        """兼容旧的只读盘点接口，按当前日志切片派生世界位姿。"""
        return {pose.submap_id: pose.T_world_submap for pose in self.causal_ledger.pose_revisions()}

    def memory_snapshot_key(self) -> tuple[int, int]:
        """用日志提交位置标记实时索引，使同一时刻补录的证据也能触发同步。"""
        return self.memory_views._ledger_mutation_gen + len(self.causal_ledger.memory_log), self.pose_revision

    @property
    def subtask_belief_history(self):
        return self._subtask_belief_revision_log

    def record_belief_clock(self, ts_ns: int) -> None:
        self.events.ledger_ns = max(self.events.ledger_ns, ts_ns)
        self.memory_views._retriever_dirty = True

    def event_time_for_frame(self, seq: int) -> int:
        return max(
            max(self.events.ledger_ns, self.causal_ledger.memory_log.version[0]) + 1,
            self.events.delta_ns + 1,
            seq * 1_000_000_000,
        )

    def next_event_ns(self, seq: int) -> int:
        """在逻辑仿真步内对采集、增量学习与推理完成事件统一定序。"""
        self.events.ledger_ns = self.event_time_for_frame(seq)
        return self.events.ledger_ns

    def clear_disambiguation(self) -> None:
        self.vision_request += 1
        self.latest_disambiguated_ok = False
        self.latest_disambiguated_kf = None
        self.latest_disambiguated_target = ""
        self.latest_disambiguated_object_id = None
        self.latest_disambiguated_det_id = None

    def begin_action(self) -> None:
        self.action_epoch += 1
        self.clear_disambiguation()

    active_target_description: str | None = None

    def reset_candidate_rank_bindings(self, *, subtask_key: str | None = None) -> None:
        """按子任务重置动态展示槽位 M*、对象坐标快照及批级冻结缓存，防止跨子任务串用旧绑定。"""
        if isinstance(getattr(self, "_emitted_rank_bindings", None), dict):
            self._emitted_rank_bindings.clear()
        else:
            self._emitted_rank_bindings = {}
        if isinstance(getattr(self, "_emitted_object_coords", None), dict):
            self._emitted_object_coords.clear()
        else:
            self._emitted_object_coords = {}
        self._frozen_rank_bindings = None
        self._frozen_object_coords = None
        self._pending_rank_bindings = None
        self._pending_object_coords = None
        self._rank_binding_subtask_key = subtask_key

    def freeze_candidate_rank_snapshot(self) -> None:
        """在单轮模型批次执行多个工具前冻结当前展示槽快照，防同批前序调用覆盖后续调用看到的 M* 绑定。"""
        _freeze_candidate_rank_snapshot(self)

    def commit_candidate_rank_snapshot(
        self,
        delivered_results: Sequence[Any] | None = None,
    ) -> None:
        """在工具批次写入模型上下文（通用 after_tool_hook 裁剪之后）提交最终可见展示槽快照。"""
        _commit_candidate_rank_snapshot(self, delivered_results=delivered_results)

    def abort_candidate_rank_snapshot(self) -> None:
        """在批次执行异常中止且未向模型上下文写入回执时释放冻结态，绝不覆盖旧绑定。"""
        _abort_candidate_rank_snapshot(self)

    def publish_candidates_snapshot(self, candidates: Sequence[dict[str, Any]]) -> None:
        """显式登记已发送给模型的候选列表绑定（含首帧 init_obs），供下轮检测 M* 重排与漂移。"""
        _record_emitted_rank_bindings(self, candidates)

    def set_active_target(self, target: str, *, target_description: str | None = None) -> None:
        target = target.strip().casefold()
        description = (target_description or '').strip() or None
        if (target, description) != (self.active_target, self.active_target_description):
            self.active_target = target
            self.active_target_description = description
            self.clear_disambiguation()
            # 切换激活目标/子任务时自动隔离展示槽绑定，避免跨题沿用上一子任务的 M1 快照
            self.reset_candidate_rank_bindings(subtask_key=f"{target}|{description or ''}")

    def reset_world(
        self,
        *,
        keep_memory: bool = True,
        keep_occupancy: bool = True,
        preserve_ingest_telemetry: bool = False,
    ) -> None:
        self.begin_action()
        self.observations.reset_capture_session()
        if self.rgbd_capture is not None:
            self.rgbd_capture.break_trajectory()
        if not keep_memory:
            if self._owns_layout_source:
                self._capture_clock = None
                self.rgbd_capture = None
                self.layout_port = LayoutHistory()
                self.ensure_capture_clock()
            self.memory = HierarchicalMemoryStore(
                KeyframeSceneGraph(), default_stop_radius_m=self.stop_radius_m
            )
            self.causal_ledger = CausalMemoryLedger()
            self.pose_revision = 0
            self.memory_views.reset()
            self.tree_retriever = (
                TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
            )
            self.events.delta_ns = 0
            self.memory_views._synced_topology_sig = self._current_topology_sig()
            if not preserve_ingest_telemetry:
                self.observed_ingest_view_names.clear()
                self.missing_ingest_view_names.clear()
                self.incomplete_surround_frames = 0
            self.total_tree_queries = 0
            self.total_tree_fallbacks = 0
            self.total_tree_candidate_queries = 0
            self.keyframe_depth_paths.clear()
            self.texture_selector = TextureKeyframeSelector()
            self.region_memory = GlobalRegionMemory(self.memory, self.texture_selector)
            self._init_room_prototypes()
            self.observations._last_kf_xyz = None
            self.observations._last_ledger_kf_id = None
            self.observations._last_ledger_T = None
            self.events.ledger_ns = 0
            self._subtask_belief_revision_log.clear()
            self.observations._recorded_region_prior_sigs.clear()
            self._last_floorplan_xyz = None
            self._last_floorplan_zone = None
            self.active_target = ""
            self.latest_disambiguated_target = ""
            self.total_vision_dets = 0
            self.total_vision_fused = 0
            self.total_deferred_hits = 0
            self.total_refutations = 0
            self.total_vlm_region_summaries = 0
            self._emitted_rank_bindings.clear()
            self._emitted_object_coords.clear()
            self._frozen_rank_bindings = None
            self._frozen_object_coords = None
            self._pending_rank_bindings = None
            self._pending_object_coords = None
            self._rank_binding_subtask_key = None
        if not keep_occupancy:
            self.occ_grid = DepthOccupancyGrid(body_width_m=self.body_width_m)
            self.motion_index.clear()
            self.observations._last_motion_xyz = None
        self.current_kf_id = None
        self.current_raw_rgb_path = None
        self.current_depth_path = None
        self.current_vis_rgb_path = None
        self.current_floorplan_path = None
        self.current_zone_id = None
        self.current_detections = []
        self.latest_disambiguated_ok = False
        self.latest_disambiguated_kf = None

    def read_observation(self) -> Mapping[str, Any]:
        return self.sim.get_sensor_observations()

    def sensor_poses(self) -> dict:
        return capture_sensor_poses(self.sim)

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        st = self.sim.agents[0].get_state()
        p_hab = np.asarray(st.position, dtype=np.float64)
        q = st.rotation
        yaw_mem = hab_quat_to_mem_yaw((q.w, q.x, q.y, q.z))
        return list(hab_to_mem(p_hab)), yaw_mem, p_hab

    def current_candidates(
        self, target_label: str, target_description: str | None = None
    ) -> list[dict[str, Any]]:
        """生成本轮供 VLM 选择的前沿/楼梯/记忆目标候选；tree_graph 臂的记忆候选自动走 B3+B4 检索。"""
        robot_mem, _, _ = self.agent_pose()
        f_cands = self.occ_grid.extract_frontiers(robot_mem, max_candidates=6)
        s_cands = self.occ_grid.extract_stair_portals(robot_mem, max_portals=3)
        # 精停 profile 下扁平与树图共用一个“实测最近可通行足印”投影回调；
        # standard/缺省 profile 返回 None，完全保留旧解析退让。
        approach_xy = self._precise_approach_xy()
        if (
            self.memory_backend == "tree_graph"
            and target_label
            and self.tree_retriever is not None
            and self.causal_ledger.has_observations
        ):
            if (target_description is None and self.active_target_description
                    and target_label.strip().casefold() == self.active_target):
                target_description = self.active_target_description
            m_cands = self._tree_graph_goal_candidates(
                target_label, robot_mem, target_description=target_description
            )
        else:
            # legacy 臂与 tree_graph 尚无观测时完全沿用旧的扁平记忆候选路径
            m_cands = (
                self.memory.memory_goal_candidates(
                    robot_mem,
                    target_label=target_label,
                    standoff_m=min(1.0, self.stop_radius_m * 0.5),
                    approach_xy=approach_xy,
                )
                if target_label
                else []
            )
        allowed, _blocked = self.memory.filter_candidates(
            [*m_cands, *s_cands, *f_cands], default_z=robot_mem[2]
        )
        # current_candidates 保持纯只读无发布副作用，展示槽绑定统一在对外发布/交付快照时登记
        return _format_agent_candidates(allowed)

    def render_floorplan_if_needed(
        self, target_label: str, *, force: bool = False, layout=UNSET, robot_pose=None
    ) -> Path | None:
        layout = current_layout(self) if layout is UNSET else layout
        robot_mem, yaw_rad = self.agent_pose()[:2] if robot_pose is None else robot_pose
        pos_arr = np.asarray(robot_mem, dtype=np.float64)
        moved = (
            float("inf")
            if self._last_floorplan_xyz is None
            else float(np.linalg.norm(pos_arr - self._last_floorplan_xyz))
        )
        zone_changed = self._last_floorplan_zone != self.current_zone_id
        key = layout.snapshot_key if layout is not None else self.pose_revision
        if not force and not zone_changed and key == self._last_floorplan_key and moved < 0.8:
            return None
        self._map_seq += 1
        if layout is not None:
            path = self.frames_dir / f"floorplan_{self._map_seq:04d}.png"
            out_path = render_layout_map(path, layout, robot_mem, yaw_rad)
        else:
            out_path = self._render_memory_floorplan(target_label, robot_mem, yaw_rad)
        self._last_floorplan_xyz = pos_arr.copy()
        self._last_floorplan_zone = self.current_zone_id
        self._last_floorplan_key = key
        self.current_floorplan_path = out_path
        return out_path

    def ensure_capture_clock(self):
        """传感器宿主可先构造后复位，首次抓帧再绑定实测时钟。"""
        if not self._owns_layout_source:
            return
        episode = getattr(self, "episode", None)
        raw = getattr(episode, "observation", None)
        if episode is not None and not raw:
            return
        clock = getattr(raw, "clock_id", None) or "monotonic"
        if self._capture_clock == clock:
            return
        if self._capture_clock is not None:
            raise ValueError("capture_clock_changed_within_session")
        self._capture_clock = clock
        self.rgbd_capture = make_rgbd_capture(self.observations.capture_session, clock)
        self.layout_port = LayoutHistory(self.rgbd_capture)
        self.layout_planner = bind_layout_planner(self.rgbd_capture, self.layout_footprint,
                                                  self._configured_layout_planner)

    def bind_layout_stepper(self, step_goal_fn):
        """仅绑定同一世界实际装配的 RGB-D 里程计与离散原语执行器。"""
        if self.layout_executor is not None or not hasattr(self, "episode"):
            return
        stepper = getattr(step_goal_fn, "__self__", None)
        module = import_module("embodied_navigation.agent.adapters.habitat_runner.stepping")
        sensor_stepper = getattr(module, "SensorEpisodeStepper", None)
        if sensor_stepper is not None and isinstance(stepper, sensor_stepper) and stepper.daemon is self:
            self.layout_executor = HabitatLayoutExecutor(self, stepper)

    def invalidate_layout_image(self):
        """位姿批次提交后，使静止机器人的地图也能按新版本发布。"""
        self._last_floorplan_key = None

    def layout_images(self, view, robot_xyz, **options):
        pos, yaw, _ = self.agent_pose()
        if tuple(pos) != tuple(robot_xyz):
            return ()
        return layout_attachments(view, self.frames_dir, pos, yaw, **options)

    def _render_memory_floorplan(self, target_label, robot_mem, yaw_rad):
        cands = self.current_candidates(target_label)
        zones = (
            self.region_memory.region_summaries(robot_mem)
            if self.region_memory.regions
            else self.memory.zone_coverage_summary(robot_mem)
        )
        objs = self.memory.l2_submap_entities(include_stale=False)["objects"]
        return self.occ_grid.render_global_floorplan(
            self.frames_dir / f"floorplan_{self._map_seq:04d}.png",
            robot_mem,
            yaw_rad,
            candidates=cands,
            zones=zones,
            objects=objs,
        )

    def milestone_summary(self, active_target: str) -> str:
        """构建用于惰性上下文压缩的紧凑全局语义区域里程碑。"""
        region_digest = self.region_memory.format_global_digest(max_regions=10)
        cands = self.current_candidates(active_target)
        refuted = [
            f"{oid}:was={meta.refuted_labels}"
            for oid, meta in self.memory.object_metadata_items()
            if meta.epistemic_status == "refuted"
        ]
        tex_m = self.texture_selector.diagnostic_metrics()
        return (
            f"Active goal: {active_target or 'unspecified'} | map_rev={self.memory.map_revision} | "
            f"texture_kfs={tex_m['retained_texture_keyframes']}/{tex_m['total_candidates_admitted']} "
            f"({tex_m['global_textured_voxels']} voxels)\n"
            f"Global Region Memory:\n{region_digest}\n"
            f"Current candidates: {[c.get('id') for c in cands]}\n"
            f"Refuted objects: {refuted[:8]}"
        )

    def export_causal_ledger(self, path: str | Path) -> Path:
        """原子持久化不可变因果观测账本及 16 位深度图引用。"""
        return self.causal_ledger.save(path)
