"""自更新 Habitat-Sim WorldDaemon，负责将传感器数据桥接至分层空间记忆与因果账本。"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools import (
    format_agent_candidates as _format_agent_candidates,
)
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
from embodied_navigation.localization_mapping.semantic_mapping.core import (
    validate_rigid_pose,
)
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
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    DepthOccupancyGrid,
    hab_quat_to_mem_yaw,
    hab_to_mem,
    pose_matrix_zup,
)

_label_strict_match = label_strict_match
_pose_matrix_zup = pose_matrix_zup


@dataclass(frozen=True)
class MotionFrameIndex:
    """用于保存关键帧之间高频位姿帧的轻量级轨迹索引。"""

    step_seq: int
    xyz_mem: tuple[float, float, float]
    yaw_rad: float
    median_depth_m: float
    zone_id: str
    promoted_kf_id: str | None = None


# 区分“未传入可选边界参数”与“调用方显式传入 None”（后者在因果前缀入口一律拒绝）
_UNSET: Any = object()


class HabitatWorldDaemon:
    """自更新 Habitat 感知、占据栅格、表面可见性关键帧及全局区域档案管理器。"""

    def __init__(
        self,
        *,
        sim: Any,
        output_dir: Path,
        stop_radius_m: float = 1.8,
        vision_client: VisionToolClient | None = None,
        vision_enhance_overlay: bool = True,
        vision_score_threshold: float = 0.25,
        vision_fuse_threshold: float = 0.35,
        vision_max_prompts: int = 5,
        memory_backend: str = "legacy",
        ingest_views: str = "front",
        approach_profile: str = "standard",
        strict_ingest_parity: bool = False,
        region_summarizer_fn: Callable[
            [RegionArchiveEntry, Sequence[str]], tuple[str | None, str | None] | None
        ]
        | None = None,
    ) -> None:
        self.sim = sim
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
        def read_width(raw_sim: Any) -> float:
            agent_cfg = getattr(raw_sim.agents[0], "agent_config", None)
            radius = getattr(agent_cfg, "radius", None)
            return 2.0 * float(radius) if radius is not None else 0.40

        self.body_width_m = sim.run_atomic(read_width) if hasattr(sim, "run_atomic") else read_width(sim)
        self.occ_grid = DepthOccupancyGrid(body_width_m=self.body_width_m)
        self.causal_ledger = CausalMemoryLedger()
        self.pose_revision: int = 0
        self._submap_poses_world: dict[str, np.ndarray] = {}
        self.hybrid_store: HybridSceneStore | None = (
            HybridSceneStore() if self.memory_backend == "tree_graph" else None
        )
        self.tree_retriever: TreeGraphRetriever | None = (
            TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
        )
        self._hybrid_dirty: bool = False
        self._retriever_dirty: bool = False
        self._ledger_mutation_gen: int = 0
        self._synced_live_state: tuple[int, int] | None = None
        self._last_delta_emit_ns: int = 0
        self._revision_cutoff_ns: dict[int, int] = {}
        self._deferred_seq: int = 0
        self._applied_local_updates: list[tuple[int, int, dict[str, Any], dict[str, tuple[Any, ...]]]] = []
        self._skeleton_history: list[tuple[int, int, tuple[Any, ...]]] = []
        self._synced_topology_sig: tuple[Any, ...] = ((), ())
        self.observed_ingest_view_names: set[str] = set()
        self.missing_ingest_view_names: set[str] = set()
        self.incomplete_surround_frames: int = 0
        self.depth_scale_m_per_unit: float = 0.001
        self.feature_model_ver: str = (
            str(self.vision_health.get("embed_model", "")).strip()
            or str(self.vision_backend or "none")
        )
        self._vision_request = 0
        self.action_epoch: int = 0
        self._active_target = ""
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

        self._last_motion_xyz: np.ndarray | None = None
        self._last_motion_yaw: float = 0.0
        self._last_kf_xyz: np.ndarray | None = None
        self._last_kf_yaw: float = 0.0
        self._last_ledger_kf_id: str | None = None
        self._last_ledger_T: np.ndarray | None = None
        self._last_ledger_ts_ns: int = 0
        self._recorded_region_prior_sigs: set[tuple[str, str, int]] = set()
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
        # 目标文本向量只与查询文本有关、与场景无关，按归一化标签缓存以避免每步重复请求嵌入服务
        self._target_text_emb_cache: dict[str, list[float] | None] = {}
        # 记录已返回给模型的动态槽位 M* 到持久 object_id 与世界坐标映射，按子任务隔离并支持批级冻结/提交
        self._emitted_rank_bindings: dict[str, dict[str, Any]] = {}
        self._emitted_object_coords: dict[str, list[float]] = {}
        self._frozen_rank_bindings: dict[str, dict[str, Any]] | None = None
        self._frozen_object_coords: dict[str, list[float]] | None = None
        self._pending_rank_bindings: dict[str, dict[str, Any]] | None = None
        self._pending_object_coords: dict[str, list[float]] | None = None
        self._rank_binding_subtask_key: str | None = None
        self._file_seq = 0
        self._vis_seq = 0
        self._map_seq = 0
        self._link_seq = 0
        self._prior_seq = 0

    def _init_room_prototypes(self) -> None:
        if self.vision_client is None or not self.vision_has_embed:
            return
        protos: dict[str, tuple[float, ...]] = {}
        for rtype, prompt in ROOM_PROTOTYPE_PROMPTS.items():
            vec = self.vision_client.embed_text(prompt)
            if vec is not None:
                protos[rtype] = vec
        if protos:
            self.region_memory.set_prototype_embeddings(protos)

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

    def _next_event_ns(self, seq: int) -> int:
        """在逻辑仿真步内对采集、增量学习与推理完成事件统一定序。"""
        self._last_ledger_ts_ns = max(
            self._last_ledger_ts_ns + 1,
            self._last_delta_emit_ns + 1,
            seq * 1_000_000_000,
        )
        return self._last_ledger_ts_ns

    def _clear_disambiguation(self) -> None:
        self._vision_request += 1
        self.latest_disambiguated_ok = False
        self.latest_disambiguated_kf = None
        self.latest_disambiguated_target = ""
        self.latest_disambiguated_object_id = None
        self.latest_disambiguated_det_id = None

    def begin_action(self) -> None:
        self.action_epoch += 1
        self._clear_disambiguation()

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
        if (target, description) != (self._active_target, self.active_target_description):
            self._active_target = target
            self.active_target_description = description
            self._clear_disambiguation()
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
        if not keep_memory:
            self.memory = HierarchicalMemoryStore(
                KeyframeSceneGraph(), default_stop_radius_m=self.stop_radius_m
            )
            self.causal_ledger = CausalMemoryLedger()
            self.pose_revision = 0
            self._submap_poses_world.clear()
            self.hybrid_store = (
                HybridSceneStore() if self.memory_backend == "tree_graph" else None
            )
            self.tree_retriever = (
                TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
            )
            self._hybrid_dirty = False
            self._retriever_dirty = False
            self._ledger_mutation_gen = 0
            self._synced_live_state = None
            self._last_delta_emit_ns = 0
            self._revision_cutoff_ns.clear()
            self._deferred_seq = 0
            self._applied_local_updates.clear()
            self._skeleton_history.clear()
            self._synced_topology_sig = self._current_topology_sig()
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
            self._last_kf_xyz = None
            self._last_ledger_kf_id = None
            self._last_ledger_T = None
            self._last_ledger_ts_ns = 0
            self._recorded_region_prior_sigs.clear()
            self._last_floorplan_xyz = None
            self._last_floorplan_zone = None
            self._active_target = ""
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
            self._last_motion_xyz = None
        self.current_kf_id = None
        self.current_raw_rgb_path = None
        self.current_depth_path = None
        self.current_vis_rgb_path = None
        self.current_floorplan_path = None
        self.current_zone_id = None
        self.current_detections = []
        self.latest_disambiguated_ok = False
        self.latest_disambiguated_kf = None

    def agent_pose(self) -> tuple[list[float], float, np.ndarray]:
        st = self.sim.agents[0].get_state()
        p_hab = np.asarray(st.position, dtype=np.float64)
        q = st.rotation
        yaw_mem = hab_quat_to_mem_yaw((q.w, q.x, q.y, q.z))
        return list(hab_to_mem(p_hab)), yaw_mem, p_hab

    @staticmethod
    def _extract_rgb_uint8(raw_rgb: Any) -> np.ndarray | None:
        if (
            not isinstance(raw_rgb, np.ndarray)
            or raw_rgb.ndim != 3
            or raw_rgb.shape[0] <= 0
            or raw_rgb.shape[1] <= 0
            or raw_rgb.shape[2] < 3
        ):
            return None
        arr = raw_rgb[:, :, :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    @staticmethod
    def _validate_depth_array(raw_depth: Any) -> np.ndarray | None:
        """校验深度数组为受支持的实数数值数组且形状符合 16 位 PNG 编码器口径（2D 或单通道 3D）。"""
        if not isinstance(raw_depth, np.ndarray):
            return None
        if np.issubdtype(raw_depth.dtype, np.bool_) or not (
            np.issubdtype(raw_depth.dtype, np.floating)
            or np.issubdtype(raw_depth.dtype, np.integer)
        ):
            return None
        if raw_depth.ndim == 2:
            if raw_depth.shape[0] <= 0 or raw_depth.shape[1] <= 0:
                return None
            return raw_depth
        if raw_depth.ndim == 3 and raw_depth.shape[0] > 0 and raw_depth.shape[1] > 0 and raw_depth.shape[2] == 1:
            return raw_depth
        return None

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
        """将单个相机槽位外参（Habitat Y-up 6-DoF）精确变换到 Z-up 记忆坐标系 ``(x, -z, y)`` 与针孔光学外参。"""
        base_z = float(robot_mem[2])
        cam_h = float(self.occ_grid.camera_height_m)
        sp_pose = (sensor_poses or {}).get(view_spec.depth_uuid)
        has_sensor_pose = False
        T_body_cam_optical: np.ndarray | None = None
        if sp_pose is not None and len(sp_pose) >= 2:
            pos_hab = np.asarray(sp_pose[0], dtype=np.float64).reshape(3)
            quat_arr = np.asarray(sp_pose[1], dtype=np.float64).reshape(4)
            q_norm = float(np.linalg.norm(quat_arr))
            if np.all(np.isfinite(pos_hab)) and np.all(np.isfinite(quat_arr)) and q_norm > 1e-9:
                quat_wxyz = quat_arr / q_norm
                pos_mem = hab_to_mem(pos_hab)
                view_yaw = float(hab_quat_to_mem_yaw(quat_wxyz))
                dz = float(pos_mem[2]) - base_z
                if math.isfinite(dz) and dz > 0.05:
                    cam_h = dz
                # T_world_view 始终锚定机器人基座原点 (robot_mem[0], robot_mem[1], base_z)，
                # 使 T_body_cam_optical 完整保留相机相对基座的水平偏置与 STOP 基座距离口径一致
                view_xyz = (float(robot_mem[0]), float(robot_mem[1]), base_z)
                T_world_view = _pose_matrix_zup(view_xyz, view_yaw)
                # Habitat 世界向 Z-up 记忆世界转换矩阵（行列式为 +1）：(x_h, -z_h, y_h)
                M_hab_to_mem = np.array(
                    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
                    dtype=np.float64,
                )
                R_hab = quaternion_matrix(
                    float(quat_wxyz[0]),
                    float(quat_wxyz[1]),
                    float(quat_wxyz[2]),
                    float(quat_wxyz[3]),
                )
                # Habitat 相机局部轴为右/上/后，标准针孔光学轴为右/下/前，右乘 diag(1, -1, -1)
                R_opt_world = M_hab_to_mem @ R_hab @ np.diag([1.0, -1.0, -1.0])
                T_world_cam_opt = np.eye(4, dtype=np.float64)
                T_world_cam_opt[:3, :3] = R_opt_world
                T_world_cam_opt[:3, 3] = np.asarray(pos_mem, dtype=np.float64)
                T_body_cam_optical = validate_rigid_pose(np.linalg.inv(T_world_view) @ T_world_cam_opt)
                has_sensor_pose = True
        if not has_sensor_pose:
            view_yaw = float(wrap_angle(float(yaw_rad) + math.radians(view_spec.yaw_offset_deg)))
            view_xyz = (float(robot_mem[0]), float(robot_mem[1]), base_z)
            T_world_view = _pose_matrix_zup(view_xyz, view_yaw)
            T_body_cam_optical = np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, cam_h],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        return view_xyz, view_yaw, cam_h, T_world_view, T_body_cam_optical, has_sensor_pose

    @staticmethod
    def _median_valid_depth(depth_m: np.ndarray) -> float:
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = arr.shape[:2]
        band = arr[int(0.25 * h) : int(0.75 * h), int(0.25 * w) : int(0.75 * w)]
        valid = band[np.isfinite(band) & (band >= 0.25) & (band <= 10.0)]
        if valid.size == 0:
            return 3.0
        return float(np.median(valid))

    def _fuse_detections(
        self,
        detections: Sequence[GroundedDetection],
        kf_id: str,
        kf_seq: int,
        *,
        min_score: float,
    ) -> int:
        fused = 0
        for gd in detections:
            if gd.abstain:
                continue
            if (
                gd.range_source == "vision_mask_depth_backproj"
                and gd.score >= float(min_score)
                and gd.valid_pixels >= 30
                and gd.surface_distance_m <= 8.0
            ):
                local_xyz = tuple(float(v) for v in gd.local_xyz)
                node, fusion_status = self.memory.add_or_fuse_object_with_status(
                    label=gd.label,
                    keyframe_id=kf_id,
                    local_xyz=list(local_xyz),
                    local_extent_xyz=gd.extent_xyz_m,
                    confidence=gd.score,
                    producer=f"{gd.backend}_depth_grounded",
                    range_source=gd.range_source,
                    evidence_frame="habitat_world",
                    evidence_stamp_s=float(kf_seq),
                    embedding=gd.embedding,
                )
                meta = self.memory._object_meta.get(node.object_id)
                if fusion_status in ("suppressed", "blocked_low_trust") or (
                    meta is not None
                    and (meta.stale or self.memory._is_object_refuted_for_query(node, meta, gd.label))
                ):
                    # 已被显式否定或淘汰的标签不再向因果账本追加正观测，也不计入新融合命中
                    continue
                if len(gd.candidate_scores) > 1 and meta is not None:
                    meta.label_scores = dict(gd.candidate_scores)
                inst_ver = max(1, int(meta.instance_version)) if meta is not None else 1
                obs_rec = self.causal_ledger.get_observation(kf_id)
                if obs_rec is not None:
                    self._link_seq += 1
                    learned_ns = self._next_event_ns(kf_seq)
                    app_key: str | None = None
                    if gd.embedding is not None:
                        try:
                            app_key, _ = self.causal_ledger.attach_appearance_embedding(
                                kf_id,
                                obs_rec.frame_id,
                                self.feature_model_ver,
                                gd.embedding,
                                produced_ns=learned_ns,
                                crop_id=f"det_{self._link_seq:05d}",
                                source_label=node.label,
                            )
                        except ValueError:
                            app_key = None
                    self.causal_ledger.attach_instance_observation(
                        InstanceObservationLink(
                            link_id=f"link_{self._link_seq:06d}",
                            instance_id=node.object_id,
                            observation_id=kf_id,
                            frame_id=obs_rec.frame_id,
                            timestamp_ns=obs_rec.timestamp_ns,
                            learned_ns=learned_ns,
                            local_center_xyz=local_xyz,
                            local_extent_xyz=tuple(float(v) for v in gd.extent_xyz_m),
                            label=node.label,
                            confidence=float(gd.score),
                            feature_model_ver=self.feature_model_ver,
                            appearance_key=app_key,
                            action_epoch=self.action_epoch,
                            instance_version=inst_ver,
                        )
                    )
                    self._ledger_mutation_gen += 1
                    self._retriever_dirty = True
                fused += 1
                self.total_vision_fused += 1
        return fused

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
        """将 ``observe_landmark`` 锚定的物体同步写入因果账本，消除 B3/B4 与旧记忆分裂。"""
        obs_rec = self.causal_ledger.get_observation(keyframe_id)
        if obs_rec is None:
            return
        meta = self.memory._object_meta.get(object_id)
        inst_ver = max(1, int(meta.instance_version)) if meta is not None else 1
        self._link_seq += 1
        learned_ns = self._next_event_ns(self.memory.allocate_step_seq())
        self.causal_ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id=f"link_{self._link_seq:06d}",
                instance_id=object_id,
                observation_id=keyframe_id,
                frame_id=obs_rec.frame_id,
                timestamp_ns=obs_rec.timestamp_ns,
                learned_ns=learned_ns,
                local_center_xyz=tuple(float(v) for v in local_xyz),
                local_extent_xyz=tuple(float(v) for v in extent_xyz),
                label=str(label).strip(),
                confidence=float(confidence),
                feature_model_ver=self.feature_model_ver,
                appearance_key=None,
                action_epoch=self.action_epoch,
                instance_version=inst_ver,
            )
        )
        self._ledger_mutation_gen += 1
        self._retriever_dirty = True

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
        """将 ``update_belief`` 或跨题降级结论与实例关闭/重开边原子同步到因果账本，杜绝半写入撕裂。"""
        if self.memory_backend != "tree_graph":
            return False
        norm_status = str(status or "").strip().lower()
        explicit_event_ns: int | None = None
        if event_ns is not None:
            if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
                raise ValueError("event_ns must be a nonnegative integer")
            explicit_event_ns = int(event_ns)

        clean_event_id = str(event_id or "").strip()
        clean_new = str(new_label or "").strip()
        store_status_lookup = "tentative" if norm_status == "candidate" else norm_status

        # 在获取 causal_ledger._lock 之前完成全部 memory 侧只读查询与步序号预分配，严防与 store._lock 反向加锁
        derived_event_ns: int | None = explicit_event_ns
        eff_source_revision: int | None = source_revision
        trans_rec: dict[str, Any] | None = None
        if explicit_event_ns is None and hasattr(self.memory, "latest_belief_transition"):
            trans_rec = self.memory.latest_belief_transition(
                object_id,
                status=store_status_lookup,
                source_revision=source_revision,
            )
            if isinstance(trans_rec, Mapping) and trans_rec.get("step_seq") is not None:
                # 复用存储临界区已固定的不可变 step_seq 做确定性时点映射，避免晚投递反超后续转换
                derived_event_ns = self.event_ns_for_step_seq(int(trans_rec["step_seq"]))
                if eff_source_revision is None and trans_rec.get("source_revision") is not None:
                    eff_source_revision = int(trans_rec["source_revision"])

        prealloc_seq = self.memory.allocate_step_seq() if derived_event_ns is None else 0
        prealloc_open_seq = (
            self.memory.allocate_step_seq()
            if (
                norm_status == "refuted"
                and clean_new
                and derived_event_ns is None
                and not (clean_event_id or eff_source_revision is not None)
            )
            else 0
        )
        mem_lock = getattr(self.memory, "_lock", None)
        if mem_lock is not None:
            with mem_lock:
                meta = self.memory._object_meta.get(object_id)
                obj = self.memory.graph.objects.get(object_id)
                meta_ver_snap = max(1, int(meta.instance_version)) if meta is not None else None
                obj_label_snap = obj.label if obj is not None else None
        else:
            meta = self.memory._object_meta.get(object_id)
            obj = self.memory.graph.objects.get(object_id)
            meta_ver_snap = max(1, int(meta.instance_version)) if meta is not None else None
            obj_label_snap = obj.label if obj is not None else None
        if isinstance(trans_rec, Mapping) and trans_rec.get("instance_version") is not None:
            meta_ver_snap = max(1, int(trans_rec["instance_version"]))

        # 在账本锁同一事务内完成：解析原始事件 -> 读取前序边 -> 构造对应边 -> 原子提交事件与边
        pending_meta_ver: int | None = None
        with self.causal_ledger._lock:
            existing_ev = None
            if clean_event_id or eff_source_revision is not None:
                lookup_event_id = (
                    clean_event_id
                    if clean_event_id
                    else f"belief:{object_id}:rev{int(eff_source_revision)}:{norm_status}"  # type: ignore[arg-type]
                )
                # 省略 event_ns 时传 None 给解析器，命中已存事件直接复用其原始 event_ns，避免重试误抛 ValueError
                existing_ev = self.causal_ledger.resolve_existing_belief_event(
                    object_id,
                    status=norm_status,
                    event_id=lookup_event_id,
                    source_revision=eff_source_revision,
                    event_ns=explicit_event_ns,
                )
            is_replay = existing_ev is not None
            if existing_ev is not None:
                canonical_event_id = existing_ev.event_id
                canonical_event_ns = existing_ev.event_ns
            else:
                canonical_event_ns = (
                    derived_event_ns
                    if derived_event_ns is not None
                    else self._next_event_ns(prealloc_seq)
                )
                if clean_event_id:
                    canonical_event_id = clean_event_id
                elif eff_source_revision is not None:
                    canonical_event_id = f"belief:{object_id}:rev{int(eff_source_revision)}:{norm_status}"
                else:
                    canonical_event_id = f"belief:{object_id}:ns{canonical_event_ns}:{norm_status}"

            close_link_id = f"link_belief:{canonical_event_id}:close"
            open_link_id = f"link_belief:{canonical_event_id}:open"
            links_to_commit: list[InstanceObservationLink] = []
            max_committed_ns = canonical_event_ns

            # 无论首次晚到投递还是重放，前序边快照一律严格排除晚于 canonical_event_ns 的未来边
            prior_links = [
                lnk
                for lnk in self.causal_ledger._instance_links.values()
                if lnk.instance_id == object_id
                and lnk.link_id not in (close_link_id, open_link_id)
                and lnk.learned_ns <= canonical_event_ns
            ]
            if prior_links:
                latest = max(prior_links, key=lambda lnk: (lnk.instance_version, lnk.learned_ns, lnk.link_id))
                anchor_obs = self.causal_ledger.get_observation(latest.observation_id)
                if anchor_obs is not None:
                    meta_ver = (
                        meta_ver_snap
                        if meta_ver_snap is not None
                        else (latest.instance_version + (1 if clean_new else 0))
                    )
                    if norm_status == "refuted":
                        learned_close_ns = max(canonical_event_ns, int(anchor_obs.timestamp_ns))
                        max_committed_ns = max(max_committed_ns, learned_close_ns)
                        links_to_commit.append(
                            InstanceObservationLink(
                                link_id=close_link_id,
                                instance_id=object_id,
                                observation_id=anchor_obs.observation_id,
                                frame_id=anchor_obs.frame_id,
                                timestamp_ns=anchor_obs.timestamp_ns,
                                learned_ns=learned_close_ns,
                                local_center_xyz=latest.local_center_xyz,
                                local_extent_xyz=latest.local_extent_xyz,
                                label=latest.label,
                                confidence=latest.confidence,
                                feature_model_ver=latest.feature_model_ver,
                                appearance_key=latest.appearance_key,
                                action_epoch=self.action_epoch,
                                existence_status="identity_swapped",
                                instance_version=latest.instance_version,
                                in_fov=True,
                                occluded=False,
                                within_range=True,
                            )
                        )
                        if clean_new:
                            target_ver = max(latest.instance_version + 1, meta_ver)
                            pending_meta_ver = target_ver
                            learned_open_ns = (
                                learned_close_ns + 1
                                if (
                                    clean_event_id
                                    or eff_source_revision is not None
                                    or is_replay
                                    or derived_event_ns is not None
                                )
                                else max(
                                    learned_close_ns + 1,
                                    self._next_event_ns(prealloc_open_seq),
                                )
                            )
                            max_committed_ns = max(max_committed_ns, learned_open_ns)
                            links_to_commit.append(
                                InstanceObservationLink(
                                    link_id=open_link_id,
                                    instance_id=object_id,
                                    observation_id=anchor_obs.observation_id,
                                    frame_id=anchor_obs.frame_id,
                                    timestamp_ns=anchor_obs.timestamp_ns,
                                    learned_ns=learned_open_ns,
                                    local_center_xyz=latest.local_center_xyz,
                                    local_extent_xyz=latest.local_extent_xyz,
                                    label=clean_new,
                                    confidence=latest.confidence,
                                    feature_model_ver=latest.feature_model_ver,
                                    appearance_key=latest.appearance_key,
                                    action_epoch=self.action_epoch,
                                    existence_status="observed",
                                    instance_version=target_ver,
                                    in_fov=True,
                                    occluded=False,
                                    within_range=True,
                                )
                            )
                    elif (
                        norm_status == "confirmed"
                        and (clean_new or latest.existence_status == "identity_swapped")
                    ) or (norm_status == "tentative" and clean_new):
                        eff_lbl = clean_new or (obj_label_snap if obj_label_snap is not None else latest.label)
                        target_ver = max(
                            latest.instance_version
                            + (1 if (clean_new or latest.existence_status == "identity_swapped") else 0),
                            meta_ver,
                        )
                        pending_meta_ver = target_ver
                        learned_ns = max(canonical_event_ns, int(anchor_obs.timestamp_ns))
                        max_committed_ns = max(max_committed_ns, learned_ns)
                        links_to_commit.append(
                            InstanceObservationLink(
                                link_id=open_link_id,
                                instance_id=object_id,
                                observation_id=anchor_obs.observation_id,
                                frame_id=anchor_obs.frame_id,
                                timestamp_ns=anchor_obs.timestamp_ns,
                                learned_ns=learned_ns,
                                local_center_xyz=latest.local_center_xyz,
                                local_extent_xyz=latest.local_extent_xyz,
                                label=eff_lbl,
                                confidence=latest.confidence,
                                feature_model_ver=latest.feature_model_ver,
                                appearance_key=latest.appearance_key,
                                action_epoch=self.action_epoch,
                                existence_status="observed",
                                instance_version=target_ver,
                                in_fov=True,
                                occluded=False,
                                within_range=True,
                            )
                        )

            committed = self.causal_ledger.commit_belief_transition(
                object_id,
                status=norm_status,
                event_ns=canonical_event_ns,
                event_id=canonical_event_id,
                source_revision=eff_source_revision,
                note=note,
                links=links_to_commit,
            )
            if not committed:
                return False

            if max_committed_ns > self._last_ledger_ts_ns:
                self._last_ledger_ts_ns = max_committed_ns
            self._link_seq += len(links_to_commit)
            self._ledger_mutation_gen += 1
            self._retriever_dirty = True

        # 释放 causal_ledger._lock 后再更新 memory 元数据版本，严守单向锁序
        if pending_meta_ver is not None:
            if mem_lock is not None:
                with mem_lock:
                    meta_now = self.memory._object_meta.get(object_id)
                    if meta_now is not None and meta_now.instance_version < pending_meta_ver:
                        meta_now.instance_version = pending_meta_ver
            elif meta is not None and meta.instance_version < pending_meta_ver:
                meta.instance_version = pending_meta_ver
        return True

    def _refresh_recent_keyframe_clearances(self, max_recent: int = 8) -> None:
        """随着墙体逐步建图，重新估计近期关键帧的 360 度占据净空。"""
        kf_ids = list(self.memory.graph.keyframe_poses.keys())[-max(1, int(max_recent)) :]
        for kid in kf_ids:
            pose = self.memory.graph.keyframe_poses.get(kid)
            if pose is None:
                continue
            p_xyz = [float(pose[0, 3]), float(pose[1, 3]), float(pose[2, 3])]
            clr_m, sec_clr = self.occ_grid.estimate_clearance_profile(
                p_xyz, num_sectors=16, max_range_m=4.5
            )
            self.memory.graph.keyframe_clearances[kid] = clr_m
            self.memory.graph.keyframe_sector_clearances[kid] = sec_clr

    def _record_observation_and_keyframe(
        self,
        *,
        seq: int,
        rgb: np.ndarray,
        depth: np.ndarray,
        robot_mem: Sequence[float],
        yaw_rad: float,
        T_world_body: np.ndarray,
        clr_m: float | None,
        sec_clr: np.ndarray | None,
        med_depth: float,
        submap_id: str,
        vox_q: dict[tuple[int, int, int], float] | None = None,
        admit_texture: bool = False,
        region_hint: str = "",
        embed_image: bool = True,
        obs_id_override: str | None = None,
        parent_obs_id_for_chain: str | None = None,
        parent_T_world_body: np.ndarray | None = None,
        chain_segment_id: str = "default",
        update_current_front: bool = True,
        view_name: str = "front",
        yaw_offset_deg: float = 0.0,
        cam_height_m: float | None = None,
        T_body_cam_optical: np.ndarray | None = None,
        has_sensor_pose: bool = False,
    ) -> tuple[str, Path]:
        """持久化 RGB 与 16 位深度 PNG，并在 causal_ledger 中绑定不可变观测记录。"""
        from PIL import Image

        self._file_seq += 1
        kf_id = obs_id_override or f"kf_{seq:04d}"
        raw_path = self.frames_dir / f"frame_{self._file_seq:05d}_{kf_id}_rgb.png"
        depth_path = self.frames_dir / f"frame_{self._file_seq:05d}_{kf_id}_depth.png"
        Image.fromarray(rgb).save(raw_path)
        depth_meta = save_depth_16bit_png(
            depth_path, depth, scale_m_per_unit=self.depth_scale_m_per_unit
        )
        self.memory.graph.add_keyframe(
            kf_id,
            T_world_body,
            clearance_m=clr_m,
            rgb_path=str(raw_path),
            sector_clearances=sec_clr,
        )
        self.region_memory.record_keyframe_depth(kf_id, med_depth)
        if vox_q is not None and (
            admit_texture or (not self.texture_selector.records and len(vox_q) >= 8)
        ):
            self.texture_selector.commit_candidate(
                kf_id,
                vox_q,
                pose_xyz=robot_mem,
                region_hint=region_hint,
            )

        ts_ns = self._next_event_ns(seq)
        T_ws = self._submap_poses_world.get(submap_id)
        if T_ws is None:
            T_ws = np.eye(4, dtype=np.float64)
            self._submap_poses_world[submap_id] = T_ws
            if self.causal_ledger.resolve_submap_pose(submap_id) is None:
                self.causal_ledger.publish_submap_pose(
                    submap_id,
                    self.pose_revision,
                    T_ws,
                    published_ns=ts_ns,
                    source="habitat_world",
                )
        T_submap_obs = np.linalg.inv(T_ws) @ T_world_body
        eff_cam_h = float(cam_height_m if cam_height_m is not None else self.occ_grid.camera_height_m)
        w_px = int(depth_meta["width"])
        h_px = int(depth_meta["height"])
        K_mat = self._build_camera_K(depth, has_sensor_pose=has_sensor_pose)
        eff_T_bc = (
            np.asarray(T_body_cam_optical, dtype=np.float64).reshape(4, 4)
            if T_body_cam_optical is not None
            else np.array(
                [
                    [0.0, 0.0, 1.0, 0.0],
                    [-1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, eff_cam_h],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        )
        obs_metadata: dict[str, Any] = {
            "depth_encoding": depth_meta["encoding"],
            "width": w_px,
            "height": h_px,
            "valid_depth_pixels": depth_meta["valid_pixels"],
            "overflow_pixels": depth_meta["overflow_pixels"],
            "view_name": str(view_name),
            "yaw_offset_deg": float(yaw_offset_deg),
            "sensor_pose_used": bool(has_sensor_pose),
            "camera_convention": "pinhole_optical",
            "K": K_mat.tolist(),
            "T_body_cam_optical": eff_T_bc.tolist(),
        }
        reg_meta = self.region_memory.regions.get(submap_id)
        if reg_meta is None and self.current_zone_id:
            reg_meta = self.region_memory.regions.get(str(self.current_zone_id))
        if reg_meta is not None:
            if reg_meta.primary_label not in ("", "open_area", "unknown"):
                obs_metadata["room_label"] = str(reg_meta.primary_label)
            if getattr(reg_meta, "floor_id", ""):
                obs_metadata["floor_label"] = str(reg_meta.floor_id)
        obs_rec = ImmutableObservation(
            observation_id=kf_id,
            timestamp_ns=ts_ns,
            frame_id=f"habitat_rgbd:{kf_id}",
            submap_id=submap_id,
            rgb_ref=str(raw_path),
            depth_16bit_png_ref=str(depth_path),
            depth_scale_m_per_unit=self.depth_scale_m_per_unit,
            extrinsic_ver="habitat_zup_v1",
            feature_model_ver=self.feature_model_ver,
            lighting_anchor="habitat_static",
            T_submap_obs=T_submap_obs,
            action_epoch=self.action_epoch,
            metadata=obs_metadata,
        )
        self.causal_ledger.record_observation(obs_rec)
        if update_current_front:
            if self._last_ledger_kf_id is not None and self._last_ledger_T is not None:
                self.causal_ledger.record_trajectory_step_from_poses(
                    from_observation_id=self._last_ledger_kf_id,
                    to_observation_id=kf_id,
                    T_world_from=self._last_ledger_T,
                    T_world_to=T_world_body,
                    submap_id=submap_id,
                    segment_id="default",
                )
            self._last_ledger_kf_id = kf_id
            self._last_ledger_T = T_world_body.copy()
        elif parent_obs_id_for_chain is not None and parent_T_world_body is not None:
            self.causal_ledger.record_trajectory_step_from_poses(
                from_observation_id=parent_obs_id_for_chain,
                to_observation_id=kf_id,
                T_world_from=parent_T_world_body,
                T_world_to=T_world_body,
                submap_id=submap_id,
                segment_id=chain_segment_id,
            )
        if embed_image and self.vision_client is not None and self.vision_has_embed:
            emb = self.vision_client.embed_image(rgb)
            if emb is not None:
                self.memory.annotate_keyframe(kf_id, embedding=emb, wall_s=float(seq))
                self.causal_ledger.attach_appearance_embedding(
                    kf_id,
                    obs_rec.frame_id,
                    self.feature_model_ver,
                    emb,
                    produced_ns=self._next_event_ns(seq),
                )
        self.keyframe_depth_paths[kf_id] = depth_path
        if update_current_front:
            if self.current_kf_id != kf_id:
                self.current_detections = []
                self.current_vis_rgb_path = None
                self._clear_disambiguation()
            self.current_kf_id = kf_id
            self.current_raw_rgb_path = raw_path
            self.current_depth_path = depth_path
            self._last_kf_xyz = np.asarray(robot_mem, dtype=np.float64).copy()
            self._last_kf_yaw = float(yaw_rad)
        self._ledger_mutation_gen += 1
        self._hybrid_dirty = True
        self._retriever_dirty = True
        return kf_id, depth_path

    @staticmethod
    def _build_camera_K(depth_arr: np.ndarray, *, has_sensor_pose: bool) -> np.ndarray:
        """构造与像素工具、栅格及账本完全一致的针孔相机内参矩阵 K。"""
        h_px, w_px = int(depth_arr.shape[0]), int(depth_arr.shape[1])
        fx_px = 0.5 * float(w_px)
        cx_px = 0.5 * float(w_px - 1) if has_sensor_pose else 0.5 * float(w_px)
        cy_px = 0.5 * float(h_px - 1) if has_sensor_pose else 0.5 * float(h_px)
        return np.array(
            [[fx_px, 0.0, cx_px], [0.0, fx_px, cy_px], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def ingest_sensor_frame(
        self,
        *,
        force_keyframe: bool = False,
        run_baseline_vision: bool = False,
        active_target: str = "",
    ) -> dict[str, Any]:
        """同步更新占据栅格、表面可见性关键帧、真实净空拓扑与区域摘要。"""
        robot_mem, yaw_rad, _ = self.agent_pose()
        obs = self.sim.get_sensor_observations()
        # 无论 front 还是 surround4 均采集传感器外参，保证占据栅格、体素、账本与像素工具口径一致
        sensor_poses = capture_sensor_poses(self.sim)
        front_spec = SURROUND_VIEW_SPECS[0]
        front_xyz, front_yaw, front_cam_h, T_world_body, front_T_bc, front_has_sp = (
            self._resolve_view_pose_mem(front_spec, robot_mem, yaw_rad, sensor_poses)
        )
        rgb = self._extract_rgb_uint8(obs.get(front_spec.color_uuid))
        if rgb is None:
            rgb = self._extract_rgb_uint8(obs.get("color_sensor"))
        depth = self._validate_depth_array(obs.get(front_spec.depth_uuid))
        if depth is None:
            depth = self._validate_depth_array(obs.get("depth_sensor"))
        front_valid = bool(rgb is not None and depth is not None and rgb.shape[:2] == depth.shape[:2])

        # 先完成前视与全部侧视 RGB-D 的非空/形状/尺寸配对校验，聚合全部缺失视角并在改写任何状态前中止
        aux_views: list[
            tuple[
                SurroundViewSpec,
                np.ndarray,
                np.ndarray,
                tuple[float, float, float],
                float,
                float,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                bool,
            ]
        ] = []
        missing_views: list[str] = []
        if not front_valid:
            missing_views.append(front_spec.name)
        if self.ingest_views == "surround4":
            for vspec in SURROUND_VIEW_SPECS[1:]:
                v_rgb = self._extract_rgb_uint8(obs.get(vspec.color_uuid))
                v_depth = self._validate_depth_array(obs.get(vspec.depth_uuid))
                if v_rgb is not None and v_depth is not None and v_rgb.shape[:2] == v_depth.shape[:2]:
                    v_xyz, v_yaw, v_cam_h, T_world_view, v_T_bc, v_has_sp = (
                        self._resolve_view_pose_mem(vspec, robot_mem, yaw_rad, sensor_poses)
                    )
                    v_K = self._build_camera_K(v_depth, has_sensor_pose=v_has_sp)
                    aux_views.append(
                        (vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp)
                    )
                else:
                    missing_views.append(vspec.name)

        if not front_valid:
            self.missing_ingest_view_names.update(missing_views)
            self.incomplete_surround_frames += 1
            if self.strict_ingest_parity:
                raise StrictIngestParityError(
                    f"strict ingest missing or malformed front RGB-D observation: {missing_views}",
                    missing_views=tuple(sorted(self.missing_ingest_view_names)),
                    observed_views=tuple(sorted(self.observed_ingest_view_names)),
                    incomplete_frames=self.incomplete_surround_frames,
                )
            raise ValueError("invalid front RGB-D observation")

        if missing_views:
            self.missing_ingest_view_names.update(missing_views)
            self.incomplete_surround_frames += 1
            if self.strict_ingest_parity:
                raise StrictIngestParityError(
                    f"strict surround4 ingest missing side camera observations: {missing_views}",
                    missing_views=tuple(sorted(self.missing_ingest_view_names)),
                    observed_views=tuple(sorted(self.observed_ingest_view_names)),
                    incomplete_frames=self.incomplete_surround_frames,
                )
        assert rgb is not None and depth is not None

        if active_target:
            self.set_active_target(active_target)
        front_K = self._build_camera_K(depth, has_sensor_pose=front_has_sp)

        self.occ_grid.update(
            depth,
            front_xyz,
            front_yaw,
            camera_height_m=front_cam_h,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        for vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp in aux_views:
            self.occ_grid.update(
                v_depth,
                v_xyz,
                v_yaw,
                camera_height_m=v_cam_h,
                K=v_K,
                T_body_cam_optical=v_T_bc,
            )

        pos_arr = np.asarray(robot_mem, dtype=np.float64)
        med_depth = self._median_valid_depth(depth)
        seq = self.memory.allocate_step_seq()
        prev_zone = self.current_zone_id
        fallback_zone_id = self.memory.record_zone_observation(
            robot_mem, median_depth_m=med_depth, step_seq=seq
        )

        # 基于表面可见性与纹理覆盖率的关键帧准入（共用同一帧内参 K 与 6-DoF 外参）
        vox_q = extract_rgbd_surface_voxels(
            depth,
            T_world_body,
            voxel_m=self.texture_selector.voxel_m,
            hfov_deg=90.0,
            camera_height_m=front_cam_h,
            stride=8,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        tex_dec = self.texture_selector.evaluate_voxels(vox_q, force=False)
        promote = bool(force_keyframe or tex_dec.admit_texture)

        clr_m, sec_clr = self.occ_grid.estimate_clearance_profile(
            robot_mem, num_sectors=16, max_range_m=4.5
        )
        need_vision_anchor = bool(run_baseline_vision and self.vision_has_seg)
        promoted_kf_id: str | None = None
        recorded_obs_id: str | None = None
        recorded_depth_path: Path | None = None
        recorded_aux_views: list[
            tuple[SurroundViewSpec, str, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]
        ] = []
        if promote or need_vision_anchor:
            submap_id = str(prev_zone or fallback_zone_id or "submap_0")
            kf_id, depth_path = self._record_observation_and_keyframe(
                seq=seq,
                rgb=rgb,
                depth=depth,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=T_world_body,
                clr_m=clr_m,
                sec_clr=sec_clr,
                med_depth=med_depth,
                submap_id=submap_id,
                vox_q=vox_q,
                admit_texture=bool(tex_dec.admit_texture),
                region_hint=(prev_zone or ""),
                embed_image=True,
                view_name=front_spec.name,
                yaw_offset_deg=front_spec.yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=front_T_bc,
                has_sensor_pose=front_has_sp,
            )
            recorded_obs_id = kf_id
            recorded_depth_path = depth_path
            if promote:
                promoted_kf_id = kf_id
            for vspec, v_rgb, v_depth, v_xyz, v_yaw, v_cam_h, T_world_view, v_K, v_T_bc, v_has_sp in aux_views:
                v_vox_q = extract_rgbd_surface_voxels(
                    v_depth,
                    T_world_view,
                    voxel_m=self.texture_selector.voxel_m,
                    hfov_deg=90.0,
                    camera_height_m=v_cam_h,
                    stride=8,
                    K=v_K,
                    T_body_cam_optical=v_T_bc,
                )
                v_tex_dec = self.texture_selector.evaluate_voxels(v_vox_q, force=False)
                v_kf_id = f"{kf_id}__{vspec.name}"
                self._record_observation_and_keyframe(
                    seq=seq,
                    rgb=v_rgb,
                    depth=v_depth,
                    robot_mem=v_xyz,
                    yaw_rad=v_yaw,
                    T_world_body=T_world_view,
                    clr_m=clr_m,
                    sec_clr=sec_clr,
                    med_depth=self._median_valid_depth(v_depth),
                    submap_id=submap_id,
                    vox_q=v_vox_q,
                    admit_texture=bool(v_tex_dec.admit_texture),
                    region_hint=(prev_zone or ""),
                    embed_image=True,
                    obs_id_override=v_kf_id,
                    parent_obs_id_for_chain=kf_id,
                    parent_T_world_body=T_world_body,
                    chain_segment_id=f"surround:{kf_id}:{vspec.name}",
                    update_current_front=False,
                    view_name=vspec.name,
                    yaw_offset_deg=vspec.yaw_offset_deg,
                    cam_height_m=v_cam_h,
                    T_body_cam_optical=v_T_bc,
                    has_sensor_pose=v_has_sp,
                )
                recorded_aux_views.append((vspec, v_kf_id, v_rgb, v_depth, v_cam_h, v_K, v_T_bc))

        # 刷新近期关键帧的占据净空，使新建图墙体能够清晰暴露门洞通道
        if promoted_kf_id is not None or run_baseline_vision:
            self._refresh_recent_keyframe_clearances(max_recent=8)

        # 为纹理关键帧之间的中间帧记录轻量级运动索引
        motion_dist = (
            float("inf")
            if self._last_motion_xyz is None
            else float(np.linalg.norm(pos_arr - self._last_motion_xyz))
        )
        motion_yaw = (
            float("inf")
            if self._last_motion_xyz is None
            else abs(float(wrap_angle(yaw_rad - self._last_motion_yaw)))
        )
        if promoted_kf_id is not None or motion_dist >= 0.65 or motion_yaw >= math.radians(30.0):
            self.motion_index.append(
                MotionFrameIndex(
                    step_seq=seq,
                    xyz_mem=(round(robot_mem[0], 3), round(robot_mem[1], 3), round(robot_mem[2], 3)),
                    yaw_rad=round(yaw_rad, 3),
                    median_depth_m=round(med_depth, 2),
                    zone_id=self.current_zone_id or fallback_zone_id,
                    promoted_kf_id=promoted_kf_id,
                )
            )
            self._last_motion_xyz = pos_arr.copy()
            self._last_motion_yaw = float(yaw_rad)

        if run_baseline_vision:
            self._clear_disambiguation()
            grounded_vdets: list[GroundedDetection] = []
            vis_path: Path | None = self.current_raw_rgb_path
            if (
                self.vision_client is not None
                and self.vision_has_seg
                and recorded_obs_id is not None
            ):
                prompts = build_vision_prompts(
                    active_target or "chair", max_prompts=self.vision_max_prompts
                )
                raw_dets = self.vision_client.segment_text(
                    rgb,
                    prompts,
                    score_threshold=self.vision_score_threshold,
                    max_detections=10,
                    include_masks=True,
                    include_crop_embeddings=self.vision_has_embed,
                )
                grounded_vdets = ground_detections_with_depth(
                    raw_dets,
                    depth,
                    camera_height_m=front_cam_h,
                    K=front_K,
                    T_body_cam_optical=front_T_bc,
                )
                self.total_vision_dets += len(grounded_vdets)
                self._fuse_detections(
                    grounded_vdets,
                    recorded_obs_id,
                    seq,
                    min_score=self.vision_fuse_threshold,
                )
                if self.vision_enhance_overlay and grounded_vdets:
                    self._vis_seq += 1
                    vis_path = render_visual_enhancement_overlay(
                        rgb,
                        grounded_vdets,
                        self.frames_dir / f"vis_{self._vis_seq:04d}.png",
                        target_label=active_target,
                    )
                # 仅在四向入库模式时对右/后/左相机执行感知检测并按各自外参融合入记忆与因果账本，
                # 不覆盖 current_detections / current_kf_id，确保停前门控始终与前视传感器对齐。
                for _vspec, v_kf_id, v_rgb, v_depth, v_cam_h, v_K, v_T_bc in recorded_aux_views:
                    v_raw_dets = self.vision_client.segment_text(
                        v_rgb,
                        prompts,
                        score_threshold=self.vision_score_threshold,
                        max_detections=10,
                        include_masks=True,
                        include_crop_embeddings=self.vision_has_embed,
                    )
                    v_grounded = ground_detections_with_depth(
                        v_raw_dets,
                        v_depth,
                        camera_height_m=v_cam_h,
                        K=v_K,
                        T_body_cam_optical=v_T_bc,
                    )
                    self.total_vision_dets += len(v_grounded)
                    self._fuse_detections(
                        v_grounded,
                        v_kf_id,
                        seq,
                        min_score=self.vision_fuse_threshold,
                    )
            self.current_detections = grounded_vdets
            self.current_vis_rgb_path = vis_path

        # 同步几何与语义区域档案、延迟 Set-Cover 裁剪以及事件驱动的 VLM 摘要
        frontiers = self.occ_grid.extract_frontiers(robot_mem, max_candidates=6)
        reg_sync = self.region_memory.sync_from_scene_graph(
            robot_mem,
            active_frontiers=frontiers,
            summarizer_fn=(self.region_summarizer_fn if run_baseline_vision else None),
        )
        self.total_vlm_region_summaries += len(reg_sync.get("summarized_regions") or ())
        active_rid = reg_sync.get("current_region_id") or fallback_zone_id
        self.current_zone_id = active_rid
        cur_reg = self.region_memory.regions.get(str(active_rid))
        cur_reg_label = cur_reg.primary_label if cur_reg is not None else "open_area"
        anchor_obs = self.causal_ledger.get_observation(self._last_ledger_kf_id) if self._last_ledger_kf_id else None
        if (
            cur_reg is not None
            and cur_reg_label not in ("", "open_area", "unknown")
            and anchor_obs is not None
        ):
            prior_sig = (str(active_rid), cur_reg_label, int(cur_reg.summary_revision))
            if prior_sig not in self._recorded_region_prior_sigs:
                prior_learned_ns = self._next_event_ns(seq)
                submap_pose_rec = self.causal_ledger.resolve_submap_pose(
                    anchor_obs.submap_id, as_of_ns=prior_learned_ns
                )
                prior_pose_rev = (
                    int(submap_pose_rec.pose_revision)
                    if submap_pose_rec is not None
                    else int(self.pose_revision)
                )
                self.causal_ledger.record_reasoning_prior(
                    ReasoningPrior(
                        prior_id=f"reg_{active_rid}_{cur_reg_label}_{cur_reg.summary_revision}",
                        timestamp_ns=anchor_obs.timestamp_ns,
                        learned_ns=prior_learned_ns,
                        observation_id=anchor_obs.observation_id,
                        submap_id=anchor_obs.submap_id,
                        prior_kind="room_hypothesis",
                        label=cur_reg_label,
                        score=float(cur_reg.label_confidence),
                        rationale=str(cur_reg.detailed_description or "")[:200],
                        map_revision=0,
                        pose_revision=prior_pose_rev,
                        action_epoch=self.action_epoch,
                    )
                )
                self._recorded_region_prior_sigs.add(prior_sig)
                self._ledger_mutation_gen += 1
                self._retriever_dirty = True

        ingested_names = [front_spec.name, *(item[0].name for item in aux_views)]
        self.observed_ingest_view_names.update(ingested_names)

        return {
            "seq": seq,
            "robot_mem": [round(v, 3) for v in robot_mem],
            "yaw_deg": round(math.degrees(yaw_rad), 1),
            "zone_id": active_rid,
            "region_label": cur_reg_label,
            "zone_changed": bool(reg_sync.get("region_changed") or (prev_zone != active_rid)),
            "clearance_m": clr_m,
            "texture_admitted": tex_dec.admit_texture,
            "texture_reason": tex_dec.reason,
            "keyframe_id": self.current_kf_id,
            "promoted_keyframe": promoted_kf_id,
            "observation_id": recorded_obs_id,
            "depth_path": (str(recorded_depth_path) if recorded_depth_path is not None else None),
            "depth_scale_m_per_unit": self.depth_scale_m_per_unit,
            "ingested_views": ingested_names,
            "missing_views": missing_views,
        }

    def _target_text_embedding(self, target_label: str) -> list[float] | None:
        """按归一化目标标签缓存视觉服务的文本向量，避免每步候选生成重复请求嵌入服务。"""
        key = " ".join(str(target_label or "").strip().lower().split())
        if not key:
            return None
        if key in self._target_text_emb_cache:
            return self._target_text_emb_cache[key]
        vec: list[float] | None = None
        if self.vision_client is not None and self.vision_ok:
            embed_fn = getattr(self.vision_client, "embed_text", None)
            if embed_fn is not None:
                raw = embed_fn(key)
                if raw is not None:
                    vec = [float(v) for v in raw]
        self._target_text_emb_cache[key] = vec
        return vec

    def _precise_approach_xy(self):
        """精停 profile 返回实测站位投影回调；standard 返回 None（沿用解析退让）。"""
        if self.approach_profile not in ("strict_viewpoint", "stretch_viewpoint"):
            return None

        def _project(center_xyz, robot_xyz):
            dist_m = math.hypot(center_xyz[0] - robot_xyz[0], center_xyz[1] - robot_xyz[1])
            standoff = viewpoint_standoff_m(self.approach_profile, dist_m)
            # 远距跨房间目标（>2.2 m）超出局部 1000 格 BFS 半径，保留精停退让量的解析投影供全局寻路；
            # 进入 2.2 m 精停区后再切换为实测自由足印贴靠点，避免把跨室目标截断在当前房间或误丢弃。
            if dist_m > 2.2:
                return original_standoff_projection(center_xyz, robot_xyz, standoff)
            return self.occ_grid.nearest_approach_xy(
                robot_xyz, (center_xyz[0], center_xyz[1]),
                (robot_xyz[0] - center_xyz[0], robot_xyz[1] - center_xyz[1]),
                standoff)

        return _project

    def _tree_graph_goal_candidates(
        self, target_label: str, robot_mem: Sequence[float], target_description: str | None = None
    ) -> list[dict[str, Any]]:
        """把树图的物体命中投影为航点。类别仍用于核对已反驳的观测。"""
        embedding_text = (target_description or '').strip() or target_label
        res = self.query_world_memory(
            target_label,
            target_description=target_description,
            robot_xyz=robot_mem,
            query_embedding=self._target_text_embedding(embedding_text),
            top_k_objects=5,
            top_k_keyframes=3,
            max_l3_images=0,
        )
        self.total_tree_candidate_queries += 1
        pos = np.asarray(robot_mem, dtype=np.float64).reshape(3)
        standoff_m = min(1.0, self.stop_radius_m * 0.5)
        approach_xy = self._precise_approach_xy()
        precise = approach_xy is not None
        max_candidates = 3
        out: list[dict[str, Any]] = []
        for row in res.get("top_objects", ()):
            if len(out) >= max_candidates:
                break
            if row.get("semantic_matched", True) is not True:
                continue
            oid = str(row.get("object_id") or "").strip()
            if not oid or oid.startswith("kf:"):
                continue
            node = self.memory.graph.objects.get(oid)
            meta = self.memory._object_meta.get(oid)
            if meta is not None and (
                meta.stale
                or (node is not None and self.memory._is_object_refuted_for_query(node, meta, target_label))
            ):
                continue
            world_xyz = row.get("world_xyz")
            if world_xyz is None and node is not None:
                world_xyz = list(node.world_center_xyz)
            if world_xyz is None or len(world_xyz) < 3:
                continue
            label = str(node.label if node is not None else row.get("label") or "").strip()
            if precise:
                has_label_hit = bool(label) and label_match_score(target_label, label) > 0.0
                desc_text = str(
                    meta.description if meta is not None else row.get("description") or ""
                ).strip()
                has_desc_hit = bool(target_description) and (
                    label_match_score(target_description, f"{label} {desc_text}".strip()) > 0.0
                )
                has_retriever_sem = row.get("semantic_matched") is True and (
                    float(row.get("visual_score", 0.0) or 0.0) >= 0.05
                    or float(row.get("description_score", 0.0) or 0.0) >= 0.05
                )
                if not (has_label_hit or has_desc_hit or has_retriever_sem):
                    continue
            projection = project_object_xy(
                world_xyz, pos, standoff_m=standoff_m, approach_xy=approach_xy
            )
            if projection is None:
                continue
            (goal_x, goal_y), dist_to_obj = projection
            obj_xyz = np.asarray(world_xyz[:3], dtype=np.float64)
            goal_z = (self.memory._support_z_for_object(node) if node is not None
                      else float(obj_xyz[2]))
            out.append(
                {
                    "kind": "memory_target",
                    "object_id": oid,
                    "label": label,
                    "description": str(meta.description if meta is not None else "")[:80],
                    "spatial_context": str(meta.spatial_context if meta is not None else "")[:60],
                    "observation_count": int(meta.observation_count if meta is not None else 1),
                    "room_id": (node.room_id if node is not None else None),
                    "keyframe_id": (
                        node.anchor_keyframe_id
                        if node is not None
                        else row.get("keyframe_id")
                    ),
                    "xy": [round(goal_x, 2), round(goal_y, 2)],
                    "z": round(goal_z, 3),
                    "object_xyz": [round(float(v), 3) for v in obj_xyz],
                    "dist_m": round(dist_to_obj, 2),
                    "clearance_m": None,
                    "clearance_known": False,
                    "turn_safe": None,
                }
            )
        if not precise and len(out) < max_candidates:
            seen_kf = {str(c.get("keyframe_id") or "") for c in out}
            for kf in res.get("top_keyframes", ()):
                if len(out) >= max_candidates:
                    break
                kf_id = str(kf.get("keyframe_id") or "").strip()
                if not kf_id or kf_id in seen_kf:
                    continue
                if float(kf.get("coarse_score", 0.0) or 0.0) <= 0.0:
                    continue
                kf_pose = self.memory.graph.keyframe_poses.get(kf_id)
                if kf_pose is None:
                    continue
                pose_xyz = np.asarray(kf_pose[:3, 3], dtype=np.float64)
                if not np.all(np.isfinite(pose_xyz)):
                    continue
                seen_kf.add(kf_id)
                out.append(
                    {
                        "kind": "memory_target",
                        "object_id": f"kf:{kf_id}",
                        "label": target_label,
                        "description": "",
                        "spatial_context": "",
                        "observation_count": 1,
                        "room_id": None,
                        "keyframe_id": kf_id,
                        "xy": [round(float(pose_xyz[0]), 2), round(float(pose_xyz[1]), 2)],
                        "z": round(float(pose_xyz[2]), 3),
                        "object_xyz": [round(float(v), 3) for v in pose_xyz],
                        "dist_m": round(float(np.linalg.norm(pose_xyz - pos)), 2),
                        "clearance_m": None,
                        "clearance_known": False,
                        "turn_safe": None,
                    }
                )
        for idx, cand in enumerate(out, start=1):
            cand["id"] = f"M{idx}"
        return out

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
            and self.causal_ledger._observations
        ):
            if (target_description is None and self.active_target_description
                    and target_label.strip().casefold() == self._active_target):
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
        self, target_label: str, *, force: bool = False
    ) -> Path | None:
        robot_mem, yaw_rad, _ = self.agent_pose()
        pos_arr = np.asarray(robot_mem, dtype=np.float64)
        moved = (
            float("inf")
            if self._last_floorplan_xyz is None
            else float(np.linalg.norm(pos_arr - self._last_floorplan_xyz))
        )
        zone_changed = self._last_floorplan_zone != self.current_zone_id
        if not force and not zone_changed and moved < 0.8:
            return None
        self._map_seq += 1
        cands = self.current_candidates(target_label)
        zones = (
            self.region_memory.region_summaries(robot_mem)
            if self.region_memory.regions
            else self.memory.zone_coverage_summary(robot_mem)
        )
        objs = self.memory.l2_submap_entities(include_stale=False)["objects"]
        out_path = self.occ_grid.render_global_floorplan(
            self.frames_dir / f"floorplan_{self._map_seq:04d}.png",
            robot_mem,
            yaw_rad,
            candidates=cands,
            zones=zones,
            objects=objs,
        )
        self._last_floorplan_xyz = pos_arr.copy()
        self._last_floorplan_zone = self.current_zone_id
        self.current_floorplan_path = out_path
        return out_path

    def run_contrastive_vision(
        self,
        prompts: Sequence[str],
        *,
        active_target: str = "",
        mode: str = "disambiguate",
    ) -> tuple[list[GroundedDetection], Path | None]:
        """使用 Agent 指定的开放词汇提示词执行多标签聚类与拒答门控检测。"""
        if (
            self.vision_client is None
            or not self.vision_has_seg
            or self.current_kf_id is None
        ):
            return [], self.current_vis_rgb_path

        clean_prompts = [
            " ".join(str(p).strip().lower().split())
            for p in prompts
            if str(p or "").strip()
        ][:12]
        if not clean_prompts:
            return [], self.current_vis_rgb_path

        obs = self.sim.get_sensor_observations()
        live_depth = self._validate_depth_array(obs.get("depth_sensor"))
        live_rgb = self._extract_rgb_uint8(obs.get("color_sensor"))
        if live_depth is None:
            return [], self.current_vis_rgb_path

        robot_mem, yaw_rad, _ = self.agent_pose()
        sensor_poses = capture_sensor_poses(self.sim)
        front_spec = SURROUND_VIEW_SPECS[0]
        front_xyz, front_yaw, front_cam_h, T_world_body, front_T_bc, front_has_sp = (
            self._resolve_view_pose_mem(front_spec, robot_mem, yaw_rad, sensor_poses)
        )
        live_h, live_w = int(live_depth.shape[0]), int(live_depth.shape[1])
        expected_K = self._build_camera_K(live_depth, has_sensor_pose=front_has_sp)
        cur_obs = (
            self.causal_ledger.get_observation(self.current_kf_id)
            if self.current_kf_id is not None
            else None
        )
        cur_obs_meta = cur_obs.metadata if cur_obs is not None else {}
        cur_K_ok = False
        if (
            "K" in cur_obs_meta
            and "T_body_cam_optical" in cur_obs_meta
            and int(cur_obs_meta.get("height", -1)) == live_h
            and int(cur_obs_meta.get("width", -1)) == live_w
        ):
            cur_K_ok = bool(
                np.allclose(front_T_bc, np.asarray(cur_obs_meta["T_body_cam_optical"], dtype=np.float64), rtol=0.0, atol=1e-4)
                and np.allclose(expected_K, np.asarray(cur_obs_meta["K"], dtype=np.float64), rtol=0.0, atol=1e-4)
            )
        cur_pose_matches = (
            self.current_kf_id in self.memory.graph.keyframe_poses
            and np.allclose(
                T_world_body,
                self.memory.graph.keyframe_poses[self.current_kf_id],
                rtol=0.0,
                atol=1e-4,
            )
            and cur_K_ok
        )
        use_frozen_current = bool(
            cur_pose_matches
            and self.current_raw_rgb_path is not None
            and self.current_raw_rgb_path.is_file()
            and self.current_depth_path is not None
            and self.current_depth_path.is_file()
        )
        frozen_rgb: np.ndarray | None = None
        frozen_depth: np.ndarray | None = None
        if use_frozen_current:
            from PIL import Image

            assert self.current_raw_rgb_path is not None and self.current_depth_path is not None
            try:
                with Image.open(self.current_raw_rgb_path) as im:
                    cand_rgb = self._extract_rgb_uint8(np.asarray(im.convert("RGB"), dtype=np.uint8))
                cand_depth = load_depth_16bit_png(
                    self.current_depth_path, scale_m_per_unit=self.depth_scale_m_per_unit
                )
                if (
                    cand_rgb is None
                    or cand_depth is None
                    or cand_rgb.shape[:2] != (live_h, live_w)
                    or cand_depth.shape[:2] != (live_h, live_w)
                ):
                    use_frozen_current = False
                else:
                    frozen_rgb = cand_rgb
                    frozen_depth = cand_depth
            except (OSError, ValueError):
                use_frozen_current = False

        if not use_frozen_current and (live_rgb is None or live_rgb.shape[:2] != live_depth.shape[:2]):
            return [], self.current_vis_rgb_path

        live_clr_m: float | None = None
        live_sec_clr: np.ndarray | None = None
        live_med_depth = 3.0
        if not use_frozen_current:
            live_med_depth = self._median_valid_depth(live_depth)
            live_clr_m, live_sec_clr = self.occ_grid.estimate_clearance_profile(
                robot_mem, num_sectors=16, max_range_m=4.5
            )

        # 全部前置输入（含冻结 PNG/RGB 解码、实数深度与尺寸/清晰度预检）通过后再变更目标、清理消歧并分配步序列号
        self.set_active_target(active_target)
        self._clear_disambiguation()
        seq = self.memory.allocate_step_seq()
        if use_frozen_current:
            assert frozen_rgb is not None and frozen_depth is not None
            rgb = frozen_rgb
            depth = frozen_depth
            front_K = np.asarray(cur_obs_meta["K"], dtype=np.float64)
            front_T_bc = np.asarray(cur_obs_meta["T_body_cam_optical"], dtype=np.float64)
            front_cam_h = float(front_T_bc[2, 3])
        else:
            assert live_rgb is not None
            rgb = live_rgb
            depth = live_depth
            front_K = expected_K
            self._record_observation_and_keyframe(
                seq=seq,
                rgb=rgb,
                depth=depth,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=T_world_body,
                clr_m=live_clr_m,
                sec_clr=live_sec_clr,
                med_depth=live_med_depth,
                submap_id=str(self.current_zone_id or "submap_0"),
                embed_image=False,
                view_name=front_spec.name,
                yaw_offset_deg=front_spec.yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=front_T_bc,
                has_sensor_pose=front_has_sp,
            )

        request = self._vision_request
        source_id = self.current_kf_id
        low_thr = 0.15 if mode == "disambiguate" else self.vision_score_threshold
        raw_dets = self.vision_client.segment_text(
            rgb,
            clean_prompts,
            score_threshold=low_thr,
            max_detections=16,
            include_masks=True,
            include_crop_embeddings=self.vision_has_embed,
        )
        grounded = ground_detections_with_depth(
            raw_dets,
            depth,
            camera_height_m=front_cam_h,
            multilabel_cluster=(mode == "disambiguate"),
            abstain_threshold=self.vision_score_threshold,
            K=front_K,
            T_body_cam_optical=front_T_bc,
        )
        if self._vision_request != request or self.current_kf_id != source_id:
            return grounded, None
        self.total_vision_dets += len(grounded)
        self._fuse_detections(
            grounded,
            source_id,
            seq,
            min_score=self.vision_score_threshold,
        )
        vis_path = self.current_raw_rgb_path
        if self.vision_enhance_overlay and grounded:
            self._vis_seq += 1
            vis_path = render_visual_enhancement_overlay(
                rgb,
                grounded,
                self.frames_dir / f"vis_{self._vis_seq:04d}.png",
                target_label=active_target,
            )
        self.current_detections = grounded
        self.current_vis_rgb_path = vis_path
        if active_target:
            matched_dets = [
                g
                for g in grounded
                if not g.abstain
                and (
                    _label_strict_match(active_target, g.label)
                    or any(
                        _label_strict_match(active_target, clbl)
                        and sc >= self.vision_score_threshold
                        for clbl, sc in g.candidate_scores.items()
                    )
                )
            ]
            if matched_dets and mode == "disambiguate":
                self.latest_disambiguated_ok = True
                self.latest_disambiguated_kf = source_id
                self.latest_disambiguated_target = self._active_target
                self.latest_disambiguated_object_id = None
                self.latest_disambiguated_det_id = None
                # 仅当本帧唯一命中 1 条非 abstain 目标检测且唯一归属单实例时，写入完整消歧三元组
                if len(matched_dets) == 1:
                    only_det = matched_dets[0]
                    det_id_val = str(getattr(only_det, "det_id", "") or "").strip() or None
                    bound_oid = str(getattr(only_det, "object_id", "") or "").strip() or None
                    if bound_oid is None and source_id is not None:
                        pose_mat = self.memory.graph.keyframe_poses.get(source_id)
                        loc = getattr(only_det, "local_xyz", None)
                        if pose_mat is not None and loc is not None and len(loc) >= 3:
                            w_pt = pose_mat[:3, :3] @ np.asarray(loc[:3], dtype=np.float64) + pose_mat[:3, 3]
                            scored_objs: list[tuple[float, str]] = []
                            for oid_k, obj_k in self.memory.graph.objects.items():
                                if not _label_strict_match(active_target, obj_k.label):
                                    continue
                                meta_k = self.memory._object_meta.get(oid_k)
                                if meta_k is not None and (
                                    meta_k.stale
                                    or self.memory._is_object_refuted_for_query(obj_k, meta_k, active_target)
                                ):
                                    continue
                                dist_k = float(np.linalg.norm(np.asarray(obj_k.world_center_xyz, dtype=np.float64) - w_pt))
                                if dist_k <= 0.75:
                                    scored_objs.append((dist_k, oid_k))
                            scored_objs.sort(key=lambda pair: pair[0])
                            if len(scored_objs) == 1 or (
                                len(scored_objs) >= 2 and (scored_objs[1][0] - scored_objs[0][0]) >= 0.25
                            ):
                                bound_oid = scored_objs[0][1]
                    if bound_oid is not None and det_id_val is not None:
                        self.latest_disambiguated_object_id = bound_oid
                        self.latest_disambiguated_det_id = det_id_val
        return grounded, vis_path

    @staticmethod
    def _validate_nonneg_int(val: Any, name: str) -> int | None:
        """在公开前缀入口处严格校验可选非负整数（仅未传参返回 None；显式传入 None/bool/浮点/字符串一律拒止）。"""
        if val is _UNSET:
            return None
        if val is None or isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        ival = int(val)
        if ival < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {ival}")
        return ival

    def _causal_prefix_bounds(
        self,
        *,
        as_of_ns: Any = _UNSET,
        pose_revision: Any = _UNSET,
    ) -> tuple[int, int]:
        """解析严格的因果前缀边界（锁定 rev=0 与未来时刻检查，拒绝未发布修订与类型截断）。"""
        req_ns = self._validate_nonneg_int(as_of_ns, "as_of_ns")
        req_rev = self._validate_nonneg_int(pose_revision, "pose_revision")
        max_seen_ns = int(self._last_ledger_ts_ns)
        belief_events = getattr(self.causal_ledger, "_belief_events", None)
        if isinstance(belief_events, dict) and belief_events:
            max_seen_ns = max(
                max_seen_ns,
                max(int(ev.event_ns) for ev in belief_events.values()),
            )
        if req_rev is not None:
            published_revs = {
                int(rev.pose_revision)
                for history in self.causal_ledger._submap_revisions.values()
                for rev in history
            }
            if req_rev > int(self.pose_revision) or (
                req_rev > 0 and req_rev not in self._revision_cutoff_ns and req_rev not in published_revs
            ):
                raise ValueError(
                    f"unpublished pose_revision={req_rev} (current={self.pose_revision})"
                )

        if req_ns is not None:
            if req_ns > max_seen_ns:
                raise ValueError(f"future as_of_ns={req_ns} exceeds ledger clock {max_seen_ns}")
            eff_ns = req_ns
        elif req_rev is not None:
            if req_rev in self._revision_cutoff_ns:
                eff_ns = min(max_seen_ns, int(self._revision_cutoff_ns[req_rev]))
            else:
                next_pub = min(
                    (
                        int(rev.published_ns)
                        for history in self.causal_ledger._submap_revisions.values()
                        for rev in history
                        if int(rev.pose_revision) > req_rev
                    ),
                    default=None,
                )
                if next_pub is not None:
                    eff_ns = min(max_seen_ns, max(0, next_pub - 1))
                else:
                    rev_update_ts = max(
                        (
                            int(rev.published_ns)
                            for history in self.causal_ledger._submap_revisions.values()
                            for rev in history
                            if int(rev.pose_revision) == req_rev and rev.source == "pose_revision_update"
                        ),
                        default=None,
                    )
                    if rev_update_ts is not None:
                        eff_ns = min(max_seen_ns, rev_update_ts)
                    else:
                        # 含空账本首查 pose_revision=0 时也锁定截止时间 0，防止后续摄入引发漂移
                        if req_rev == 0:
                            self._revision_cutoff_ns[0] = max_seen_ns
                        eff_ns = max_seen_ns
        else:
            eff_ns = max_seen_ns

        if req_rev is not None:
            eff_rev = req_rev
        elif req_ns is not None:
            eff_rev = max(
                (
                    int(rev.pose_revision)
                    for history in self.causal_ledger._submap_revisions.values()
                    for rev in history
                    if int(rev.published_ns) <= eff_ns
                ),
                default=0,
            )
        else:
            eff_rev = int(self.pose_revision)
        return eff_ns, eff_rev

    def _current_topology_sig(self) -> tuple[Any, ...]:
        """提取当前记忆图中门洞与楼梯拓扑签名，用于干净缓存下的待发布变更检测。"""
        doors = tuple(
            (
                str(d.room_a),
                str(d.room_b),
                tuple(round(float(v), 4) for v in (getattr(d, "gateway_xyz", None) or ())),
                tuple(str(k) for k in (getattr(d, "bottleneck_anchor_ids", None) or ())),
            )
            for d in self.memory.graph.doorways
        )
        stairs = tuple(
            (
                str(s.edge_id),
                str(s.from_floor),
                str(s.to_floor),
                tuple(str(k) for k in (getattr(s, "keyframe_ids", None) or ())),
            )
            for s in self.memory.graph.stairs
        )
        return (doors, stairs)

    def _attach_prefix_safe_skeleton(
        self,
        hybrid_store: HybridSceneStore,
        *,
        graph: KeyframeSceneGraph | None = None,
    ) -> bool:
        """仅挂载端点与源观测全部落入当前 ``hybrid_store`` 前缀内的门洞与楼梯骨架边。"""
        src_graph = graph if graph is not None else self.memory.graph
        visible_obs = set(hybrid_store.anchor_submaps.keys())
        safe_doors = [
            door
            for door in src_graph.doorways
            if getattr(door, "bottleneck_anchor_ids", None)
            and set(door.bottleneck_anchor_ids).issubset(visible_obs)
        ]
        safe_stairs = [
            stair
            for stair in src_graph.stairs
            if getattr(stair, "keyframe_ids", None)
            and set(stair.keyframe_ids).issubset(visible_obs)
        ]

        class _PrefixSkeletonProxy:
            def __init__(self, doorways: list[Any], stairs: list[Any]) -> None:
                self.doorways = doorways
                self.stairs = stairs

        # 即使当前前缀下门洞或楼梯为空，也必须调用 attach_scene_graph_skeleton 清理已失效的历史骨架边
        before_skel = tuple(
            copy.deepcopy(e)
            for e in hybrid_store.skeleton_edges
            if getattr(e, "relation", None) in ("stair_link", "doorway_pass")
        )
        hybrid_store.attach_scene_graph_skeleton(_PrefixSkeletonProxy(safe_doors, safe_stairs))
        after_skel = tuple(
            e
            for e in hybrid_store.skeleton_edges
            if getattr(e, "relation", None) in ("stair_link", "doorway_pass")
        )
        return before_skel != after_skel

    def _record_skeleton_snapshot(
        self,
        hybrid_store: HybridSceneStore | None,
        *,
        ts_ns: int,
        pose_revision: int,
    ) -> None:
        """按因果时刻与修订号记录已同步骨架边快照，供隔离历史前缀回放无未来泄漏地恢复门洞与楼梯。"""
        if hybrid_store is None:
            return
        edges = tuple(
            copy.deepcopy(e)
            for e in hybrid_store.skeleton_edges
            if getattr(e, "relation", None) in ("stair_link", "doorway_pass")
        )
        if not self._skeleton_history and not edges:
            return
        if self._skeleton_history and self._skeleton_history[-1][2] == edges:
            return
        self._skeleton_history.append((int(ts_ns), int(pose_revision), edges))

    @staticmethod
    def _capture_local_update_meta(
        hybrid_store: HybridSceneStore | None,
        upd_map: Mapping[str, tuple[str, list[float]]],
    ) -> dict[str, tuple[Any, ...]]:
        """记录局部修正目标实体的稳定跨重聚类描述符（子图、锚帧、类别与锚系初始中心）。"""
        meta: dict[str, tuple[Any, ...]] = {}
        if hybrid_store is None:
            return meta
        planes_by_id = {p.plane_id: p for p in hybrid_store.planar_patches}
        objs_by_id = {o.object_id: o for o in hybrid_store.objects}
        for nid in upd_map:
            if not nid.startswith("geom:"):
                continue
            raw_id = nid.split(":", 1)[1]
            if raw_id in planes_by_id:
                p = planes_by_id[raw_id]
                meta[nid] = (
                    "plane",
                    str(p.submap_id),
                    str(p.anchor_observation_id),
                    str(p.plane_kind),
                    tuple(float(v) for v in p.center_anchor_xyz),
                )
            elif raw_id in objs_by_id:
                o = objs_by_id[raw_id]
                meta[nid] = (
                    "obj",
                    str(o.submap_id),
                    str(o.anchor_observation_id),
                    str(o.geometric_category),
                    tuple(float(v) for v in o.center_anchor_xyz),
                )
        return meta

    @staticmethod
    def _resolve_local_target_nid(
        nid: str,
        desc_map: Mapping[str, tuple[Any, ...]],
        hybrid_store: HybridSceneStore | None,
        retriever: TreeGraphRetriever,
    ) -> str | None:
        """按稳定几何描述符解析 ``geom:*`` 重聚类后的实体 ID；非匹配实体不误套旧局部修正。"""
        if not nid.startswith("geom:"):
            return nid if (nid in retriever.graph._nodes and nid in retriever.voxel_index._entities) else None
        desc = desc_map.get(nid)
        if desc is None or hybrid_store is None:
            return None
        kind, sid, anchor_id, cat, orig_ctr = desc
        pool = hybrid_store.planar_patches if kind == "plane" else hybrid_store.objects
        orig_arr = np.asarray(orig_ctr, dtype=np.float64)
        matches: list[tuple[float, str]] = []
        for rec in pool:
            rec_cat = str(rec.plane_kind if kind == "plane" else rec.geometric_category)
            if str(rec.submap_id) != sid or str(rec.anchor_observation_id) != anchor_id or rec_cat != cat:
                continue
            cand_id = f"geom:{rec.plane_id if kind == 'plane' else rec.object_id}"
            if cand_id not in retriever.graph._nodes or cand_id not in retriever.voxel_index._entities:
                continue
            dist = float(np.linalg.norm(np.asarray(rec.center_anchor_xyz, dtype=np.float64) - orig_arr))
            if dist <= 0.75:
                matches.append((dist, cand_id))
        if len(matches) != 1:
            return None
        return matches[0][1]

    def _latest_entity_evidence_ns(
        self,
        nid: str,
        hybrid_store: HybridSceneStore | None,
        max_ns: int | None,
    ) -> int:
        """返回实体的最新观测/证据时间戳，阻止早期局部修正覆写后来同实体新关键帧实测。"""
        if nid.startswith("inst:"):
            raw_iid = nid.split(":", 1)[1]
            return max(
                (
                    int(lk.learned_ns)
                    for lk in self.causal_ledger._instance_links.values()
                    if lk.instance_id == raw_iid
                    and lk.existence_status == "observed"
                    and (max_ns is None or int(lk.learned_ns) <= int(max_ns))
                ),
                default=0,
            )
        if nid.startswith("geom:") and hybrid_store is not None:
            raw_id = nid.split(":", 1)[1]
            src_obs: tuple[str, ...] = ()
            for p in hybrid_store.planar_patches:
                if p.plane_id == raw_id:
                    src_obs = tuple(p.source_observation_ids) or (p.anchor_observation_id,)
                    break
            else:
                for o in hybrid_store.objects:
                    if o.object_id == raw_id:
                        src_obs = tuple(o.observation_ids) or (o.anchor_observation_id,)
                        break
            return max(
                (
                    int(self.causal_ledger._observations[oid].timestamp_ns)
                    for oid in src_obs
                    if oid in self.causal_ledger._observations
                    and (max_ns is None or int(self.causal_ledger._observations[oid].timestamp_ns) <= int(max_ns))
                ),
                default=0,
            )
        return 0

    def _replay_local_updates(
        self,
        retriever: TreeGraphRetriever,
        *,
        hybrid_store: HybridSceneStore | None = None,
        max_ns: int | None = None,
        max_rev: int | None = None,
        skip_nids: set[str] | frozenset[str] = (),
        force_ts_ns: int | None = None,
        force_rev: int | None = None,
    ) -> None:
        """按稳定实体与观测版本重放局部修正，绝不以旧修覆写更新的关键帧实测。"""
        # 归并到最新未过时修正，避免历史修正覆盖后来同实体新观测
        latest_by_nid: dict[str, tuple[int, int, tuple[str, Any]]] = {}
        for upd_ts, upd_rev, upd_map, desc_map in self._applied_local_updates:
            if max_ns is not None and int(upd_ts) > int(max_ns):
                continue
            if max_rev is not None and int(upd_rev) > int(max_rev):
                continue
            for nid, upd in upd_map.items():
                target_nid = self._resolve_local_target_nid(nid, desc_map, hybrid_store, retriever)
                if target_nid is None or target_nid in skip_nids:
                    continue
                latest_ev_ns = self._latest_entity_evidence_ns(target_nid, hybrid_store, max_ns)
                if latest_ev_ns > int(upd_ts):
                    # 该实体在本次局部修正之后已有更新的实测帧/语义链接，禁止旧修覆新
                    continue
                node = retriever.graph._nodes[target_nid]
                snap = node.resolve_snapshot(as_of_ns=max_ns, pose_revision=max_rev)
                base_ns = int(snap.ts_ns) if snap is not None else int(node.created_ns)
                eff_ts = max(int(upd_ts), base_ns)
                if force_ts_ns is not None:
                    eff_ts = max(eff_ts, int(force_ts_ns))
                if max_ns is not None and eff_ts > int(max_ns):
                    continue
                eff_rev = int(force_rev) if force_rev is not None else int(upd_rev)
                latest_by_nid[target_nid] = (eff_ts, eff_rev, (upd[0], upd[1]))

        grouped_by_batch: dict[tuple[int, int], dict[str, tuple[str, Any]]] = {}
        for target_nid, (eff_ts, eff_rev, upd_pair) in latest_by_nid.items():
            grouped_by_batch.setdefault((eff_ts, eff_rev), {})[target_nid] = upd_pair
        for (eff_ts, eff_rev), batch_map in sorted(grouped_by_batch.items()):
            retriever.on_loop_closure(
                {},
                published_ns=eff_ts,
                non_rigid_local_updates=batch_map,
                batch_pose_revision=eff_rev,
            )

    def _build_isolated_prefix_retriever(
        self, eff_ns: int, eff_rev: int
    ) -> tuple[TreeGraphRetriever, dict[str, Any]]:
        """构造完全隔离的历史因果前缀检索器与快照，含前缀内局部修正但不读写实时状态。"""
        prefix = self.causal_ledger.query_prefix(as_of_ns=eff_ns, pose_revision=eff_rev)
        max_obs_ts = max(
            (int(o["timestamp_ns"]) for o in prefix.get("observations", ())),
            default=eff_ns,
        )
        temp_hybrid = HybridSceneStore.build_from_causal_ledger(
            self.causal_ledger,
            as_of_ns=eff_ns,
            pose_revision=eff_rev,
            published_ns=min(int(eff_ns), int(max_obs_ts)),
            stride=16,
            tolerate_invalid_frames=True,
        )
        # 仅恢复 (ts <= eff_ns, rev <= eff_rev) 时刻已同步过的因果骨架边，不读取未来拓扑边
        visible_obs = set(temp_hybrid.anchor_submaps.keys())
        matched_snap: tuple[int, int, tuple[Any, ...]] | None = None
        for s_ts, s_rev, s_edges in self._skeleton_history:
            if s_ts <= eff_ns and s_rev <= eff_rev:
                matched_snap = (int(s_ts), int(s_rev), s_edges)
        skel_pub_ns: int | None = None
        skel_pub_rev: int | None = None
        if matched_snap is not None:
            skel_pub_ns, skel_pub_rev, snap_edges = matched_snap
            kept_skel = [
                copy.deepcopy(e)
                for e in snap_edges
                if e.anchor_observation_id in visible_obs
                and (e.end_anchor_observation_id is None or e.end_anchor_observation_id in visible_obs)
                and set(e.source_observation_ids).issubset(visible_obs)
            ]
            temp_hybrid.skeleton_edges = [
                e for e in temp_hybrid.skeleton_edges if getattr(e, "relation", None) not in ("stair_link", "doorway_pass")
            ] + kept_skel
        temp_ret = TreeGraphRetriever()
        temp_ret.sync_from_sources(
            self.causal_ledger,
            hybrid_store=temp_hybrid,
            hybrid_published_ns=temp_hybrid.published_ns,
            skeleton_published_ns=skel_pub_ns,
            skeleton_pose_revision=skel_pub_rev,
            as_of_ns=eff_ns,
            pose_revision=eff_rev,
        )
        self._replay_local_updates(
            temp_ret,
            hybrid_store=temp_hybrid,
            max_ns=eff_ns,
            max_rev=eff_rev,
        )
        return temp_ret, prefix

    @staticmethod
    def _prefix_region_hints_and_coverage(
        prefix: Mapping[str, Any], query_text: str
    ) -> tuple[tuple[str, ...], list[dict[str, Any]]]:
        """严格从因果账本前缀恢复区域提示与覆盖摘要，避免泄漏未来区域先验。"""
        obs_by_submap: dict[str, int] = {}
        obs_room_label: dict[str, str] = {}
        for obs_row in prefix.get("observations") or ():
            sid = str(obs_row.get("submap_id") or "").strip()
            if not sid:
                continue
            obs_by_submap[sid] = obs_by_submap.get(sid, 0) + 1
            meta = obs_row.get("metadata") or {}
            rl = str(meta.get("room_label") or "").strip()
            if rl and rl not in ("open_area", "unknown"):
                obs_room_label[sid] = rl

        latest_prior_by_submap: dict[str, tuple[int, str, float]] = {}
        for prior in prefix.get("reasoning_priors") or ():
            if prior.get("prior_kind") != "room_hypothesis":
                continue
            sid = str(prior.get("submap_id") or "").strip()
            lbl = str(prior.get("label") or "").strip()
            if not sid or not lbl or lbl in ("open_area", "unknown"):
                continue
            learned = int(prior.get("learned_ns", 0))
            prev = latest_prior_by_submap.get(sid)
            if prev is None or learned >= prev[0]:
                latest_prior_by_submap[sid] = (learned, lbl, float(prior.get("score", 0.5)))

        zone_cov: list[dict[str, Any]] = []
        cand_labels: list[str] = []
        for sid in sorted(obs_by_submap.keys() | latest_prior_by_submap.keys()):
            prior_info = latest_prior_by_submap.get(sid)
            lbl = prior_info[1] if prior_info is not None else obs_room_label.get(sid, "open_area")
            if lbl not in ("", "open_area", "unknown") and lbl not in cand_labels:
                cand_labels.append(lbl)
            zone_cov.append(
                {
                    "zone_id": sid,
                    "label": lbl,
                    "observation_count": obs_by_submap.get(sid, 0),
                }
            )
        q_tokens = {tok for tok in query_text.lower().replace("_", " ").split() if len(tok) >= 2}
        matched_hints: list[str] = []
        if q_tokens:
            for lbl in cand_labels:
                lbl_tokens = set(lbl.lower().replace("_", " ").split())
                if q_tokens & lbl_tokens:
                    matched_hints.append(lbl)
        return tuple(matched_hints[:2]), zone_cov

    def sync_tree_graph_retriever(
        self,
        *,
        as_of_ns: Any = _UNSET,
        pose_revision: Any = _UNSET,
        rebuild_hybrid: bool = True,
    ) -> dict[str, int]:
        """将因果账本与混合存储同步至实时 ``TreeGraphRetriever``（严格禁止回退到历史前缀）。"""
        if self.tree_retriever is None:
            return {"observations": 0, "appearance_added": 0, "tree_nodes": 0, "graph_nodes": 0, "graph_edges": 0}
        req_ns = self._validate_nonneg_int(as_of_ns, "as_of_ns")
        req_rev = self._validate_nonneg_int(pose_revision, "pose_revision")
        if req_ns is not None and int(req_ns) < int(self._last_ledger_ts_ns):
            raise ValueError(
                f"sync_tree_graph_retriever does not allow past as_of_ns={req_ns} < {self._last_ledger_ts_ns}"
            )
        if req_rev is not None and int(req_rev) < int(self.pose_revision):
            raise ValueError(
                f"sync_tree_graph_retriever does not allow past pose_revision={req_rev} < {self.pose_revision}"
            )
        eff_ns, eff_rev = self._causal_prefix_bounds(as_of_ns=as_of_ns, pose_revision=pose_revision)
        rebuilt_hybrid = False
        skel_changed = False
        if rebuild_hybrid and self._hybrid_dirty and self.causal_ledger._observations:
            max_obs_ts = max(
                (
                    int(o.timestamp_ns)
                    for o in self.causal_ledger._observations.values()
                    if int(o.timestamp_ns) <= eff_ns
                ),
                default=eff_ns,
            )
            self.hybrid_store = HybridSceneStore.build_from_causal_ledger(
                self.causal_ledger,
                as_of_ns=eff_ns,
                pose_revision=eff_rev,
                published_ns=min(int(eff_ns), int(max_obs_ts)),
                stride=16,
                tolerate_invalid_frames=True,
            )
            skel_changed = self._attach_prefix_safe_skeleton(self.hybrid_store, graph=self.memory.graph)
            self._hybrid_dirty = False
            rebuilt_hybrid = True
        elif self.hybrid_store is not None:
            skel_changed = bool(self._attach_prefix_safe_skeleton(self.hybrid_store, graph=self.memory.graph))

        # 实时拓扑变更先冻结新骨架边并分配独立于几何 published_ns 的骨架发布时间，绝不覆写既有局部几何修正
        topo_sig_now = self._current_topology_sig()
        topo_sig_changed = topo_sig_now != self._synced_topology_sig
        skel_pub_ns: int | None = None
        skel_pub_rev: int | None = None
        topo_updated = False
        if self.hybrid_store is not None:
            cur_skel = tuple(
                e
                for e in self.hybrid_store.skeleton_edges
                if getattr(e, "relation", None) in ("stair_link", "doorway_pass")
            )
            latest_hist_skel = self._skeleton_history[-1][2] if self._skeleton_history else ()
            if (
                (skel_changed or cur_skel != latest_hist_skel or topo_sig_changed)
                and as_of_ns is _UNSET
                and pose_revision is _UNSET
            ):
                snap_ts = self._next_event_ns(self.memory.allocate_step_seq())
                eff_ns = snap_ts
                skel_pub_ns = snap_ts
                skel_pub_rev = eff_rev
                topo_updated = True
                self._record_skeleton_snapshot(self.hybrid_store, ts_ns=snap_ts, pose_revision=eff_rev)
            else:
                self._record_skeleton_snapshot(self.hybrid_store, ts_ns=eff_ns, pose_revision=eff_rev)
                if self._skeleton_history:
                    skel_pub_ns = int(self._skeleton_history[-1][0])
                    skel_pub_rev = int(self._skeleton_history[-1][1])

        if rebuilt_hybrid:
            # 全前缀聚类可能重排 geom_* ID；保留外观向量缓存（零重算）与 delta 流并原子重建图/树索引
            prev_app = self.tree_retriever.appearance_index
            prev_stream = self.tree_retriever.delta_stream
            fresh_ret = TreeGraphRetriever(delta_stream=prev_stream)
            fresh_ret.appearance_index = prev_app
            self.tree_retriever = fresh_ret
        live_sig_now = (self._ledger_mutation_gen, self.pose_revision)
        skeleton_only = bool(
            not rebuilt_hybrid
            and not self._retriever_dirty
            and self._synced_live_state == live_sig_now
            and topo_updated
        )
        stats = self.tree_retriever.sync_from_sources(
            self.causal_ledger,
            hybrid_store=self.hybrid_store,
            hybrid_published_ns=(self.hybrid_store.published_ns if self.hybrid_store is not None else None),
            skeleton_published_ns=skel_pub_ns,
            skeleton_pose_revision=skel_pub_rev,
            skeleton_only=skeleton_only,
            as_of_ns=eff_ns,
            pose_revision=eff_rev,
        )
        if not skeleton_only and self._applied_local_updates:
            self._replay_local_updates(
                self.tree_retriever,
                hybrid_store=self.hybrid_store,
                max_ns=eff_ns,
                max_rev=eff_rev,
            )
        if not self._hybrid_dirty:
            self._retriever_dirty = False
            self._synced_live_state = (self._ledger_mutation_gen, self.pose_revision)
            self._synced_topology_sig = topo_sig_now
        return stats

    def reproject_pose_revision(
        self,
        submap_poses: Mapping[str, np.ndarray],
        *,
        pose_revision: int,
        published_ns: int | None = None,
        non_rigid_local_updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """基于深拷贝沙箱整批推演并原子提交单调递增的 ``pose_revision``，任何中途失败均零残留回滚。"""
        rev_int = int(pose_revision)
        if rev_int <= self.pose_revision:
            raise ValueError(
                f"pose_revision must increase monotonically: {rev_int} <= {self.pose_revision}"
            )
        if not submap_poses:
            raise ValueError("submap_poses must not be empty")
        if non_rigid_local_updates and (self.memory_backend != "tree_graph" or self.tree_retriever is None):
            raise ValueError("non_rigid_local_updates requires memory_backend='tree_graph'")
        clean_poses: dict[str, np.ndarray] = {}
        for sid, mat in submap_poses.items():
            sid_str = str(sid).strip()
            if not sid_str:
                raise ValueError("submap_id must be a non-empty string")
            clean_poses[sid_str] = validate_rigid_pose(mat).copy()
        min_ts_exclusive = max(int(self._last_ledger_ts_ns), int(self._last_delta_emit_ns))
        if published_ns is not None:
            if isinstance(published_ns, bool) or not isinstance(published_ns, int) or published_ns < 0:
                raise ValueError("published_ns must be a nonnegative integer")
            ts_ns = int(published_ns)
            if ts_ns <= min_ts_exclusive:
                raise ValueError(
                    f"published_ns must advance strictly beyond ledger/delta clock: {ts_ns} <= {min_ts_exclusive}"
                )
        else:
            seq_peek = self.memory._next_step_seq
            ts_ns = max(
                min_ts_exclusive + 1,
                seq_peek * 1_000_000_000,
            )

        clean_local_updates: dict[str, tuple[str, list[float]]] = {}
        if non_rigid_local_updates:
            for nid, upd in non_rigid_local_updates.items():
                if not isinstance(upd, (tuple, list)) or len(upd) not in (2, 3):
                    raise ValueError(f"invalid non_rigid_local_update entry for {nid!r}: {upd!r}")
                if len(upd) == 3 and int(upd[2]) != ts_ns:
                    raise ValueError(
                        f"non_rigid_local_updates timestamp {upd[2]} must match batch published_ns={ts_ns}"
                    )
                pt_arr = np.asarray(upd[1], dtype=np.float64).reshape(3)
                if not np.all(np.isfinite(pt_arr)):
                    raise ValueError(f"non-finite local update coordinates for {nid!r}")
                clean_local_updates[str(nid)] = (str(upd[0]).strip(), pt_arr.tolist())

        # 全流程沙箱演练：依次在拷贝上完成账本发布、memory.sync_poses、骨架挂载、混合库重投影与树图局部更新
        staged_ledger = copy.deepcopy(self.causal_ledger)
        for sid_str, T_ws in clean_poses.items():
            staged_ledger.publish_submap_pose(
                sid_str,
                rev_int,
                T_ws,
                published_ns=ts_ns,
                source="pose_revision_update",
            )

        staged_memory = copy.deepcopy(self.memory)
        updated_kf_poses: dict[str, np.ndarray] = {}
        for obs_rec in staged_ledger._observations.values():
            T_ws = clean_poses.get(obs_rec.submap_id)
            if T_ws is not None and obs_rec.observation_id in staged_memory.graph.keyframe_poses:
                updated_kf_poses[obs_rec.observation_id] = T_ws @ obs_rec.T_submap_obs
        if updated_kf_poses:
            staged_memory.sync_poses(updated_kf_poses)

        prev_hybrid = self.hybrid_store
        pre_rebuild_desc_meta = (
            self._capture_local_update_meta(prev_hybrid, clean_local_updates)
            if (clean_local_updates and prev_hybrid is not None)
            else {}
        )
        staged_hybrid: HybridSceneStore | None = None
        staged_ret: TreeGraphRetriever | None = None
        prev_stream = self.tree_retriever.delta_stream if self.tree_retriever is not None else None
        live_app = self.tree_retriever.appearance_index if self.tree_retriever is not None else None
        if self.memory_backend == "tree_graph":
            if self._hybrid_dirty and staged_ledger._observations:
                max_obs_ts = max(
                    (
                        int(o.timestamp_ns)
                        for o in staged_ledger._observations.values()
                        if int(o.timestamp_ns) <= ts_ns
                    ),
                    default=ts_ns,
                )
                staged_hybrid = HybridSceneStore.build_from_causal_ledger(
                    staged_ledger,
                    as_of_ns=ts_ns,
                    pose_revision=rev_int,
                    published_ns=min(int(ts_ns), int(max_obs_ts)),
                    stride=16,
                    tolerate_invalid_frames=True,
                )
                staged_skel_changed = self._attach_prefix_safe_skeleton(staged_hybrid, graph=staged_memory.graph)
            elif self.hybrid_store is not None:
                staged_hybrid = copy.deepcopy(self.hybrid_store)
                if staged_hybrid.anchor_poses_world:
                    staged_hybrid.reproject_from_ledger(
                        staged_ledger, as_of_ns=ts_ns, pose_revision=rev_int
                    )
                staged_skel_changed = self._attach_prefix_safe_skeleton(staged_hybrid, graph=staged_memory.graph)
            else:
                staged_skel_changed = False

            if self.tree_retriever is not None:
                rebuilt_in_stage = bool(self._hybrid_dirty and staged_ledger._observations)
                if rebuilt_in_stage:
                    staged_ret = TreeGraphRetriever(delta_stream=copy.deepcopy(prev_stream))
                    staged_ret.appearance_index = copy.deepcopy(live_app)  # type: ignore[assignment]
                else:
                    staged_ret = copy.deepcopy(self.tree_retriever)
                if staged_skel_changed:
                    st_skel_ns: int | None = ts_ns
                    st_skel_rev: int | None = rev_int
                elif self._skeleton_history:
                    st_skel_ns = int(self._skeleton_history[-1][0])
                    st_skel_rev = int(self._skeleton_history[-1][1])
                else:
                    st_skel_ns = None
                    st_skel_rev = None
                staged_ret.sync_from_sources(
                    staged_ledger,
                    hybrid_store=staged_hybrid,
                    hybrid_published_ns=(
                        staged_hybrid.published_ns if staged_hybrid is not None else None
                    ),
                    skeleton_published_ns=st_skel_ns,
                    skeleton_pose_revision=st_skel_rev,
                    as_of_ns=ts_ns,
                    pose_revision=rev_int,
                )
                applied_clean_updates: dict[str, tuple[str, list[float]]] = {}
                if clean_local_updates:
                    for nid, upd_pair in clean_local_updates.items():
                        if nid.startswith("geom:"):
                            if nid not in pre_rebuild_desc_meta:
                                raise ValueError(f"missing pre-rebuild descriptor for local update target: {nid}")
                            resolved_nid = self._resolve_local_target_nid(
                                nid, pre_rebuild_desc_meta, staged_hybrid, staged_ret
                            )
                            if resolved_nid is None:
                                raise ValueError(f"local anchor target missing or ambiguous after rebuild: {nid}")
                        else:
                            resolved_nid = nid
                            if resolved_nid not in staged_ret.graph._nodes or resolved_nid not in staged_ret.voxel_index._entities:
                                raise KeyError(resolved_nid)
                        if resolved_nid in applied_clean_updates:
                            raise ValueError(f"many-to-one local anchor collision on {resolved_nid}")
                        if self._latest_entity_evidence_ns(resolved_nid, staged_hybrid, None) > ts_ns:
                            raise ValueError(f"local anchor update preceded newer entity evidence: {resolved_nid}")
                        applied_clean_updates[resolved_nid] = upd_pair
                if self._applied_local_updates:
                    self._replay_local_updates(
                        staged_ret,
                        hybrid_store=staged_hybrid,
                        max_ns=ts_ns,
                        max_rev=rev_int,
                        skip_nids=set(applied_clean_updates.keys()),
                        force_ts_ns=(None if rebuilt_in_stage else ts_ns),
                        force_rev=(None if rebuilt_in_stage else rev_int),
                    )
                if applied_clean_updates:
                    staged_ret.on_loop_closure(
                        {},
                        published_ns=ts_ns,
                        non_rigid_local_updates=applied_clean_updates,
                        batch_pose_revision=rev_int,
                    )

        # 沙箱推演全部通过，一次性原子提交全部分量并原地回写原 memory / ObjectNode / appearance_index 保持外部持有引用与只读分片
        if published_ns is None:
            staged_memory.allocate_step_seq()
        self.causal_ledger = staged_ledger
        prev_objects = self.memory.graph.objects
        for oid, new_node in staged_memory.graph.objects.items():
            old_node = prev_objects.get(oid)
            if old_node is not None and old_node is not new_node:
                old_node.__dict__.update(new_node.__dict__)
                staged_memory.graph.objects[oid] = old_node
        self.memory.graph.__dict__.update(staged_memory.graph.__dict__)
        staged_memory.graph = self.memory.graph
        self.memory.__dict__.update(staged_memory.__dict__)
        self.region_memory.memory = self.memory
        prev_ledger_ts = int(self._last_ledger_ts_ns)
        self._last_ledger_ts_ns = max(self._last_ledger_ts_ns, ts_ns)
        self._submap_poses_world.update(clean_poses)
        self.pose_revision = rev_int
        if rev_int > 0 and 0 not in self._revision_cutoff_ns:
            self._revision_cutoff_ns[0] = prev_ledger_ts
        self._revision_cutoff_ns[rev_int] = ts_ns
        self._ledger_mutation_gen += 1

        if self.memory_backend == "tree_graph":
            self.hybrid_store = staged_hybrid
            if staged_hybrid is not None:
                self._record_skeleton_snapshot(staged_hybrid, ts_ns=ts_ns, pose_revision=rev_int)
            if staged_hybrid is not None or not self.causal_ledger._observations:
                self._hybrid_dirty = False
            if staged_ret is not None:
                if live_app is not None:
                    live_app.__dict__.update(staged_ret.appearance_index.__dict__)
                    staged_ret.appearance_index = live_app
                if prev_stream is not None:
                    staged_ret.delta_stream = prev_stream
                self.tree_retriever = staged_ret
                self._retriever_dirty = False
                self._synced_live_state = (self._ledger_mutation_gen, self.pose_revision)
                self._synced_topology_sig = self._current_topology_sig()
        if clean_local_updates and applied_clean_updates:
            desc_meta = self._capture_local_update_meta(staged_hybrid, applied_clean_updates)
            self._applied_local_updates.append((ts_ns, rev_int, copy.deepcopy(applied_clean_updates), desc_meta))

        return {
            "pose_revision": self.pose_revision,
            "as_of_ns": ts_ns,
            "appearance_recompute_count": (
                self.tree_retriever.appearance_index.recompute_count
                if self.tree_retriever is not None
                else 0
            ),
        }

    @staticmethod
    def _deferred_query_matches(query: str, label: str, d_query: str) -> bool:
        """判断延迟扫描发现记录的标签或检索词是否与当前查询语义匹配（空查询不泛化召回）。"""
        q_str = str(query or "").strip()
        if not q_str:
            return False
        q_tokens = {tok for tok in q_str.lower().replace("_", " ").split() if len(tok) >= 2}
        lbl = str(label or "").strip()
        dq = str(d_query or "").strip()
        lbl_tokens = set(lbl.lower().replace("_", " ").split())
        dq_tokens = set(dq.lower().replace("_", " ").split())
        return bool(
            (q_tokens and (q_tokens <= lbl_tokens or (q_tokens & lbl_tokens) or q_tokens <= dq_tokens or (q_tokens & dq_tokens)))
            or (lbl and label_strict_match(q_str, lbl))
            or (dq and label_strict_match(q_str, dq))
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
        as_of_ns: Any = _UNSET,
        pose_revision: Any = _UNSET,
        object_id: str | None = None,
    ) -> dict[str, Any]:
        """按 ``memory_backend`` 路由世界记忆检索（``legacy`` 扁平检索 vs B3+B4 因果树图检索）。"""
        is_historical = as_of_ns is not _UNSET or pose_revision is not _UNSET
        target_oid = str(object_id or "").strip() or None
        if self.memory_backend != "tree_graph" or self.tree_retriever is None:
            if is_historical:
                raise ValueError(
                    "legacy memory_backend does not support as_of_ns or pose_revision prefix queries"
                )
            res = self.memory.coarse_to_fine_search(
                query,
                robot_xyz=robot_xyz,
                query_embedding=query_embedding,
                top_k_objects=top_k_objects,
                top_k_keyframes=top_k_keyframes,
                max_l3_images=max_l3_images,
            )
            res["memory_backend"] = "legacy"
            if target_oid is not None:
                filtered_objs = [o for o in res.get("top_objects", ()) if o.get("object_id") == target_oid]
                if not filtered_objs and target_oid in self.memory.graph.objects:
                    obj_node = self.memory.graph.objects[target_oid]
                    meta_live = self.memory._object_meta.get(target_oid)
                    ref_arr_leg = (
                        np.asarray(robot_xyz, dtype=np.float64).reshape(3)
                        if robot_xyz is not None
                        else None
                    )
                    w_xyz = [round(float(v), 3) for v in obj_node.world_center_xyz]
                    leg_row: dict[str, Any] = {
                        "object_id": target_oid,
                        "label": obj_node.label,
                        "keyframe_id": obj_node.anchor_keyframe_id,
                        "world_xyz": w_xyz,
                        "coarse_score": round(float(obj_node.confidence), 4),
                        "belief_status": (
                            str(getattr(meta_live, "epistemic_status", "") or "tentative")
                            if meta_live is not None
                            else "tentative"
                        ),
                    }
                    if ref_arr_leg is not None:
                        leg_row["distance_m"] = round(
                            float(np.linalg.norm(np.asarray(w_xyz) - ref_arr_leg)), 2
                        )
                    filtered_objs = [leg_row]
                else:
                    for obj_row in filtered_objs:
                        meta_live = self.memory._object_meta.get(target_oid)
                        obj_row["belief_status"] = (
                            str(getattr(meta_live, "epistemic_status", "") or "tentative")
                            if meta_live is not None
                            else "tentative"
                        )
                res["top_objects"] = filtered_objs
            live_non_stale = sum(
                1
                for oid in self.memory.graph.objects
                if not (
                    oid in self.memory._object_meta and self.memory._object_meta[oid].stale
                )
            )
            res["total_objects"] = max(len(res.get("top_objects", ())), live_non_stale)
            return res

        q_str = str(query or "").strip()
        eff_ns, eff_rev = self._causal_prefix_bounds(as_of_ns=as_of_ns, pose_revision=pose_revision)
        if not is_historical:
            live_sig = (self._ledger_mutation_gen, self.pose_revision)
            topo_dirty = self._current_topology_sig() != self._synced_topology_sig
            if (
                self._retriever_dirty
                or self._hybrid_dirty
                or self._synced_live_state != live_sig
                or topo_dirty
            ):
                # 实时查询触发同步时不传旧截止参数，让拓扑变更自动获得单调发布时间戳，并在同步后刷新界限
                self.sync_tree_graph_retriever()
                eff_ns, eff_rev = self._causal_prefix_bounds()
        if not self.causal_ledger._observations or eff_ns <= 0:
            return {
                "query": q_str,
                "memory_backend": "tree_graph",
                "pose_revision": eff_rev,
                "as_of_ns": eff_ns,
                "map_revision": 0 if is_historical else self.memory.map_revision,
                "total_objects": 0,
                "top_objects": [],
                "top_keyframes": [],
                "top1_prob": 0.0,
                "confidence_margin": 0.0,
                "needs_l3_verification": False,
                "l3_verify_rgb_paths": [],
                "zone_coverage": [] if is_historical else self.memory.zone_coverage_summary(robot_xyz),
                "tree_fallback_triggered": False,
                "matched_branch_ids": [],
                "pruned_leaf_count": 0,
                "global_leaf_count": 0,
                "appearance_recompute_count": (
                    0 if is_historical else self.tree_retriever.appearance_index.recompute_count
                ),
                "odometry_edge_recompute_count": (
                    0 if is_historical else self.tree_retriever.graph.odometry_edge_recompute_count
                ),
                "emitted_deltas_count": 0,
            }

        if is_historical:
            active_retriever, prefix = self._build_isolated_prefix_retriever(eff_ns, eff_rev)
            prefix_hints, prefix_zone_cov = self._prefix_region_hints_and_coverage(prefix, q_str)
            eff_region_hints = (
                tuple(str(r).strip() for r in region_hints if str(r or "").strip())
                if region_hints
                else prefix_hints
            )
        else:
            active_retriever = self.tree_retriever
            if region_hints:
                eff_region_hints = tuple(str(r).strip() for r in region_hints if str(r or "").strip())
            else:
                matched_regs = self.region_memory.search_regions(q_str, top_k=2) if q_str else []
                eff_region_hints = tuple(
                    str(r["primary_label"]).strip()
                    for r in matched_regs
                    if str(r.get("primary_label") or "").strip() not in ("", "open_area", "unknown")
                )

        emit_ts = None if is_historical else max(eff_ns, self._last_delta_emit_ns) + 1
        ret = active_retriever.retrieve(
            q_str,
            description=target_description,
            query_visual_vec=query_embedding,
            feature_model_ver=(self.feature_model_ver if query_embedding is not None else None),
            query_world_xyz=robot_xyz,
            region_hints=eff_region_hints,
            floor_hints=tuple(str(f).strip() for f in floor_hints if str(f or "").strip()),
            as_of_ns=eff_ns,
            pose_revision=eff_rev,
            max_hops=2,
            top_k=max(8, int(top_k_objects) + int(top_k_keyframes) + 2),
            emit_deltas=not is_historical,
            action_epoch=(0 if is_historical else self.action_epoch),
            emit_at_ns=emit_ts,
        )
        if not is_historical:
            if ret.emitted_deltas:
                self._last_delta_emit_ns = max(
                    self._last_delta_emit_ns,
                    *(int(d.learned_ns) for d in ret.emitted_deltas),
                )
            self.total_tree_queries += 1
            if ret.fallback_triggered:
                self.total_tree_fallbacks += 1

        ref_arr = (
            np.asarray(robot_xyz, dtype=np.float64).reshape(3)
            if robot_xyz is not None
            else None
        )

        def _visible_obs(oid: str) -> ImmutableObservation | None:
            obs_rec = self.causal_ledger.get_observation(oid)
            if obs_rec is None or int(obs_rec.timestamp_ns) > eff_ns:
                return None
            return obs_rec

        top_objects: list[dict[str, Any]] = []
        kf_seeds: list[tuple[str, ImmutableObservation, float, float, int, tuple[str, ...]]] = []
        for cand in ret.candidates:
            obs_rec = _visible_obs(cand.observation_id)
            if obs_rec is None:
                continue
            app_obs = (
                _visible_obs(cand.appearance_observation_id)
                if cand.appearance_observation_id
                else None
            )
            best_obs = app_obs or obs_rec
            if cand.entity_id.startswith(("inst:", "geom:")):
                raw_oid = cand.entity_id.split(":", 1)[1]
                if target_oid is not None and raw_oid != target_oid:
                    continue
                if not is_historical and target_oid is None:
                    meta = self.memory._object_meta.get(raw_oid)
                    obj_node = self.memory.graph.objects.get(raw_oid)
                    if meta is not None and (
                        meta.stale or self.memory._is_object_refuted_for_query(obj_node, meta, q_str)
                    ):
                        continue
                if (cand.semantic_matched or target_oid == raw_oid) and len(top_objects) < max(1, int(top_k_objects)):
                    dist_m = (
                        round(float(np.linalg.norm(np.asarray(cand.world_xyz) - ref_arr)), 2)
                        if (cand.world_xyz is not None and ref_arr is not None)
                        else None
                    )
                    ledger_belief = (
                        self.causal_ledger.belief_status_as_of(raw_oid, eff_ns)
                        if hasattr(self.causal_ledger, "belief_status_as_of")
                        else None
                    )
                    if ledger_belief is not None:
                        belief_status = ledger_belief
                    elif not is_historical:
                        meta_live = self.memory._object_meta.get(raw_oid)
                        belief_status = (
                            str(getattr(meta_live, "epistemic_status", "") or "tentative")
                            if meta_live is not None
                            else "tentative"
                        )
                    else:
                        # 历史前缀查询严禁读取活体 meta，未记录显式信念事件时保持初始默认 tentative
                        belief_status = "tentative"
                    row: dict[str, Any] = {
                        "object_id": raw_oid,
                        "semantic_matched": bool(cand.semantic_matched),
                        "entity_id": cand.entity_id,
                        "label": cand.label,
                        "belief_status": belief_status,
                        "keyframe_id": cand.observation_id,
                        "rgb_path": best_obs.rgb_ref,
                        "world_xyz": (
                            [round(float(v), 3) for v in cand.world_xyz]
                            if cand.world_xyz is not None
                            else None
                        ),
                        "coarse_score": round(float(cand.score), 4),
                        "rerank_score": round(float(cand.rerank_score), 4),
                        "hop": int(cand.hop),
                        "via_edge_kinds": list(cand.via_edge_kinds),
                        "learned_ns": int(cand.learned_ns),
                        "required_revision": int(cand.required_revision),
                    }
                    if cand.appearance_observation_id:
                        row["appearance_observation_id"] = cand.appearance_observation_id
                    if cand.description:
                        row["description"] = cand.description
                    if dist_m is not None:
                        row["distance_m"] = dist_m
                    top_objects.append(row)
            kf_seeds.append(
                (
                    best_obs.observation_id,
                    best_obs,
                    float(cand.score),
                    float(cand.rerank_score),
                    int(cand.hop),
                    cand.via_edge_kinds,
                )
            )
            if best_obs.observation_id != obs_rec.observation_id:
                kf_seeds.append(
                    (
                        obs_rec.observation_id,
                        obs_rec,
                        float(cand.score),
                        float(cand.rerank_score),
                        int(cand.hop),
                        cand.via_edge_kinds,
                    )
                )

        # 按 object_id 精准查询时：默认类别检索继续过滤 refuted，而指定对象可按因果前缀直读含 refuted 的完整三态
        if target_oid is not None and not any(o.get("object_id") == target_oid for o in top_objects):
            prefix_for_obj = (
                prefix
                if (is_historical and isinstance(prefix, Mapping))
                else self.causal_ledger.query_prefix(as_of_ns=eff_ns, pose_revision=eff_rev)
            )
            inst_rows = prefix_for_obj.get("instances", ()) if isinstance(prefix_for_obj, Mapping) else ()
            matched_inst = next(
                (
                    inst
                    for inst in inst_rows
                    if isinstance(inst, Mapping) and str(inst.get("instance_id") or "") == target_oid
                ),
                None,
            )
            if matched_inst is not None:
                hist = matched_inst.get("history") or ()
                latest_hist = hist[-1] if hist else {}
                obs_id = str(latest_hist.get("observation_id") or "")
                obs_rec_obj = _visible_obs(obs_id) if obs_id else None
                world_xyz_obj = matched_inst.get("world_center_xyz")
                if world_xyz_obj is None and hist:
                    # 实例已被 identity_swapped 关闭时，回退该因果前缀内最后一条 observed 边在同一位姿修订下的重投影坐标
                    last_obs_lnk = next(
                        (h for h in reversed(hist) if h.get("existence_status") == "observed"),
                        latest_hist,
                    )
                    l_oid = str(last_obs_lnk.get("observation_id") or "")
                    l_center = last_obs_lnk.get("local_center_xyz")
                    if l_oid and l_center is not None:
                        try:
                            T_wo, _ = self.causal_ledger.resolve_observation_world_pose(
                                l_oid, pose_revision=eff_rev, as_of_ns=eff_ns
                            )
                            if T_wo is not None:
                                w_pt = T_wo[:3, :3] @ np.asarray(l_center, dtype=np.float64) + T_wo[:3, 3]
                                world_xyz_obj = w_pt.tolist()
                        except ValueError:
                            world_xyz_obj = None
                w_xyz_rounded = (
                    [round(float(v), 3) for v in world_xyz_obj]
                    if world_xyz_obj is not None
                    else None
                )
                dist_obj = (
                    round(float(np.linalg.norm(np.asarray(w_xyz_rounded) - ref_arr)), 2)
                    if (w_xyz_rounded is not None and ref_arr is not None)
                    else None
                )
                ledger_belief_obj = (
                    self.causal_ledger.belief_status_as_of(target_oid, eff_ns)
                    if hasattr(self.causal_ledger, "belief_status_as_of")
                    else None
                )
                ex_status = str(
                    matched_inst.get("existence_status") or latest_hist.get("existence_status") or "observed"
                )
                if ledger_belief_obj is not None:
                    b_status_obj = ledger_belief_obj
                elif ex_status == "identity_swapped":
                    b_status_obj = "refuted"
                elif not is_historical:
                    meta_live_obj = self.memory._object_meta.get(target_oid)
                    b_status_obj = (
                        str(getattr(meta_live_obj, "epistemic_status", "") or "tentative")
                        if meta_live_obj is not None
                        else "tentative"
                    )
                else:
                    b_status_obj = "tentative"
                obj_conf = round(float(matched_inst.get("confidence", 0.0) or 0.0), 4)
                direct_row: dict[str, Any] = {
                    "object_id": target_oid,
                    "semantic_matched": True,
                    "entity_id": f"inst:{target_oid}",
                    "label": str(matched_inst.get("label") or latest_hist.get("label") or ""),
                    "belief_status": b_status_obj,
                    "existence_status": ex_status,
                    "keyframe_id": obs_id,
                    "rgb_path": obs_rec_obj.rgb_ref if obs_rec_obj is not None else None,
                    "world_xyz": w_xyz_rounded,
                    "coarse_score": obj_conf,
                    "rerank_score": obj_conf,
                    "hop": 0,
                    "via_edge_kinds": [],
                    "learned_ns": int(latest_hist.get("learned_ns", 0) or 0),
                    "required_revision": int(eff_rev),
                }
                if dist_obj is not None:
                    direct_row["distance_m"] = dist_obj
                top_objects.append(direct_row)

        # 先从可见因果账本按查询召回纯 2D 延迟发现帧，与检索树/图召回候选共同参与关键帧限额
        disc_kf_best: dict[str, tuple[float, int, ImmutableObservation]] = {}
        if q_str:
            for disc in self.causal_ledger._deferred_discoveries.values():
                if int(disc.learned_ns) > eff_ns:
                    continue
                if not self._deferred_query_matches(q_str, disc.label, disc.query):
                    continue
                d_obs = _visible_obs(disc.observation_id)
                if d_obs is None:
                    continue
                if (
                    self.causal_ledger.resolve_submap_pose(
                        d_obs.submap_id, as_of_ns=eff_ns, pose_revision=eff_rev
                    )
                    is None
                ):
                    continue
                raw_sc = float(disc.score)
                cur_best = disc_kf_best.get(d_obs.observation_id)
                if cur_best is None or (raw_sc, int(disc.learned_ns)) > (cur_best[0], cur_best[1]):
                    disc_kf_best[d_obs.observation_id] = (raw_sc, int(disc.learned_ns), d_obs)
        disc_seeds: list[tuple[str, ImmutableObservation, float, float, int, tuple[str, ...]]] = [
            (oid, d_obs, sc, sc, 0, ("deferred_discovery",))
            for oid, (sc, _lns, d_obs) in sorted(
                disc_kf_best.items(),
                key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]),
            )
        ]

        top_keyframes: list[dict[str, Any]] = []
        seen_kf_paths: set[str] = set()
        seen_kf_ids: set[str] = set()
        for kf_id, kf_obs, sc_val, rr_val, hop_val, via_kinds in [*disc_seeds, *kf_seeds]:
            if len(top_keyframes) >= max(1, int(top_k_keyframes)):
                break
            rp = kf_obs.rgb_ref
            if not rp or rp in seen_kf_paths or kf_id in seen_kf_ids:
                continue
            obs_node = active_retriever.graph._nodes.get(f"obs:{kf_id}")
            pose_xyz = None
            if obs_node is not None:
                pose_arr, _ = active_retriever.graph.resolve_node_world_xyz(
                    obs_node, as_of_ns=eff_ns, pose_revision=eff_rev
                )
                if pose_arr is not None:
                    pose_xyz = [round(float(v), 3) for v in pose_arr]
            kf_dist = (
                round(float(np.linalg.norm(np.asarray(pose_xyz) - ref_arr)), 2)
                if (pose_xyz is not None and ref_arr is not None)
                else None
            )
            kf_entry: dict[str, Any] = {
                "keyframe_id": kf_id,
                "rgb_path": rp,
                "pose_xyz": pose_xyz,
                "coarse_score": round(sc_val, 4),
                "rerank_score": round(rr_val, 4),
                "hop": hop_val,
                "via_edge_kinds": list(via_kinds),
            }
            if kf_dist is not None:
                kf_entry["distance_m"] = kf_dist
            seen_kf_paths.add(rp)
            seen_kf_ids.add(kf_id)
            top_keyframes.append(kf_entry)

        if top_objects:
            logits = np.array([float(o["coarse_score"]) * 10.0 for o in top_objects], dtype=np.float64)
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= float(np.sum(probs))
            for obj_row, p in zip(top_objects, probs):
                obj_row["prob"] = round(float(p), 3)
            top1_prob = float(probs[0])
            margin = float(probs[0] - probs[1]) if len(top_objects) >= 2 else top1_prob
            needs_l3 = bool(
                float(top_objects[0]["coarse_score"]) < 0.65
                or (len(top_objects) >= 2 and margin < 0.22)
            )
        else:
            top1_prob = 0.0
            margin = 0.0
            needs_l3 = bool(top_keyframes)

        l3_paths: list[str] = []
        if needs_l3:
            limit_l3 = max(1, int(max_l3_images))
            for row in [*top_objects, *top_keyframes]:
                rp = row.get("rgb_path")
                if isinstance(rp, str) and rp and rp not in l3_paths:
                    l3_paths.append(rp)
                if len(l3_paths) >= limit_l3:
                    break

        if is_historical:
            prefix_instances = prefix.get("instances", ()) if isinstance(prefix, Mapping) else ()
            total_objects_count = max(
                len(top_objects),
                sum(
                    1
                    for inst in prefix_instances
                    if isinstance(inst, Mapping) and inst.get("existence_status") == "observed"
                ),
            )
        else:
            live_non_stale = sum(
                1
                for oid in self.memory.graph.objects
                if not (
                    oid in self.memory._object_meta and self.memory._object_meta[oid].stale
                )
            )
            total_objects_count = max(len(top_objects), live_non_stale)

        return {
            "query": q_str,
            "memory_backend": "tree_graph",
            "pose_revision": eff_rev,
            "as_of_ns": eff_ns,
            "map_revision": (0 if is_historical else self.memory.map_revision),
            "total_objects": total_objects_count,
            "top_objects": top_objects,
            "top_keyframes": top_keyframes,
            "top1_prob": round(top1_prob, 3),
            "confidence_margin": round(margin, 3),
            "needs_l3_verification": bool(needs_l3),
            "l3_verify_rgb_paths": l3_paths,
            "zone_coverage": (
                prefix_zone_cov if is_historical else self.memory.zone_coverage_summary(robot_xyz)
            ),
            "tree_fallback_triggered": bool(ret.fallback_triggered),
            "matched_branch_ids": list(ret.matched_branch_ids),
            "pruned_leaf_count": int(ret.pruned_leaf_count),
            "global_leaf_count": int(ret.global_leaf_count),
            "appearance_recompute_count": int(ret.appearance_recompute_count),
            "odometry_edge_recompute_count": int(ret.odometry_edge_recompute_count),
            "emitted_deltas_count": len(ret.emitted_deltas),
        }

    def deferred_scan_keyframes(
        self,
        query: str,
        top_keyframes: Sequence[dict[str, Any]],
        *,
        max_kfs: int = 2,
        as_of_ns: Any = _UNSET,
        pose_revision: Any = _UNSET,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """在零 VLM token 开销下，本地扫描 Top-K 历史清晰 L3 关键帧（历史前缀严禁调用当前分割器）。"""
        is_explicit_prefix = as_of_ns is not _UNSET or pose_revision is not _UNSET
        if self.memory_backend != "tree_graph" and is_explicit_prefix:
            raise ValueError(
                "legacy memory_backend does not support as_of_ns or pose_revision in deferred_scan_keyframes"
            )
        out_root = self.output_dir.resolve()
        eff_ns, eff_rev = self._causal_prefix_bounds(as_of_ns=as_of_ns, pose_revision=pose_revision)

        # 任何显式传入 as_of_ns 或 pose_revision 的因果前缀查询都必须完全确定性且无副作用，
        # 绝不可调用当前实时 vision_client.segment_text 或改写 total_deferred_hits；且账本命中与 RGB 附件解耦
        if self.memory_backend == "tree_graph" and is_explicit_prefix:
            prefix = self.causal_ledger.query_prefix(as_of_ns=eff_ns, pose_revision=eff_rev)
            q_str = str(query or "").strip()
            q_tokens = {tok for tok in q_str.lower().replace("_", " ").split() if len(tok) >= 2}
            hits: list[dict[str, Any]] = []
            hit_rgbs: list[str] = []

            # 先从可见账本按查询召回已落账 2D/3D 发现帧，再与普通候选帧合并限额，避免被 max_kfs 截断丢失
            disc_best_by_kf: dict[str, tuple[float, int]] = {}
            if q_str:
                for disc in prefix.get("deferred_discoveries", ()):
                    if int(disc.get("learned_ns", eff_ns + 1)) > eff_ns:
                        continue
                    if not self._deferred_query_matches(
                        q_str, str(disc.get("label") or ""), str(disc.get("query") or "")
                    ):
                        continue
                    d_kf = str(disc.get("observation_id") or "").strip()
                    if not d_kf:
                        continue
                    d_obs = self.causal_ledger.get_observation(d_kf)
                    if d_obs is None or int(d_obs.timestamp_ns) > eff_ns:
                        continue
                    if (
                        self.causal_ledger.resolve_submap_pose(
                            d_obs.submap_id, as_of_ns=eff_ns, pose_revision=eff_rev
                        )
                        is None
                    ):
                        continue
                    raw_sc = float(disc.get("score", 0.0))
                    lns = int(disc.get("learned_ns", 0))
                    prev_b = disc_best_by_kf.get(d_kf)
                    if prev_b is None or (raw_sc, lns) > prev_b:
                        disc_best_by_kf[d_kf] = (raw_sc, lns)
            ordered_kf_ids: list[str] = [
                k
                for k, _ in sorted(
                    disc_best_by_kf.items(),
                    key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]),
                )
            ]
            seen_cand_kfs: set[str] = set(ordered_kf_ids)
            for kf in top_keyframes:
                cand_id = str(kf.get("keyframe_id", "")).strip()
                if cand_id and cand_id not in seen_cand_kfs:
                    seen_cand_kfs.add(cand_id)
                    ordered_kf_ids.append(cand_id)

            scanned = 0
            for kf_id in ordered_kf_ids:
                if scanned >= max(1, int(max_kfs)):
                    break
                obs_rec = self.causal_ledger.get_observation(kf_id)
                if obs_rec is None or int(obs_rec.timestamp_ns) > eff_ns:
                    continue
                submap_pose = self.causal_ledger.resolve_submap_pose(
                    obs_rec.submap_id, as_of_ns=eff_ns, pose_revision=eff_rev
                )
                if submap_pose is None:
                    continue
                world_mat = submap_pose.T_world_submap @ obs_rec.T_submap_obs
                pose_xyz = [round(float(v), 3) for v in world_mat[:3, 3]]
                resolved_rgb: str | None = None
                rp = obs_rec.rgb_ref
                if isinstance(rp, str) and rp:
                    try:
                        resolved = Path(rp).resolve()
                        resolved.relative_to(out_root)
                        if resolved.is_file():
                            resolved_rgb = str(resolved)
                    except (OSError, ValueError):
                        resolved_rgb = None
                scanned += 1
                matched_hist: list[dict[str, Any]] = []
                for inst in prefix.get("instances", ()):
                    if inst.get("existence_status") != "observed":
                        continue
                    if kf_id not in (inst.get("observation_ids") or ()):
                        continue
                    lbl = str(inst.get("label") or "").strip()
                    if not lbl:
                        continue
                    lbl_tokens = set(lbl.lower().replace("_", " ").split())
                    if q_tokens and not (q_tokens <= lbl_tokens or (q_tokens & lbl_tokens) or label_strict_match(str(query), lbl)):
                        continue
                    hist_links = [
                        lk
                        for lk in (inst.get("history") or ())
                        if lk.get("observation_id") == kf_id
                        and lk.get("existence_status") == "observed"
                        and int(lk.get("learned_ns", eff_ns + 1)) <= eff_ns
                    ]
                    if not hist_links:
                        continue
                    newest_lk = max(hist_links, key=lambda lk: int(lk.get("learned_ns", 0)))
                    raw_sc = float(newest_lk.get("confidence", inst.get("confidence", 0.0)))
                    matched_hist.append(
                        {
                            "keyframe_id": kf_id,
                            "pose_xyz": pose_xyz,
                            "label": lbl,
                            "_raw_score": raw_sc,
                            "score": round(raw_sc, 2),
                            "learned_ns": int(newest_lk.get("learned_ns", eff_ns)),
                            "backend": "causal_ledger_prefix",
                        }
                    )
                for disc in prefix.get("deferred_discoveries", ()):
                    if disc.get("observation_id") != kf_id:
                        continue
                    if int(disc.get("learned_ns", eff_ns + 1)) > eff_ns:
                        continue
                    lbl = str(disc.get("label") or "").strip()
                    d_query = str(disc.get("query") or "").strip()
                    if q_str and not self._deferred_query_matches(q_str, lbl, d_query):
                        continue
                    raw_sc = float(disc.get("score", 0.0))
                    matched_hist.append(
                        {
                            "keyframe_id": kf_id,
                            "pose_xyz": pose_xyz,
                            "label": lbl,
                            "_raw_score": raw_sc,
                            "score": round(raw_sc, 2),
                            "box_px": list(disc.get("box_px") or []),
                            "query": d_query,
                            "learned_ns": int(disc.get("learned_ns", eff_ns)),
                            "backend": "causal_ledger_prefix",
                        }
                    )
                if matched_hist:
                    best_hist = max(
                        matched_hist,
                        key=lambda item: (
                            1 if "box_px" in item else 0,
                            float(item["_raw_score"]),
                            int(item["learned_ns"]),
                        ),
                    )
                    best_hist = {k: v for k, v in best_hist.items() if k != "_raw_score"}
                    hits.append(best_hist)
                    if resolved_rgb is not None and resolved_rgb not in hit_rgbs:
                        hit_rgbs.append(resolved_rgb)
            return hits, hit_rgbs

        if self.vision_client is None or not self.vision_has_seg:
            return [], []
        hits = []
        hit_rgbs = []
        scanned = 0
        for kf in top_keyframes:
            if scanned >= max(1, int(max_kfs)):
                break
            kf_id = str(kf.get("keyframe_id", "")).strip()
            pose_xyz = kf.get("pose_xyz")
            obs_rec: ImmutableObservation | None = None
            if self.memory_backend == "tree_graph":
                if not kf_id:
                    continue
                obs_rec = self.causal_ledger.get_observation(kf_id)
                if obs_rec is None or int(obs_rec.timestamp_ns) > eff_ns:
                    continue
                submap_pose = self.causal_ledger.resolve_submap_pose(
                    obs_rec.submap_id, as_of_ns=eff_ns, pose_revision=eff_rev
                )
                if submap_pose is None:
                    continue
                world_mat = submap_pose.T_world_submap @ obs_rec.T_submap_obs
                pose_xyz = [round(float(v), 3) for v in world_mat[:3, 3]]
                rp = obs_rec.rgb_ref
            else:
                rp = kf.get("rgb_path")
            if not isinstance(rp, str) or not rp:
                continue
            try:
                resolved = Path(rp).resolve()
                resolved.relative_to(out_root)
            except (OSError, ValueError):
                continue
            if not resolved.is_file():
                continue
            scanned += 1
            dets = self.vision_client.segment_text(
                resolved,
                [query],
                score_threshold=self.vision_fuse_threshold,
                max_detections=3,
                include_masks=False,
            )
            if not dets:
                continue
            best = max(dets, key=lambda d: float(d.score))
            box_px = [int(round(v)) for v in best.box_xyxy]
            hit_entry: dict[str, Any] = {
                "keyframe_id": kf_id,
                "pose_xyz": pose_xyz,
                "label": best.label,
                "score": round(float(best.score), 2),
                "box_px": box_px,
                "backend": best.backend,
            }
            if self.memory_backend == "tree_graph" and obs_rec is not None:
                seq_hit = self.memory.allocate_step_seq()
                learned_ns = self._next_event_ns(seq_hit)
                # 先持久化不可变 2D 延迟扫描收据，绝不因后续可选 3D 解码或校验异常丢失 2D 命中
                self._deferred_seq += 1
                self.causal_ledger.record_deferred_discovery(
                    DeferredScanDiscovery(
                        discovery_id=f"def_{self._deferred_seq:06d}",
                        observation_id=kf_id,
                        frame_id=obs_rec.frame_id,
                        timestamp_ns=obs_rec.timestamp_ns,
                        learned_ns=learned_ns,
                        query=str(query or "").strip(),
                        label=str(best.label).strip(),
                        score=float(best.score),
                        box_px=(box_px[0], box_px[1], box_px[2], box_px[3]),
                        backend=str(best.backend),
                        verified_instance_id=None,
                    )
                )
                self._ledger_mutation_gen += 1

                obs_meta = obs_rec.metadata or {}
                depth_scale = float(obs_rec.depth_scale_m_per_unit)
                if (
                    obs_rec.depth_16bit_png_ref
                    and Path(obs_rec.depth_16bit_png_ref).is_file()
                    and math.isfinite(depth_scale)
                    and depth_scale > 0.0
                    and "K" in obs_meta
                    and "T_body_cam_optical" in obs_meta
                    and "height" in obs_meta
                    and "width" in obs_meta
                    and kf_id in self.memory.graph.keyframe_poses
                ):
                    try:
                        exp_h = int(obs_meta["height"])
                        exp_w = int(obs_meta["width"])
                        if exp_h <= 0 or exp_w <= 0:
                            raise ValueError("invalid observation dimensions")
                        k_arr = np.asarray(obs_meta["K"], dtype=np.float64)
                        if (
                            k_arr.shape != (3, 3)
                            or not np.all(np.isfinite(k_arr))
                            or float(k_arr[0, 0]) <= 0.0
                            or float(k_arr[1, 1]) <= 0.0
                            or abs(float(k_arr[2, 2]) - 1.0) > 1e-6
                            or abs(float(k_arr[1, 0])) > 1e-6
                            or abs(float(k_arr[2, 0])) > 1e-6
                            or abs(float(k_arr[2, 1])) > 1e-6
                        ):
                            raise ValueError("invalid camera intrinsics K")
                        t_bc = validate_rigid_pose(obs_meta["T_body_cam_optical"])
                        frozen_depth = load_depth_16bit_png(
                            Path(obs_rec.depth_16bit_png_ref),
                            scale_m_per_unit=depth_scale,
                        )
                        if exp_h != int(frozen_depth.shape[0]) or exp_w != int(frozen_depth.shape[1]):
                            raise ValueError("frozen depth shape mismatches observation metadata")
                        bp3d = measure_box_foreground_body_xyz(
                            frozen_depth,
                            best.box_xyxy,
                            K=k_arr,
                            T_body_cam_optical=t_bc,
                        )
                    except (OSError, ValueError, TypeError, np.linalg.LinAlgError):
                        bp3d = None
                    if bp3d is not None:
                        loc_xyz, ext_xyz, _ = bp3d
                        node, fusion_status = self.memory.add_or_fuse_object_with_status(
                            label=str(best.label).strip(),
                            keyframe_id=kf_id,
                            local_xyz=list(loc_xyz),
                            local_extent_xyz=ext_xyz,
                            confidence=float(best.score),
                            producer=f"{best.backend}_deferred_depth_grounded",
                            range_source="frozen_depth_box_backproj",
                            evidence_frame="habitat_world",
                            evidence_stamp_s=float(seq_hit),
                        )
                        if fusion_status in ("created", "fused"):
                            obj_meta = self.memory._object_meta.get(node.object_id)
                            inst_ver = max(1, int(obj_meta.instance_version)) if obj_meta is not None else 1
                            self._link_seq += 1
                            self.causal_ledger.attach_instance_observation(
                                InstanceObservationLink(
                                    link_id=f"link_{self._link_seq:06d}",
                                    instance_id=node.object_id,
                                    observation_id=kf_id,
                                    frame_id=obs_rec.frame_id,
                                    timestamp_ns=obs_rec.timestamp_ns,
                                    learned_ns=learned_ns,
                                    local_center_xyz=loc_xyz,
                                    local_extent_xyz=ext_xyz,
                                    label=str(best.label).strip(),
                                    confidence=float(best.score),
                                    feature_model_ver=self.feature_model_ver,
                                    appearance_key=None,
                                    action_epoch=self.action_epoch,
                                    instance_version=inst_ver,
                                )
                            )
                            self._retriever_dirty = True
            hits.append(hit_entry)
            if str(resolved) not in hit_rgbs:
                hit_rgbs.append(str(resolved))
        self.total_deferred_hits += len(hits)
        return hits, hit_rgbs

    def milestone_summary(self, active_target: str) -> str:
        """构建用于惰性上下文压缩的紧凑全局语义区域里程碑。"""
        region_digest = self.region_memory.format_global_digest(max_regions=10)
        cands = self.current_candidates(active_target)
        refuted = [
            f"{oid}:was={meta.refuted_labels}"
            for oid, meta in self.memory._object_meta.items()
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

    def causal_prefix_query(
        self,
        *,
        as_of_ns: Any = _UNSET,
        pose_revision: Any = _UNSET,
        label: str | None = None,
    ) -> dict[str, Any]:
        """对不可变观测与轨迹账本执行只读因果前缀查询，沿用统一前缀定界与未发布修订校验。"""
        eff_ns, eff_rev = self._causal_prefix_bounds(as_of_ns=as_of_ns, pose_revision=pose_revision)
        return self.causal_ledger.query_prefix(
            as_of_ns=eff_ns,
            pose_revision=eff_rev,
            label=label,
        )

    def export_causal_ledger(self, path: str | Path) -> Path:
        """原子持久化不可变因果观测账本及 16 位深度图引用。"""
        return self.causal_ledger.save(path)
