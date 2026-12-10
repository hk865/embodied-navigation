"""自更新 Habitat-Sim WorldDaemon，负责将传感器数据桥接至分层空间记忆与因果账本。"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
import threading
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
from embodied_navigation.localization_mapping.semantic_mapping.core import validate_rigid_pose
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_match_score,
    label_strict_match,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    original_standoff_projection,
    # 保留为 mock.patch 锚点：摄入混合类通过惰性转发读取本模块属性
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
    HabitatDaemonIngestMixin,
    MotionFrameIndex,
    _label_strict_match,
)
from .habitat_daemon_causal import HabitatDaemonCausalMixin, _UNSET

_pose_matrix_zup = pose_matrix_zup


@dataclass
class _RoomPrototypeEmbeddings:
    lock: threading.Lock = field(default_factory=threading.Lock)
    vectors: dict[str, tuple[float, ...]] = field(default_factory=dict)


_room_cache_lock = threading.Lock()
_room_cache: dict[tuple[str, str, tuple[tuple[str, str], ...]], _RoomPrototypeEmbeddings] = {}


class HabitatWorldDaemon(HabitatDaemonIngestMixin, HabitatDaemonCausalMixin):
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
        self._hybrid_store: HybridSceneStore | None = None
        self.tree_retriever: TreeGraphRetriever | None = (
            TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
        )
        self._hybrid_preview: HybridSceneStore | None = None
        self._hybrid_dirty: bool = False
        self._retriever_dirty: bool = False
        self._ledger_mutation_gen: int = 0
        self._synced_live_state: tuple[int, int] | None = None
        self._last_delta_emit_ns: int = 0
        self._revision_cutoff_ns: dict[int, int] = {}
        self._deferred_seq: int = 0
        self._applied_local_updates: list[tuple[int, int, dict[str, Any], dict[str, tuple[Any, ...]]]] = []
        self._latest_skeleton: tuple[int, int, tuple[Any, ...]] | None = None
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
        self._subtask_belief_revision_log: list[dict[str, Any]] = []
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
        return self._ledger_mutation_gen + len(self.causal_ledger.memory_log), self.pose_revision

    @property
    def subtask_belief_history(self):
        return self._subtask_belief_revision_log

    def record_belief_clock(self, ts_ns: int) -> None:
        self._last_ledger_ts_ns = max(self._last_ledger_ts_ns, ts_ns)
        self._retriever_dirty = True

    def _event_time_for_frame(self, seq: int) -> int:
        return max(
            max(self._last_ledger_ts_ns, self.causal_ledger.memory_log.version[0]) + 1,
            self._last_delta_emit_ns + 1,
            seq * 1_000_000_000,
        )

    def _next_event_ns(self, seq: int) -> int:
        """在逻辑仿真步内对采集、增量学习与推理完成事件统一定序。"""
        self._last_ledger_ts_ns = self._event_time_for_frame(seq)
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
            self._hybrid_store = None
            self.tree_retriever = (
                TreeGraphRetriever() if self.memory_backend == "tree_graph" else None
            )
            self._hybrid_preview = None
            self._hybrid_dirty = False
            self._retriever_dirty = False
            self._ledger_mutation_gen = 0
            self._synced_live_state = None
            self._last_delta_emit_ns = 0
            self._revision_cutoff_ns.clear()
            self._deferred_seq = 0
            self._applied_local_updates.clear()
            self._latest_skeleton = None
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
            self._subtask_belief_revision_log.clear()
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
