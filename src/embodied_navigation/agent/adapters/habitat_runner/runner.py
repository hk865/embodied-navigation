"""由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器。"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    EXECUTOR_MODE,
    EXECUTOR_MODE_NOTE,
    compute_geodesic_dist,
    create_habitat_sim,
    eval_gt_proximity,
    empty_radius_flags,
    render_reference_goal_image,
    run_on_sim,
)
from embodied_navigation.agent.adapters.habitat_runner.stepping import EpisodeStepper
from embodied_navigation.agent.prompts import (
    build_agent_system_prompt,
    build_vlm_region_summarizer as _build_vlm_region_summarizer,
)
from embodied_navigation.agent.prompts.embodied_prompts import (
    build_subtask_prompt,
    resolve_stop_contract,
)
from embodied_navigation.agent.runtime import (
    AgentRunResult,
    EmbodiedAgentRuntime,
    FinishCheckResult,
    ImageAttachment,
    OpenCodeToolChatClient,
    PrefixStableContextManager,
    ToolResult,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    build_agent_tools,
    build_compact_map_digest,
    build_dual_radius_summary,
    evaluate_subtask_parity,
    normalize_approach_profile,
    normalize_ingest_views,
    normalize_map_feed_mode,
    normalize_memory_backend,
    normalize_surround_mode,
    render_map_attachments,
    render_surround_images,
    resolve_ingest_and_surround_modes,
    update_surround_occupancy,
)
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    enrich_candidates_for_tool,
    resolve_target_reference,
)
from embodied_navigation.agent.tools.observation_views import ObservationFrameStore
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    classify_target_morphology,
    confusable_sets_for_target,
    is_confusable_label,
    label_morphology_match,
    normalize_label_tokens,
)
from embodied_navigation.perception.vision_tools import VisionToolClient
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    build_private_hm3d_gt,
    compute_spl,
)


# 兼容再导出：保持拆分前 runner 模块的完整导入面
from .runner_belief_sync import (
    reset_subtask_rank_bindings,
    _ensure_belief_revision_log,
    _ensure_synced_belief_event_ids,
    _allocate_demotion_causal_ns,
    _call_sync_belief_to_ledger,
    query_belief_status_as_of,
    invalidate_subtask_confirmed_beliefs,
)
from .runner_credentials import (
    _MOTION_VERIFICATION_TOOLS,
    _FAILED_TOOL_STATUSES,
    _OWNERSHIP_AMBIGUITY_MARGIN_M,
    _MODAL_SIMILARITY_MIN,
    _BASIC_COLOR_WORDS,
    _DESC_STOP_WORDS,
    _ATTR_SYNONYM_MAP,
    _MUTUALLY_EXCLUSIVE_ATTR_GROUPS,
    _ALL_DISCRIMINATING_ATTRS,
    _NEIGHBOR_SPATIAL_CLAUSE_RE,
    _confusables_for_target_with_base,
    _is_confusable_label_for_target,
    _det_has_competing_candidate_score,
    _has_competing_confusor_detection,
    _matching_target_detections,
    _pixel_hits_detection,
    _safe_xyz_tuple,
    _is_object_belief_active_for_target,
    _detection_world_xyz,
    _object_anchor_world_xyz,
    _resolve_unique_object_by_world_xyz,
    _resolve_unique_detection_object_id,
    _cosine_sim,
    _load_rgb_array,
    _resolve_localized_reference_crop,
    _extract_reference_foreground_pixels,
    _save_localized_reference_crop,
    _masked_rgb_matches_reference,
    _strip_neighbor_spatial_clauses,
    _canonicalize_attr_tokens,
    _masked_rgb_matches_color,
    _get_instance_embedding,
    _verify_instance_modality_match,
    _lookup_current_detection_by_id,
    _clear_daemon_disambiguation,
    _extract_disambiguation_binding,
    _is_executed_disambiguation_receipt,
    _evaluate_inspect_vision_receipt,
    _publish_disambiguation_credential,
    _detect_explicit_visual_contradiction_for_object,
    _evaluate_subtask_verification_tool,
)


_SUBTASK_FRESH_VERIFICATION_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_vision",
        "query_pixel_3d",
        "scan_surroundings",
        "observe_landmark",
        "navigate_to",
        "goto_pixel",
        "maneuver",
        "traverse_stairs",
    }
)


_FINISH_LATCH_RECHECK_TOOLS: frozenset[str] = frozenset(
    {"inspect_vision", "query_pixel_3d", "get_evidence", "query_world", "scan_surroundings"}
)


class HabitatAgentRunner:
    """由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器。"""

    def __init__(
        self,
        *,
        scene_dataset_config: str | Path,
        scene_id: str | Path,
        chat_client: OpenCodeToolChatClient,
        output_dir: str | Path,
        stop_radius_m: float = 1.8,
        memory_carryover: bool = True,
        stop_advances_subtask: bool = False,
        pre_stop_sensor_gate: bool = False,
        stop_gate_mode: str = "strict",
        max_pre_stop_rejects: int = 2,
        reset_occupancy_per_subtask: bool = False,
        vision_client: VisionToolClient | None = None,
        vision_enhance_overlay: bool = True,
        vision_score_threshold: float = 0.25,
        vision_fuse_threshold: float = 0.35,
        max_context_tokens: int = 1_000_000,
        soft_compaction_tokens: int = 350_000,
        max_active_images: int | None = 50,
        max_payload_bytes: int | None = 14 * 1024 * 1024,
        image_offload_batch: int = 20,
        image_compress_max_bytes: int | None = 200_000,
        image_jpeg_quality: int = 85,
        enable_vlm_region_summary: bool = True,
        memory_backend: str = "legacy",
        ingest_views: str = "front",
        surround_mode: str | None = "none",
        strict_ingest_parity: bool = False,
        map_feed_mode: str = "global_only",
        enable_pixel_goal: bool = True,
        approach_profile: str = "standard",
        turn_angle_deg: float = 30.0,
        gpu_device_id: int = 0,
        seed: int = 42,
    ) -> None:
        if stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(f"stop_gate_mode must be strict or soft_confirm, got {stop_gate_mode!r}")
        self.scene_dataset_config = str(scene_dataset_config)
        self.scene_id = str(scene_id)
        self.chat_client = chat_client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stop_radius_m = float(stop_radius_m)
        self.memory_carryover = bool(memory_carryover)
        self.stop_advances_subtask = bool(stop_advances_subtask)
        self.pre_stop_sensor_gate = bool(pre_stop_sensor_gate)
        self.stop_gate_mode = str(stop_gate_mode)
        self.max_pre_stop_rejects = max(0, int(max_pre_stop_rejects))
        self.reset_occupancy_per_subtask = bool(reset_occupancy_per_subtask)
        self.vision_client = vision_client
        self.vision_enhance_overlay = bool(vision_enhance_overlay)
        self.vision_score_threshold = float(vision_score_threshold)
        self.vision_fuse_threshold = float(vision_fuse_threshold)
        self.max_context_tokens = int(max_context_tokens)
        self.soft_compaction_tokens = int(soft_compaction_tokens)
        self.max_active_images = max_active_images
        self.max_payload_bytes = max_payload_bytes
        self.image_offload_batch = max(1, int(image_offload_batch))
        self.image_compress_max_bytes = image_compress_max_bytes
        self.image_jpeg_quality = int(image_jpeg_quality)
        self.enable_vlm_region_summary = bool(enable_vlm_region_summary)
        self.memory_backend = normalize_memory_backend(memory_backend)
        self.ingest_views, self.surround_mode = resolve_ingest_and_surround_modes(
            ingest_views,
            surround_mode,
            strict_match=bool(strict_ingest_parity),
        )
        self.strict_ingest_parity = bool(strict_ingest_parity)
        self.map_feed_mode = normalize_map_feed_mode(map_feed_mode)
        self.enable_pixel_goal = bool(enable_pixel_goal)
        self.approach_profile = normalize_approach_profile(approach_profile)
        turn_deg = float(turn_angle_deg)
        if not math.isfinite(turn_deg) or turn_deg <= 0.0:
            raise ValueError(f"turn_angle_deg must be > 0, got {turn_angle_deg!r}")
        self.turn_angle_deg = turn_deg
        self.gpu_device_id = int(gpu_device_id)
        self.seed = int(seed)

    def _create_sim(self) -> Any:
        return create_habitat_sim(
            scene_dataset_config=self.scene_dataset_config,
            scene_id=self.scene_id,
            surround_mode=self.surround_mode,
            turn_angle_deg=self.turn_angle_deg,
            gpu_device_id=self.gpu_device_id,
            ingest_views=self.ingest_views,
        )

    @staticmethod
    def _on_sim(sim_obj: Any, fn: Callable[[Any], Any]) -> Any:
        return run_on_sim(sim_obj, fn)

    @staticmethod
    def _geodesic_dist(sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
        return compute_geodesic_dist(sim, start_hab, end_hab)

    def _eval_gt_proximity(
        self,
        sim: Any,
        robot_hab: Sequence[float],
        gt_list: Sequence[HabitatObjectGT],
        stop_radius_m: float,
    ) -> tuple[float, float, bool, HabitatObjectGT | None, dict[str, bool]]:
        return eval_gt_proximity(
            sim,
            robot_hab,
            gt_list,
            stop_radius_m,
            on_sim_fn=self._on_sim,
            geodesic_dist_fn=self._geodesic_dist,
        )

    def _render_reference_goal_image(
        self,
        sim: Any,
        *,
        cam_pos_hab: Sequence[float],
        cam_rot_xyzw: Sequence[float],
        hfov_deg: float | None = None,
        out_path: Path,
    ) -> Path | None:
        """渲染私有 GOAT 参考图像位姿，且不改变机器人状态或地图。"""
        return render_reference_goal_image(
            sim,
            cam_pos_hab=cam_pos_hab,
            cam_rot_xyzw=cam_rot_xyzw,
            hfov_deg=hfov_deg,
            out_path=out_path,
            image_jpeg_quality=self.image_jpeg_quality,
            on_sim_fn=self._on_sim,
        )

    def run_sequential_episode(
        self,
        subtasks: Sequence[HabitatSubtaskSpec],
        *,
        start_hab: Sequence[float] | None = None,
        start_rot_xyzw: Sequence[float] | None = None,
        private_gt_override: dict[str, list[HabitatObjectGT]] | None = None,
        private_ref_poses_by_subtask_id: Mapping[
            str,
            tuple[Sequence[float], Sequence[float]]
            | tuple[Sequence[float], Sequence[float], float | None],
        ] | None = None,
        independent_subtasks: bool = False,
        shared_scene_host: Any = None,
        session_id: str | None = None,
        eval_mode_label: str | None = None,
        stop_gate_mode: str | None = None,
    ) -> dict[str, Any]:
        import quaternion

        episode_stop_gate_mode = self.stop_gate_mode if stop_gate_mode is None else str(stop_gate_mode)
        if episode_stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(
                f"stop_gate_mode must be strict or soft_confirm, got {episode_stop_gate_mode!r}"
            )

        t_ep = time.perf_counter()
        owns_sim = shared_scene_host is None
        sid = str(session_id or f"sess_{self.seed}_{int(time.time() * 1000) % 100000}").strip()
        fb_switches_start = int(getattr(self.chat_client, "fallback_switches", 0))
        fb_served_start = int(getattr(self.chat_client, "fallback_served_turns", 0))
        if owns_sim:
            sim: Any = self._create_sim()
        else:
            sim = shared_scene_host.create_session(sid)

        try:
            cot_log_path = self.output_dir / "agent_cot_traces.jsonl"
            cot_log_path.write_text("", encoding="utf-8")

            target_cats = sorted({st.target_category.strip().lower() for st in subtasks})
            max_stop_r = max((float(st.stop_radius_m) for st in subtasks), default=self.stop_radius_m)
            if private_gt_override is not None:
                private_gt = private_gt_override
            elif not owns_sim and bool(getattr(shared_scene_host, "gt_precomputed", False)):
                private_gt = shared_scene_host.private_gt
            else:
                private_gt = self._on_sim(
                    sim,
                    lambda raw_sim: build_private_hm3d_gt(
                        raw_sim,
                        target_categories=target_cats,
                        num_samples=260,
                        seed=self.seed,
                        max_view_dist_m=max_stop_r,
                    ),
                )

            reg_summarizer = (
                _build_vlm_region_summarizer(self.chat_client.config, self.output_dir)
                if self.enable_vlm_region_summary
                else None
            )
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=self.output_dir,
                stop_radius_m=self.stop_radius_m,
                vision_client=self.vision_client,
                vision_enhance_overlay=self.vision_enhance_overlay,
                vision_score_threshold=self.vision_score_threshold,
                vision_fuse_threshold=self.vision_fuse_threshold,
                memory_backend=self.memory_backend,
                ingest_views=self.ingest_views,
                approach_profile=self.approach_profile,
                strict_ingest_parity=self.strict_ingest_parity,
                region_summarizer_fn=reg_summarizer,
            )

            # 每个会话独占一个 NavMesh。只有精确位置与同一冻结实例集合
            # 完全一致时才可复用结果（包括跨 RPC 封装调用）。
            cached_targets = None
            cached_key = None
            cached_result = None

            def proximity(sim_obj, position, targets, radius):
                nonlocal cached_targets, cached_key, cached_result
                key = (tuple(position), radius)
                if targets is not cached_targets or key != cached_key:
                    cached_result = self._eval_gt_proximity(sim_obj, position, targets, radius)
                    cached_targets, cached_key = targets, key
                return cached_result

            active_state: dict[str, Any] = {
                "target": "",
                "gt_list": [],
                "stop_radius_m": self.stop_radius_m,
                "max_prim_budget": 500,
                "traveled_m": 0.0,
                "primitives_used": 0,
                "oracle_reached": False,
                "min_gt_geo_m": float("inf"),
                "min_gt_euc_m": float("inf"),
                "reached_by_radius": empty_radius_flags(),
                "first_stop_attempted": False,
                "first_stop_success": False,
                "first_stop_gt_geo_m": None,
                "first_stop_gt_euc_m": None,
                "first_stop_traveled_m": None,
                "first_stop_reached_by_radius": None,
                "false_stops": 0,
                "stop_verified_gt": False,
            }
            stepper = EpisodeStepper(
                sim=sim,
                daemon=daemon,
                seed=self.seed,
                approach_profile=self.approach_profile,
                active_state=active_state,
                on_sim_fn=self._on_sim,
                eval_gt_proximity_fn=proximity,
            )

            def _sample_init_pose(raw_sim: Any) -> np.ndarray:
                stepper.seed_pathfinder(raw_sim, 1)
                if start_hab is not None:
                    pt = np.asarray(start_hab, dtype=np.float32)
                else:
                    avail_cats = [c for c in target_cats if private_gt.get(c)]
                    pt = np.asarray(raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
                    for _ in range(40):
                        cand_pt = np.asarray(
                            raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                        )
                        if all(
                            math.isfinite(
                                proximity(
                                    raw_sim, cand_pt, private_gt.get(c, []), max_stop_r
                                )[1]
                            )
                            for c in avail_cats
                        ):
                            pt = cand_pt
                            break
                st0 = raw_sim.agents[0].get_state()
                st0.position = pt
                if start_rot_xyzw is not None and len(start_rot_xyzw) >= 4:
                    rx, ry, rz, rw = [float(v) for v in start_rot_xyzw[:4]]
                    st0.rotation = quaternion.quaternion(rw, rx, ry, rz)
                else:
                    st0.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
                raw_sim.agents[0].set_state(st0)
                return pt

            init_pt = self._on_sim(sim, _sample_init_pose)

            shared_context: PrefixStableContextManager | None = None
            runtime: EmbodiedAgentRuntime | None = None

            frame_store = ObservationFrameStore()
            tools = build_agent_tools(
                frame_store=frame_store,
                daemon=daemon,
                active_target_getter=lambda: str(active_state["target"]),
                step_goal_fn=stepper.step_goal,
                step_primitives_fn=stepper.step_prims,
                step_stairs_fn=stepper.step_stairs,
                record_zone_annotation_fn=stepper.record_zone_note,
                surround_mode=self.surround_mode,
                map_feed_mode=self.map_feed_mode,
                enable_pixel_goal=self.enable_pixel_goal,
                approach_profile=self.approach_profile,
                turn_step_deg=self.turn_angle_deg,
            )

            eff_memory_carryover = (not independent_subtasks) and bool(self.memory_carryover)
            eff_occupancy_carryover = eff_memory_carryover and (not self.reset_occupancy_per_subtask)
            subtask_reports: list[dict[str, Any]] = []
            raw_parity_reports: list[dict[str, Any]] = []
            init_obs_seq = [0]
            for sub_idx, subtask in enumerate(subtasks, start=1):
                confirmed_demoted = 0
                if sub_idx > 1 and not eff_memory_carryover:
                    frame_store.clear_history()
                if independent_subtasks and sub_idx > 1:
                    daemon.reset_world(
                        keep_memory=False,
                        keep_occupancy=False,
                        preserve_ingest_telemetry=True,
                    )
                    shared_context = None
                    runtime = None
                    cat_gts = (
                        private_gt[subtask.subtask_id]
                        if subtask.subtask_id in private_gt
                        else private_gt.get(subtask.target_category.strip().lower(), [])
                    )

                    def _respawn(raw_sim: Any) -> None:
                        stepper.seed_pathfinder(raw_sim, 3)
                        sub_init_pt = init_pt
                        for _ in range(40):
                            cand_pt = np.asarray(
                                raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                            )
                            if not cat_gts:
                                sub_init_pt = cand_pt
                                break
                            _, dg, _, _, _ = proximity(
                                raw_sim, cand_pt, cat_gts, subtask.stop_radius_m
                            )
                            if math.isfinite(dg) and dg >= 1.5:
                                sub_init_pt = cand_pt
                                break
                        st_r = raw_sim.agents[0].get_state()
                        st_r.position = sub_init_pt
                        st_r.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
                        raw_sim.agents[0].set_state(st_r)

                    self._on_sim(sim, _respawn)
                elif sub_idx > 1:
                    if not eff_memory_carryover:
                        # 冷启动消融臂在跨子任务时同步清空占据图与运动索引，但保留整集级视角入库遥测
                        daemon.reset_world(
                            keep_memory=False,
                            keep_occupancy=False,
                            preserve_ingest_telemetry=True,
                        )
                        shared_context = None
                        runtime = None
                    else:
                        if not eff_occupancy_carryover:
                            daemon.reset_world(
                                keep_memory=True,
                                keep_occupancy=False,
                                preserve_ingest_telemetry=True,
                            )
                        # 保留跨任务拓扑与候选坐标，经规范接口作废旧 confirmed 并隔离新任务展示槽绑定
                        confirmed_demoted = invalidate_subtask_confirmed_beliefs(
                            daemon,
                            subtask_id=subtask.subtask_id,
                        )
                        reset_subtask_rank_bindings(daemon, subtask_key=subtask.subtask_id)

                category = subtask.target_category.strip()
                description = (getattr(subtask, 'description', None) or '').strip()
                instruction = (getattr(subtask, 'instruction', None) or '').strip()
                target_description = next((
                    text for text in (description, instruction)
                    if text and text.rstrip('.!?').strip().casefold() != category.casefold()
                ), None)
                if target_description is None and getattr(subtask, 'goal_modality', None) == 'description':
                    target_description = description or instruction or category
                daemon.set_active_target(category, target_description=target_description)
                gt_list = (
                    private_gt[subtask.subtask_id]
                    if subtask.subtask_id in private_gt
                    else private_gt.get(subtask.target_category.strip().lower(), [])
                )
                _, _, sub_start_h = daemon.agent_pose()
                init_euc_m, optimal_geo_m, reached_init, _, init_flags = proximity(
                    sim, sub_start_h, gt_list, subtask.stop_radius_m
                )
                if not gt_list or not math.isfinite(optimal_geo_m):
                    invalid_row = {
                        "subtask_id": subtask.subtask_id,
                        "target_category": subtask.target_category,
                        "valid_gt": bool(gt_list),
                        "skipped_reason": "unreachable_from_start" if gt_list else "missing_gt",
                        "first_stop_attempted": False,
                        "first_stop_status": "not_attempted",
                        "first_stop_reached_by_radius": None,
                        "sr": 0.0,
                        "first_stop_sr": 0.0,
                        "osr": 0.0,
                        "spl": 0.0,
                        "optimal_geodesic_m": None,
                        "traveled_m": 0.0,
                        "stop_called": False,
                        "steps_used": 0,
                        "memory_diagnostics": daemon.memory.diagnostic_metrics(),
                    }
                    subtask_reports.append(invalid_row)
                    raw_parity_reports.append(invalid_row)
                    continue

                active_state.update(
                    {
                        "target": subtask.target_category,
                        "gt_list": gt_list,
                        "stop_radius_m": float(subtask.stop_radius_m),
                        "max_prim_budget": max(1, int(subtask.max_primitive_steps)),
                        "traveled_m": 0.0,
                        "primitives_used": 0,
                        "oracle_reached": bool(reached_init),
                        "min_gt_geo_m": float(optimal_geo_m),
                        "min_gt_euc_m": float(init_euc_m),
                        "reached_by_radius": dict(init_flags),
                        "first_stop_attempted": False,
                        "first_stop_success": False,
                        "first_stop_radius_flags": None,
                        "first_stop_gt_geo_m": None,
                        "first_stop_gt_euc_m": None,
                        "first_stop_traveled_m": None,
                        "first_stop_reached_by_radius": None,
                        "false_stops": 0,
                        "stop_verified_gt": False,
                        "subtask_confirmed_beliefs_reset": int(confirmed_demoted),
                        "subtask_fresh_verification_rejects": 0,
                        "stop_gate_exhausted_events": 0,
                        "stop_gate_replan_exhausted": False,
                    }
                )

                stop_contract = resolve_stop_contract(
                    eval_mode_label=eval_mode_label,
                    approach_profile=self.approach_profile,
                    stop_radius_m=float(subtask.stop_radius_m),
                )
                daemon.stop_radius_m = float(stop_contract.verifier_stop_radius_m)
                daemon.memory.default_stop_radius_m = float(stop_contract.verifier_stop_radius_m)
                ing0 = daemon.ingest_sensor_frame(
                    force_keyframe=True,
                    run_baseline_vision=True,
                    active_target=subtask.target_category,
                )
                init_obs_raw = sim.get_sensor_observations()
                if self.surround_mode != "none" and self.ingest_views != "surround4":
                    update_surround_occupancy(daemon, init_obs_raw)
                init_obs_seq[0] += 1
                init_imgs: list[ImageAttachment] = []
                ref_imgs: list[ImageAttachment] = []
                subtask_ref_path: Path | None = None
                if (
                    private_ref_poses_by_subtask_id is not None
                    and subtask.subtask_id in private_ref_poses_by_subtask_id
                ):
                    import re as _re

                    ref_spec = private_ref_poses_by_subtask_id[subtask.subtask_id]
                    ref_pos = ref_spec[0]
                    ref_rot = ref_spec[1]
                    ref_hfov = float(ref_spec[2]) if len(ref_spec) >= 3 and ref_spec[2] is not None else None
                    safe_sid = _re.sub(r"[^A-Za-z0-9._-]+", "_", subtask.subtask_id).strip("._-") or "ref"
                    ref_path = self._render_reference_goal_image(
                        sim,
                        cam_pos_hab=ref_pos,
                        cam_rot_xyzw=ref_rot,
                        hfov_deg=ref_hfov,
                        out_path=daemon.frames_dir / f"goal_ref_{safe_sid}.jpg",
                    )
                    if ref_path is None:
                        raise RuntimeError(f"reference_image_render_failed: {subtask.subtask_id}")
                    subtask_ref_path = ref_path
                    att_ref = ImageAttachment(
                        ref_path,
                        "TARGET_REFERENCE_IMAGE (find this exact target object instance)",
                    )
                    ref_imgs.append(att_ref)
                    init_imgs.append(att_ref)
                init_imgs.extend(
                    render_surround_images(
                        obs=init_obs_raw,
                        frames_dir=daemon.frames_dir,
                        seq=init_obs_seq[0],
                        surround_mode=self.surround_mode,
                        front_vis_path=daemon.current_vis_rgb_path,
                        front_raw_path=daemon.current_raw_rgb_path,
                        prefix="init",
                        frame_store=frame_store,
                        robot_pose=daemon.agent_pose()[:2],
                        keyframe_id=daemon.current_kf_id,
                        sensor_poses=capture_sensor_poses(sim),
                    )
                )
                init_imgs.extend(
                    render_map_attachments(
                        daemon,
                        subtask.target_category,
                        frames_dir=daemon.frames_dir,
                        seq=init_obs_seq[0],
                        map_feed_mode=self.map_feed_mode,
                        include_floorplan=True,
                        force_floorplan=True,
                        prefix="init",
                    )
                )

                raw_cands0 = daemon.current_candidates(subtask.target_category)
                cands0 = enrich_candidates_for_tool(
                    daemon,
                    raw_cands0,
                    robot_xyz=ing0["robot_mem"],
                    record_bindings=True,
                )
                subtask_goal_modality = (
                    "image"
                    if ref_imgs
                    else (
                        "description"
                        if (
                            getattr(subtask, "goal_modality", None) == "description"
                            or bool(description)
                        )
                        else "object"
                    )
                )
                subtask_ref_embedding: Sequence[float] | None = None
                if (
                    subtask_goal_modality == "image"
                    and subtask_ref_path is not None
                    and getattr(daemon, "vision_client", None) is not None
                    and callable(getattr(daemon.vision_client, "embed_image", None))
                ):
                    # 仅在参考目标经唯一精确定位后对裁切前景计算嵌入，严禁直接对含多实例/背景的整张参考图求嵌入
                    ref_rgb_init = _load_rgb_array(subtask_ref_path)
                    ref_loc_init = (
                        _resolve_localized_reference_crop(
                            ref_rgb_init,
                            daemon=daemon,
                            target_category=subtask.target_category,
                        )
                        if ref_rgb_init is not None
                        else None
                    )
                    if ref_rgb_init is not None and ref_loc_init is not None:
                        crop_path_init = _save_localized_reference_crop(
                            ref_rgb_init, ref_loc_init[1], subtask_ref_path
                        )
                        if crop_path_init is not None:
                            try:
                                subtask_ref_embedding = daemon.vision_client.embed_image(crop_path_init)
                            except Exception:
                                subtask_ref_embedding = None
                subtask_desc_embedding: Sequence[float] | None = None
                if (
                    subtask_goal_modality == "description"
                    and target_description
                    and getattr(daemon, "vision_client", None) is not None
                    and callable(getattr(daemon.vision_client, "embed_text", None))
                ):
                    try:
                        subtask_desc_embedding = daemon.vision_client.embed_text(target_description)
                    except Exception:
                        subtask_desc_embedding = None
                # 跨子任务核验凭据与表面门及拒停预算彻底解耦；图像/描述模态同样强制实例级模态核验
                has_carried_memory_state = bool(
                    confirmed_demoted > 0 or len(daemon.memory.graph.objects) > 0
                )
                fresh_verification_required = bool(
                    subtask_goal_modality in ("image", "description")
                    or (
                        sub_idx > 1
                        and eff_memory_carryover
                        and (
                            self.pre_stop_sensor_gate
                            or (not self.stop_advances_subtask)
                            or has_carried_memory_state
                        )
                    )
                )
                init_obs = {
                    "subtask": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "robot_xyz": ing0["robot_mem"],
                    "yaw_deg": ing0["yaw_deg"],
                    "region_id": ing0["zone_id"],
                    "region_label": ing0.get("region_label", "open_area"),
                    "keyframe_id": ing0["keyframe_id"],
                    "map_revision": daemon.memory.map_revision,
                    "stop_contract": stop_contract.to_prompt_dict(),
                    "confirmed_beliefs_reset": int(confirmed_demoted),
                    "requires_fresh_verification": fresh_verification_required,
                    "map_digest": build_compact_map_digest(daemon, subtask.target_category),
                    "candidates": cands0,
                    "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
                    "global_region_memory": daemon.region_memory.region_summaries(ing0["robot_mem"]),
                }

                is_transition = shared_context is not None
                if is_transition and shared_context is not None:
                    shared_context.set_active_reference_images(())
                    if shared_context.needs_token_compaction():
                        shared_context.compact(daemon.milestone_summary(subtask.target_category))
                    elif shared_context.needs_image_offload():
                        shared_context.offload_oldest_images()
                        if (
                            shared_context._exceeds_image_or_payload_limits()
                            and len(shared_context._turn_groups) > 1
                        ):
                            shared_context.compact(daemon.milestone_summary(subtask.target_category))
                if shared_context is None:
                    shared_context = PrefixStableContextManager(
                        system_prompt=build_agent_system_prompt(
                            surround_mode=self.surround_mode,
                            map_feed_mode=self.map_feed_mode,
                            enable_pixel_goal=self.enable_pixel_goal,
                            approach_profile=self.approach_profile,
                            eval_mode_label=eval_mode_label,
                            stop_radius_m=float(subtask.stop_radius_m),
                            stop_gate_mode=episode_stop_gate_mode,
                        ),
                        initial_task_prompt=build_subtask_prompt(
                            subtask_index=sub_idx,
                            total_subtasks=len(subtasks),
                            target_category=subtask.target_category,
                            instruction=subtask.instruction,
                            stop_radius_m=float(subtask.stop_radius_m),
                            max_primitive_steps=int(subtask.max_primitive_steps),
                            eval_mode_label=eval_mode_label,
                            approach_profile=self.approach_profile,
                            enable_pixel_goal=self.enable_pixel_goal,
                            is_transition=False,
                            goal_modality=subtask_goal_modality,
                            requires_fresh_verification=fresh_verification_required,
                        ),
                        allowed_image_roots=[self.output_dir.resolve()],
                        max_context_tokens=self.max_context_tokens,
                        soft_compaction_tokens=self.soft_compaction_tokens,
                        keep_recent_groups=4,
                        max_active_images=self.max_active_images,
                        max_payload_bytes=self.max_payload_bytes,
                        image_offload_batch=self.image_offload_batch,
                        image_compress_max_bytes=self.image_compress_max_bytes,
                        image_jpeg_quality=self.image_jpeg_quality,
                    )

                from .sim_helpers import record_accepted_viewpoint_stop

                def _on_stop_attempt(ver: FinishCheckResult) -> None:
                    is_first = not active_state["first_stop_attempted"]
                    active_state["first_stop_attempted"] = True
                    _, _, r_hab = daemon.agent_pose()
                    euc_now, geo_now, _, _, fs_flags = proximity(
                        sim, r_hab, gt_list, subtask.stop_radius_m
                    )
                    if is_first:
                        active_state["first_stop_gt_geo_m"] = float(geo_now)
                        active_state["first_stop_gt_euc_m"] = float(euc_now)
                        active_state["first_stop_traveled_m"] = float(active_state["traveled_m"])
                        active_state["first_stop_radius_flags"] = dict(fs_flags)
                        active_state["first_stop_reached_by_radius"] = {
                            k: bool(active_state["reached_by_radius"].get(k, False) or fs_flags.get(k, False))
                            for k in fs_flags
                        }
                    if ver.allowed:
                        record_accepted_viewpoint_stop(
                            active_state, geo_now, subtask.stop_radius_m, is_first=is_first,
                        )

                _min_clearance_by_profile = {"stretch_viewpoint": 0.25}
                verifier = ObjectNavFinishVerifier(
                    daemon=daemon,
                    target_category=subtask.target_category,
                    stop_radius_m=stop_contract.verifier_stop_radius_m,
                    max_surface_distance_m=stop_contract.online_surface_proxy_m,
                    min_forward_clearance_m=_min_clearance_by_profile.get(self.approach_profile, 0.40),
                    stop_advances_subtask=self.stop_advances_subtask,
                    pre_stop_sensor_gate=self.pre_stop_sensor_gate,
                    stop_gate_mode=episode_stop_gate_mode,
                    max_pre_stop_rejects=self.max_pre_stop_rejects,
                    enable_pixel_goal=self.enable_pixel_goal,
                    on_attempt_cb=_on_stop_attempt,
                )
                if episode_stop_gate_mode == "soft_confirm":
                    verifier.set_soft_context(
                        subtask_id=subtask.subtask_id,
                        goal_modality=subtask_goal_modality,
                        subtask_index=sub_idx,
                        reference_image_path=subtask_ref_path,
                    )

                # 按子任务维护独立核验凭据、finish_latch 与停门耗尽重规划状态机
                subtask_observed_kf_ids: set[str] = (
                    {str(ing0["keyframe_id"])} if ing0.get("keyframe_id") else set()
                )
                subtask_credential: dict[str, Any] = {
                    "required": fresh_verification_required,
                    "issued": False,
                    "ever_issued": False,
                    "source_tool": None,
                    "view": None,
                    "keyframe_id": None,
                    "issued_map_revision": None,
                    "verified_object_id": None,
                    "verified_detection_id": None,
                    "subtask_id": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "goal_modality": subtask_goal_modality,
                    "modality_matched": False,
                    "revoked_reason": "",
                    "active_fresh_claim_key": None,
                    "consecutive_fresh_rejects": 0,
                }
                raw_subtask_cap = int(getattr(verifier, "max_subtask_pre_stop_rejects", 0) or 0)
                max_subtask_reject_budget = (
                    raw_subtask_cap
                    if raw_subtask_cap > 0
                    else max(6, int(self.max_pre_stop_rejects) * 3)
                )
                stop_gate_state: dict[str, Any] = {
                    "consecutive_claim_exhausted": 0,
                    "subtask_total_rejects": 0,
                    "subtask_budget_exhausted": False,
                    "last_exhausted_sig": None,
                    "last_claim_key": None,
                    "force_replan_notice": "",
                }
                finish_latch_state: dict[str, Any] = {
                    "armed": False,
                    "turns_since_armed": 0,
                    "armed_turns_total": 0,
                    "recheck_calls_used": 0,
                    "recheck_calls_blocked": 0,
                    "surface_m": None,
                    "keyframe_id": None,
                }

                def _revoke_subtask_credential(reason: str = "") -> None:
                    """在换帧、反证或改标时立即撤销当前已签发凭据，防止失效凭据在同帧继续放行正式 STOP。"""
                    subtask_credential["issued"] = False
                    subtask_credential["verified_object_id"] = None
                    subtask_credential["verified_detection_id"] = None
                    subtask_credential["issued_map_revision"] = None
                    subtask_credential["modality_matched"] = False
                    if reason:
                        subtask_credential["revoked_reason"] = reason

                def _clear_disambiguation_if_matches(oid: str | None) -> None:
                    """若同帧反证/改标命中已消歧实例，立即清除 daemon 上的消歧凭据。"""
                    cur_d_oid = getattr(daemon, "latest_disambiguated_object_id", None)
                    if not oid or (cur_d_oid is not None and str(cur_d_oid) == str(oid)):
                        daemon.latest_disambiguated_ok = False
                        daemon.latest_disambiguated_object_id = None
                        daemon.latest_disambiguated_det_id = None

                def _disarm_finish_latch() -> None:
                    """出现反证、竞争类、无有效记忆或条件失效时立即解除 finish_latch 并清零复核计数。"""
                    finish_latch_state["armed"] = False
                    finish_latch_state["turns_since_armed"] = 0
                    finish_latch_state["recheck_calls_used"] = 0
                    finish_latch_state["surface_m"] = None
                    finish_latch_state["keyframe_id"] = None

                def _sync_verifier_credential(
                    cred_oid: str | None,
                    *,
                    map_revision: int | None = None,
                    keyframe_id: str | None = None,
                    detection_id: str | None = None,
                    modality_matched: bool | None = None,
                ) -> None:
                    """仅经可信属性/方法向 verifier 同步完整凭据（对象、修订、帧、检测 ID、模态结论）。"""
                    set_cred_fn = getattr(verifier, "set_verified_credential_object_id", None)
                    if callable(set_cred_fn):
                        try:
                            sig = inspect.signature(set_cred_fn)
                            params = sig.parameters
                            has_varkw = any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                            )
                            cred_kw: dict[str, Any] = {}
                            if has_varkw or "map_revision" in params:
                                cred_kw["map_revision"] = map_revision
                            if has_varkw or "keyframe_id" in params:
                                cred_kw["keyframe_id"] = keyframe_id
                            if has_varkw or "detection_id" in params:
                                cred_kw["detection_id"] = detection_id
                            if has_varkw or "modality_matched" in params:
                                cred_kw["modality_matched"] = modality_matched
                            set_cred_fn(cred_oid, **cred_kw)
                        except (TypeError, ValueError):
                            set_cred_fn(cred_oid)
                    else:
                        setattr(verifier, "verified_credential_object_id", cred_oid)

                def _refresh_finish_latch(*, advance_turn: bool = False) -> None:
                    """向只读 verifier 同步完整凭据（含签发修订）并判定 finish_latch；凭据过期立即解除武装释放复核额度。"""
                    if episode_stop_gate_mode == "soft_confirm":
                        return
                    cur_kf = daemon.current_kf_id
                    cur_map_rev = int(getattr(daemon.memory, "map_revision", 0) or 0)
                    cred_oid_now: str | None = None
                    if subtask_credential["required"]:
                        cand_cred_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                        raw_issued_rev = subtask_credential.get("issued_map_revision")
                        rev_expired = bool(
                            raw_issued_rev is not None and int(raw_issued_rev) != cur_map_rev
                        )
                        if (
                            not subtask_credential["issued"]
                            or subtask_credential["keyframe_id"] != cur_kf
                            or rev_expired
                            or not cand_cred_oid
                            or not subtask_credential.get("modality_matched")
                            or not _is_object_belief_active_for_target(
                                daemon, cand_cred_oid, subtask.target_category
                            )
                        ):
                            if rev_expired and subtask_credential["issued"]:
                                _revoke_subtask_credential("credential_map_revision_stale")
                            _sync_verifier_credential(None)
                            _disarm_finish_latch()
                            return
                        cred_oid_now = cand_cred_oid
                        _sync_verifier_credential(
                            cred_oid_now,
                            map_revision=(int(raw_issued_rev) if raw_issued_rev is not None else None),
                            keyframe_id=(
                                str(subtask_credential["keyframe_id"])
                                if subtask_credential.get("keyframe_id") is not None
                                else None
                            ),
                            detection_id=(
                                str(subtask_credential["verified_detection_id"]).strip() or None
                                if subtask_credential.get("verified_detection_id") is not None
                                else None
                            ),
                            modality_matched=bool(subtask_credential.get("modality_matched", False)),
                        )
                    else:
                        _sync_verifier_credential(None)

                    hard_limit = (
                        stop_contract.online_surface_proxy_m
                        if stop_contract.online_surface_proxy_m is not None
                        else stop_contract.verifier_stop_radius_m
                    )
                    best_surf: float | None = None
                    eval_latch_fn = getattr(verifier, "evaluate_finish_latch_readiness", None)
                    can_arm_fn = getattr(verifier, "can_arm_finish_latch", None)
                    if callable(eval_latch_fn):
                        latch_info = eval_latch_fn(
                            verified_object_id=cred_oid_now,
                            min_det_score=self.vision_score_threshold,
                            hard_limit_m=float(hard_limit),
                        )
                        if not bool(latch_info.get("can_arm", False)):
                            _disarm_finish_latch()
                            return
                        raw_s = latch_info.get("surface_m")
                        best_surf = float(raw_s) if isinstance(raw_s, (int, float)) else 0.0
                    elif callable(can_arm_fn):
                        if not bool(
                            can_arm_fn(
                                verified_object_id=cred_oid_now,
                                min_det_score=self.vision_score_threshold,
                                hard_limit_m=float(hard_limit),
                            )
                        ):
                            _disarm_finish_latch()
                            return
                        all_dets = getattr(daemon, "current_detections", ())
                        dets = _matching_target_detections(
                            all_dets,
                            subtask.target_category,
                            min_score=self.vision_score_threshold,
                        )
                        best_surf = min(
                            (float(getattr(d, "surface_distance_m", float("inf"))) for d in dets),
                            default=0.0,
                        )
                    else:
                        all_dets = getattr(daemon, "current_detections", ())
                        dets = _matching_target_detections(
                            all_dets,
                            subtask.target_category,
                            min_score=self.vision_score_threshold,
                        )
                        close_dets = [
                            d
                            for d in dets
                            if float(getattr(d, "surface_distance_m", float("inf"))) <= float(hard_limit)
                        ]
                        if not close_dets:
                            _disarm_finish_latch()
                            return
                        matched_close = [
                            d
                            for d in close_dets
                            if (
                                (oid_d := _resolve_unique_detection_object_id(
                                    daemon, subtask.target_category, kf_id=cur_kf, det=d
                                ))
                                is not None
                                and (cred_oid_now is None or oid_d == cred_oid_now)
                            )
                        ]
                        if not matched_close:
                            _disarm_finish_latch()
                            return
                        best_target_score = max(
                            float(getattr(d, "score", 0.0) or 0.0) for d in matched_close
                        )
                        if _has_competing_confusor_detection(
                            all_dets, subtask.target_category, best_target_score
                        ):
                            _disarm_finish_latch()
                            return
                        best_surf = min(
                            float(getattr(d, "surface_distance_m", float("inf"))) for d in matched_close
                        )

                    if finish_latch_state["armed"]:
                        if advance_turn:
                            finish_latch_state["turns_since_armed"] = (
                                int(finish_latch_state["turns_since_armed"]) + 1
                            )
                    else:
                        finish_latch_state["armed"] = True
                        finish_latch_state["turns_since_armed"] = 0
                        finish_latch_state["recheck_calls_used"] = 0
                    if advance_turn:
                        finish_latch_state["armed_turns_total"] = (
                            int(finish_latch_state["armed_turns_total"]) + 1
                        )
                    finish_latch_state["surface_m"] = best_surf
                    finish_latch_state["keyframe_id"] = cur_kf

                def _tail_status_hook(_t_idx: int) -> str:
                    _refresh_finish_latch(advance_turn=True)
                    rid = daemon.region_memory.current_region_id or daemon.current_zone_id or "R?"
                    reg_obj = daemon.region_memory.regions.get(str(rid))
                    rlbl = reg_obj.primary_label if reg_obj is not None else "open_area"
                    tex_m = daemon.texture_selector.diagnostic_metrics()
                    parts = [
                        f"[map_rev={daemon.memory.map_revision} | region={rid}({rlbl}) | "
                        f"regions={len(daemon.region_memory.regions)} | "
                        f"tex_kfs={tex_m['retained_texture_keyframes']}/{tex_m['total_candidates_admitted']} | "
                        f"atomic={active_state['primitives_used']}/{active_state['max_prim_budget']}]"
                    ]
                    notice = str(stop_gate_state.get("force_replan_notice") or "").strip()
                    if notice:
                        parts.append(notice)
                    elif finish_latch_state["armed"]:
                        surf_v = float(finish_latch_state["surface_m"] or 0.0)
                        if (
                            int(finish_latch_state["turns_since_armed"]) <= 0
                            and int(finish_latch_state["recheck_calls_used"]) < 1
                        ):
                            parts.append(
                                f"[FINISH_LATCH_ARMED: target identity & distance satisfied "
                                f"(surface={surf_v:.2f}m); perform at most 1 quick contrastive "
                                "check or call finish_task immediately — do NOT back off for framing.]"
                            )
                        else:
                            parts.append(
                                "[FINISH_LATCH_FINAL: verification budget reached; call "
                                "finish_task now unless target was refuted.]"
                            )
                    return "\n".join(parts)

                def _consume_stop_gate_exhaustion(res_chk: FinishCheckResult) -> None:
                    """全入口统一记一次整题拒停计数，并独立消费单声明连续耗尽与整题总上限（绝不因换声明绕过整题上限）。"""
                    if episode_stop_gate_mode == "soft_confirm":
                        return
                    cur_sig = (daemon.current_kf_id, int(active_state["primitives_used"]))
                    if (
                        stop_gate_state["last_exhausted_sig"] is not None
                        and stop_gate_state["last_exhausted_sig"] != cur_sig
                    ):
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = None
                        if not stop_gate_state["subtask_budget_exhausted"]:
                            stop_gate_state["force_replan_notice"] = ""
                    if res_chk.allowed:
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = None
                        stop_gate_state["force_replan_notice"] = ""
                        return

                    # 所有实际处理的 finish_task 拒绝（含缺凭据前置拦截、冲突引用与 verifier 拒绝）共用整题总计数
                    stop_gate_state["subtask_total_rejects"] = (
                        int(stop_gate_state["subtask_total_rejects"]) + 1
                    )
                    meta = res_chk.metadata if isinstance(res_chk.metadata, Mapping) else {}
                    claim_key = str(
                        meta.get("claim_key")
                        or meta.get("resolved_object_id")
                        or res_chk.reason
                        or ""
                    ).strip()
                    subtask_exhausted = bool(
                        meta.get("subtask_budget_exhausted")
                        or (
                            max_subtask_reject_budget > 0
                            and int(stop_gate_state["subtask_total_rejects"]) >= max_subtask_reject_budget
                        )
                    )
                    if isinstance(res_chk.metadata, dict):
                        res_chk.metadata["subtask_total_reject_count"] = int(
                            stop_gate_state["subtask_total_rejects"]
                        )
                        res_chk.metadata["max_subtask_pre_stop_rejects"] = int(
                            max_subtask_reject_budget
                        )
                        if subtask_exhausted:
                            res_chk.metadata["subtask_budget_exhausted"] = True
                            res_chk.metadata["budget_exhausted"] = True
                            res_chk.metadata["reject_exhausted"] = True
                            res_chk.metadata["gate_state"] = "reject_exhausted"
                            res_chk.metadata["force_replan_or_abort"] = True

                    is_exhausted = bool(
                        subtask_exhausted
                        or meta.get("force_replan_or_abort")
                        or meta.get("reject_exhausted")
                        or str(meta.get("gate_state") or "").strip() == "reject_exhausted"
                        or str(meta.get("stop_decision") or "").strip() == "reject_exhausted"
                    )
                    if not is_exhausted:
                        # 遇到普通拒绝（reject_retry）断开上一次连续声明耗尽序列，避免 A,A,B,B 在第 4 次提前误杀
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = claim_key
                        if not stop_gate_state["subtask_budget_exhausted"]:
                            stop_gate_state["force_replan_notice"] = ""
                        return

                    active_state["stop_gate_exhausted_events"] = (
                        int(active_state["stop_gate_exhausted_events"]) + 1
                    )
                    stop_gate_state["last_exhausted_sig"] = cur_sig
                    # 整题总预算耗尽独立消费：达到整题上限后即使交替切换声明 A/B 或冲突引用也立即锁止退出
                    if subtask_exhausted:
                        stop_gate_state["subtask_budget_exhausted"] = True
                        stop_gate_state["last_claim_key"] = claim_key
                        stop_gate_state["force_replan_notice"] = (
                            "[FORCE_ABORT_SUBTASK_STOP_BUDGET: subtask total stop-gate reject budget "
                            "exhausted; further finish_task attempts are blocked.]"
                        )
                        active_state["stop_gate_replan_exhausted"] = True
                        return

                    if (
                        stop_gate_state["last_claim_key"] is not None
                        and claim_key
                        and stop_gate_state["last_claim_key"] != claim_key
                    ):
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                    stop_gate_state["last_claim_key"] = claim_key
                    stop_gate_state["consecutive_claim_exhausted"] = (
                        int(stop_gate_state["consecutive_claim_exhausted"]) + 1
                    )
                    stop_gate_state["force_replan_notice"] = (
                        "[FORCE_REPLAN_REQUIRED: stop gate rejected on exhausted evidence; "
                        "do NOT repeat finish_task without moving or acquiring fresh visual evidence, "
                        "or this subtask will abort.]"
                    )
                    if int(stop_gate_state["consecutive_claim_exhausted"]) >= 2:
                        active_state["stop_gate_replan_exhausted"] = True

                def _resolve_finish_claimed_oid(args_map: Mapping[str, Any]) -> tuple[str | None, str | None]:
                    """统一解析 finish_task 的 object_id / target_object_id / target_id 三参数并校验冲突。"""
                    raw_oid = str(args_map.get("object_id") or "").strip()
                    raw_toid = str(args_map.get("target_object_id") or "").strip()
                    raw_tid = str(args_map.get("target_id") or "").strip()
                    resolved_set: list[str] = []
                    cands_now = daemon.current_candidates(subtask.target_category)
                    for raw_ref, as_target_id in (
                        (raw_oid, False),
                        (raw_toid, False),
                        (raw_tid, True),
                    ):
                        if not raw_ref:
                            continue
                        ref_info = resolve_target_reference(
                            daemon,
                            object_id=(None if as_target_id else raw_ref),
                            target_id=(raw_ref if as_target_id else None),
                            candidates=cands_now,
                            target_label=subtask.target_category,
                        )
                        cand_oid = str(ref_info.get("resolved_object_id") or "").strip() or raw_ref
                        if cand_oid not in resolved_set:
                            resolved_set.append(cand_oid)
                    if len(resolved_set) > 1:
                        return None, "conflicting_target_references"
                    return (resolved_set[0] if resolved_set else None), None

                def _subtask_before_finish_hook(call: Any) -> FinishCheckResult:
                    if episode_stop_gate_mode == "soft_confirm":
                        return verifier(call)
                    # 若整题停门预算已耗尽，立即短路拦截，避免同轮批调用或交替切换声明继续消耗 STOP 尝试
                    if bool(active_state["stop_gate_replan_exhausted"]) or bool(
                        stop_gate_state["subtask_budget_exhausted"]
                    ):
                        return FinishCheckResult(
                            allowed=False,
                            reason="subtask_stop_budget_exhausted",
                            metadata={
                                "stop_decision": "reject",
                                "gate_state": "reject_exhausted",
                                "reject_exhausted": True,
                                "subtask_budget_exhausted": True,
                                "budget_exhausted": True,
                                "force_replan_or_abort": True,
                                "reason_code": "subtask_stop_budget_exhausted",
                                "next_action": "REACQUIRE_TARGET",
                                "hint": "Subtask stop-gate reject budget already exhausted.",
                            },
                        )

                    args_map = call.arguments if isinstance(getattr(call, "arguments", None), Mapping) else {}
                    claimed_oid, claim_err = _resolve_finish_claimed_oid(args_map)
                    if claim_err is not None:
                        # 冲突引用是一次独立的实际处理声明，必须打断前一个缺凭据声明的连续序列，同时照常计入整题总上限
                        subtask_credential["active_fresh_claim_key"] = None
                        subtask_credential["consecutive_fresh_rejects"] = 0
                        res_conf = FinishCheckResult(
                            allowed=False,
                            reason=claim_err,
                            metadata={
                                "stop_decision": "reject",
                                "reason_code": claim_err,
                                "next_action": "REACQUIRE_TARGET",
                                "hint": "Conflicting object_id / target_object_id / target_id passed to finish_task.",
                            },
                        )
                        if not self.stop_advances_subtask:
                            _on_stop_attempt(res_conf)
                        _consume_stop_gate_exhaustion(res_conf)
                        return res_conf

                    cred_oid_for_verifier: str | None = None
                    cred_rev_for_verifier: int | None = None
                    cred_kf_for_verifier: str | None = None
                    cred_det_for_verifier: str | None = None
                    cred_mod_for_verifier: bool | None = None
                    if subtask_credential["required"]:
                        cur_kf = daemon.current_kf_id
                        cred_stale = bool(
                            subtask_credential["issued"]
                            and subtask_credential["keyframe_id"] != cur_kf
                        )
                        if cred_stale:
                            _revoke_subtask_credential("frame_changed")

                        cred_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                        cred_revoked_belief = False
                        if subtask_credential["issued"] and cred_oid:
                            if not _is_object_belief_active_for_target(
                                daemon, cred_oid, subtask.target_category
                            ):
                                _revoke_subtask_credential("belief_refuted_or_relabeled")
                                _clear_disambiguation_if_matches(cred_oid)
                                cred_oid = ""
                                cred_revoked_belief = True

                        cur_map_rev = int(getattr(daemon.memory, "map_revision", 0) or 0)
                        raw_issued_rev = subtask_credential.get("issued_map_revision")
                        cred_rev_stale = bool(
                            subtask_credential["issued"]
                            and raw_issued_rev is not None
                            and int(raw_issued_rev) != cur_map_rev
                        )
                        if cred_rev_stale:
                            _revoke_subtask_credential("credential_map_revision_stale")
                            cred_stale = True

                        oid_mismatch = bool(
                            subtask_credential["issued"]
                            and claimed_oid
                            and cred_oid
                            and claimed_oid != cred_oid
                        )
                        cred_invalid = bool(
                            not subtask_credential["issued"]
                            or not cred_oid
                            or not subtask_credential.get("modality_matched")
                            or oid_mismatch
                        )

                        if cred_invalid:
                            fresh_claim_key = (
                                f"fresh:{subtask.subtask_id}:"
                                f"{claimed_oid or cred_oid or subtask.target_category}"
                            )
                            # 缺凭据分支按当前 claim_key 隔离单声明连续数（换声明从 1 起算），整题总计数继续单调递增
                            if fresh_claim_key == subtask_credential.get("active_fresh_claim_key"):
                                subtask_credential["consecutive_fresh_rejects"] = (
                                    int(subtask_credential["consecutive_fresh_rejects"]) + 1
                                )
                            else:
                                subtask_credential["active_fresh_claim_key"] = fresh_claim_key
                                subtask_credential["consecutive_fresh_rejects"] = 1
                            active_state["subtask_fresh_verification_rejects"] = (
                                int(active_state["subtask_fresh_verification_rejects"]) + 1
                            )
                            fresh_limit = max(2, int(self.max_pre_stop_rejects))
                            exhausted_fresh = (
                                int(subtask_credential["consecutive_fresh_rejects"]) >= fresh_limit
                            )
                            if oid_mismatch:
                                guard_reason = "subtask_verification_object_mismatch"
                            elif (
                                cred_revoked_belief
                                or subtask_credential.get("revoked_reason") == "belief_refuted_or_relabeled"
                            ):
                                guard_reason = "subtask_verification_revoked_belief"
                            elif cred_stale or subtask_credential["ever_issued"]:
                                guard_reason = "subtask_verification_stale_frame"
                            else:
                                guard_reason = "subtask_requires_fresh_verification"
                            meta_guard: dict[str, Any] = {
                                "stop_decision": "reject",
                                "gate_state": "reject_exhausted" if exhausted_fresh else "active",
                                "reject_exhausted": exhausted_fresh,
                                "reason_code": guard_reason,
                                "claim_key": fresh_claim_key,
                                "next_action": "REACQUIRE_TARGET",
                                "confirmed_beliefs_reset": int(confirmed_demoted),
                                "fresh_verification_reject_count": int(
                                    subtask_credential["consecutive_fresh_rejects"]
                                ),
                                "verified_keyframe_id": subtask_credential.get("keyframe_id"),
                                "current_keyframe_id": cur_kf,
                                "verified_object_id": cred_oid or None,
                                "claimed_object_id": claimed_oid,
                                "budget_exhausted": exhausted_fresh,
                                "force_replan_or_abort": exhausted_fresh,
                                "hint": (
                                    "STOP rejected: fresh current-frame target verification "
                                    "credential is missing, revoked after belief refutation, stale "
                                    "after frame change, or mismatched with the claimed instance. "
                                    "Verify the target on the current frame before calling finish_task."
                                ),
                            }
                            if exhausted_fresh:
                                meta_guard["terminal_guidance"] = "abort_or_replan"
                            res_guard = FinishCheckResult(
                                allowed=False,
                                reason=guard_reason,
                                metadata=meta_guard,
                            )
                            if not self.stop_advances_subtask:
                                _on_stop_attempt(res_guard)
                            _consume_stop_gate_exhaustion(res_guard)
                            return res_guard
                        cred_oid_for_verifier = cred_oid
                        subtask_credential["active_fresh_claim_key"] = None
                        subtask_credential["consecutive_fresh_rejects"] = 0
                        raw_cred_rev = subtask_credential.get("issued_map_revision")
                        cred_rev_for_verifier = int(raw_cred_rev) if raw_cred_rev is not None else None
                        cred_kf_for_verifier = (
                            str(subtask_credential["keyframe_id"])
                            if subtask_credential.get("keyframe_id") is not None
                            else None
                        )
                        cred_det_for_verifier = (
                            str(subtask_credential["verified_detection_id"]).strip() or None
                            if subtask_credential.get("verified_detection_id") is not None
                            else None
                        )
                        cred_mod_for_verifier = bool(subtask_credential.get("modality_matched", False))

                    _sync_verifier_credential(
                        cred_oid_for_verifier,
                        map_revision=cred_rev_for_verifier,
                        keyframe_id=cred_kf_for_verifier,
                        detection_id=cred_det_for_verifier,
                        modality_matched=cred_mod_for_verifier,
                    )

                    res_ver = verifier(call)
                    _consume_stop_gate_exhaustion(res_ver)
                    return res_ver

                runtime = EmbodiedAgentRuntime(
                    chat_client=self.chat_client,
                    context=shared_context,
                    before_turn_hook=_tail_status_hook,
                    before_finish_hook=_subtask_before_finish_hook,
                    world_milestone_fn=daemon.milestone_summary,
                    budget_exhausted_fn=lambda: (
                        int(active_state["primitives_used"]) >= int(active_state["max_prim_budget"])
                        or bool(active_state["stop_gate_replan_exhausted"])
                    ),
                    motion_progress_fn=lambda: int(active_state["primitives_used"]),
                    max_consecutive_zero_motion_turns=12,
                )
                for spec, handler in tools:
                    def _wrap_subtask_tool(
                        fn: Callable[[Any], Any],
                        t_name: str = spec.name,
                    ) -> Callable[[Any], Any]:
                        def _wrapped(call_arg: Any) -> Any:
                            # 分派前先按最新地图修订与凭据状态刷新 latch，确保异步/批内修订推进时立即解除旧武装并释放复核额度
                            if finish_latch_state["armed"] and t_name in _FINISH_LATCH_RECHECK_TOOLS:
                                _refresh_finish_latch(advance_turn=False)
                            # finish_latch 武装后，在工具分派层真正兑现“最多 1 次复核工具额度”（允许 update_belief 反证与 finish_task）
                            if finish_latch_state["armed"] and t_name in _FINISH_LATCH_RECHECK_TOOLS:
                                if int(finish_latch_state["recheck_calls_used"]) >= 1:
                                    finish_latch_state["recheck_calls_blocked"] = (
                                        int(finish_latch_state["recheck_calls_blocked"]) + 1
                                    )
                                    return ToolResult(
                                        call_id=getattr(call_arg, "call_id", "latch_block"),
                                        name=t_name,
                                        payload={
                                            "ok": False,
                                            "blocked_by_finish_latch": True,
                                            "reason": "finish_latch_recheck_quota_exhausted",
                                            "recheck_calls_used": int(finish_latch_state["recheck_calls_used"]),
                                            "next_action": "CALL_FINISH_TASK_OR_REFUTE",
                                            "hint": (
                                                "finish_latch is armed and the 1 allowed contrastive "
                                                "re-check has been consumed. Call finish_task immediately "
                                                "(or update_belief(status='refuted') if disproven)."
                                            ),
                                        },
                                        is_error=False,
                                    )
                                finish_latch_state["recheck_calls_used"] = (
                                    int(finish_latch_state["recheck_calls_used"]) + 1
                                )

                            prev_prims = int(active_state["primitives_used"])
                            prev_kf = daemon.current_kf_id
                            # 在执行 inspect_vision 前清空旧消歧标志，保证仅本次调用新产生的肯定消歧结论才可生效
                            if t_name == "inspect_vision":
                                daemon.latest_disambiguated_ok = False
                                daemon.latest_disambiguated_kf = None
                                daemon.latest_disambiguated_target = None
                                daemon.latest_disambiguated_object_id = None
                                daemon.latest_disambiguated_det_id = None
                            tool_res = fn(call_arg)
                            if episode_stop_gate_mode == "soft_confirm":
                                verifier.invalidate_soft_challenge_if_moved()
                            cur_prims = int(active_state["primitives_used"])
                            cur_kf = daemon.current_kf_id
                            call_args_map = (
                                call_arg.arguments
                                if isinstance(getattr(call_arg, "arguments", None), Mapping)
                                else None
                            )
                            if cur_kf:
                                subtask_observed_kf_ids.add(str(cur_kf))
                            # 一旦真实移动或新关键帧入库，清除上一位姿的单声明耗尽状态（整题总上限不清除）并使旧帧凭据失效
                            if cur_prims > prev_prims or (cur_kf and cur_kf != prev_kf):
                                stop_gate_state["consecutive_claim_exhausted"] = 0
                                stop_gate_state["last_claim_key"] = None
                                if not stop_gate_state["subtask_budget_exhausted"]:
                                    stop_gate_state["force_replan_notice"] = ""
                                if (
                                    subtask_credential["issued"]
                                    and cur_kf != subtask_credential["keyframe_id"]
                                ):
                                    _revoke_subtask_credential("frame_changed")
                            # 同帧 update_belief 反证或改标立即撤销对应实例的核验与消歧凭据，绝不等换帧
                            if t_name == "update_belief" and not bool(getattr(tool_res, "is_error", False)):
                                ub_payload = getattr(tool_res, "payload", None)
                                if (
                                    isinstance(ub_payload, Mapping)
                                    and ub_payload.get("ok") is True
                                    and ub_payload.get("updated") is True
                                ):
                                    ub_oid = str(
                                        ub_payload.get("resolved_object_id")
                                        or ub_payload.get("object_id")
                                        or ""
                                    ).strip()
                                    ub_status = str(
                                        ub_payload.get("requested_status")
                                        or (call_args_map or {}).get("status")
                                        or ""
                                    ).strip().lower()
                                    ub_new_lbl = str((call_args_map or {}).get("new_label") or "").strip()
                                    if ub_status == "refuted" or bool(ub_new_lbl):
                                        _clear_disambiguation_if_matches(ub_oid or None)
                                        cred_bound_oid = str(
                                            subtask_credential.get("verified_object_id") or ""
                                        ).strip()
                                        if subtask_credential["issued"] and (
                                            not ub_oid
                                            or ub_oid == cred_bound_oid
                                            or not _is_object_belief_active_for_target(
                                                daemon, cred_bound_oid, subtask.target_category
                                            )
                                        ):
                                            _revoke_subtask_credential("belief_refuted_or_relabeled")
                                            _sync_verifier_credential(None)

                            # P0-3：先检查本次视觉/地标回执是否包含针对已签发对象/检测的明确反证，命中先撤销再评估是否允许独立重签
                            contradicted_oids: set[str] = set()
                            if t_name in ("inspect_vision", "query_pixel_3d", "observe_landmark"):
                                check_pairs: list[tuple[str, str | None]] = []
                                if subtask_credential["issued"]:
                                    c_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                                    c_did = str(subtask_credential.get("verified_detection_id") or "").strip() or None
                                    if c_oid:
                                        check_pairs.append((c_oid, c_did))
                                d_oid = str(getattr(daemon, "latest_disambiguated_object_id", "") or "").strip()
                                d_did = str(getattr(daemon, "latest_disambiguated_det_id", "") or "").strip() or None
                                if d_oid and all(p[0] != d_oid for p in check_pairs):
                                    check_pairs.append((d_oid, d_did))
                                for chk_oid, chk_did in check_pairs:
                                    if _detect_explicit_visual_contradiction_for_object(
                                        tool_name=t_name,
                                        tool_res=tool_res,
                                        daemon=daemon,
                                        target_category=subtask.target_category,
                                        bound_object_id=chk_oid,
                                        bound_det_id=chk_did,
                                        cur_kf_id=cur_kf,
                                        current_detections=getattr(daemon, "current_detections", ()),
                                        goal_modality=subtask_goal_modality,
                                        target_description=target_description,
                                        reference_image_path=subtask_ref_path,
                                        reference_image_embedding=subtask_ref_embedding,
                                        target_description_embedding=subtask_desc_embedding,
                                        min_det_score=self.vision_score_threshold,
                                    ):
                                        contradicted_oids.add(chk_oid)
                                        if (
                                            subtask_credential["issued"]
                                            and str(subtask_credential.get("verified_object_id") or "").strip() == chk_oid
                                        ):
                                            _revoke_subtask_credential("belief_refuted_or_relabeled")
                                            _sync_verifier_credential(None)
                                        _clear_disambiguation_if_matches(chk_oid)

                            # P0-2：单次 inspect_vision 统一只做一次评估（首题与跨题共用同一结果对象，消除双次签发）
                            excl_frozen = frozenset(contradicted_oids)
                            issued_cred: dict[str, Any] | None = None
                            if t_name == "inspect_vision":
                                issued_cred = _evaluate_inspect_vision_receipt(
                                    daemon=daemon,
                                    tool_res=tool_res,
                                    target_category=subtask.target_category,
                                    cur_kf_id=cur_kf,
                                    current_detections=getattr(daemon, "current_detections", ()),
                                    min_det_score=self.vision_score_threshold,
                                    call_arguments=call_args_map,
                                    goal_modality=subtask_goal_modality,
                                    target_description=target_description,
                                    reference_image_path=subtask_ref_path,
                                    reference_image_embedding=subtask_ref_embedding,
                                    target_description_embedding=subtask_desc_embedding,
                                    excluded_object_ids=excl_frozen,
                                )
                            elif (
                                subtask_credential["required"]
                                and t_name in _SUBTASK_FRESH_VERIFICATION_TOOLS
                            ):
                                issued_cred = _evaluate_subtask_verification_tool(
                                    tool_name=t_name,
                                    tool_res=tool_res,
                                    target_category=subtask.target_category,
                                    prev_prims=prev_prims,
                                    cur_prims=cur_prims,
                                    prev_kf_id=prev_kf,
                                    cur_kf_id=cur_kf,
                                    subtask_observed_kf_ids=subtask_observed_kf_ids,
                                    current_detections=getattr(daemon, "current_detections", ()),
                                    min_det_score=self.vision_score_threshold,
                                    vision_enabled=bool(self.vision_client is not None),
                                    daemon=daemon,
                                    goal_modality=subtask_goal_modality,
                                    call_arguments=call_args_map,
                                    target_description=target_description,
                                    reference_image_path=subtask_ref_path,
                                    reference_image_embedding=subtask_ref_embedding,
                                    target_description_embedding=subtask_desc_embedding,
                                    excluded_object_ids=excl_frozen,
                                )

                            if subtask_credential["required"] and issued_cred is not None:
                                subtask_credential["issued"] = True
                                subtask_credential["ever_issued"] = True
                                subtask_credential["source_tool"] = issued_cred["source_tool"]
                                subtask_credential["view"] = issued_cred.get("view")
                                subtask_credential["keyframe_id"] = issued_cred["keyframe_id"]
                                subtask_credential["issued_map_revision"] = int(
                                    getattr(daemon.memory, "map_revision", 0) or 0
                                )
                                subtask_credential["verified_object_id"] = issued_cred.get(
                                    "verified_object_id"
                                )
                                subtask_credential["verified_detection_id"] = issued_cred.get(
                                    "verified_detection_id"
                                )
                                subtask_credential["modality_matched"] = bool(
                                    issued_cred.get("modality_matched", False)
                                )
                                subtask_credential["revoked_reason"] = ""
                                subtask_credential["active_fresh_claim_key"] = None
                                subtask_credential["consecutive_fresh_rejects"] = 0
                                stop_gate_state["consecutive_claim_exhausted"] = 0
                                stop_gate_state["last_claim_key"] = None
                                if not stop_gate_state["subtask_budget_exhausted"]:
                                    stop_gate_state["force_replan_notice"] = ""
                            # 任意工具调用后若已签发凭据对象已失效（如被外部反证/淘汰），立即撤销
                            if subtask_credential["issued"]:
                                bound_oid = str(
                                    subtask_credential.get("verified_object_id") or ""
                                ).strip()
                                if not _is_object_belief_active_for_target(
                                    daemon, bound_oid, subtask.target_category
                                ):
                                    _revoke_subtask_credential("belief_refuted_or_relabeled")
                                    _clear_disambiguation_if_matches(bound_oid or None)
                                    _sync_verifier_credential(None)
                            # 每次工具调用后及时同步刷新 latch 状态（遇反证、竞争分、修订过期或 refuted 立即解除）
                            _refresh_finish_latch(advance_turn=False)
                            return tool_res

                        rank_daemon = getattr(fn, "_rank_snapshot_daemon", None)
                        if rank_daemon is not None:
                            setattr(_wrapped, "_rank_snapshot_daemon", rank_daemon)
                        return _wrapped

                    runtime.register_tool(spec, _wrap_subtask_tool(handler))

                import json as _json

                shared_context.set_active_reference_images(tuple(ref_imgs))
                res: AgentRunResult = runtime.run_task(
                    task_label=subtask.target_category,
                    initial_observation_text=_json.dumps(init_obs, ensure_ascii=False, separators=(",", ":")),
                    initial_images=tuple(init_imgs),
                    max_turns=subtask.max_steps,
                    append_transition=is_transition,
                    transition_prompt=build_subtask_prompt(
                        subtask_index=sub_idx,
                        total_subtasks=len(subtasks),
                        target_category=subtask.target_category,
                        instruction=subtask.instruction,
                        stop_radius_m=float(subtask.stop_radius_m),
                        max_primitive_steps=int(subtask.max_primitive_steps),
                        eval_mode_label=eval_mode_label,
                        approach_profile=self.approach_profile,
                        enable_pixel_goal=self.enable_pixel_goal,
                        is_transition=True,
                        confirmed_beliefs_reset=confirmed_demoted,
                        goal_modality=subtask_goal_modality,
                        requires_fresh_verification=fresh_verification_required,
                    ),
                )

                with cot_log_path.open("a", encoding="utf-8") as cf:
                    for tr in res.traces:
                        cf.write(
                            _json.dumps(
                                {
                                    "subtask_id": subtask.subtask_id,
                                    "target": subtask.target_category,
                                    **tr,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                _, _, end_h = daemon.agent_pose()
                end_euc, end_geo, _, _, end_flags = proximity(
                    sim, end_h, gt_list, subtask.stop_radius_m
                )
                min_geo_seen = min(float(active_state["min_gt_geo_m"]), float(end_geo))
                min_euc_seen = min(float(active_state["min_gt_euc_m"]), float(end_euc))
                reached_by_radius = dict(active_state["reached_by_radius"])
                for k, v in end_flags.items():
                    if v:
                        reached_by_radius[k] = True
                raw_traveled_m = float(active_state["traveled_m"])
                sr = 1.0 if active_state["stop_verified_gt"] else 0.0
                first_sr = 1.0 if active_state["first_stop_success"] else 0.0
                osr = 1.0 if active_state["oracle_reached"] else 0.0
                spl = compute_spl(
                    bool(active_state["stop_verified_gt"]),
                    optimal_geo_m,
                    raw_traveled_m,
                )
                print(
                    f"[AgentRT sub {sub_idx}:{subtask.target_category}] sr={sr} osr={osr} spl={spl:.3f} "
                    f"turns={res.turns_used} prims={active_state['primitives_used']} "
                    f"false_stops={active_state['false_stops']} end_geo={end_geo:.2f}m "
                    f"term={res.termination_reason} cache_hit={res.context_metrics.get('cache_hit_rate')}",
                    flush=True,
                )
                fs_geo_raw = active_state.get("first_stop_gt_geo_m")
                fs_euc_raw = active_state.get("first_stop_gt_euc_m")
                fs_trav_raw = active_state.get("first_stop_traveled_m")
                fs_reached_map = active_state.get("first_stop_reached_by_radius")
                surface_sources = {bool(getattr(gt, "surface_points_mem", ())) for gt in gt_list}
                surface_distance_source = (
                    "measured_surface" if surface_sources == {True}
                    else "center_fallback" if surface_sources == {False}
                    else "mixed" if surface_sources == {True, False}
                    else "no_evidence"
                )
                eff_term_reason = (
                    "stop_gate_replan_exhausted"
                    if (
                        bool(active_state["stop_gate_replan_exhausted"])
                        and not res.completed
                        and res.termination_reason == "environment_budget_exhausted"
                    )
                    else res.termination_reason
                )
                raw_parity_row: dict[str, Any] = {
                    "subtask_id": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "valid_gt": True,
                    "sr": sr,
                    "first_stop_sr": first_sr,
                    "osr": osr,
                    "stop_radius_m": float(subtask.stop_radius_m),
                    "stop_called": bool(res.completed),
                    "optimal_geodesic_m": float(optimal_geo_m),
                    "traveled_m": raw_traveled_m,
                    "false_stops": int(active_state["false_stops"]),
                    "end_gt_euc_m": (None if not math.isfinite(end_euc) else float(end_euc)),
                    "surface_distance_source": surface_distance_source,
                    "end_gt_geo_m": (None if not math.isfinite(end_geo) else float(end_geo)),
                    "min_gt_euc_m": (None if not math.isfinite(min_euc_seen) else float(min_euc_seen)),
                    "min_gt_geo_m": (None if not math.isfinite(min_geo_seen) else float(min_geo_seen)),
                    "first_stop_gt_geo_m": (
                        None if (fs_geo_raw is None or not math.isfinite(float(fs_geo_raw))) else float(fs_geo_raw)
                    ),
                    "first_stop_gt_euc_m": (
                        None if (fs_euc_raw is None or not math.isfinite(float(fs_euc_raw))) else float(fs_euc_raw)
                    ),
                    "first_stop_traveled_m": (
                        None if fs_trav_raw is None else float(fs_trav_raw)
                    ),
                    "end_radius_flags": end_flags,
                    "reached_by_radius": reached_by_radius,
                    "first_stop_attempted": bool(active_state["first_stop_attempted"]),
                    "first_stop_status": (
                        "not_attempted" if fs_geo_raw is None else
                        "reachable" if math.isfinite(fs_geo_raw) else "unreachable"
                    ),
                    "first_stop_radius_flags": active_state["first_stop_radius_flags"],
                    "first_stop_reached_by_radius": fs_reached_map,
                    "termination_reason": eff_term_reason,
                }
                parity_res = evaluate_subtask_parity(
                    raw_parity_row, scene_id=self.scene_id, subtask_index=sub_idx
                )
                sub_row: dict[str, Any] = {
                    **raw_parity_row,
                    "spl": spl,
                    "steps_used": res.turns_used,
                    "primitives_used": int(active_state["primitives_used"]),
                    "max_primitive_steps": int(active_state["max_prim_budget"]),
                    "pre_stop_gate_rejects": int(verifier.pre_stop_rejects),
                    "pre_stop_gate_reasons": list(verifier.pre_stop_reject_reasons),
                    "front_evidence_gate_rejects": int(verifier.front_evidence_rejects),
                    "front_evidence_gate_reasons": list(verifier.front_evidence_reject_reasons),
                    "subtask_confirmed_beliefs_reset": int(active_state["subtask_confirmed_beliefs_reset"]),
                    "subtask_fresh_verification_rejects": int(active_state["subtask_fresh_verification_rejects"]),
                    "stop_gate_exhausted_events": int(active_state["stop_gate_exhausted_events"]),
                    "stop_gate_replan_exhausted": bool(active_state["stop_gate_replan_exhausted"]),
                    "finish_latch_armed_turns": int(finish_latch_state["armed_turns_total"]),
                    "finish_latch_rechecks_blocked": int(finish_latch_state["recheck_calls_blocked"]),
                    "context_metrics": res.context_metrics,
                    "memory_diagnostics": daemon.memory.diagnostic_metrics(),
                    "official_parity": parity_res["metrics"],
                }
                subtask_reports.append(sub_row)
                raw_parity_reports.append(raw_parity_row)

            valid_reports = [r for r in subtask_reports if r.get("valid_gt", True)]
            denom = max(1, len(valid_reports))
            ctx_final = shared_context.metrics_dict() if shared_context is not None else {}
            ctx_final["provider_fallback_switches"] = max(
                0, int(getattr(self.chat_client, "fallback_switches", 0)) - fb_switches_start
            )
            ctx_final["provider_fallback_served_turns"] = max(
                0, int(getattr(self.chat_client, "fallback_served_turns", 0)) - fb_served_start
            )
            resolved_eval_mode = (
                str(eval_mode_label)
                if eval_mode_label
                else ("independent_cold_start" if independent_subtasks else "sequential_multi_task")
            )
            summary = {
                "scene_id": self.scene_id,
                "session_id": sid,
                "seed": self.seed,
                "executor_mode": EXECUTOR_MODE,
                "executor_mode_note": EXECUTOR_MODE_NOTE,
                "stop_advances_subtask": self.stop_advances_subtask,
                "pre_stop_sensor_gate": self.pre_stop_sensor_gate,
                "stop_gate_mode": episode_stop_gate_mode,
                "max_pre_stop_rejects": self.max_pre_stop_rejects,
                "runtime": "standalone_embodied_agent_runtime_v1",
                "eval_mode": resolved_eval_mode,
                "memory_backend": self.memory_backend,
                "ingest_views": self.ingest_views,
                "surround_mode": self.surround_mode,
                "observed_ingest_view_names": sorted(daemon.observed_ingest_view_names),
                "missing_ingest_view_names": sorted(daemon.missing_ingest_view_names),
                "incomplete_surround_frames": int(daemon.incomplete_surround_frames),
                "pose_revision": daemon.pose_revision,
                "tree_graph_diagnostics": {
                    "queries": daemon.total_tree_queries,
                    "fallbacks": daemon.total_tree_fallbacks,
                    "candidate_queries": int(
                        getattr(daemon, "total_tree_candidate_queries", 0)
                    ),
                    "appearance_recompute_count": (
                        daemon.tree_retriever.appearance_index.recompute_count
                        if daemon.tree_retriever is not None
                        else 0
                    ),
                },
                "map_feed_mode": self.map_feed_mode,
                "enable_pixel_goal": self.enable_pixel_goal,
                "approach_profile": self.approach_profile,
                "turn_angle_deg": self.turn_angle_deg,
                "memory_carryover": eff_memory_carryover,
                "occupancy_carryover": eff_occupancy_carryover,
                "vision_tools": {
                    "enabled": bool(daemon.vision_client is not None and daemon.vision_ok),
                    "backend": daemon.vision_backend,
                    "embed_model": str(daemon.vision_health.get("embed_model", "")),
                    "total_detections": daemon.total_vision_dets,
                    "total_fused": daemon.total_vision_fused,
                    "total_deferred_hits": daemon.total_deferred_hits,
                    "total_refutations": daemon.total_refutations,
                },
                "runtime_metrics": ctx_final,
                "planner_config": self.chat_client.config.to_safe_dict(),
                "fallback_configs": [
                    fc.to_safe_dict() for fc in getattr(self.chat_client, "fallback_configs", ())
                ],
                "vlm_region_summary_route_policy": "primary_route_only",
                "vlm_region_summary_metrics": (
                    reg_summarizer.metrics_dict()
                    if reg_summarizer is not None and hasattr(reg_summarizer, "metrics_dict")
                    else {
                        "calls": 0,
                        "max_calls": 0,
                        "skipped_budget": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
                ),
                "subtasks_count": len(subtask_reports),
                "valid_subtasks_count": len(valid_reports),
                "invalid_subtasks_count": len(subtask_reports) - len(valid_reports),
                "sr": round(sum(r["sr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "first_stop_sr": (
                    round(sum(r["first_stop_sr"] for r in valid_reports) / denom, 4)
                    if valid_reports
                    else 0.0
                ),
                "osr": round(sum(r["osr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "spl": round(sum(r["spl"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "false_stops": sum(int(r.get("false_stops", 0)) for r in valid_reports),
                "total_traveled_m": round(sum(r["traveled_m"] for r in valid_reports), 2),
                "total_steps": sum(r["steps_used"] for r in valid_reports),
                "total_primitives": sum(int(r.get("primitives_used", 0)) for r in valid_reports),
                "motion_index_frames": len(daemon.motion_index),
                "keyframes_total": len(daemon.memory.graph.keyframe_poses),
                "scene_graph_rooms": len(daemon.memory.graph.rooms),
                "scene_graph_doorways": len(daemon.memory.graph.doorways),
                "scene_graph_stairs": len(daemon.memory.graph.stairs),
                "texture_keyframe_metrics": daemon.texture_selector.diagnostic_metrics(),
                "vlm_region_summaries": daemon.total_vlm_region_summaries,
                "global_regions": daemon.region_memory.region_summaries(),
                "wall_s": round(time.perf_counter() - t_ep, 2),
                "private_gt_counts": {k: len(v) for k, v in private_gt.items()},
                "dual_radius_summary": build_dual_radius_summary(
                    raw_parity_reports, scene_id=self.scene_id
                ),
                "subtasks": subtask_reports,
            }
            daemon.memory.save(self.output_dir / "habitat_hierarchical_memory.json")
            atomic_write_json(self.output_dir / "habitat_eval_report.json", summary)
            return summary
        finally:
            if owns_sim:
                sim.close()
            elif hasattr(sim, "drop"):
                sim.drop()
            else:
                shared_scene_host.drop_session(sid)
