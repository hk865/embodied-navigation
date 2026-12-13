"""由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.contracts.world import EpisodeHostPort, VisionBackend, VisionProvider
from embodied_navigation.agent.contracts.tools import ToolPlugin, ToolRegistry
from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_unprivileged import SensorActionPort, SensorWorldDaemon, sensor_tool_pairs
from embodied_navigation.localization_mapping.rgbd_odometry import DepthCalibration
from ..habitat_official_episodes_data import normalize_stop_gate_mode
from ..habitat_episode_metrics import daemon_episode_metrics, merge_runtime_metrics_from_episode
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    EXECUTOR_MODE,
    EXECUTOR_MODE_NOTE,
    compute_geodesic_dist,
    create_habitat_sim,
    eval_gt_proximity,
    empty_radius_flags,
    executor_identity,
    make_sensor_episode,
    load_rgb_array,
    record_accepted_viewpoint_stop,
    resolve_localized_reference_crop,
    save_localized_reference_crop,
    render_reference_goal_image,
    run_on_sim,
)
from embodied_navigation.agent.adapters.habitat_runner.stepping import (
    EpisodeStepper,
    SensorEpisodeStepper,
    SensorMapSource,
    VerifiedMapSliceProvider,
)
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
)
from embodied_navigation.agent.tools import (
    AdvisoryFinishHook,
    build_agent_tools,
    build_compact_map_digest,
    build_dual_radius_summary,
    evaluate_subtask_parity,
    normalize_approach_profile,
    normalize_map_feed_mode,
    normalize_memory_backend,
    render_map_attachments,
    render_surround_images,
    resolve_ingest_and_surround_modes,
    update_surround_occupancy,
)
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    enrich_candidates_for_tool,
)
from embodied_navigation.agent.tools.observation_views import ObservationFrameStore
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.planning.exploration.habitat import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    build_private_hm3d_gt,
    compute_spl,
)

from .runner_belief_sync import (
    reset_subtask_rank_bindings,
    invalidate_subtask_confirmed_beliefs,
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
        stop_gate_mode: str = "advisory",
        max_pre_stop_rejects: int = 0,
        reset_occupancy_per_subtask: bool = False,
        vision_client: VisionBackend | None = None,
        vision_provider: VisionProvider | None = None,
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
        sim_factory: Callable[..., EpisodeHostPort] = create_habitat_sim,
        executor_kind: str = EXECUTOR_MODE,
        planner_slice_factory: Callable[[], SensorMapSource] | None = None,
        sensor_calibration: DepthCalibration = DepthCalibration(),
        geodesic_distance: Callable[..., float] | None = None,
        tool_plugins: Sequence[ToolPlugin] = (),
        gpu_device_id: int = 0,
        seed: int = 42,
        evidence_collectors: Sequence[Any] = (),
        evidence_predicates: Sequence[Any] = (),
        max_soft_confirm_attempts: int = 0,
    ) -> None:
        self.stop_gate_mode = normalize_stop_gate_mode(stop_gate_mode)
        self.scene_dataset_config = str(scene_dataset_config)
        self.scene_id = str(scene_id)
        self.tool_plugins = tuple(tool_plugins)
        self.executor_kind = executor_identity(executor_kind)["executor_kind"]
        self.planner_slice_factory = planner_slice_factory
        if self.executor_kind == EXECUTOR_MODE and sensor_calibration != DepthCalibration():
            raise ValueError("custom camera mount requires sensor_rgbd_discrete")
        self.sensor_calibration = sensor_calibration
        self.sim_factory = sim_factory
        self.geodesic_distance = geodesic_distance
        self.chat_client = chat_client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stop_radius_m = float(stop_radius_m)
        self.memory_carryover = bool(memory_carryover)
        self.stop_advances_subtask = bool(stop_advances_subtask)
        self.pre_stop_sensor_gate = False
        self.max_pre_stop_rejects = 0
        self.reset_occupancy_per_subtask = bool(reset_occupancy_per_subtask)
        self.vision_provider = vision_provider
        self.vision_client = vision_provider if vision_provider is not None else vision_client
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
        return self.sim_factory(
            scene_dataset_config=self.scene_dataset_config,
            scene_id=self.scene_id,
            surround_mode=self.surround_mode,
            turn_angle_deg=self.turn_angle_deg,
            gpu_device_id=self.gpu_device_id,
            ingest_views=self.ingest_views,
            **({"executor_kind": self.executor_kind, "sensor_calibration": self.sensor_calibration}
               if self.sim_factory is create_habitat_sim or self.sensor_calibration != DepthCalibration() else {}),
        )

    @staticmethod
    def _on_sim(sim_obj: Any, fn: Callable[[Any], Any]) -> Any:
        return run_on_sim(sim_obj, fn)

    def _geodesic_dist(self, sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
        distance = self.geodesic_distance or compute_geodesic_dist
        return distance(sim, start_hab, end_hab)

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
            sensor_calibration=self.sensor_calibration,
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
        sensor_port: SensorActionPort | None = None,
        session_id: str | None = None,
        eval_mode_label: str | None = None,
        stop_gate_mode: str | None = None,
    ) -> dict[str, Any]:
        sensor_mode = self.executor_kind == "sensor_rgbd_discrete"
        if sensor_port is None:
            import quaternion
        elif (not sensor_mode or shared_scene_host is not None or start_hab is not None
              or private_gt_override is not None or private_ref_poses_by_subtask_id or independent_subtasks):
            raise ValueError("external RGB-D port requires an already reset sequential sensor-only episode")

        episode_stop_gate_mode = normalize_stop_gate_mode(
            self.stop_gate_mode if stop_gate_mode is None else stop_gate_mode
        )
        t_ep = time.perf_counter()
        owns_sim = sensor_port is None and shared_scene_host is None
        sid = str(session_id or f"sess_{self.seed}_{int(time.time() * 1000) % 100000}").strip()
        fb_switches_start = int(getattr(self.chat_client, "fallback_switches", 0))
        fb_served_start = int(getattr(self.chat_client, "fallback_served_turns", 0))
        if sensor_port is not None:
            sim = None
        elif owns_sim:
            sim = self._create_sim()
        else:
            sim = shared_scene_host.create_session(sid)

        try:
            cot_log_path = self.output_dir / "agent_cot_traces.jsonl"
            cot_log_path.write_text("", encoding="utf-8")

            target_cats = sorted({st.target_category.strip().lower() for st in subtasks})
            max_stop_r = max((float(st.stop_radius_m) for st in subtasks), default=self.stop_radius_m)
            if sensor_port is not None:
                private_gt = {}
            elif private_gt_override is not None:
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
            private_positions = []
            if sensor_mode:
                sensor_episode = make_sensor_episode(sim, self.sensor_calibration, self.ingest_views,
                                                     self.surround_mode, private_positions, sensor_port)
                daemon_cls, world_kwargs = SensorWorldDaemon, {"episode": sensor_episode}
            else:
                daemon_cls, world_kwargs = HabitatWorldDaemon, {"sim": sim}

            daemon = daemon_cls(
                **world_kwargs,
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
                if sensor_port is not None:
                    return math.inf, math.inf, False, None, empty_radius_flags()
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
            host_stepper = EpisodeStepper(
                sim=sim,
                daemon=daemon,
                seed=self.seed,
                approach_profile=self.approach_profile,
                active_state=active_state,
                on_sim_fn=self._on_sim,
                eval_gt_proximity_fn=proximity,
            )

            def _sample_init_pose(raw_sim: Any) -> np.ndarray:
                if not sensor_mode or start_hab is None:
                    host_stepper.seed_pathfinder(raw_sim, 1)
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

            init_pt = self._on_sim(sim, _sample_init_pose) if sim is not None else None
            if sensor_mode:
                sensor_episode.reset()
                motion = {"primitives_used": 0, "max_prim_budget": 0}
                provider = (
                    self.planner_slice_factory()
                    if self.planner_slice_factory
                    else VerifiedMapSliceProvider(daemon)
                )
                stepper = SensorEpisodeStepper(daemon, motion, self.turn_angle_deg, self.approach_profile, provider)
            else:
                motion = active_state
                stepper = host_stepper

            def score_position():
                if sensor_port is not None:
                    return None
                if sensor_mode:
                    return self._on_sim(sim, lambda raw: np.array(raw.agents[0].get_state().position, copy=True))
                return daemon.agent_pose()[2]

            def flush_private_trajectory():
                if not private_positions:
                    return
                prev = active_state["private_last_position"]
                for cur in private_positions:
                    active_state["traveled_m"] += float(np.linalg.norm(cur-prev))
                    euc, geo, hit, _, flags = proximity(sim, cur, active_state["gt_list"], active_state["stop_radius_m"])
                    active_state["min_gt_geo_m"] = min(active_state["min_gt_geo_m"], geo)
                    active_state["min_gt_euc_m"] = min(active_state["min_gt_euc_m"], euc)
                    active_state["oracle_reached"] |= hit
                    for key, value in flags.items():
                        active_state["reached_by_radius"][key] |= value
                    prev = cur
                active_state["private_last_position"] = prev
                private_positions.clear()

            shared_context: PrefixStableContextManager | None = None
            runtime: EmbodiedAgentRuntime | None = None

            frame_store = ObservationFrameStore()
            prior_object_ids: set[str] = set()
            tools = build_agent_tools(
                prior_object_ids=prior_object_ids,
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

            if sensor_mode:
                tools = sensor_tool_pairs(tools)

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
                        host_stepper.seed_pathfinder(raw_sim, 3)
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
                    if sensor_mode:
                        sensor_episode.reset()
                        stepper.slice_provider = (
                            self.planner_slice_factory()
                            if self.planner_slice_factory
                            else VerifiedMapSliceProvider(daemon)
                        )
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

                prior_object_ids.clear()
                if sub_idx > 1 and eff_memory_carryover:
                    prior_object_ids.update(daemon.memory.graph.objects)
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
                sub_start_h = score_position()
                init_euc_m, optimal_geo_m, reached_init, _, init_flags = proximity(
                    sim, sub_start_h, gt_list, subtask.stop_radius_m
                )
                if not sensor_mode and (not gt_list or not math.isfinite(optimal_geo_m)):
                    invalid_row = {
                        "subtask_id": subtask.subtask_id,
                        "target_category": subtask.target_category,
                        "valid_gt": bool(gt_list),
                        "skipped_reason": "unreachable_from_start" if gt_list else "missing_gt",
                        "pre_stop_gate_rejects": 0,
                        "front_evidence_gate_rejects": 0,
                        "stop_gate_replan_exhausted": False,
                        "advisories": [],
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
                        "advisories": [],
                    }
                )

                if sensor_mode:
                    motion.update(primitives_used=0, estimated_traveled_m=0., max_prim_budget=active_state["max_prim_budget"])
                    active_state["private_last_position"] = sub_start_h
                    stepper.refresh()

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
                init_obs_raw = daemon.read_observation() if sensor_mode else sim.get_sensor_observations()
                if not sensor_mode and self.surround_mode != "none" and self.ingest_views != "surround4":
                    update_surround_occupancy(daemon, init_obs_raw)
                init_obs_seq[0] += 1
                init_imgs: list[ImageAttachment] = []
                ref_imgs: list[ImageAttachment] = []
                if (
                    private_ref_poses_by_subtask_id is not None
                    and subtask.subtask_id in private_ref_poses_by_subtask_id
                ):
                    ref_spec = private_ref_poses_by_subtask_id[subtask.subtask_id]
                    ref_pos = ref_spec[0]
                    ref_rot = ref_spec[1]
                    ref_hfov = float(ref_spec[2]) if len(ref_spec) >= 3 and ref_spec[2] is not None else None
                    safe_sid = re.sub(r"[^A-Za-z0-9._-]+", "_", subtask.subtask_id).strip("._-") or "ref"
                    ref_path = self._render_reference_goal_image(
                        sim,
                        cam_pos_hab=ref_pos,
                        cam_rot_xyzw=ref_rot,
                        hfov_deg=ref_hfov,
                        out_path=daemon.frames_dir / f"goal_ref_{safe_sid}.jpg",
                    )
                    if ref_path is None:
                        raise RuntimeError(f"reference_image_render_failed: {subtask.subtask_id}")
                    ref_imgs.append(ImageAttachment(
                        ref_path, "TARGET_REFERENCE_IMAGE (find this exact target object instance)",
                    ))
                    if daemon.vision_client is not None:
                        ref_rgb = load_rgb_array(ref_path)
                        if ref_rgb is not None:
                            localized = resolve_localized_reference_crop(
                                ref_rgb, daemon=daemon, target_category=category,
                            )
                            if localized is not None:
                                crop = save_localized_reference_crop(ref_rgb, localized[1], ref_path)
                                if crop is not None:
                                    ref_imgs.append(ImageAttachment(crop, "TARGET_REFERENCE_FOREGROUND"))
                    init_imgs.extend(ref_imgs)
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
                        sensor_poses=daemon.sensor_poses() if sensor_mode else capture_sensor_poses(sim),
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

                def _on_stop_attempt(ver: FinishCheckResult) -> None:
                    active_state["advisories"] = list(ver.metadata.get("advisories", ()))
                    is_first = not active_state["first_stop_attempted"]
                    active_state["first_stop_attempted"] = True
                    if sensor_port is not None:
                        return
                    flush_private_trajectory()
                    r_hab = score_position()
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
                    record_accepted_viewpoint_stop(
                        active_state, geo_now, subtask.stop_radius_m, is_first=is_first,
                    )

                finish_hook = AdvisoryFinishHook(
                    daemon=daemon,
                    target_category=category,
                    stop_radius_m=stop_contract.verifier_stop_radius_m,
                    max_surface_distance_m=stop_contract.online_surface_proxy_m,
                    stop_advances_subtask=self.stop_advances_subtask,
                    on_attempt_cb=_on_stop_attempt,
                    vision_provider=self.vision_provider,
                )

                def _tail_status_hook(_t_idx: int) -> str:
                    rid = daemon.region_memory.current_region_id or daemon.current_zone_id or "R?"
                    reg_obj = daemon.region_memory.regions.get(str(rid))
                    rlbl = reg_obj.primary_label if reg_obj is not None else "open_area"
                    tex_m = daemon.texture_selector.diagnostic_metrics()
                    return (
                        f"[map_rev={daemon.memory.map_revision} | region={rid}({rlbl}) | "
                        f"regions={len(daemon.region_memory.regions)} | "
                        f"tex_kfs={tex_m['retained_texture_keyframes']}/{tex_m['total_candidates_admitted']} | "
                        f"atomic={motion['primitives_used']}/{motion['max_prim_budget']}]"
                    )

                runtime = EmbodiedAgentRuntime(
                    chat_client=self.chat_client,
                    context=shared_context,
                    before_turn_hook=_tail_status_hook,
                    before_finish_hook=finish_hook,
                    world_milestone_fn=daemon.milestone_summary,
                    budget_exhausted_fn=lambda: (
                        int(motion["primitives_used"]) >= int(motion["max_prim_budget"])
                    ),
                    motion_progress_fn=lambda: int(motion["primitives_used"]),
                    max_consecutive_zero_motion_turns=12,
                )
                registry = ToolRegistry.from_pairs(tools)
                for plugin in self.tool_plugins:
                    registry.register(plugin)
                for spec, handler in registry.pairs():
                    runtime.register_tool(spec, handler)

                shared_context.set_active_reference_images(tuple(ref_imgs))
                res: AgentRunResult = runtime.run_task(
                    task_label=subtask.target_category,
                    initial_observation_text=json.dumps(init_obs, ensure_ascii=False, separators=(",", ":")),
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
                    ),
                )

                with cot_log_path.open("a", encoding="utf-8") as cf:
                    for tr in res.traces:
                        cf.write(
                            json.dumps(
                                {
                                    "subtask_id": subtask.subtask_id,
                                    "target": subtask.target_category,
                                    **tr,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                flush_private_trajectory()
                end_h = score_position()
                end_euc, end_geo, _, _, end_flags = proximity(
                    sim, end_h, gt_list, subtask.stop_radius_m
                )
                min_geo_seen = min(float(active_state["min_gt_geo_m"]), float(end_geo))
                min_euc_seen = min(float(active_state["min_gt_euc_m"]), float(end_euc))
                reached_by_radius = dict(active_state["reached_by_radius"])
                for k, v in end_flags.items():
                    if v:
                        reached_by_radius[k] = True
                raw_traveled_m = float(active_state["traveled_m"] if sensor_port is None
                                       else motion["estimated_traveled_m"])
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
                    f"turns={res.turns_used} prims={motion['primitives_used']} "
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
                raw_parity_row: dict[str, Any] = {
                    "subtask_id": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "valid_gt": bool(gt_list) and math.isfinite(optimal_geo_m),
                    "sr": sr,
                    "first_stop_sr": first_sr,
                    "osr": osr,
                    "stop_radius_m": float(subtask.stop_radius_m),
                    "stop_called": bool(res.completed),
                    "optimal_geodesic_m": float(optimal_geo_m) if math.isfinite(optimal_geo_m) else None,
                    "traveled_m": raw_traveled_m,
                    "distance_source": "simulator_truth" if sensor_port is None else "episode_local_rgbd_odometry",
                    "estimated_traveled_m": motion.get("estimated_traveled_m"),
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
                        "unscored" if sensor_port is not None and active_state["first_stop_attempted"] else
                        "not_attempted" if fs_geo_raw is None else
                        "reachable" if math.isfinite(fs_geo_raw) else "unreachable"
                    ),
                    "first_stop_radius_flags": active_state["first_stop_radius_flags"],
                    "first_stop_reached_by_radius": fs_reached_map,
                    "termination_reason": res.termination_reason,
                }
                parity_res = evaluate_subtask_parity(
                    raw_parity_row, scene_id=self.scene_id, subtask_index=sub_idx
                )
                sub_row: dict[str, Any] = {
                    **raw_parity_row,
                    "spl": spl,
                    "steps_used": res.turns_used,
                    "primitives_used": int(motion["primitives_used"]),
                    "max_primitive_steps": int(motion["max_prim_budget"]),
                    "advisories": active_state["advisories"],
                    "pre_stop_gate_rejects": 0,
                    "pre_stop_gate_reasons": [],
                    "front_evidence_gate_rejects": 0,
                    "front_evidence_gate_reasons": [],
                    "subtask_confirmed_beliefs_reset": int(confirmed_demoted),
                    "subtask_fresh_verification_rejects": 0,
                    "stop_gate_exhausted_events": 0,
                    "stop_gate_replan_exhausted": False,
                    "finish_latch_armed_turns": 0,
                    "finish_latch_rechecks_blocked": 0,
                    "context_metrics": res.context_metrics,
                    "runtime_metrics": res.runtime_metrics,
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
                **executor_identity(self.executor_kind),
                "private_scoring_enabled": sensor_port is None,
                "sensor_calibration": asdict(self.sensor_calibration),
                "executor_mode_note": "局部 RGB-D 里程计与离散原语" if sensor_mode else EXECUTOR_MODE_NOTE,
                "stop_advances_subtask": self.stop_advances_subtask,
                "pre_stop_sensor_gate": self.pre_stop_sensor_gate,
                "stop_gate_mode": episode_stop_gate_mode,
                "max_pre_stop_rejects": self.max_pre_stop_rejects,
                "runtime": "standalone_embodied_agent_runtime_v1",
                "eval_mode": resolved_eval_mode,
                "memory_backend": self.memory_backend,
                "ingest_views": self.ingest_views,
                "surround_mode": self.surround_mode,
                **daemon_episode_metrics(daemon),
                "map_feed_mode": self.map_feed_mode,
                "enable_pixel_goal": self.enable_pixel_goal,
                "approach_profile": self.approach_profile,
                "turn_angle_deg": self.turn_angle_deg,
                "memory_carryover": eff_memory_carryover,
                "occupancy_carryover": eff_occupancy_carryover,
                "runtime_metrics": merge_runtime_metrics_from_episode(
                    {"runtime_metrics": ctx_final, "memory_carryover": eff_memory_carryover}, subtask_reports
                ),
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
            elif sim is not None and hasattr(sim, "drop"):
                sim.drop()
            elif shared_scene_host is not None:
                shared_scene_host.drop_session(sid)
