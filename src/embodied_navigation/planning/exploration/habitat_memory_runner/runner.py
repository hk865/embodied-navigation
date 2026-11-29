"""Closed-loop Habitat sequential multi-task memory runner."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.semantic_mapping import (
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    _label_strict_match,
)
from embodied_navigation.perception.vision_tools import (
    GroundedDetection,
    VisionToolClient,
    build_vision_prompts,
    ground_detections_with_depth,
    render_visual_enhancement_overlay,
)
from embodied_navigation.planning.exploration.streaming_task_agent import (
    OpenCodeTaskPlanner,
    TaskDecision,
)

from .geometry import (
    _pose_matrix_zup,
    depth_bearing_to_local_xy,
    hab_quat_to_mem_yaw,
    hab_to_mem,
    measure_depth_bearing_patch,
    mem_to_hab,
)
from .gt_eval import (
    HabitatObjectGT,
    build_private_hm3d_gt,
    compute_spl,
    is_geodesic_target_reached,
)
from .occupancy_grid import DepthOccupancyGrid

# ---------------------------------------------------------------------------
# Closed-Loop Habitat Sequential Multi-Task Memory Runner (GOAT-Bench Style)
# ---------------------------------------------------------------------------


@dataclass
class HabitatSubtaskSpec:
    subtask_id: str
    target_category: str
    instruction: str
    stop_radius_m: float = 1.8
    max_steps: int | None = None
    max_primitive_steps: int = 500


class HabitatMemoryRunner:
    """Run GOAT-Bench style sequential multi-task navigation inside real Habitat-Sim HM3D."""

    def __init__(
        self,
        *,
        scene_dataset_config: str | Path,
        scene_id: str | Path,
        planner: OpenCodeTaskPlanner,
        output_dir: str | Path,
        stop_radius_m: float = 1.8,
        memory_carryover: bool = True,
        reset_occupancy_per_subtask: bool = False,
        vision_client: VisionToolClient | None = None,
        vision_enhance_overlay: bool = True,
        vision_score_threshold: float = 0.25,
        vision_fuse_threshold: float = 0.35,
        vision_max_prompts: int = 6,
        vision_deferred_l3: bool = True,
        gpu_device_id: int = 0,
        seed: int = 42,
    ) -> None:
        self.scene_dataset_config = str(scene_dataset_config)
        self.scene_id = str(scene_id)
        self.planner = planner
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stop_radius_m = float(stop_radius_m)
        self.memory_carryover = bool(memory_carryover)
        self.reset_occupancy_per_subtask = bool(reset_occupancy_per_subtask)
        self.vision_client = vision_client
        self.vision_enhance_overlay = bool(vision_enhance_overlay)
        self.vision_score_threshold = float(vision_score_threshold)
        self.vision_fuse_threshold = float(vision_fuse_threshold)
        self.vision_max_prompts = max(1, int(vision_max_prompts))
        self.vision_deferred_l3 = bool(vision_deferred_l3)
        self.gpu_device_id = int(gpu_device_id)
        self.seed = int(seed)

        if self.planner.allowed_image_roots is None:
            self.planner.allowed_image_roots = (self.output_dir.resolve(),)
        else:
            roots = list(self.planner.allowed_image_roots)
            out_res = self.output_dir.resolve()
            if out_res not in roots:
                roots.append(out_res)
            self.planner.allowed_image_roots = tuple(roots)

    def _create_sim(self) -> Any:
        import habitat_sim

        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_dataset_config_file = self.scene_dataset_config
        sim_cfg.scene_id = self.scene_id
        sim_cfg.enable_physics = True
        sim_cfg.gpu_device_id = self.gpu_device_id

        rgb_spec = habitat_sim.CameraSensorSpec()
        rgb_spec.uuid = "color_sensor"
        rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
        rgb_spec.resolution = [512, 512]
        rgb_spec.position = [0.0, 0.88, 0.0]

        depth_spec = habitat_sim.CameraSensorSpec()
        depth_spec.uuid = "depth_sensor"
        depth_spec.sensor_type = habitat_sim.SensorType.DEPTH
        depth_spec.resolution = [512, 512]
        depth_spec.position = [0.0, 0.88, 0.0]

        # Strictly private for offline GT scan; NEVER read by agent or planner!
        sem_spec = habitat_sim.CameraSensorSpec()
        sem_spec.uuid = "semantic_sensor"
        sem_spec.sensor_type = habitat_sim.SensorType.SEMANTIC
        sem_spec.resolution = [512, 512]
        sem_spec.position = [0.0, 0.88, 0.0]

        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = [rgb_spec, depth_spec, sem_spec]
        agent_cfg.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec(
                "move_forward", habitat_sim.agent.ActuationSpec(amount=0.25)
            ),
            "turn_left": habitat_sim.agent.ActionSpec(
                "turn_left", habitat_sim.agent.ActuationSpec(amount=15.0)
            ),
            "turn_right": habitat_sim.agent.ActionSpec(
                "turn_right", habitat_sim.agent.ActuationSpec(amount=15.0)
            ),
        }
        return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))

    def _agent_pose_mem(self, sim: Any) -> tuple[list[float], float, np.ndarray]:
        st = sim.agents[0].get_state()
        p_hab = np.asarray(st.position, dtype=np.float64)
        q = st.rotation
        yaw_mem = hab_quat_to_mem_yaw((q.w, q.x, q.y, q.z))
        return list(hab_to_mem(p_hab)), yaw_mem, p_hab

    def _geodesic_dist(self, sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
        import habitat_sim

        sp = habitat_sim.ShortestPath()
        sp.requested_start = np.asarray(start_hab, dtype=np.float32)
        sp.requested_end = np.asarray(end_hab, dtype=np.float32)
        if sim.pathfinder.find_path(sp) and math.isfinite(float(sp.geodesic_distance)):
            return float(sp.geodesic_distance)
        return float("inf")

    def _step_toward_goal(
        self,
        sim: Any,
        occ_grid: DepthOccupancyGrid,
        goal_xyz_mem: Sequence[float],
        *,
        max_primitives: int = 24,
    ) -> dict[str, Any]:
        """Step toward agent-chosen goal using real discrete Habitat primitives.

        Updates the live depth occupancy grid every 4 primitives and stops early
        if stuck or arrived within 0.45 m of the requested waypoint.
        """
        import habitat_sim

        goal_hab = np.asarray(mem_to_hab(goal_xyz_mem), dtype=np.float32)
        snapped = np.asarray(sim.pathfinder.snap_point(goal_hab), dtype=np.float32)
        if not np.all(np.isfinite(snapped)) or not sim.pathfinder.is_navigable(snapped):
            return {"status": "failed", "reason": "unnavigable_goal", "traveled_m": 0.0, "primitives": 0}

        start_mem, _, start_hab = self._agent_pose_mem(sim)
        path_dist = self._geodesic_dist(sim, start_hab, snapped)
        if not math.isfinite(path_dist):
            return {"status": "failed", "reason": "disconnected_navmesh", "traveled_m": 0.0, "primitives": 0}

        follower = habitat_sim.GreedyGeodesicFollower(
            sim.pathfinder, sim.agents[0], goal_radius=0.45
        )
        traveled = 0.0
        prev_hab = start_hab
        prims_taken = 0
        arrived = False
        follower_error: str | None = None
        traj_hab: list[tuple[float, float, float]] = [
            (float(start_hab[0]), float(start_hab[1]), float(start_hab[2]))
        ]
        for idx in range(max_primitives):
            try:
                act = follower.next_action_along(snapped)
            except habitat_sim.errors.GreedyFollowerError:
                follower_error = "greedy_follower_error"
                break
            if act is None or act == "stop":
                arrived = True
                break
            obs = sim.step(act)
            prims_taken += 1
            cur_mem, cur_yaw, cur_hab = self._agent_pose_mem(sim)
            traj_hab.append((float(cur_hab[0]), float(cur_hab[1]), float(cur_hab[2])))
            traveled += float(np.linalg.norm(cur_hab - prev_hab))
            prev_hab = cur_hab
            if idx % 4 == 3:
                occ_grid.update(obs["depth_sensor"], cur_mem, cur_yaw)

        cur_mem, cur_yaw, cur_hab = self._agent_pose_mem(sim)
        obs = sim.get_sensor_observations()
        occ_grid.update(obs["depth_sensor"], cur_mem, cur_yaw)
        rem_geo = self._geodesic_dist(sim, cur_hab, snapped)
        rem_out = None if not math.isfinite(rem_geo) else round(rem_geo, 3)
        if arrived or (math.isfinite(rem_geo) and rem_geo <= 0.65):
            status = "completed"
            reason = "waypoint_reached"
        elif prims_taken == 0:
            status = "failed"
            reason = follower_error or "follower_no_action"
        elif follower_error is not None and traveled < 0.25:
            status = "failed"
            reason = follower_error
        elif traveled < 0.25 and prims_taken >= 4:
            status = "stuck"
            reason = "no_forward_progress"
        else:
            status = "completed"
            reason = "partial_progress"
        return {
            "status": status,
            "reason": reason,
            "traveled_m": round(traveled, 3),
            "primitives": prims_taken,
            "remaining_m": rem_out,
            "_traj_hab": traj_hab,
        }

    def _eval_gt_proximity(
        self,
        sim: Any,
        robot_hab: Sequence[float],
        gt_list: Sequence[HabitatObjectGT],
        stop_radius_m: float,
    ) -> tuple[float, float, bool, HabitatObjectGT | None]:
        """Return ``(min_euc_m, min_geo_to_vp_m, reached_same_object, nearest_gt)``.

        Evaluates NavMesh geodesic across ALL valid viewpoints (including cross-floor
        stair routes) without height-filtering so cross-floor SPL is exact.
        """
        best_euc = float("inf")
        best_geo = float("inf")
        best_gt: HabitatObjectGT | None = None
        reached = False
        r_mem = np.asarray(hab_to_mem(robot_hab), dtype=np.float64)
        for gt in gt_list:
            if gt.surface_points_mem:
                surf_arr = np.asarray(gt.surface_points_mem, dtype=np.float64)
                d_euc = float(np.min(np.linalg.norm(surf_arr - r_mem[None, :], axis=1)))
            else:
                d_euc = float(np.linalg.norm(r_mem - np.asarray(gt.center_mem, dtype=np.float64)))
            obj_best_geo = float("inf")
            for vp in gt.viewpoints_hab:
                d_geo = self._geodesic_dist(sim, robot_hab, vp)
                if d_geo < obj_best_geo:
                    obj_best_geo = d_geo
            if obj_best_geo < best_geo:
                best_geo = obj_best_geo
                best_gt = gt
            if d_euc < best_euc:
                best_euc = d_euc
            if is_geodesic_target_reached(obj_best_geo, d_euc, stop_radius_m):
                reached = True
        return best_euc, best_geo, reached, best_gt

    def _deferred_vision_scan_keyframes(
        self,
        query: str,
        top_keyframes: Sequence[dict[str, Any]],
        *,
        has_seg: bool,
        max_kfs: int = 2,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Run free local vision-tool segmentation on Top-K historical L3 keyframes."""
        if self.vision_client is None or not has_seg or not self.vision_deferred_l3:
            return [], []
        out_root = self.output_dir.resolve()
        hits: list[dict[str, Any]] = []
        hit_rgbs: list[str] = []
        scanned = 0
        for kf in top_keyframes:
            if scanned >= max(1, int(max_kfs)):
                break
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
                include_crop_embeddings=False,
            )
            if not dets:
                continue
            best = max(dets, key=lambda d: float(d.score))
            hits.append(
                {
                    "keyframe_id": str(kf.get("keyframe_id", "")),
                    "pose_xyz": kf.get("pose_xyz"),
                    "label": best.label,
                    "score": round(float(best.score), 2),
                    "box_px": [int(round(v)) for v in best.box_xyxy],
                    "backend": best.backend,
                }
            )
            if str(resolved) not in hit_rgbs:
                hit_rgbs.append(str(resolved))
        return hits, hit_rgbs

    def run_sequential_episode(
        self,
        subtasks: Sequence[HabitatSubtaskSpec],
        *,
        start_hab: Sequence[float] | None = None,
        independent_subtasks: bool = False,
    ) -> dict[str, Any]:
        """Execute a sequential multi-subtask (or independent single-target) Habitat-Sim episode."""
        from PIL import Image
        import quaternion

        t_ep = time.perf_counter()
        vision_health: dict[str, Any] = {"ok": False, "backend": "none", "embed_model": ""}
        if self.vision_client is not None:
            vision_health = self.vision_client.health()
        vision_ok = bool(vision_health.get("ok"))
        vision_has_seg = vision_ok and str(vision_health.get("backend", "none")) != "none"
        vision_has_embed = vision_ok and bool(str(vision_health.get("embed_model", "")).strip())
        total_vision_dets = 0
        total_vision_fused = 0
        total_deferred_hits = 0

        sim = self._create_sim()
        try:
            target_cats = sorted({st.target_category.strip().lower() for st in subtasks})
            max_stop_r = max((float(st.stop_radius_m) for st in subtasks), default=self.stop_radius_m)
            private_gt = build_private_hm3d_gt(
                sim,
                target_categories=target_cats,
                num_samples=260,
                seed=self.seed,
                max_view_dist_m=max_stop_r,
            )

            # Place agent at a navigable starting point reachable to all available target categories
            sim.pathfinder.seed(self.seed + 7)
            if start_hab is not None:
                init_pt = np.asarray(start_hab, dtype=np.float32)
            else:
                avail_cats = [c for c in target_cats if private_gt.get(c)]
                init_pt = np.asarray(sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
                for _ in range(40):
                    cand_pt = np.asarray(sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
                    all_reach = True
                    for cat in avail_cats:
                        gts = private_gt.get(cat, [])
                        _, d_geo, _, _ = self._eval_gt_proximity(sim, cand_pt, gts, max_stop_r)
                        if not math.isfinite(d_geo):
                            all_reach = False
                            break
                    if all_reach:
                        init_pt = cand_pt
                        break

            st0 = sim.agents[0].get_state()
            st0.position = init_pt
            st0.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
            sim.agents[0].set_state(st0)

            memory = HierarchicalMemoryStore(
                KeyframeSceneGraph(), default_stop_radius_m=self.stop_radius_m
            )
            occ_grid = DepthOccupancyGrid()
            subtask_reports: list[dict[str, Any]] = []

            for sub_idx, subtask in enumerate(subtasks, start=1):
                if independent_subtasks and sub_idx > 1:
                    # Cold-start independent episode: re-sample navigable start & reset memory/map
                    memory = HierarchicalMemoryStore(
                        KeyframeSceneGraph(), default_stop_radius_m=subtask.stop_radius_m
                    )
                    occ_grid = DepthOccupancyGrid()
                    cat_gts = private_gt.get(subtask.target_category.strip().lower(), [])
                    sub_init_pt = init_pt
                    for _ in range(40):
                        cand_pt = np.asarray(
                            sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                        )
                        if not cat_gts:
                            sub_init_pt = cand_pt
                            break
                        _, d_g, _, _ = self._eval_gt_proximity(
                            sim, cand_pt, cat_gts, subtask.stop_radius_m
                        )
                        if math.isfinite(d_g) and d_g >= 1.5:
                            sub_init_pt = cand_pt
                            break
                    st_r = sim.agents[0].get_state()
                    st_r.position = sub_init_pt
                    st_r.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
                    sim.agents[0].set_state(st_r)
                else:
                    if not self.memory_carryover and sub_idx > 1:
                        memory = HierarchicalMemoryStore(
                            KeyframeSceneGraph(), default_stop_radius_m=subtask.stop_radius_m
                        )
                    if self.reset_occupancy_per_subtask and sub_idx > 1:
                        occ_grid = DepthOccupancyGrid()

                gt_list = private_gt.get(subtask.target_category.strip().lower(), [])
                _, _, sub_start_hab = self._agent_pose_mem(sim)
                _, optimal_geo_m, _, _ = self._eval_gt_proximity(
                    sim, sub_start_hab, gt_list, subtask.stop_radius_m
                )
                if not gt_list or not math.isfinite(optimal_geo_m):
                    subtask_reports.append(
                        {
                            "subtask_id": subtask.subtask_id,
                            "target_category": subtask.target_category,
                            "valid_gt": False,
                            "skipped_reason": "no_reachable_gt",
                            "sr": 0.0,
                            "first_stop_sr": 0.0,
                            "osr": 0.0,
                            "spl": 0.0,
                            "optimal_geodesic_m": None,
                            "traveled_m": 0.0,
                            "steps_used": 0,
                            "memory_recalls": 0,
                            "fallbacks": 0,
                            "memory_diagnostics": memory.diagnostic_metrics(),
                            "steps": [],
                        }
                    )
                    continue

                # Safe directory naming independent of user-supplied category text
                sub_dir = self.output_dir / f"subtask_{sub_idx:02d}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                traveled_m = 0.0
                primitives_used = 0
                max_prim_budget = max(1, int(subtask.max_primitive_steps))
                oracle_reached = False
                stop_verified_gt = False
                first_stop_attempted = False
                first_stop_success = False
                memory_recalls = 0
                l3_selective_triggers = 0
                l3_bypassed = 0
                fallbacks = 0
                last_feedback = (
                    f"Started subtask {sub_idx}/{len(subtasks)}: find '{subtask.target_category}' "
                    f"(budget: {max_prim_budget} atomic steps)."
                )
                pending_recall: dict[str, Any] | None = None
                extra_l3_rgb: list[str] = []
                step_traces: list[dict[str, Any]] = []

                # Scene-Q confidence-aware coarse-to-fine search at subtask start when memory carries over
                if (
                    not independent_subtasks
                    and self.memory_carryover
                    and sub_idx > 1
                    and memory.graph.keyframe_poses
                ):
                    _, _, init_sub_hab = self._agent_pose_mem(sim)
                    init_sub_mem = list(hab_to_mem(init_sub_hab))
                    q_emb_init = (
                        self.vision_client.embed_text(f"a photo of a {subtask.target_category}")
                        if (self.vision_client is not None and vision_has_embed)
                        else None
                    )
                    c2f_init = memory.coarse_to_fine_search(
                        subtask.target_category,
                        robot_xyz=init_sub_mem,
                        query_embedding=q_emb_init,
                        top_k_objects=4,
                        top_k_keyframes=3,
                        max_l3_images=2,
                    )
                    def_hits_init, def_rgbs_init = self._deferred_vision_scan_keyframes(
                        subtask.target_category,
                        c2f_init["top_keyframes"],
                        has_seg=vision_has_seg,
                        max_kfs=2,
                    )
                    total_deferred_hits += len(def_hits_init)
                    if c2f_init["top_objects"] or c2f_init["top_keyframes"] or def_hits_init:
                        # Strip host filesystem paths before passing recalled memory to the planner
                        safe_top_objs = [
                            {k: v for k, v in o.items() if k != "rgb_path"}
                            for o in c2f_init["top_objects"][:4]
                        ]
                        pending_recall = {
                            "mode": "coarse_to_fine_init",
                            "untrusted_observation_data": True,
                            "query": subtask.target_category,
                            "top1_prob": c2f_init["top1_prob"],
                            "confidence_margin": c2f_init["confidence_margin"],
                            "needs_l3_verification": c2f_init["needs_l3_verification"],
                            "top_objects": safe_top_objs,
                            "top_keyframes": [
                                {
                                    "keyframe_id": kf["keyframe_id"],
                                    "room_type": kf.get("room_type", ""),
                                    "scene_description": kf.get("scene_description", ""),
                                    "surfaces": kf.get("surfaces", []),
                                    "pose_xyz": kf["pose_xyz"],
                                    "match_reasons": kf.get("match_reasons", []),
                                }
                                for kf in c2f_init["top_keyframes"][:3]
                            ],
                        }
                        if def_hits_init:
                            pending_recall["deferred_vision_hits"] = def_hits_init
                        merged_l3 = list(
                            dict.fromkeys([*def_rgbs_init, *c2f_init["l3_verify_rgb_paths"]])
                        )
                        if (c2f_init["needs_l3_verification"] or def_rgbs_init) and merged_l3:
                            extra_l3_rgb = merged_l3[:2]
                            l3_selective_triggers += 1
                        else:
                            l3_bypassed += 1

                for step in range(1, int(subtask.max_steps or 25) + 1):
                    if primitives_used >= max_prim_budget:
                        break
                    robot_mem, yaw_rad, robot_hab = self._agent_pose_mem(sim)
                    obs = sim.get_sensor_observations()
                    rgb = obs["color_sensor"][:, :, :3]
                    depth = obs["depth_sensor"]
                    occ_grid.update(depth, robot_mem, yaw_rad)

                    # Check private Oracle proximity (NavMesh geodesic to unoccluded viewpoint + stop_radius)
                    euc_gt, geo_gt, reached_gt, nearest_gt = self._eval_gt_proximity(
                        sim, robot_hab, gt_list, subtask.stop_radius_m
                    )
                    if reached_gt:
                        oracle_reached = True

                    rgb_path = sub_dir / f"step_{step:02d}_rgb.png"
                    Image.fromarray(rgb).save(rgb_path)

                    # Register current keyframe with raw RGB archive (never polluted by visual overlays)
                    kf_seq = memory.allocate_step_seq()
                    kf_id = f"hab_s{sub_idx}_step_{kf_seq:04d}"
                    memory.graph.add_keyframe(
                        kf_id,
                        _pose_matrix_zup(robot_mem, yaw_rad),
                        clearance_m=0.8,
                        rgb_path=str(rgb_path),
                    )
                    if len(memory.graph.keyframe_poses) >= 3:
                        memory.graph.segment_floors()
                        memory.graph.partition_rooms()

                    # Optional Layer-2 local vision foundation model tools (SAM 3 / YOLOE + SigLIP)
                    grounded_vdets: list[GroundedDetection] = []
                    vision_fused_step = 0
                    planner_rgb_path: Path = rgb_path
                    if self.vision_client is not None:
                        if vision_has_seg:
                            v_prompts = build_vision_prompts(
                                subtask.target_category,
                                max_prompts=self.vision_max_prompts,
                            )
                            raw_vdets = self.vision_client.segment_text(
                                rgb,
                                v_prompts,
                                score_threshold=self.vision_score_threshold,
                                max_detections=10,
                                include_masks=True,
                                include_crop_embeddings=vision_has_embed,
                            )
                            grounded_vdets = ground_detections_with_depth(raw_vdets, depth)
                            total_vision_dets += len(grounded_vdets)
                            for gd in grounded_vdets:
                                # Only fuse true pixel-mask backprojections into verified 3D memory;
                                # box-only fallbacks remain VLM prompt hints only.
                                if (
                                    gd.range_source == "vision_mask_depth_backproj"
                                    and gd.score >= self.vision_fuse_threshold
                                    and gd.valid_pixels >= 30
                                    and gd.surface_distance_m <= 8.0
                                ):
                                    memory.add_or_fuse_object(
                                        label=gd.label,
                                        keyframe_id=kf_id,
                                        local_xyz=list(gd.local_xyz),
                                        local_extent_xyz=gd.extent_xyz_m,
                                        confidence=gd.score,
                                        producer=f"{gd.backend}_depth_grounded",
                                        range_source=gd.range_source,
                                        evidence_frame="habitat_world",
                                        evidence_stamp_s=float(kf_seq),
                                        embedding=gd.embedding,
                                    )
                                    vision_fused_step += 1
                                    total_vision_fused += 1
                            if self.vision_enhance_overlay and grounded_vdets:
                                planner_rgb_path = render_visual_enhancement_overlay(
                                    rgb,
                                    grounded_vdets,
                                    sub_dir / f"step_{step:02d}_rgb_vis.png",
                                    target_label=subtask.target_category,
                                )
                        if vision_has_embed:
                            kf_emb = self.vision_client.embed_image(rgb)
                            if kf_emb is not None:
                                memory.annotate_keyframe(
                                    kf_id,
                                    embedding=kf_emb,
                                    wall_s=float(kf_seq),
                                )

                    f_cands = occ_grid.extract_frontiers(robot_mem, max_candidates=6)
                    m_cands = memory.memory_goal_candidates(
                        robot_mem,
                        target_label=subtask.target_category,
                        standoff_m=min(1.0, subtask.stop_radius_m * 0.5),
                    )
                    allowed_cands, _blocked = memory.filter_candidates(
                        [*m_cands, *f_cands], default_z=robot_mem[2]
                    )
                    allowed_m = [c for c in allowed_cands if c.get("kind") == "memory_target"]
                    map_path = occ_grid.render_local_map(
                        sub_dir / f"step_{step:02d}_map.png",
                        robot_mem,
                        yaw_rad,
                        allowed_cands,
                    )
                    mem_summary = memory.narrative_summary(
                        robot_xyz=robot_mem,
                        target_label=subtask.target_category,
                        memory_candidates=allowed_m,
                    )

                    decision: TaskDecision = self.planner.decide(
                        task_instruction=subtask.instruction,
                        step_index=step,
                        robot_xyz=robot_mem,
                        yaw_rad=yaw_rad,
                        candidates=allowed_cands,
                        memory_summary=mem_summary,
                        memory_l0=memory.l0_global_topology(),
                        target_label=subtask.target_category,
                        stop_radius_m=subtask.stop_radius_m,
                        estimated_travel_m=traveled_m,
                        last_feedback=last_feedback,
                        tool_recall_result=pending_recall,
                        vision_detections=[g.to_prompt_dict() for g in grounded_vdets],
                        rgb_path=planner_rgb_path,
                        local_map_path=map_path,
                        extra_rgb_paths=extra_l3_rgb,
                    )
                    pending_recall = None
                    extra_l3_rgb = []
                    if decision.fallback:
                        fallbacks += 1

                    # Merge VLM rich keyframe annotations + depth-grounded landmarks onto kf_id
                    if decision.room_type or decision.scene_description or decision.visible_surfaces:
                        memory.annotate_keyframe(
                            kf_id,
                            room_type=decision.room_type,
                            scene_description=decision.scene_description,
                            surfaces=(decision.visible_surfaces if decision.visible_surfaces else None),
                            wall_s=float(kf_seq),
                        )

                    grounded_count = vision_fused_step
                    for item in decision.observed_objects:
                        b_deg = float(item.get("bearing_deg", 0.0))
                        patch_res = measure_depth_bearing_patch(depth, b_deg)
                        if patch_res is not None:
                            d_meas, ext_xyz = patch_res
                            lx, ly = depth_bearing_to_local_xy(d_meas, b_deg)
                            prod = "vlm_depth_grounded"
                            r_src = "habitat_depth_raycast"
                            grounded_count += 1
                        else:
                            dist_use = float(item.get("dist_m", 2.0))
                            b_rad = math.radians(b_deg)
                            lx, ly = dist_use * math.cos(b_rad), dist_use * math.sin(b_rad)
                            ext_xyz = (0.0, 0.0, 0.0)
                            prod = "opencode_vlm_unverified"
                            r_src = "vlm_unverified_guess"
                        memory.add_or_fuse_object(
                            label=str(item["label"]),
                            keyframe_id=kf_id,
                            local_xyz=[lx, ly, 0.0],
                            local_extent_xyz=ext_xyz,
                            confidence=float(item.get("confidence", 0.8)),
                            producer=prod,
                            range_source=r_src,
                            evidence_frame="habitat_world",
                            evidence_stamp_s=float(kf_seq),
                            description=str(item.get("desc", "")),
                            attributes=tuple(item.get("attrs", ())),
                            spatial_context=str(item.get("on", "")),
                        )

                    exec_info: dict[str, Any] = {}
                    if decision.action == "noop":
                        exec_info = {"status": "noop", "reason": decision.reason}
                        last_feedback = f"Planner noop ({decision.reason}); holding."
                    elif decision.action == "query_memory":
                        memory_recalls += 1
                        q = decision.query or subtask.target_category
                        q_l1 = memory.l1_submap_summaries(query=q, near_xyz=robot_mem, top_k=3)
                        q_emb = (
                            self.vision_client.embed_text(f"a photo of a {q}")
                            if (self.vision_client is not None and vision_has_embed)
                            else None
                        )
                        c2f = memory.coarse_to_fine_search(
                            q,
                            robot_xyz=robot_mem,
                            query_embedding=q_emb,
                            top_k_objects=4,
                            top_k_keyframes=3,
                            max_l3_images=2,
                        )
                        def_hits_q, def_rgbs_q = self._deferred_vision_scan_keyframes(
                            q,
                            c2f["top_keyframes"],
                            has_seg=vision_has_seg,
                            max_kfs=2,
                        )
                        total_deferred_hits += len(def_hits_q)
                        merged_l3_q = list(
                            dict.fromkeys([*def_rgbs_q, *c2f["l3_verify_rgb_paths"]])
                        )
                        if (c2f["needs_l3_verification"] or def_rgbs_q) and merged_l3_q:
                            extra_l3_rgb = merged_l3_q[:2]
                            l3_selective_triggers += 1
                        else:
                            l3_bypassed += 1
                        safe_top_objs = [
                            {k: v for k, v in o.items() if k != "rgb_path"}
                            for o in c2f["top_objects"][:4]
                        ]
                        pending_recall = {
                            "mode": "coarse_to_fine_query",
                            "untrusted_observation_data": True,
                            "query": q,
                            "top1_prob": c2f["top1_prob"],
                            "confidence_margin": c2f["confidence_margin"],
                            "needs_l3_verification": c2f["needs_l3_verification"],
                            "l1_rooms": q_l1[:3],
                            "top_objects": safe_top_objs,
                            "top_keyframes": [
                                {
                                    "keyframe_id": kf["keyframe_id"],
                                    "room_type": kf.get("room_type", ""),
                                    "scene_description": kf.get("scene_description", ""),
                                    "surfaces": kf.get("surfaces", []),
                                    "pose_xyz": kf["pose_xyz"],
                                    "match_reasons": kf.get("match_reasons", []),
                                }
                                for kf in c2f["top_keyframes"][:3]
                            ],
                        }
                        if def_hits_q:
                            pending_recall["deferred_vision_hits"] = def_hits_q
                        exec_info = {
                            "status": "memory_queried",
                            "l2_hits": len(c2f["top_objects"]),
                            "kf_hits": len(c2f["top_keyframes"]),
                            "deferred_vision_hits": len(def_hits_q),
                            "needs_l3_verification": c2f["needs_l3_verification"],
                        }
                        last_feedback = (
                            f"query_memory('{q}') -> {len(c2f['top_objects'])} 3D objs, "
                            f"{len(c2f['top_keyframes'])} keyframes, "
                            f"{len(def_hits_q)} deferred_vision_hits "
                            f"(L3_attached={len(extra_l3_rgb)})."
                        )
                    elif decision.action == "stop_claim":
                        is_first_stop = not first_stop_attempted
                        first_stop_attempted = True
                        if (
                            decision.target_label is not None
                            and not _label_strict_match(subtask.target_category, decision.target_label)
                        ):
                            exec_info = {"allowed": False, "reason": "target_label_mismatch"}
                            last_feedback = f"STOP rejected: claimed '{decision.target_label}' != '{subtask.target_category}'."
                        else:
                            ver = memory.verify_stop_claim(
                                robot_mem,
                                target_label=subtask.target_category,
                                stop_radius_m=subtask.stop_radius_m,
                                require_current_keyframe_id=kf_id,
                                excluded_producers=("opencode_vlm", "opencode_vlm_unverified"),
                            )
                            exec_info = ver.to_dict()
                            exec_info["private_gt_euc_m"] = (
                                None if not math.isfinite(euc_gt) else round(euc_gt, 3)
                            )
                            exec_info["private_gt_geo_m"] = (
                                None if not math.isfinite(geo_gt) else round(geo_gt, 3)
                            )
                            if ver.allowed:
                                # Agent committed to STOP using sensor-only evidence.
                                # Terminate subtask immediately (never leak private GT feedback).
                                gt_ok = bool(reached_gt)
                                exec_info["gt_verified"] = gt_ok
                                if gt_ok:
                                    stop_verified_gt = True
                                    oracle_reached = True
                                    if is_first_stop:
                                        first_stop_success = True
                                else:
                                    exec_info["reason"] = "gt_target_not_within_stop_radius"
                                step_traces.append(
                                    {
                                        "step": step,
                                        "robot_mem": [round(v, 2) for v in robot_mem],
                                        "action": decision.action,
                                        "target_id": decision.target_id,
                                        "reason": decision.reason,
                                        "grounded_obs": grounded_count,
                                        "gt_euc_m": (
                                            None if not math.isfinite(euc_gt) else round(euc_gt, 3)
                                        ),
                                        "gt_geo_m": (
                                            None if not math.isfinite(geo_gt) else round(geo_gt, 3)
                                        ),
                                        "latency_ms": round(decision.latency_ms, 1),
                                        "execution": exec_info,
                                    }
                                )
                                break
                            else:
                                if ver.reason == "requires_current_frame_visual_confirmation":
                                    last_feedback = (
                                        f"STOP rejected ({ver.reason}, dist={ver.distance_m}): "
                                        f"target '{subtask.target_category}' was only in old memory; "
                                        "turn/scan or move so it is directly visible in the CURRENT front RGB and list it in observed_objects before calling stop_claim."
                                    )
                                else:
                                    last_feedback = f"STOP rejected ({ver.reason}, dist={ver.distance_m}). Move closer."
                    elif decision.action in ("goto_candidate", "goto_xyz"):
                        goal_mem: list[float] | None = None
                        if decision.action == "goto_candidate":
                            for c in allowed_cands:
                                if c.get("id") == decision.target_id:
                                    xy = c.get("xy")
                                    if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                                        goal_mem = [float(xy[0]), float(xy[1]), float(c.get("z", robot_mem[2]))]
                                    break
                        elif decision.xyz is not None:
                            goal_mem = [float(v) for v in decision.xyz]

                        if goal_mem is None:
                            exec_info = {"status": "skipped", "reason": "unresolved_goal"}
                            last_feedback = "Unresolved goto goal."
                        elif memory.match_blacklist(goal_mem):
                            exec_info = {"status": "blacklisted_goal"}
                            last_feedback = "Goal blocked by failure blacklist; pick another candidate."
                        else:
                            rem_prims = max(1, max_prim_budget - primitives_used)
                            exec_info = self._step_toward_goal(
                                sim, occ_grid, goal_mem, max_primitives=min(24, rem_prims)
                            )
                            traj_hab = exec_info.pop("_traj_hab", [])
                            primitives_used += int(exec_info.get("primitives", 0))
                            traveled_m += float(exec_info.get("traveled_m", 0.0))
                            memory.record_attempt(
                                "goto",
                                goal_mem,
                                str(exec_info.get("status", "unknown")),
                                reason=str(exec_info.get("reason", "")),
                                keyframe_id=kf_id,
                            )
                            if not oracle_reached:
                                for pt_h in traj_hab:
                                    _, _, r_pt, _ = self._eval_gt_proximity(
                                        sim, pt_h, gt_list, subtask.stop_radius_m
                                    )
                                    if r_pt:
                                        oracle_reached = True
                                        break
                            if (
                                exec_info.get("status") == "completed"
                                and int(exec_info.get("primitives", 0)) == 0
                                and float(exec_info.get("traveled_m", 0.0)) < 0.05
                            ):
                                last_feedback = (
                                    f"Already at goal {[round(v, 2) for v in goal_mem]} (0 steps needed). "
                                    "Do NOT repeat the same goto_candidate; if target is visible within stop_radius call stop_claim, "
                                    "otherwise scan or explore a different frontier F*."
                                )
                            else:
                                last_feedback = (
                                    f"goto {[round(v, 2) for v in goal_mem]} -> "
                                    f"{exec_info['status']} (+{exec_info['traveled_m']}m, "
                                    f"atomic_steps={primitives_used}/{max_prim_budget})."
                                )
                    elif decision.action in ("scan", "maneuver"):
                        # Turn 60 deg (4 x 15 deg) or short forward step using real primitives
                        rem_prims = max(0, max_prim_budget - primitives_used)
                        req_prims = 4 if decision.action == "scan" else max(1, min(6, int(round(decision.duration * 2))))
                        prims = min(req_prims, rem_prims)
                        act_name = "turn_left" if (decision.action == "scan" or decision.yaw_rate >= 0.0) else "turn_right"
                        if decision.action == "maneuver" and decision.forward > 0.15:
                            act_name = "move_forward"
                        t_step = 0.0
                        _, _, prev_h = self._agent_pose_mem(sim)
                        for _ in range(prims):
                            o_s = sim.step(act_name)
                            primitives_used += 1
                            cm, cy, ch = self._agent_pose_mem(sim)
                            t_step += float(np.linalg.norm(ch - prev_h))
                            prev_h = ch
                            occ_grid.update(o_s["depth_sensor"], cm, cy)
                            if not oracle_reached:
                                _, _, r_pt, _ = self._eval_gt_proximity(
                                    sim, ch, gt_list, subtask.stop_radius_m
                                )
                                if r_pt:
                                    oracle_reached = True
                        traveled_m += t_step
                        exec_info = {
                            "status": "completed",
                            "action": act_name,
                            "primitives": prims,
                            "traveled_m": round(t_step, 3),
                        }
                        last_feedback = (
                            f"{decision.action} ({act_name} x{prims}) completed "
                            f"(atomic_steps={primitives_used}/{max_prim_budget})."
                        )

                    print(
                        f"[Habitat sub {sub_idx}:{subtask.target_category} | step {step}] "
                        f"pos={[round(v, 2) for v in robot_mem]} act={decision.action} "
                        f"tgt={decision.target_id or decision.target_label} obs={grounded_count} "
                        f"gt_geo={round(geo_gt, 2) if math.isfinite(geo_gt) else 'inf'}m "
                        f"llm={decision.latency_ms:.0f}ms -> {exec_info.get('status', exec_info.get('reason'))}",
                        flush=True,
                    )
                    trace_entry: dict[str, Any] = {
                        "step": step,
                        "robot_mem": [round(v, 2) for v in robot_mem],
                        "action": decision.action,
                        "target_id": decision.target_id,
                        "reason": decision.reason,
                        "grounded_obs": grounded_count,
                        "gt_euc_m": (None if not math.isfinite(euc_gt) else round(euc_gt, 3)),
                        "gt_geo_m": (None if not math.isfinite(geo_gt) else round(geo_gt, 3)),
                        "latency_ms": round(decision.latency_ms, 1),
                        "execution": exec_info,
                    }
                    if decision.fallback:
                        trace_entry["fallback_raw_preview"] = decision.raw_text[:200]
                    step_traces.append(trace_entry)

                sr = 1.0 if stop_verified_gt else 0.0
                first_stop_sr = 1.0 if first_stop_success else 0.0
                osr = 1.0 if oracle_reached else 0.0
                spl = compute_spl(stop_verified_gt, optimal_geo_m, traveled_m)
                subtask_reports.append(
                    {
                        "subtask_id": subtask.subtask_id,
                        "target_category": subtask.target_category,
                        "valid_gt": True,
                        "sr": sr,
                        "first_stop_sr": first_stop_sr,
                        "osr": osr,
                        "spl": round(spl, 4),
                        "optimal_geodesic_m": round(optimal_geo_m, 2),
                        "traveled_m": round(traveled_m, 2),
                        "steps_used": len(step_traces),
                        "primitives_used": primitives_used,
                        "max_primitive_steps": max_prim_budget,
                        "memory_recalls": memory_recalls,
                        "l3_selective_triggers": l3_selective_triggers,
                        "l3_bypassed": l3_bypassed,
                        "fallbacks": fallbacks,
                        "memory_diagnostics": memory.diagnostic_metrics(),
                        "steps": step_traces,
                    }
                )

            valid_reports = [r for r in subtask_reports if r.get("valid_gt", True)]
            invalid_count = len(subtask_reports) - len(valid_reports)
            denom = max(1, len(valid_reports))
            summary = {
                "scene_id": self.scene_id,
                "eval_mode": ("independent_cold_start" if independent_subtasks else "sequential_multi_task"),
                "navigation_executor": "habitat_navmesh_greedy_geodesic_follower",
                "stop_protocol": "current_frame_confirmed_sensor_gate_with_first_stop_tracking",
                "retrieval_protocol": "scene_q_rich_index_coarse_to_fine_selective_l3",
                "memory_carryover": (False if independent_subtasks else self.memory_carryover),
                "occupancy_carryover": (False if independent_subtasks else not self.reset_occupancy_per_subtask),
                "vision_tools": {
                    "enabled": bool(self.vision_client is not None and vision_ok),
                    "backend": str(vision_health.get("backend", "none")),
                    "embed_model": str(vision_health.get("embed_model", "")),
                    "enhance_overlay": self.vision_enhance_overlay,
                    "deferred_l3": self.vision_deferred_l3,
                    "total_detections": total_vision_dets,
                    "total_fused": total_vision_fused,
                    "total_deferred_hits": total_deferred_hits,
                },
                "planner_config": self.planner.config.to_safe_dict(),
                "subtasks_count": len(subtask_reports),
                "valid_subtasks_count": len(valid_reports),
                "invalid_subtasks_count": invalid_count,
                "sr": round(sum(r["sr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "first_stop_sr": (
                    round(sum(r["first_stop_sr"] for r in valid_reports) / denom, 4)
                    if valid_reports
                    else 0.0
                ),
                "osr": round(sum(r["osr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "spl": round(sum(r["spl"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "total_traveled_m": round(sum(r["traveled_m"] for r in valid_reports), 2),
                "total_steps": sum(r["steps_used"] for r in valid_reports),
                "total_primitives": sum(int(r.get("primitives_used", 0)) for r in valid_reports),
                "l3_selective_triggers": sum(r.get("l3_selective_triggers", 0) for r in valid_reports),
                "l3_bypassed": sum(r.get("l3_bypassed", 0) for r in valid_reports),
                "wall_s": round(time.perf_counter() - t_ep, 2),
                "private_gt_counts": {k: len(v) for k, v in private_gt.items()},
                "subtasks": subtask_reports,
            }
            memory.save(self.output_dir / "habitat_hierarchical_memory.json")
            atomic_write_json(self.output_dir / "habitat_eval_report.json", summary)
            return summary
        finally:
            sim.close()
