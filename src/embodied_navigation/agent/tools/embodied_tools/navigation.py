"""导航、基元微调机动、楼梯通行与像素目标（PixelGoal）工具处理函数。"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from embodied_navigation.agent.runtime import ToolCall, ToolResult
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.observation_views import (
    VIEW_BY_NAME,
    backproject_pixel_3d,
    build_compact_map_digest,
    resolve_pixel_in_view,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    viewpoint_standoff_m,
)


def handle_navigate_to(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """向候选前沿/记忆物体/楼梯 ID 或三维航点导航。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    robot_mem, _yaw_rad, _ = daemon.agent_pose()
    tid = call.arguments.get("target_id")
    raw_xyz = call.arguments.get("xyz")
    goal_mem: list[float] | None = None

    cands = daemon.current_candidates(target_label)
    selected_stair_dir: str | None = None
    selected_stair_xy: list[float] | None = None
    if isinstance(tid, str) and tid.strip():
        tid_s = tid.strip()
        for c in cands:
            if c.get("id") == tid_s:
                xy = c.get("xy")
                if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    goal_mem = [float(xy[0]), float(xy[1]), float(c.get("z", robot_mem[2]))]
                    kind = str(c.get("kind") or "")
                    if kind in ("stair_down", "stair_up"):
                        selected_stair_dir = "down" if kind == "stair_down" else "up"
                        selected_stair_xy = [float(xy[0]), float(xy[1])]
                    elif (
                        ctx.approach_norm in ("strict_viewpoint", "stretch_viewpoint")
                        and (kind == "memory_target" or tid_s.startswith("M"))
                        and hasattr(daemon, "memory")
                        and hasattr(daemon.memory, "memory_goal_candidates")
                    ):
                        # 优先按真实记忆目标距离 dist_m 分段，避免用预退距后的候选坐标造成 M* 与 goto_pixel 分界不一致
                        raw_obj_dist = c.get("dist_m")
                        dist_to_obj = (
                            float(raw_obj_dist)
                            if isinstance(raw_obj_dist, (int, float)) and math.isfinite(float(raw_obj_dist))
                            else math.hypot(goal_mem[0] - robot_mem[0], goal_mem[1] - robot_mem[1])
                        )
                        # 与 goto_pixel 共用同一精停上限；daemon 已按实测足印投影时沿用同一回调。
                        cand_standoff = viewpoint_standoff_m(ctx.approach_norm, dist_to_obj)
                        tight_approach = getattr(daemon, "_precise_approach_xy", lambda: None)()
                        tight_cands = daemon.memory.memory_goal_candidates(
                            robot_mem,
                            target_label=target_label,
                            standoff_m=cand_standoff,
                            approach_xy=tight_approach,
                        )
                        obj_id = c.get("object_id")
                        for tc in tight_cands:
                            if (obj_id and tc.get("object_id") == obj_id) or tc.get("id") == tid_s:
                                txy = tc.get("xy")
                                if isinstance(txy, (list, tuple)) and len(txy) >= 2:
                                    goal_mem = [
                                        float(txy[0]),
                                        float(txy[1]),
                                        float(tc.get("z", goal_mem[2])),
                                    ]
                                break
                break
    elif isinstance(raw_xyz, (list, tuple)) and len(raw_xyz) == 3:
        try:
            vals = [float(v) for v in raw_xyz]
            if all(math.isfinite(v) for v in vals):
                if not daemon.is_within_observed_map(vals, max_margin_m=1.2):
                    return ToolResult(
                        call_id=call.call_id,
                        name=call.name,
                        payload={
                            "status": "outside_observed_map",
                            "reason": "xyz_not_in_explored_region",
                            "available_candidates": cands,
                        },
                        is_error=False,
                    )
                goal_mem = vals
        except (TypeError, ValueError):
            goal_mem = None

    if goal_mem is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "status": "error",
                "reason": "unresolved_target_id_or_xyz",
                "available_candidates": cands,
            },
            is_error=True,
        )

    if daemon.memory.match_blacklist(goal_mem):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "status": "blocked_by_blacklist",
                "available_candidates": cands,
            },
            is_error=False,
        )

    if selected_stair_dir is not None and ctx.step_stairs_fn is not None:
        exec_info = ctx.step_stairs_fn(selected_stair_dir, selected_stair_xy)
    else:
        exec_info = ctx.step_goal_fn(goal_mem)
    daemon.memory.record_attempt(
        "goto",
        goal_mem,
        str(exec_info.get("status", "unknown")),
        reason=str(exec_info.get("reason", "")),
        keyframe_id=daemon.current_kf_id,
    )
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    new_cands = daemon.current_candidates(target_label)
    zero_step = (
        exec_info.get("status") == "completed"
        and int(exec_info.get("primitives", 0)) == 0
        and float(exec_info.get("traveled_m", 0.0)) < 0.05
    )
    payload: dict[str, Any] = {
        **exec_info,
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label),
        "candidates": new_cands,
        "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
    }
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    if zero_step:
        payload["already_at_goal"] = True
        payload["hint"] = (
            "Already at goal (0 steps). Do NOT repeat this navigate_to; inspect/finish_task "
            "if visible or choose another frontier F*."
        )
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs),
    )


def handle_scan_surroundings(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """原地旋转环视并吸收产生的视觉与空间观测。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    direction = str(call.arguments.get("direction", "left")).strip().lower()
    act = "turn_right" if direction == "right" else "turn_left"
    try:
        angle = float(call.arguments.get("angle_deg", 60.0))
    except (TypeError, ValueError):
        angle = 60.0
    if not math.isfinite(angle):
        return ToolResult(call.call_id, call.name, {"error": "invalid_scan_angle"}, is_error=True)
    max_steps = math.floor(120.0 / ctx.turn_step_val)
    steps = max(1, min(max_steps, round(min(120.0, abs(angle)) / ctx.turn_step_val)))
    exec_info = ctx.step_primitives_fn(act, steps)
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            **exec_info,
            "executed_angle_deg": int(exec_info.get("primitives", steps)) * ctx.turn_step_val,
            "robot_xyz": ing["robot_mem"],
            "yaw_deg": ing["yaw_deg"],
            "zone_id": ing["zone_id"],
            "keyframe_id": ing["keyframe_id"],
            "map_digest": build_compact_map_digest(daemon, target_label),
            "candidates": daemon.current_candidates(target_label),
            "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
        },
        images=ctx.obs_images(
            include_floorplan=bool(ing["zone_changed"]),
            target_label=target_label,
            obs=cur_obs,
        ),
    )


def handle_maneuver(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """执行有界离散前进/转向步进，并强制采集一帧新的关键帧。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    motion_raw = call.arguments.get("motion")
    steps_raw = call.arguments.get("steps")
    if not isinstance(motion_raw, str) or motion_raw.strip().lower() not in (
        "forward",
        "left",
        "right",
        "turn_left",
        "turn_right",
    ):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "invalid_or_missing_motion"},
            is_error=True,
        )
    try:
        if steps_raw is None or isinstance(steps_raw, bool):
            raise ValueError("missing_steps")
        steps = max(1, min(16, int(steps_raw)))
    except (TypeError, ValueError):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "invalid_or_missing_steps"},
            is_error=True,
        )
    motion = motion_raw.strip().lower()
    act = "move_forward"
    if motion in ("left", "turn_left"):
        act = "turn_left"
    elif motion in ("right", "turn_right"):
        act = "turn_right"
    exec_info = ctx.step_primitives_fn(act, steps)
    # 始终将 maneuver 完成状态绑定到一个新的 keyframe ID，避免旧视角的掩码被拿来背书
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            **exec_info,
            "robot_xyz": ing["robot_mem"],
            "yaw_deg": ing["yaw_deg"],
            "zone_id": ing["zone_id"],
            "keyframe_id": ing["keyframe_id"],
            "map_digest": build_compact_map_digest(daemon, target_label),
            "candidates": daemon.current_candidates(target_label),
            "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
        },
        images=ctx.obs_images(include_floorplan=False, target_label=target_label, obs=cur_obs),
    )


def handle_traverse_stairs(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """沿附近楼梯上行或下行至相邻楼层。"""
    if ctx.step_stairs_fn is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"status": "unsupported", "reason": "stair_traversal_unavailable"},
            is_error=True,
        )
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    direction = str(call.arguments.get("direction", "down")).strip().lower()
    if direction not in ("up", "down"):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "invalid_direction", "expected": ["up", "down"]},
            is_error=True,
        )
    raw_xy = call.arguments.get("xy")
    anchor_xy: list[float] | None = None
    if isinstance(raw_xy, (list, tuple)) and len(raw_xy) >= 2:
        try:
            vx, vy = float(raw_xy[0]), float(raw_xy[1])
            if math.isfinite(vx) and math.isfinite(vy):
                anchor_xy = [vx, vy]
        except (TypeError, ValueError):
            anchor_xy = None
    exec_info = ctx.step_stairs_fn(direction, anchor_xy)
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    new_cands = daemon.current_candidates(target_label)
    payload: dict[str, Any] = {
        **exec_info,
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label),
        "candidates": new_cands,
        "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
    }
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs),
    )


def resolve_pixel_query(
    ctx: _ToolContext,
    call: ToolCall,
) -> tuple[dict[str, Any] | None, ToolResult | None, Any]:
    """校验并将二维视图中的像素反投影至公制三维世界坐标。"""
    daemon = ctx.daemon
    raw_px = call.arguments.get("pixel_xy")
    if raw_px is None:
        raw_px = call.arguments.get("uv")
    view_arg = str(call.arguments.get("view", "front")).strip().lower() or "front"
    normalized = bool(call.arguments.get("normalized", False))

    if ctx.frame_store is not None:
        try:
            fid, frame, tile, x, y = ctx.frame_store.resolve(
                call.arguments.get("frame_id"), raw_px, call.arguments.get("view", "auto"), normalized
            )
            depth = np.load(tile.depth_path, mmap_mode="r", allow_pickle=False)
            h, w = depth.shape[:2]
            u, v = np.clip(x*w-0.5, 0, w-1), np.clip(y*h-0.5, 0, h-1)
            projected = backproject_pixel_3d(
                depth, (u, v), robot_xyz_mem=frame.robot_xyz, robot_yaw_rad=frame.yaw,
                view=tile.view, hfov_deg=ctx.cam_hfov_deg, sensor_pose=tile.sensor_pose,
                camera_height_m=float(getattr(daemon.occ_grid, "camera_height_m", 0.88)),
            )
        except (ValueError, TypeError, OSError) as exc:
            return None, ToolResult(call.call_id, call.name, {"valid": False, "error": str(exc)},
                                    is_error=True), None
        if projected is None:
            return None, ToolResult(call.call_id, call.name,
                                    {"valid": False, "frame_id": fid,
                                     "reason": "no_valid_depth_at_pixel"}), None
        projected.update(frame_id=fid, source_robot_xyz=frame.robot_xyz,
                         source_keyframe_id=frame.keyframe_id,
                         capture_monotonic_ns=frame.capture_monotonic_ns)
        return projected, None, None
    if call.arguments.get("frame_id") is not None:
        return None, ToolResult(call.call_id, call.name,
                                {"valid": False, "error": "unknown_frame_id"}, is_error=True), None

    obs = daemon.sim.get_sensor_observations()
    base_depth = obs.get("depth_sensor") if isinstance(obs, dict) else None
    if base_depth is not None and hasattr(base_depth, "shape") and len(base_depth.shape) >= 2:
        img_h, img_w = int(base_depth.shape[0]), int(base_depth.shape[1])
    else:
        img_h, img_w = 512, 512

    try:
        resolved_view, u, v = resolve_pixel_in_view(
            raw_px,
            view=view_arg,
            img_width=img_w,
            img_height=img_h,
            normalized=normalized,
            surround_mode=ctx.surround_norm,
        )
    except ValueError as exc:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"valid": False, "error": str(exc)},
                is_error=True,
            ),
            obs,
        )

    depth_uuid = VIEW_BY_NAME[resolved_view].depth_uuid
    depth_arr = obs.get(depth_uuid) if isinstance(obs, dict) else None
    if depth_arr is None:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "valid": False,
                    "reason": "view_depth_unavailable",
                    "view": resolved_view,
                },
                is_error=False,
            ),
            obs,
        )

    robot_mem, yaw_rad, _ = daemon.agent_pose()
    cam_h = float(getattr(getattr(daemon, "occ_grid", None), "camera_height_m", 0.88))
    projected = backproject_pixel_3d(
        depth_arr,
        (u, v),
        robot_xyz_mem=robot_mem,
        robot_yaw_rad=yaw_rad,
        view=resolved_view,
        hfov_deg=ctx.cam_hfov_deg,
        camera_height_m=cam_h,
    )
    if projected is None:
        return (
            None,
            ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "valid": False,
                    "reason": "no_valid_depth_at_pixel",
                    "view": resolved_view,
                    "pixel_xy": [round(u, 1), round(v, 1)],
                },
                is_error=False,
            ),
            obs,
        )
    return projected, None, obs


def handle_query_pixel_3d(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """在不执行运动步进的前提下，将像素 [x, y] 反投影至世界三维坐标。"""
    projected, err_res, _obs = resolve_pixel_query(ctx, call)
    if err_res is not None or projected is None:
        return err_res  # type: ignore[return-value]
    wxyz = projected["world_xyz"]
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            "valid": True,
            **projected,
            "within_observed_map": bool(ctx.daemon.is_within_observed_map(wxyz, max_margin_m=1.2)),
            "blacklisted": bool(ctx.daemon.memory.match_blacklist(wxyz)),
        },
    )


def _resolve_standoff_m(ctx, call: ToolCall, current_dist_m: float, support_hit: bool) -> float:
    """解析本轮退让量：精停 profile 用同一自动上限并按上限裁剪显式值。"""
    limit = viewpoint_standoff_m(ctx.approach_norm, current_dist_m)
    default = 0.0 if support_hit else (0.60 if limit is None else limit)
    raw = call.arguments.get("standoff_m")
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return max(0.0, min(2.0 if limit is None else limit, float(raw)))
    except (TypeError, ValueError):
        return default


def _analytic_standoff_xy(hit_xy, origin_xyz, normal_xy, standoff_m):
    """沿表面法向解析后退 standoff_m 且不越过源相机位置；水平法向退化时原地不动。"""
    length = math.hypot(float(normal_xy[0]), float(normal_xy[1]))
    if length <= 0.0:
        return hit_xy
    reach = min(float(standoff_m), math.hypot(float(origin_xyz[0]) - hit_xy[0],
                                              float(origin_xyz[1]) - hit_xy[1]))
    return (hit_xy[0] + float(normal_xy[0]) * reach / length,
            hit_xy[1] + float(normal_xy[1]) * reach / length)


def handle_goto_pixel(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """沿可通行 NavMesh 向反投影得到的像素目标位置导航。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    projected, err_res, _obs = resolve_pixel_query(ctx, call)
    if err_res is not None or projected is None:
        return err_res  # type: ignore[return-value]

    robot_mem, _, _ = daemon.agent_pose()
    wx, wy, wz = [float(v) for v in projected["world_xyz"]]
    rx, ry, rz = float(robot_mem[0]), float(robot_mem[1]), float(robot_mem[2])
    h_above = float(projected["height_above_floor_m"])

    current_dist = math.hypot(wx - rx, wy - ry)
    support_hit = h_above < 0.25 or projected["upward_facing_surface"]
    standoff = _resolve_standoff_m(ctx, call, current_dist, support_hit)
    projected["effective_standoff_m"] = round(float(standoff), 3)
    origin = projected["source_camera_xyz"]
    retreat = projected.get("surface_normal_world")
    projected["standoff_direction_source"] = "surface_normal" if retreat else "source_observer"
    ax, ay = retreat[:2] if retreat else (origin[0] - wx, origin[1] - wy)
    click_x, click_y = wx, wy
    if ctx.approach_norm in ("strict_viewpoint", "stretch_viewpoint") and current_dist <= 2.2:
        # 2.2 m 精停区内直接落到实测可通行足印，避免解析退让点落进家具实体内部；
        # 远距目标（>2.2 m）超出局部 1000 格 BFS 半径，沿用裁剪后退让量的解析投影直走（上限 5.5 m）。
        xy = daemon.occ_grid.nearest_approach_xy(robot_mem, (click_x, click_y), (ax, ay), standoff)
        if xy is None:
            # 栅格尚未观测到目标周边自由格（首帧/稀疏单测）：回退解析退让。
            xy = _analytic_standoff_xy((click_x, click_y), origin, (ax, ay), standoff)
        elif math.hypot(xy[0] - rx, xy[1] - ry) <= 1e-6:
            # 当前已是精停最近可达点：明确告知调用方不要再下发原地动作。
            return ToolResult(call.call_id, call.name, {
                "status": "already_at_nearest_approach",
                "reason": "no_closer_standable_cell",
                "pixel_query": projected,
                "goal_xyz": [round(rx, 3), round(ry, 3), round(rz, 3)],
            }, is_error=False)
        wx, wy = xy
    else:
        wx, wy = _analytic_standoff_xy((click_x, click_y), origin, (ax, ay), standoff)
    dx, dy = wx - rx, wy - ry
    goal_dist = math.hypot(dx, dy)
    frac = min(1.0, 5.5 / goal_dist) if goal_dist else 1.0
    gx, gy = rx + frac * dx, ry + frac * dy
    projected["current_horizontal_dist_m"] = current_dist
    projected["waypoint_truncated"] = frac < 1.0
    measured_z = daemon.occ_grid.observed_support_height(gx, gy, rz)
    # 只有最终 XY 仍是原点击位置时，才沿用点击表面的高度。
    at_clicked_xy = math.hypot(gx - click_x, gy - click_y) <= 1e-6
    if measured_z is not None:
        gz = measured_z
        projected["goal_height_source"] = "observed_support_cell"
    elif support_hit and frac == 1.0 and standoff == 0.0 and abs(wz - rz) <= 1.5 and at_clicked_xy:
        gz = wz
        projected["goal_height_source"] = "clicked_surface"
    else:
        gz = rz
        projected["goal_height_source"] = "current_floor_snap_seed"
    goal_mem = [gx, gy, gz]

    if not daemon.is_within_observed_map(goal_mem, max_margin_m=1.2):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "status": "outside_observed_map",
                "reason": "pixel_goal_outside_observed_map",
                "pixel_query": projected,
                "goal_xyz": [round(v, 3) for v in goal_mem],
            },
            is_error=False,
        )
    if daemon.memory.match_blacklist(goal_mem):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "status": "blocked_by_blacklist",
                "pixel_query": projected,
                "goal_xyz": [round(v, 3) for v in goal_mem],
            },
            is_error=False,
        )

    exec_info = ctx.step_goal_fn(goal_mem)
    daemon.memory.record_attempt(
        "goto_pixel",
        goal_mem,
        str(exec_info.get("status", "unknown")),
        reason=str(exec_info.get("reason", "")),
        keyframe_id=daemon.current_kf_id,
    )
    ing = daemon.ingest_sensor_frame(
        force_keyframe=True,
        run_baseline_vision=True,
        active_target=target_label,
    )
    cur_obs = ctx.sync_surround_occ()
    payload: dict[str, Any] = {
        **exec_info,
        "pixel_query": projected,
        "goal_xyz": [round(v, 3) for v in goal_mem],
        "robot_xyz": ing["robot_mem"],
        "yaw_deg": ing["yaw_deg"],
        "region_id": ing["zone_id"],
        "region_label": ing.get("region_label", "open_area"),
        "keyframe_id": ing["keyframe_id"],
        "map_revision": daemon.memory.map_revision,
        "map_digest": build_compact_map_digest(daemon, target_label),
        "candidates": daemon.current_candidates(target_label),
        "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
    }
    if ing.get("zone_changed"):
        payload["global_regions_digest"] = daemon.region_memory.format_global_digest()
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=ctx.obs_images(include_floorplan=True, target_label=target_label, obs=cur_obs),
    )
