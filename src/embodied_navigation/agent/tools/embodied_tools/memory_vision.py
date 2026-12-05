"""视觉检验、世界记忆查询、历史证据回溯、置信更新及完成处理函数。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment, ToolCall, ToolResult
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    backproject_bearing_depth_to_body_xyz,
    build_compact_map_digest,
    render_map_attachments,
)
from embodied_navigation.localization_mapping.backend.pose_graph import invert


def handle_inspect_vision(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """运行本地对比式 SAM 3 像素分割与深度三维定位。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    raw_prompts = call.arguments.get("prompts") or [target_label or "chair"]
    if not isinstance(raw_prompts, (list, tuple)):
        raw_prompts = [str(raw_prompts)]
    mode = str(call.arguments.get("mode", "disambiguate")).strip().lower()
    mode = "segment" if mode == "segment" else "disambiguate"
    grounded, vis_path = daemon.run_contrastive_vision(
        [str(p) for p in raw_prompts],
        active_target=target_label,
        mode=mode,
    )
    imgs: tuple[ImageAttachment, ...] = ()
    if vis_path is not None and vis_path.is_file():
        imgs = (ImageAttachment(vis_path, "contrastive vision overlay"),)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            "backend": daemon.vision_backend,
            "mode": mode,
            "keyframe_id": daemon.current_kf_id,
            "detections": [g.to_prompt_dict() for g in grounded[:10]],
            "candidates": daemon.current_candidates(target_label),
        },
        images=imgs,
    )


# 严格对等输出集合：legacy 与 tree_graph 交集白名单，确保双臂暴露给 VLM 的结构与字段完全一致
_VLM_OBJECT_WHITELIST = frozenset(
    {
        "object_id",
        "label",
        "keyframe_id",
        "world_xyz",
        "coarse_score",
        "description",
        "distance_m",
        "prob",
    }
)
_VLM_KEYFRAME_WHITELIST = frozenset(
    {
        "keyframe_id",
        "pose_xyz",
        "coarse_score",
        "distance_m",
    }
)


def _parse_nonneg_int_arg(raw: Any) -> int:
    """严格校验显式非负整数参数，拒绝 bool、None、浮点与字符串截断。"""
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError("must be an integer")
    val = int(raw)
    if val < 0:
        raise ValueError("must be non-negative")
    return val


def _build_prefix_map_digest(c2f: Mapping[str, Any]) -> str:
    """严格基于显式历史前缀查询结果生成摘要，避免读取实时激活目标或图状态。"""
    zone_cov = c2f.get("zone_coverage") or ()
    top_objs = c2f.get("top_objects") or ()
    return (
        f"query={c2f.get('query') or 'none'} | map_rev={c2f.get('map_revision', 0)} | "
        f"zones={len(zone_cov)} | prefix_objs={len(top_objs)} | "
        f"pose_rev={c2f.get('pose_revision', 0)}"
    )


def handle_query_world(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """查询 L0-L3 空间记忆，并按需附加全局平面图或局部深度图。"""
    daemon = ctx.daemon
    has_as_of = "as_of_ns" in call.arguments
    has_rev = "pose_revision" in call.arguments
    as_of_ns: int | None = None
    pose_revision: int | None = None
    if has_as_of:
        try:
            as_of_ns = _parse_nonneg_int_arg(call.arguments["as_of_ns"])
        except ValueError:
            return ToolResult(call_id=call.call_id, name=call.name, payload={"error": "invalid_as_of_ns"}, is_error=True)
    if has_rev:
        try:
            pose_revision = _parse_nonneg_int_arg(call.arguments["pose_revision"])
        except ValueError:
            return ToolResult(call_id=call.call_id, name=call.name, payload={"error": "invalid_pose_revision"}, is_error=True)
    is_explicit_prefix = has_as_of or has_rev
    target_label = "" if is_explicit_prefix else ctx.active_target_getter()
    q = str(call.arguments.get("query") or target_label or "").strip()
    include_fp = bool(call.arguments.get("include_floorplan", False))
    include_local = bool(call.arguments.get("include_local_map", False))
    # 显式因果前缀回放严禁读取当前实时机器人位姿、文本编码器与实时地图渲染/摘要，防止未来姿态或文本权重泄漏
    robot_mem = None if is_explicit_prefix else daemon.agent_pose()[0]
    q_emb = (
        daemon.vision_client.embed_text(f"a photo of a {q}")
        if (not is_explicit_prefix and daemon.vision_client is not None and daemon.vision_has_embed and q)
        else None
    )
    prefix_kwargs: dict[str, int] = {}
    if has_as_of:
        assert as_of_ns is not None
        prefix_kwargs["as_of_ns"] = as_of_ns
    if has_rev:
        assert pose_revision is not None
        prefix_kwargs["pose_revision"] = pose_revision
    if hasattr(daemon, "query_world_memory"):
        try:
            c2f = daemon.query_world_memory(
                q,
                robot_xyz=robot_mem,
                query_embedding=q_emb,
                top_k_objects=5,
                top_k_keyframes=3,
                max_l3_images=2,
                **prefix_kwargs,
            )
        except ValueError as exc:
            return ToolResult(call_id=call.call_id, name=call.name, payload={"error": str(exc)}, is_error=True)
    else:
        if is_explicit_prefix:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={"error": "prefix_query_requires_causal_daemon"},
                is_error=True,
            )
        c2f = daemon.memory.coarse_to_fine_search(
            q,
            robot_xyz=robot_mem,
            query_embedding=q_emb,
            top_k_objects=5,
            top_k_keyframes=3,
            max_l3_images=2,
        )
    # 若调用方显式指定历史前缀则严格透传实际参数至 deferred_scan_keyframes；否则运行实时延迟扫描
    if is_explicit_prefix:
        try:
            def_hits, def_rgbs = daemon.deferred_scan_keyframes(
                q,
                c2f["top_keyframes"],
                max_kfs=2,
                **prefix_kwargs,
            )
        except ValueError as exc:
            return ToolResult(call_id=call.call_id, name=call.name, payload={"error": str(exc)}, is_error=True)
    else:
        def_hits, def_rgbs = daemon.deferred_scan_keyframes(
            q,
            c2f["top_keyframes"],
            max_kfs=2,
        )
    safe_objs = [
        {k: v for k, v in o.items() if k in _VLM_OBJECT_WHITELIST}
        for o in c2f["top_objects"]
    ]
    safe_kfs = [
        {k: v for k, v in kf.items() if k in _VLM_KEYFRAME_WHITELIST}
        for kf in c2f["top_keyframes"]
    ]
    imgs: list[ImageAttachment] = []
    if not is_explicit_prefix and (include_fp or include_local):
        seq = ctx.next_seq()
        imgs.extend(
            render_map_attachments(
                daemon,
                target_label,
                frames_dir=ctx.frames_dir,
                seq=seq,
                map_feed_mode=ctx.map_feed_norm,
                include_floorplan=include_fp,
                include_local_map=include_local,
                force_floorplan=include_fp,
                prefix="tool",
            )
        )
    if c2f["needs_l3_verification"] or def_rgbs:
        merged_l3 = list(dict.fromkeys([*def_rgbs, *c2f["l3_verify_rgb_paths"]]))[:2]
        for rp in merged_l3:
            resolved = ctx.resolve_contained_path(rp)
            if resolved is not None:
                imgs.append(ImageAttachment(resolved, f"recalled L3 frame ({resolved.stem})"))
    payload: dict[str, object] = {
        "query": q,
        "map_revision": c2f["map_revision"],
        "map_digest": (
            _build_prefix_map_digest(c2f)
            if is_explicit_prefix
            else build_compact_map_digest(daemon, target_label)
        ),
        "top1_prob": c2f["top1_prob"],
        "confidence_margin": c2f["confidence_margin"],
        "needs_l3_verification": c2f["needs_l3_verification"],
        "top_objects": safe_objs,
        "top_keyframes": safe_kfs,
        "deferred_vision_hits": def_hits,
        "matched_regions": [] if is_explicit_prefix else daemon.region_memory.search_regions(q, top_k=4),
        "global_regions": [] if is_explicit_prefix else daemon.region_memory.region_summaries(robot_mem),
        "zone_coverage": (
            c2f["zone_coverage"]
            if is_explicit_prefix
            else (daemon.region_memory.region_summaries(robot_mem) or c2f["zone_coverage"])
        ),
        "candidates": [] if is_explicit_prefix else daemon.current_candidates(target_label),
    }
    if is_explicit_prefix:
        payload["as_of_ns"] = c2f.get("as_of_ns", as_of_ns)
        payload["pose_revision"] = c2f.get("pose_revision", pose_revision)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=tuple(imgs),
    )


def handle_get_evidence(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """按 keyframe_id 或 region_id 附加历史 L3 关键帧原始 RGB 图像。"""
    daemon = ctx.daemon
    kf_id = str(call.arguments.get("keyframe_id", "")).strip()
    reg_id = str(call.arguments.get("region_id", "")).strip()
    if reg_id and not kf_id:
        reg = daemon.region_memory.regions.get(reg_id)
        if reg is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                payload={
                    "error": "unknown_region_id",
                    "region_id": reg_id,
                    "available_regions": list(daemon.region_memory.regions.keys()),
                },
                is_error=True,
            )
        imgs: list[ImageAttachment] = []
        attached_kfs: list[str] = []
        for kid in reg.texture_keyframe_ids[:3]:
            resolved_k = ctx.resolve_contained_path(daemon.memory.graph.keyframe_rgb_paths.get(kid))
            if resolved_k is not None:
                imgs.append(ImageAttachment(resolved_k, f"{reg.region_id}({reg.primary_label}) texture KF {kid}"))
                attached_kfs.append(kid)
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                **reg.to_dict(),
                "attached_texture_keyframe_ids": attached_kfs,
            },
            images=tuple(imgs),
        )
    rp = daemon.memory.graph.keyframe_rgb_paths.get(kf_id)
    if not rp:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "unknown_keyframe_id", "keyframe_id": kf_id},
            is_error=True,
        )
    try:
        resolved = Path(rp).resolve()
        resolved.relative_to(ctx.out_root)
    except (OSError, ValueError):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "evidence_outside_output_root", "keyframe_id": kf_id},
            is_error=True,
        )
    if not resolved.is_file():
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "evidence_file_missing", "keyframe_id": kf_id},
            is_error=True,
        )
    pose = daemon.memory.graph.keyframe_poses.get(kf_id)
    pos_list = [round(float(v), 2) for v in pose[:3, 3]] if pose is not None else None
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={"keyframe_id": kf_id, "pose_xyz": pos_list},
        images=(ImageAttachment(resolved, f"L3 keyframe {kf_id}"),),
    )


def handle_update_belief(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """确认或否定记忆物体，或标注当前所处的功能区（Zone）。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    oid = str(call.arguments.get("object_id", "")).strip()
    status = str(call.arguments.get("status", "refuted")).strip().lower()
    new_lbl = str(call.arguments.get("new_label", "")).strip()
    note = str(call.arguments.get("note", "")).strip()
    zone_type = str(call.arguments.get("zone_type", "")).strip()
    if zone_type and ctx.record_zone_annotation_fn is not None:
        ctx.record_zone_annotation_fn(zone_type, note)
    if not oid and zone_type:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"updated_zone_type": zone_type, "map_revision": daemon.memory.map_revision},
        )
    try:
        res = daemon.memory.update_object_belief(
            oid, status=status, new_label=(new_lbl or None), note=note
        )
    except ValueError as exc:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": str(exc)},
            is_error=True,
        )
    if hasattr(daemon, "sync_object_belief_to_causal_ledger"):
        daemon.sync_object_belief_to_causal_ledger(
            oid, status=status, new_label=(new_lbl or None), note=note
        )
    if status == "refuted":
        daemon.total_refutations += 1
    res["candidates"] = daemon.current_candidates(target_label)
    return ToolResult(call_id=call.call_id, name=call.name, payload=res)


def handle_observe_landmark(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """沿相机水平相对方位角将可见物体锚定至三维记忆中。"""
    daemon = ctx.daemon
    label = str(call.arguments.get("label") or "").strip()
    if not label or daemon.current_kf_id is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"error": "missing_label_or_keyframe"},
            is_error=True,
        )
    try:
        bearing = float(call.arguments.get("bearing_deg", 0.0))
    except (TypeError, ValueError):
        bearing = 0.0
    obs = daemon.sim.get_sensor_observations()
    raw_depth = obs.get("depth_sensor")
    depth_arr = (
        daemon._validate_depth_array(raw_depth)
        if hasattr(daemon, "_validate_depth_array")
        else (
            raw_depth
            if isinstance(raw_depth, np.ndarray)
            and raw_depth.shape[0] > 0
            and raw_depth.shape[1] > 0
            and (raw_depth.ndim == 2 or (raw_depth.ndim == 3 and raw_depth.shape[2] == 1))
            else None
        )
    )
    if depth_arr is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"grounded": False, "reason": "no_valid_depth_at_bearing"},
        )
    live_K = None
    live_T_bc = None
    live_T_wb = None
    T_anchor_body = None
    if hasattr(daemon, "_resolve_view_pose_mem") and hasattr(daemon, "_build_camera_K"):
        robot_mem, yaw_rad, _ = daemon.agent_pose()
        sensor_poses = capture_sensor_poses(daemon.sim)
        front_xyz, front_yaw, front_cam_h, live_T_wb, live_T_bc, has_sp = daemon._resolve_view_pose_mem(
            SURROUND_VIEW_SPECS[0], robot_mem, yaw_rad, sensor_poses
        )
        live_K = daemon._build_camera_K(depth_arr, has_sensor_pose=has_sp)
        # 若当前位姿或标定已相对 current_kf_id 移动/切换，必须以成对有效的实时 RGB-D 新建来源帧，否则直接拒绝落盘
        kf_pose = daemon.memory.graph.keyframe_poses.get(daemon.current_kf_id)
        cur_obs = (
            daemon.causal_ledger.get_observation(daemon.current_kf_id)
            if hasattr(daemon, "causal_ledger") and daemon.causal_ledger is not None
            else None
        )
        cur_meta = cur_obs.metadata if cur_obs is not None else {}
        pose_aligned = bool(
            kf_pose is not None
            and np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4)
            and "K" in cur_meta
            and "T_body_cam_optical" in cur_meta
            and "height" in cur_meta
            and "width" in cur_meta
            and int(cur_meta["height"]) == int(depth_arr.shape[0])
            and int(cur_meta["width"]) == int(depth_arr.shape[1])
            and np.allclose(live_K, np.asarray(cur_meta["K"], dtype=np.float64), rtol=0.0, atol=1e-4)
            and np.allclose(live_T_bc, np.asarray(cur_meta["T_body_cam_optical"], dtype=np.float64), rtol=0.0, atol=1e-4)
        )
        rgb_live = (
            daemon._extract_rgb_uint8(obs.get("color_sensor"))
            if hasattr(daemon, "_extract_rgb_uint8")
            else None
        )
        live_rgbd_paired = bool(rgb_live is not None and rgb_live.shape[:2] == depth_arr.shape[:2])
        reuse_frozen_depth: np.ndarray | None = None
        need_new_frame = not pose_aligned
        if pose_aligned and cur_obs is not None:
            frozen_ok = False
            if cur_obs.depth_16bit_png_ref and Path(cur_obs.depth_16bit_png_ref).is_file():
                try:
                    from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png

                    cand_frozen = load_depth_16bit_png(
                        Path(cur_obs.depth_16bit_png_ref),
                        scale_m_per_unit=float(cur_obs.depth_scale_m_per_unit),
                    )
                    if cand_frozen.shape[:2] == (int(cur_meta["height"]), int(cur_meta["width"])):
                        reuse_frozen_depth = cand_frozen
                        frozen_ok = True
                except (OSError, ValueError):
                    frozen_ok = False
            frozen_rgb: np.ndarray | None = None
            if cur_obs.rgb_ref and Path(cur_obs.rgb_ref).is_file() and hasattr(daemon, "_extract_rgb_uint8"):
                try:
                    from PIL import Image

                    with Image.open(cur_obs.rgb_ref) as im:
                        cand_rgb = daemon._extract_rgb_uint8(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    if cand_rgb is not None and cand_rgb.shape[:2] == (
                        int(cur_meta["height"]),
                        int(cur_meta["width"]),
                    ):
                        frozen_rgb = cand_rgb
                except (OSError, ValueError):
                    frozen_rgb = None
            if live_rgbd_paired:
                assert rgb_live is not None
                # 实时 RGB-D 配对且 RGB 或深度相对当前帧变化时必须写入新来源帧，防止新语义覆写旧图像帧
                depth_same = bool(
                    frozen_ok
                    and reuse_frozen_depth is not None
                    and np.allclose(
                        np.where(np.isfinite(reuse_frozen_depth), reuse_frozen_depth, 0.0),
                        np.where(
                            np.isfinite(depth_arr[:, :, 0] if depth_arr.ndim == 3 else depth_arr),
                            depth_arr[:, :, 0] if depth_arr.ndim == 3 else depth_arr,
                            0.0,
                        ),
                        rtol=0.0,
                        atol=5e-3,
                    )
                )
                rgb_same = bool(
                    frozen_rgb is not None
                    and frozen_rgb.shape == rgb_live.shape
                    and np.array_equal(frozen_rgb, rgb_live)
                )
                if not depth_same or not rgb_same:
                    need_new_frame = True
            elif not frozen_ok:
                return ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={"grounded": False, "reason": "stale_keyframe_missing_matching_live_rgbd"},
                )

        if need_new_frame:
            if not hasattr(daemon, "_record_observation_and_keyframe") or not live_rgbd_paired:
                return ToolResult(
                    call_id=call.call_id,
                    name=call.name,
                    payload={"grounded": False, "reason": "stale_keyframe_missing_matching_live_rgbd"},
                )
            assert rgb_live is not None
            seq_obs = daemon.memory.allocate_step_seq()
            clr_m, sec_clr = daemon.occ_grid.estimate_clearance_profile(
                robot_mem, num_sectors=16, max_range_m=4.5
            )
            daemon._record_observation_and_keyframe(
                seq=seq_obs,
                rgb=rgb_live,
                depth=depth_arr,
                robot_mem=front_xyz,
                yaw_rad=front_yaw,
                T_world_body=live_T_wb,
                clr_m=clr_m,
                sec_clr=sec_clr,
                med_depth=daemon._median_valid_depth(depth_arr),
                submap_id=str(getattr(daemon, "current_zone_id", None) or "submap_0"),
                embed_image=False,
                view_name=SURROUND_VIEW_SPECS[0].name,
                yaw_offset_deg=SURROUND_VIEW_SPECS[0].yaw_offset_deg,
                cam_height_m=front_cam_h,
                T_body_cam_optical=live_T_bc,
                has_sensor_pose=has_sp,
            )
            kf_pose = daemon.memory.graph.keyframe_poses.get(daemon.current_kf_id)
        elif reuse_frozen_depth is not None:
            # 复用旧关键帧时严格使用该帧自身冻结深度与内参，绝不把未配对新实时深度写入旧帧 ID
            depth_arr = reuse_frozen_depth
            live_K = np.asarray(cur_meta["K"], dtype=np.float64)
            live_T_bc = np.asarray(cur_meta["T_body_cam_optical"], dtype=np.float64)
        if kf_pose is not None and not np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4):
            T_anchor_body = invert(kf_pose) @ live_T_wb

    bp = backproject_bearing_depth_to_body_xyz(
        depth_arr,
        bearing,
        hfov_deg=ctx.cam_hfov_deg,
        K=live_K,
        T_body_cam_optical=live_T_bc,
        T_anchor_body=T_anchor_body,
    )
    if bp is None:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"grounded": False, "reason": "no_valid_depth_at_bearing"},
        )
    local_for_kf_tup, ext_xyz, d_meas, live_body_tup = bp
    local_for_kf = [float(local_for_kf_tup[0]), float(local_for_kf_tup[1]), float(local_for_kf_tup[2])]
    lx_live, ly_live, _ = live_body_tup

    seq = daemon.memory.allocate_step_seq()
    node, fusion_status = daemon.memory.add_or_fuse_object_with_status(
        label=label,
        keyframe_id=daemon.current_kf_id,
        local_xyz=local_for_kf,
        local_extent_xyz=ext_xyz,
        confidence=0.8,
        producer="vlm_depth_grounded",
        range_source="habitat_depth_raycast",
        attributes=("height_unknown",),
        evidence_frame="habitat_world",
        evidence_stamp_s=float(seq),
    )
    meta = daemon.memory._object_meta.get(node.object_id)
    if fusion_status == "suppressed" or (
        meta is not None and (meta.stale or daemon.memory._is_object_refuted_for_query(node, meta, label))
    ):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "grounded": False,
                "reason": "refuted_label_suppressed",
                "object_id": node.object_id,
                "label": node.label,
            },
        )
    if fusion_status == "blocked_low_trust":
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "grounded": False,
                "reason": "sensor_evidence_preserved",
                "object_id": node.object_id,
                "label": node.label,
            },
        )
    if hasattr(daemon, "record_landmark_to_causal_ledger"):
        daemon.record_landmark_to_causal_ledger(
            node.object_id,
            keyframe_id=daemon.current_kf_id,
            label=node.label,
            local_xyz=local_for_kf,
            extent_xyz=ext_xyz,
            confidence=0.8,
        )
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            "grounded": True,
            "object_id": node.object_id,
            "label": node.label,
            "surface_dist_m": round(math.hypot(lx_live, ly_live), 2),
            "planar_depth_m": d_meas,
            "height_valid": False,
            "keyframe_id": daemon.current_kf_id,
        },
    )


def handle_finish_task(_ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """兜底完成处理函数；实际的完成门控由 BeforeFinishHook 强制执行。"""
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={"allowed": True, "reason": "default_finish", **call.arguments},
    )
