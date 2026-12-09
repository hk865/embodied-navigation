"""视觉检验、世界记忆查询、历史证据回溯、置信更新及完成处理函数。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment, ToolCall, ToolResult
from embodied_navigation.agent.runtime.hooks import strip_host_paths_recursive
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    ID_CONTRACT_NOTE,
    compute_object_distances,
    enrich_candidates_for_tool,
    enrich_detections_for_tool,
    extract_visible_rank_bindings_from_tool_result,
    get_object_verification_state,
    record_emitted_rank_bindings,
    resolve_target_reference,
)
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    backproject_bearing_depth_to_body_xyz,
    build_compact_map_digest,
    render_map_attachments,
)
from embodied_navigation.localization_mapping.backend.pose_graph import invert


# 记忆查询截断提醒固定文案前缀，防止模型把截断当成“记忆中不存在该物体”
_QUERY_TRUNCATION_WARNING = (
    "记忆被截断，仅展示前 K 项，切勿视为记忆中不存在该物体，请用关键词重试"
)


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
            "detections": enrich_detections_for_tool(grounded, max_items=10),
            "candidates": enrich_candidates_for_tool(daemon, daemon.current_candidates(target_label)),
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


# 协议非负整数字段（as_of_ns / pose_revision）最大 64 位有符号整数上限，防极端超长整型撑爆序列化预算
_MAX_PROTOCOL_INT64 = (1 << 63) - 1


def _parse_nonneg_int_arg(raw: Any) -> int:
    """严格校验显式非负 64 位整数参数，拒绝 bool、None、浮点、字符串及超 64 位超大整型。"""
    if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
        raise ValueError("must be an integer")
    val = int(raw)
    if val < 0 or val > _MAX_PROTOCOL_INT64:
        raise ValueError("must be a non-negative 64-bit integer")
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


def _compact_region_entry(
    reg: Mapping[str, Any],
    *,
    max_desc_chars: int = 60,
    max_objects: int = 4,
    include_summary: bool = True,
) -> dict[str, Any]:
    """裁剪区域摘要字典体积，同时保留 connected_regions 拓扑连通字段，防止触发全局 6KB 盲截断。"""
    out: dict[str, Any] = {}
    for key in (
        "region_id",
        "zone_id",
        "primary_label",
        "zone_type",
        "coverage_status",
        "status",
        "distance_m",
        "unexplored_exits_count",
    ):
        if key in reg:
            out[key] = reg[key]
    raw_conn = reg.get("connected_regions")
    if isinstance(raw_conn, (list, tuple)):
        out["connected_regions"] = list(raw_conn)[:4]
        if len(raw_conn) > 4:
            out["connected_regions_total"] = len(raw_conn)
            out["connected_regions_truncated"] = True
    raw_objs = reg.get("objects")
    if isinstance(raw_objs, (list, tuple)):
        out["objects"] = list(raw_objs)[:max_objects]
        if len(raw_objs) > max_objects:
            out["objects_total"] = len(raw_objs)
    if include_summary:
        raw_desc = reg.get("detailed_description") or reg.get("summary")
        if isinstance(raw_desc, str) and raw_desc.strip():
            desc_s = raw_desc.strip()
            out["summary"] = (desc_s[:max_desc_chars] + "...") if len(desc_s) > max_desc_chars else desc_s
        raw_kfs = reg.get("texture_keyframe_ids")
        if isinstance(raw_kfs, (list, tuple)):
            out["texture_keyframe_ids"] = list(raw_kfs)[:2]
    return out


def _trim_query_world_payload_to_budget(
    payload: dict[str, object],
    *,
    total_objects: int,
    max_budget: int = 5600,
) -> None:
    """按 default_after_tool_hook 相同序列化方式强制保底裁剪，确保实时与历史前缀均 <= 5600 字符且 <= 5600 字节。"""

    def _within_budget() -> bool:
        cleaned = strip_host_paths_recursive(payload)
        encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
        return len(encoded) <= max_budget and len(encoded.encode("utf-8")) <= max_budget

    def _sync_truncation() -> None:
        top_objs = payload.get("top_objects")
        ret_cnt = len(top_objs) if isinstance(top_objs, list) else int(payload.get("returned_objects", 0) or 0)
        payload["returned_objects"] = ret_cnt
        payload["truncated"] = True
        payload["truncation_warning"] = (
            f"{_QUERY_TRUNCATION_WARNING} (returned_objects={ret_cnt}/{total_objects})"
        )

    if _within_budget():
        return
    # 阶段 1：截断超长 query 回显并压缩区域与覆盖摘要条数
    q_val = payload.get("query")
    if isinstance(q_val, str) and len(q_val) > 160:
        payload["query"] = q_val[:160] + "..."
        _sync_truncation()
    g_regs = payload.get("global_regions")
    if isinstance(g_regs, list) and len(g_regs) > 3:
        payload["global_regions"] = g_regs[:3]
        _sync_truncation()
    z_cov = payload.get("zone_coverage")
    if isinstance(z_cov, list) and len(z_cov) > 4:
        payload["zone_coverage"] = z_cov[:4]
        _sync_truncation()
    if _within_budget():
        return
    # 阶段 2：收紧长描述与地图诊断明细，尽量完整保留结构化 Top-K
    top_objs = payload.get("top_objects")
    if isinstance(top_objs, list):
        for o in top_objs:
            if isinstance(o, dict) and isinstance(o.get("description"), str) and len(o["description"]) > 48:
                o["description"] = o["description"][:48] + "..."
                _sync_truncation()
    m_regs = payload.get("matched_regions")
    if isinstance(m_regs, list):
        for r in m_regs:
            if isinstance(r, dict) and isinstance(r.get("summary"), str) and len(r["summary"]) > 40:
                r["summary"] = r["summary"][:40] + "..."
                _sync_truncation()
    md = payload.get("map_digest")
    if isinstance(md, dict) and "clearance_4dir_evidence" in md:
        md_copy = dict(md)
        md_copy.pop("clearance_4dir_evidence", None)
        payload["map_digest"] = md_copy
        _sync_truncation()
    if _within_budget():
        return
    # 阶段 3：进一步收缩辅助列表（区域、候选、关键帧与延迟命中）
    for key, cap in (
        ("global_regions", 2),
        ("matched_regions", 1),
        ("zone_coverage", 3),
        ("candidates", 4),
        ("top_keyframes", 2),
        ("deferred_vision_hits", 2),
    ):
        val = payload.get(key)
        if isinstance(val, list) and len(val) > cap:
            payload[key] = val[:cap]
            _sync_truncation()
    if _within_budget():
        return
    # 阶段 4：同步缩减 top_objects 与 objects_summary 条数并实时更新 returned_objects
    objs = payload.get("top_objects")
    sums = payload.get("objects_summary")
    while not _within_budget() and isinstance(objs, list) and len(objs) > 1:
        objs.pop()
        if isinstance(sums, list) and len(sums) > len(objs):
            sums.pop()
        _sync_truncation()
    if _within_budget():
        return
    # 阶段 5：极限保底裁剪（含字典型 map_digest 替换），确保任何超大输入都绝不触发全局 hook 盲截断
    for key in ("global_regions", "matched_regions", "zone_coverage", "candidates", "deferred_vision_hits"):
        val = payload.get(key)
        if isinstance(val, list) and val:
            payload[key] = []
            _sync_truncation()
    if not _within_budget():
        md_val = payload.get("map_digest")
        if isinstance(md_val, dict):
            payload["map_digest"] = {
                "map_rev": int(md_val.get("map_rev", payload.get("map_revision", 0)) or 0),
                "truncated": True,
            }
            _sync_truncation()
        elif isinstance(md_val, str) and len(md_val) > 120:
            payload["map_digest"] = md_val[:120] + "..."
            _sync_truncation()
    if isinstance(payload.get("query"), str) and len(str(payload["query"])) > 80:
        payload["query"] = str(payload["query"])[:80] + "..."
        _sync_truncation()
    while not _within_budget() and isinstance(objs, list) and objs:
        objs.pop()
        if isinstance(sums, list) and len(sums) > len(objs):
            sums.pop()
        _sync_truncation()
    if not _within_budget() and isinstance(payload.get("top_keyframes"), list):
        payload["top_keyframes"] = []
        _sync_truncation()
    # 阶段 6：可证大小后置保证——若极端载荷（含直接注入的超大协议字段）仍超预算，收缩为固定大小最小结构化回执
    if not _within_budget():
        payload["query"] = str(payload.get("query") or "")[:32]
        payload["map_digest"] = f"map_rev={int(payload.get('map_revision', 0) or 0) if abs(int(payload.get('map_revision', 0) or 0)) <= _MAX_PROTOCOL_INT64 else 'overflow'}|truncated"
        payload["id_contract_note"] = "Use persistent object_id."
        payload["objects_summary"] = []
        payload["top_objects"] = []
        payload["top_keyframes"] = []
        payload["deferred_vision_hits"] = []
        payload["matched_regions"] = []
        payload["global_regions"] = []
        payload["zone_coverage"] = []
        payload["candidates"] = []
        for proto_k in ("as_of_ns", "pose_revision", "map_revision"):
            if proto_k in payload:
                raw_v = payload[proto_k]
                if isinstance(raw_v, int) and abs(raw_v) > _MAX_PROTOCOL_INT64:
                    payload[proto_k] = f"int_overflow_digits={len(str(abs(raw_v)))}"
                elif isinstance(raw_v, str) and len(raw_v) > 32:
                    payload[proto_k] = raw_v[:32] + "..."
        _sync_truncation()
        # 最终绝对硬上界检查：若仍超过 max_budget，收紧告警文案长度确保数学上严格 <= max_budget
        if not _within_budget():
            payload["truncation_warning"] = _QUERY_TRUNCATION_WARNING
            for k in list(payload.keys()):
                v = payload[k]
                if isinstance(v, str) and len(v) > 96 and k != "truncation_warning":
                    payload[k] = v[:64] + "..."
        if not _within_budget():
            raise RuntimeError("query_world payload exceeded hard budget after minimal compaction")


def _compact_zone_coverage(raw_zones: Any, *, max_zones: int = 8) -> list[dict[str, Any]]:
    """生成超紧凑区域覆盖度列表，避免在 query_world 中重复序列化整份区域明细。"""
    if not isinstance(raw_zones, (list, tuple)):
        return []
    out: list[dict[str, Any]] = []
    for z in list(raw_zones)[:max_zones]:
        if not isinstance(z, Mapping):
            continue
        item: dict[str, Any] = {}
        if "region_id" in z:
            item["region_id"] = z["region_id"]
        if "zone_id" in z:
            item["zone_id"] = z["zone_id"]
        if "primary_label" in z:
            item["primary_label"] = z["primary_label"]
        elif "zone_type" in z:
            item["zone_type"] = z["zone_type"]
        if "coverage_status" in z:
            item["status"] = z["coverage_status"]
        elif "status" in z:
            item["status"] = z["status"]
        if "distance_m" in z:
            item["distance_m"] = z["distance_m"]
        out.append(item)
    return out


def _count_live_non_stale_objects(daemon: Any) -> int:
    """统计当前实时记忆中未过期物体的总数，用于精确标记 query_world 是否发生截断。"""
    memory = getattr(daemon, "memory", None)
    graph = getattr(memory, "graph", None) if memory is not None else None
    objects = getattr(graph, "objects", None) if graph is not None else None
    meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
    if not isinstance(objects, dict):
        return 0
    total = 0
    for oid in objects:
        meta = meta_map.get(oid) if isinstance(meta_map, dict) else None
        if meta is not None and bool(getattr(meta, "stale", False)):
            continue
        total += 1
    return total


def handle_query_world(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """查询 L0-L3 空间记忆，返回精炼 Top-K 结构化对象摘要与防静默截断提示。"""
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
    raw_top_k = call.arguments.get("top_k", 5)
    try:
        top_k_obj = (
            max(1, min(10, int(raw_top_k)))
            if raw_top_k is not None and not isinstance(raw_top_k, bool)
            else 5
        )
    except (TypeError, ValueError):
        top_k_obj = 5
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
                top_k_objects=top_k_obj,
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
            top_k_objects=top_k_obj,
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
    safe_objs = []
    for o in c2f["top_objects"]:
        row = {k: v for k, v in o.items() if k in _VLM_OBJECT_WHITELIST}
        if not is_explicit_prefix and isinstance(row.get("description"), str) and len(row["description"]) > 80:
            row["description"] = row["description"][:80] + "..."
        safe_objs.append(row)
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

    if is_explicit_prefix:
        enriched_cands: list[dict[str, Any]] = []
        compact_matched_regions: list[dict[str, Any]] = []
        compact_global_regions: list[dict[str, Any]] = []
        zone_cov = c2f["zone_coverage"]
        regions_truncated = False
        rank_by_oid: dict[str, str] = {}
        total_objects = max(len(safe_objs), int(c2f.get("total_objects", len(safe_objs))))
    else:
        # 先不登记绑定，待整包受预算裁剪定稿后再仅对最终交付给模型的候选登记槽位绑定
        enriched_cands = enrich_candidates_for_tool(
            daemon,
            daemon.current_candidates(target_label),
            robot_xyz=robot_mem,
            record_bindings=False,
        )
        rank_by_oid = {
            str(c.get("object_id")): str(c.get("candidate_rank") or c.get("id"))
            for c in enriched_cands
            if isinstance(c, dict) and c.get("object_id")
        }
        raw_matched = daemon.region_memory.search_regions(q, top_k=2)
        raw_global = daemon.region_memory.region_summaries(robot_mem)
        compact_matched_regions = [_compact_region_entry(r, include_summary=True) for r in raw_matched[:2]]
        compact_global_regions = [_compact_region_entry(r, max_objects=3, include_summary=False) for r in raw_global[:4]]
        regions_truncated = len(raw_global) > len(compact_global_regions)
        zone_cov = (
            _compact_zone_coverage(raw_global, max_zones=6)
            if raw_global
            else _compact_zone_coverage(c2f["zone_coverage"], max_zones=6)
        )
        live_total = _count_live_non_stale_objects(daemon)
        total_objects = max(len(safe_objs), int(c2f.get("total_objects", live_total)))

    # 精炼结构化 Top-K 摘要：包含稳定主键 object_id、展示槽位 candidate_rank、拆分距离与验证态
    objects_summary: list[dict[str, Any]] = []
    for o in safe_objs:
        oid = str(o.get("object_id") or "").strip()
        if is_explicit_prefix:
            dists = {
                "anchor_distance_m": o.get("distance_m"),
                "candidate_surface_distance_m": None,
            }
            ver_state = "historical_prefix"
        else:
            dists = compute_object_distances(
                daemon,
                oid,
                robot_mem,
                fallback_dist_m=o.get("distance_m"),
            )
            ver_state = get_object_verification_state(daemon, oid)
        objects_summary.append(
            {
                "object_id": oid,
                "candidate_rank": rank_by_oid.get(oid),
                "label": o.get("label"),
                "score": o.get("coarse_score"),
                "dist": o.get("distance_m"),
                "anchor_distance_m": dists["anchor_distance_m"],
                "candidate_surface_distance_m": dists["candidate_surface_distance_m"],
                "verification_state": ver_state,
            }
        )

    echo_q = (q[:256] + "...") if len(q) > 256 else q
    query_truncated = len(q) > 256
    returned_objects = len(safe_objs)
    truncated = bool(total_objects > returned_objects or regions_truncated or query_truncated)
    truncation_warning = (
        f"{_QUERY_TRUNCATION_WARNING} (returned_objects={returned_objects}/{total_objects})"
        if truncated
        else ""
    )

    payload: dict[str, object] = {
        "query": echo_q,
        "map_revision": c2f["map_revision"],
        "map_digest": (
            _build_prefix_map_digest(c2f)
            if is_explicit_prefix
            else build_compact_map_digest(daemon, target_label)
        ),
        "id_contract_note": ID_CONTRACT_NOTE,
        "top1_prob": c2f["top1_prob"],
        "confidence_margin": c2f["confidence_margin"],
        "needs_l3_verification": c2f["needs_l3_verification"],
        "total_objects": total_objects,
        "returned_objects": returned_objects,
        "truncated": truncated,
        "truncation_warning": truncation_warning,
        "objects_summary": objects_summary,
        "top_objects": safe_objs,
        "top_keyframes": safe_kfs,
        "deferred_vision_hits": def_hits,
        "matched_regions": compact_matched_regions,
        "global_regions": compact_global_regions,
        "zone_coverage": zone_cov,
        "candidates": enriched_cands,
    }
    if is_explicit_prefix:
        payload["as_of_ns"] = c2f.get("as_of_ns", as_of_ns)
        payload["pose_revision"] = c2f.get("pose_revision", pose_revision)
    # 对实时与历史前缀统一执行受预算序列化保底裁剪，绝不触发全局 6KB 盲截断
    _trim_query_world_payload_to_budget(
        payload,
        total_objects=total_objects,
        max_budget=5600,
    )
    # 仅在最终交付给模型的 candidates / objects_summary 存在可见项且非历史前缀时登记槽位绑定
    if not is_explicit_prefix:
        visible_rows = extract_visible_rank_bindings_from_tool_result(payload)
        if visible_rows:
            record_emitted_rank_bindings(daemon, visible_rows)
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
    """更新记忆物体认知信念（显式 status、优先持久 object_id、不覆写传感器验证态），或标注当前功能区。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    raw_oid = str(call.arguments.get("object_id", "")).strip()
    raw_tid = str(call.arguments.get("target_id", "")).strip()
    raw_status = call.arguments.get("status")
    new_lbl = str(call.arguments.get("new_label", "")).strip()
    note = str(call.arguments.get("note", "")).strip()
    zone_type = str(call.arguments.get("zone_type", "")).strip()
    if zone_type and ctx.record_zone_annotation_fn is not None:
        ctx.record_zone_annotation_fn(zone_type, note)
    if not raw_oid and not raw_tid and zone_type:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": True,
                "updated_zone_type": zone_type,
                "verification_source": "agent_belief",
                "map_revision": daemon.memory.map_revision,
            },
        )

    # 强制显式传入 status，取消静默默认 "refuted"，并统一外部词表 tentative/candidate/refuted
    if not isinstance(raw_status, str) or not raw_status.strip():
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "missing_or_invalid_status",
                "allowed_statuses": ["tentative", "candidate", "refuted"],
                "hint": "Explicitly pass status in ['tentative', 'candidate', 'refuted'].",
            },
            is_error=True,
        )
    req_status = raw_status.strip().lower()
    # 严格与 builder.py schema 词表 ["tentative", "candidate", "refuted"] 100% 对齐，彻底拒绝外部传入 confirmed
    if req_status not in ("tentative", "candidate", "refuted"):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "error": "invalid_belief_status",
                "received_status": req_status,
                "allowed_statuses": ["tentative", "candidate", "refuted"],
                "hint": (
                    "Only 'tentative', 'candidate', or 'refuted' are allowed in update_belief; "
                    "'confirmed' is disabled to prevent agent self-confirmation."
                ),
            },
            is_error=True,
        )
    store_status = "tentative" if req_status == "candidate" else req_status

    cands = daemon.current_candidates(target_label)
    ref_info = resolve_target_reference(
        daemon,
        object_id=(raw_oid or None),
        target_id=(raw_tid or None),
        target_label=target_label,
        candidates=cands,
        approach_norm=ctx.approach_norm,
    )
    resolved_oid = ref_info["resolved_object_id"] or raw_oid or raw_tid

    # 若动态槽位 M* 发生重排或坐标漂移超阈值，先中止写入并返回最新绑定，杜绝误改新对象 B
    if ref_info["id_reassigned_warning"]:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "updated": False,
                "status": "rejected_id_reassigned_or_drifted",
                "reason": "slot_reassigned_or_drifted",
                "requested_status": req_status,
                "resolved_object_id": resolved_oid,
                "resolved_goal_xyz": ref_info["resolved_goal_xyz"],
                "candidate_rank": ref_info["candidate_rank"],
                "id_reassigned_warning": True,
                "reassigned_from_object_id": ref_info.get("reassigned_from_object_id"),
                "coordinate_drift_m": ref_info["coordinate_drift_m"],
                "id_warning": ref_info.get("warning"),
                "verification_source": "agent_belief",
                "hint": (
                    "Belief update aborted because the referenced slot/object changed or drifted. "
                    "Inspect the refreshed candidates and retry with the explicit persistent object_id."
                ),
                "candidates": enrich_candidates_for_tool(daemon, cands),
            },
            is_error=False,
        )

    ver_state_before = get_object_verification_state(daemon, resolved_oid)

    # 禁止对从未经过传感器观测验证（unverified）的候选随意 refute，避免静默污染记忆
    known_in_graph = resolved_oid in getattr(getattr(daemon.memory, "graph", None), "objects", {})
    if store_status == "refuted" and (resolved_oid.startswith("kf:") or (known_in_graph and ver_state_before == "unverified")):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "updated": False,
                "status": "refute_blocked_unverified",
                "reason": "cannot_refute_unverified_candidate",
                "requested_status": req_status,
                "resolved_object_id": resolved_oid,
                "resolved_goal_xyz": ref_info["resolved_goal_xyz"],
                "candidate_rank": ref_info["candidate_rank"],
                "id_reassigned_warning": False,
                "coordinate_drift_m": ref_info["coordinate_drift_m"],
                "verification_state": "unverified",
                "verification_source": "agent_belief",
                "hint": (
                    "Cannot refute an unverified candidate (verification_state='unverified'). "
                    "Move closer and observe/inspect it with sensors before refuting."
                ),
                "candidates": enrich_candidates_for_tool(daemon, cands),
            },
            is_error=False,
        )

    # 直接在 store 原子写入口更新信念字段（不回写快照字典，杜绝覆盖并发新帧传感器验证态）
    try:
        res = daemon.memory.update_object_belief(
            resolved_oid, status=store_status, new_label=(new_lbl or None), note=note
        )
    except ValueError as exc:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "error": str(exc)},
            is_error=True,
        )

    if hasattr(daemon, "sync_object_belief_to_causal_ledger"):
        daemon.sync_object_belief_to_causal_ledger(
            resolved_oid, status=store_status, new_label=(new_lbl or None), note=note
        )
    if store_status == "refuted":
        daemon.total_refutations += 1

    ver_state_after = get_object_verification_state(daemon, resolved_oid)
    res.update(
        {
            "ok": True,
            "updated": True,
            "requested_status": req_status,
            "agent_belief_status": req_status,
            "verification_source": "agent_belief",
            "sensor_verification_preserved": True,
            "current_frame_sensor_verified": ver_state_after == "current_frame_verified",
            "verification_state": ver_state_after,
            "resolved_object_id": resolved_oid,
            "resolved_goal_xyz": ref_info["resolved_goal_xyz"],
            "candidate_rank": ref_info["candidate_rank"],
            "id_reassigned_warning": False,
            "coordinate_drift_m": ref_info["coordinate_drift_m"],
            "candidates": enrich_candidates_for_tool(daemon, daemon.current_candidates(target_label)),
        }
    )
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
    surf_d = round(math.hypot(lx_live, ly_live), 2)
    anchor_d = round(
        math.sqrt(
            float(local_for_kf[0]) ** 2
            + float(local_for_kf[1]) ** 2
            + float(local_for_kf[2]) ** 2
        ),
        2,
    )
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload={
            "grounded": True,
            "object_id": node.object_id,
            "label": node.label,
            "surface_dist_m": surf_d,
            "candidate_surface_distance_m": surf_d,
            "anchor_distance_m": anchor_d,
            "planar_depth_m": d_meas,
            "height_valid": False,
            "keyframe_id": daemon.current_kf_id,
        },
    )


def handle_finish_task(ctx: _ToolContext, call: ToolCall) -> ToolResult:
    """兜底完成处理函数：统一校验 object_id/target_object_id/target_id，未知、冲突或漂移一律拒绝。"""
    daemon = ctx.daemon
    target_label = ctx.active_target_getter()
    raw_oid = call.arguments.get("object_id")
    raw_toid = call.arguments.get("target_object_id")
    raw_tid = call.arguments.get("target_id")
    oid_s = raw_oid.strip() if isinstance(raw_oid, str) and raw_oid.strip() else None
    toid_s = raw_toid.strip() if isinstance(raw_toid, str) and raw_toid.strip() else None
    tid_s = raw_tid.strip() if isinstance(raw_tid, str) and raw_tid.strip() else None
    has_ref = bool(oid_s or toid_s or tid_s)

    payload: dict[str, Any] = {
        "allowed": True,
        "reason": "default_finish",
        **call.arguments,
        "resolved_object_id": None,
        "resolved_goal_xyz": None,
        "candidate_rank": None,
        "id_reassigned_warning": False,
        "coordinate_drift_m": None,
    }
    if has_ref and daemon is not None:
        cands = (
            daemon.current_candidates(target_label)
            if hasattr(daemon, "current_candidates")
            else []
        )
        # 逐一解析三个兼容参数，检测显式引用冲突
        resolved_refs: list[tuple[str, dict[str, Any]]] = []
        for field_name, kw in (
            ("object_id", {"object_id": oid_s}),
            ("target_object_id", {"object_id": toid_s}),
            ("target_id", {"target_id": tid_s}),
        ):
            val = next(iter(kw.values()))
            if val is None:
                continue
            info = resolve_target_reference(
                daemon,
                target_label=target_label,
                candidates=cands,
                approach_norm=ctx.approach_norm,
                **kw,
            )
            resolved_refs.append((field_name, info))

        distinct_oids = {
            str(info["resolved_object_id"])
            for _, info in resolved_refs
            if info.get("found") and info.get("resolved_object_id")
        }
        # 显式引用必须解析出真实持久 object_id，拒绝把无 object_id 的 F1/S1 前沿楼梯或 kf:* 放行
        any_unresolved = any(
            (not info.get("found"))
            or (not info.get("resolved_object_id"))
            or str(info.get("resolved_object_id") or "").startswith("kf:")
            for _, info in resolved_refs
        )
        primary_info = resolved_refs[0][1]
        payload["resolved_object_id"] = primary_info["resolved_object_id"]
        payload["resolved_goal_xyz"] = primary_info["resolved_goal_xyz"]
        payload["candidate_rank"] = primary_info["candidate_rank"]
        payload["id_reassigned_warning"] = any(
            bool(info.get("id_reassigned_warning")) for _, info in resolved_refs
        )
        drift_vals = [
            float(info["coordinate_drift_m"])
            for _, info in resolved_refs
            if isinstance(info.get("coordinate_drift_m"), (int, float))
        ]
        payload["coordinate_drift_m"] = max(drift_vals) if drift_vals else None
        for _, info in resolved_refs:
            if info.get("reassigned_from_object_id"):
                payload["reassigned_from_object_id"] = info["reassigned_from_object_id"]
            if info.get("warning"):
                payload["id_warning"] = info["warning"]

        if len(distinct_oids) > 1:
            payload["allowed"] = False
            payload["reason"] = "conflicting_target_identifiers"
            payload["candidates"] = enrich_candidates_for_tool(daemon, cands)
        elif any_unresolved:
            payload["allowed"] = False
            payload["reason"] = "unresolved_target_identifier"
            payload["candidates"] = enrich_candidates_for_tool(daemon, cands)
        elif payload["id_reassigned_warning"]:
            payload["allowed"] = False
            payload["reason"] = "target_id_reassigned_or_drifted"
            payload["candidates"] = enrich_candidates_for_tool(daemon, cands)
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
    )
