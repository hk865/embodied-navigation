"""常识信息获取工具（路标/导览牌 OCR、结构化记忆查询、预算受控人工询问）与预案目录格式化。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
import json
import math
from pathlib import Path
from typing import Any

from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    MemoryAnchorRecord,
    OcrDetection,
    TacticalPlaybook,
)
from embodied_navigation.agent.contracts.tools import ToolHandler
from embodied_navigation.agent.runtime import ImageAttachment, ToolCall, ToolResult, ToolSpec
from embodied_navigation.agent.runtime.hooks import strip_host_paths_recursive
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext

_MAX_COMMONSENSE_PAYLOAD_BYTES = 5600
_VALID_SIGNAGE_KINDS = ("signage", "directory")


def _json_byte_len(payload: Mapping[str, Any]) -> int:
    """按 runtime hook 相同序列化规则计算 JSON 的 UTF-8 字节长度。"""
    cleaned = strip_host_paths_recursive(dict(payload))
    encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    return len(encoded.encode("utf-8"))


def _trim_str(text: str, max_chars: int) -> str:
    """将过长字符串截断至指定字符上限并附加省略号。"""
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max(0, max_chars)]
    return text[: max_chars - 3] + "..."


def _trim_payload_to_budget(
    payload: dict[str, Any],
    *,
    max_bytes: int = _MAX_COMMONSENSE_PAYLOAD_BYTES,
) -> dict[str, Any]:
    """渐进裁剪工具返回载荷，确保最终 JSON 严格不超过字节预算。"""
    if _json_byte_len(payload) <= max_bytes:
        return payload

    payload["truncated"] = True

    # 阶段 1：优先压缩长文本字段与单条锚点 OCR 文本，尽量保留拓扑与命中条目
    for key in ("ocr_text", "answer"):
        val = payload.get(key)
        if isinstance(val, str) and len(val) > 512:
            payload[key] = _trim_str(val, 512)
    lines = payload.get("lines")
    if isinstance(lines, list) and len(lines) > 16:
        payload["lines"] = [_trim_str(str(x), 120) for x in lines[:16]]
    matches = payload.get("matches")
    if isinstance(matches, list):
        for row in matches:
            if isinstance(row, dict) and isinstance(row.get("ocr_text"), str) and len(row["ocr_text"]) > 120:
                row["ocr_text"] = _trim_str(row["ocr_text"], 120)
    if _json_byte_len(payload) <= max_bytes:
        return payload

    # 阶段 2：缩减连通性边列表与房间/楼层上下文列表
    conn = payload.get("connectivity")
    if isinstance(conn, dict):
        for ckey in ("doors", "stairs"):
            cval = conn.get(ckey)
            if isinstance(cval, list) and len(cval) > 8:
                conn[ckey] = cval[:8]
    for list_key, cap in (("rooms", 8), ("floors", 4)):
        lval = payload.get(list_key)
        if isinstance(lval, list) and len(lval) > cap:
            payload[list_key] = lval[:cap]
    if _json_byte_len(payload) <= max_bytes:
        return payload

    # 阶段 3：逐条弹出末尾命中项并同步更新 returned_matches
    if isinstance(matches, list):
        while matches and _json_byte_len(payload) > max_bytes:
            matches.pop()
            payload["returned_matches"] = len(matches)
    if _json_byte_len(payload) <= max_bytes:
        return payload

    # 阶段 4：极限保底裁剪，清空辅助列表并收紧自由文本字段
    for key in ("rooms", "floors", "lines"):
        if isinstance(payload.get(key), list):
            payload[key] = []
    if isinstance(conn, dict):
        payload["connectivity"] = {"doors": [], "stairs": []}
    filters = payload.get("filters")
    if isinstance(filters, dict) and isinstance(filters.get("text_query"), str):
        filters["text_query"] = _trim_str(filters["text_query"], 64)
    for key in ("ocr_text", "answer", "reason", "error"):
        val = payload.get(key)
        if isinstance(val, str) and len(val) > 160:
            payload[key] = _trim_str(val, 160)
    while _json_byte_len(payload) > max_bytes:
        shrunk = False
        for key in ("answer", "ocr_text", "reason", "error"):
            val = payload.get(key)
            if isinstance(val, str) and len(val) > 32:
                payload[key] = _trim_str(val, max(16, len(val) // 2))
                shrunk = True
        if not shrunk:
            break
    return payload


def _parse_box_xyxy(raw: Any) -> tuple[int, int, int, int] | None:
    """校验可选二维像素包围框参数。"""
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError("box_xyxy 必须是长度为 4 的整数列表")
    coords: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("box_xyxy 元素必须为整数")
        if isinstance(item, float) and (not math.isfinite(item) or not item.is_integer()):
            raise ValueError("box_xyxy 元素必须为整数")
        coords.append(int(item))
    return (coords[0], coords[1], coords[2], coords[3])


def _resolve_room_and_floor(
    world: Any,
    robot_xyz: Sequence[float],
) -> tuple[str, str]:
    """根据当前区域编号或最近房间质心解析 room_id 与 floor_id。"""
    memory = getattr(world, "memory", None)
    graph = getattr(memory, "graph", None) if memory is not None else None
    rooms = getattr(graph, "rooms", None) if graph is not None else None
    floors = getattr(graph, "floors", None) if graph is not None else None
    zone_id = str(getattr(world, "current_zone_id", None) or "").strip()

    matched_room_id = zone_id
    matched_floor_id = ""
    if isinstance(rooms, Mapping) and rooms:
        if zone_id and zone_id in rooms:
            rnode = rooms[zone_id]
            matched_floor_id = str(getattr(rnode, "floor_id", "") or "")
        else:
            rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
            best_dist = float("inf")
            for rid, rnode in rooms.items():
                cxyz = getattr(rnode, "centroid_xyz", None)
                if not cxyz or len(cxyz) < 3:
                    continue
                dist = math.sqrt(
                    (float(cxyz[0]) - rx) ** 2
                    + (float(cxyz[1]) - ry) ** 2
                    + (float(cxyz[2]) - rz) ** 2
                )
                if dist < best_dist:
                    best_dist = dist
                    matched_room_id = str(rid)
                    matched_floor_id = str(getattr(rnode, "floor_id", "") or "")

    if not matched_floor_id and isinstance(floors, Mapping) and floors:
        rz = float(robot_xyz[2])
        best_dz = float("inf")
        for fid, fnode in floors.items():
            dz = abs(float(getattr(fnode, "z_mean_m", 0.0)) - rz)
            if dz < best_dz:
                best_dz = dz
                matched_floor_id = str(fid)

    return matched_room_id, matched_floor_id


def _normalize_ocr_result(raw: Any, fallback_box: tuple[int, int, int, int] | None) -> OcrDetection:
    """将 OCR 后端输出统一归一化为 OcrDetection。"""
    if isinstance(raw, OcrDetection):
        if raw.box_xyxy is None and fallback_box is not None:
            return OcrDetection(
                text=raw.text,
                confidence=raw.confidence,
                box_xyxy=fallback_box,
                lines=raw.lines,
            )
        return raw
    if isinstance(raw, Mapping):
        text = str(raw.get("text", ""))
        conf = float(raw.get("confidence", 1.0))
        raw_box = raw.get("box_xyxy", fallback_box)
        box = _parse_box_xyxy(raw_box) if raw_box is not None else fallback_box
        raw_lines = raw.get("lines")
        lines = tuple(str(x) for x in raw_lines) if isinstance(raw_lines, (list, tuple)) else ()
        return OcrDetection(text=text, confidence=conf, box_xyxy=box, lines=lines)
    return OcrDetection(text=str(raw or ""), confidence=1.0, box_xyxy=fallback_box)


def handle_inspect_signage(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """读取当前视角下的路标或大厅导览牌文字，并可选写入轻量语义锚点记录。"""
    world = ctx.world
    raw_kind = call.arguments.get("anchor_kind", "signage")
    anchor_kind = str(raw_kind or "signage").strip().lower()
    if anchor_kind not in _VALID_SIGNAGE_KINDS:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={
                "ok": False,
                "reason": "invalid_anchor_kind",
                "anchor_kind": anchor_kind,
            },
            is_error=True,
        )

    try:
        box_tuple = _parse_box_xyxy(call.arguments.get("box_xyxy"))
    except ValueError as exc:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "reason": "invalid_box_xyxy", "error": str(exc)},
            is_error=True,
        )

    raw_label = str(call.arguments.get("label") or "").strip()
    resolved_label = raw_label or anchor_kind
    robot_xyz, _yaw, _ = world.agent_pose()
    room_id, floor_id = _resolve_room_and_floor(world, robot_xyz)

    if ctx.ocr_backend is None:
        payload = {
            "ok": False,
            "reason": "ocr_unavailable",
            "anchor_kind": anchor_kind,
            "ocr_text": "",
            "lines": [],
            "confidence": 0.0,
            "room_id": room_id,
            "floor_id": floor_id,
            "anchor_id": None,
            "persisted": False,
        }
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    img_path = getattr(world, "current_raw_rgb_path", None) or getattr(world, "current_vis_rgb_path", None)
    if img_path is None:
        payload = {
            "ok": False,
            "reason": "no_rgb_image",
            "anchor_kind": anchor_kind,
            "ocr_text": "",
            "lines": [],
            "confidence": 0.0,
            "room_id": room_id,
            "floor_id": floor_id,
            "anchor_id": None,
            "persisted": False,
        }
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    try:
        raw_det = ctx.ocr_backend.read_text(img_path, box_xyxy=box_tuple)
        det = _normalize_ocr_result(raw_det, box_tuple)
    except Exception as exc:
        payload = _trim_payload_to_budget(
            {
                "ok": False,
                "reason": "ocr_failed",
                "error": str(exc),
                "anchor_kind": anchor_kind,
                "ocr_text": "",
                "lines": [],
                "confidence": 0.0,
                "room_id": room_id,
                "floor_id": floor_id,
                "anchor_id": None,
                "persisted": False,
            }
        )
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    ocr_text = det.text.strip()
    kf_id = str(getattr(world, "current_kf_id", None) or "kf_0000")
    anchor_id = f"anc_{anchor_kind}_{kf_id}_{ctx.next_seq()}"
    persisted = False
    persist_error = ""

    if ctx.record_anchor_fn is not None and ocr_text:
        record = MemoryAnchorRecord(
            anchor_id=anchor_id,
            anchor_kind=anchor_kind,
            room_id=room_id,
            floor_id=floor_id,
            label=resolved_label,
            world_center_xyz=(float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])),
            world_extent_xyz=(0.4, 0.4, 0.4),
            best_keyframe_id=kf_id,
            best_crop_box_xyxy=det.box_xyxy,
            best_crop_path=Path(img_path).name if isinstance(img_path, (str, Path)) else None,
            best_crop_score=float(det.confidence),
            embedding=None,
            ocr_text=ocr_text,
            source_observation_id=f"ocr_{kf_id}_{anchor_id}",
            quarantined_dynamic=False,
        )
        try:
            ctx.record_anchor_fn(record)
            persisted = True
        except Exception as exc:
            persist_error = str(exc)

    payload: dict[str, Any] = {
        "ok": True,
        "anchor_kind": anchor_kind,
        "ocr_text": ocr_text,
        "lines": list(det.lines),
        "confidence": round(float(det.confidence), 4),
        "room_id": room_id,
        "floor_id": floor_id,
        "anchor_id": anchor_id,
        "persisted": persisted,
    }
    if persist_error:
        payload["persist_error"] = persist_error
    _trim_payload_to_budget(payload)

    images: tuple[ImageAttachment, ...] = ()
    resolved_img = ctx.resolve_contained_path(img_path)
    if resolved_img is not None:
        images = (ImageAttachment(resolved_img, f"{anchor_kind} view"),)

    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=payload,
        images=images,
        is_error=False,
    )


def _normalize_anchor_item(item: Any) -> dict[str, Any]:
    """将自定义锚点查询结果裁剪为不含高维向量与宿主机路径的紧凑字典。"""
    if isinstance(item, MemoryAnchorRecord):
        raw = item.to_dict()
    elif hasattr(item, "to_dict") and callable(item.to_dict):
        raw = dict(item.to_dict())
    elif isinstance(item, Mapping):
        raw = dict(item)
    else:
        return {"value": str(item)}
    raw.pop("embedding", None)
    raw.pop("best_crop_path", None)
    return raw


def _matches_text_query(text_query: str, *fields: Any) -> bool:
    """支持空格分词与子串匹配，容忍中英文混合查询。"""
    q = text_query.strip().lower()
    if not q:
        return True
    haystack = " ".join(str(f).lower() for f in fields if f is not None and str(f).strip())
    if not haystack:
        return False
    if q in haystack:
        return True
    tokens = [tok for tok in q.replace("_", " ").split() if tok]
    return bool(tokens) and all(tok in haystack for tok in tokens)


def handle_query_memory_schema(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """按锚点类别、房间、楼层与关键词查询结构化时空记忆与楼层拓扑。"""
    world = ctx.world
    raw_kind = call.arguments.get("anchor_kind")
    anchor_kind = str(raw_kind).strip().lower() if raw_kind is not None and str(raw_kind).strip() else None
    raw_room = call.arguments.get("room_id")
    room_id = str(raw_room).strip() if raw_room is not None and str(raw_room).strip() else None
    raw_floor = call.arguments.get("floor_id")
    floor_id = str(raw_floor).strip() if raw_floor is not None and str(raw_floor).strip() else None
    raw_query = call.arguments.get("text_query")
    text_query = str(raw_query).strip() if raw_query is not None and str(raw_query).strip() else None

    raw_top_k = call.arguments.get("top_k", 8)
    if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "reason": "invalid_top_k"},
            is_error=True,
        )
    top_k = max(1, min(32, int(raw_top_k)))

    memory = getattr(world, "memory", None)
    topo: dict[str, Any] = {"rev": 0, "floors": [], "rooms": [], "doors": [], "stairs": []}
    if memory is not None and hasattr(memory, "l0_global_topology"):
        raw_topo = memory.l0_global_topology()
        if isinstance(raw_topo, Mapping):
            topo = dict(raw_topo)

    room_floor_map: dict[str, str] = {}
    room_alias_map: dict[str, str] = {}
    for r in topo.get("rooms", []) or ():
        if isinstance(r, Mapping) and r.get("id"):
            rid = str(r["id"])
            room_floor_map[rid] = str(r.get("f", ""))
            if r.get("a"):
                room_alias_map[rid] = str(r["a"])

    filtered_floors = [
        dict(f)
        for f in (topo.get("floors", []) or ())
        if isinstance(f, Mapping) and (floor_id is None or str(f.get("id", "")).lower() == floor_id.lower())
    ]

    if ctx.anchor_query_fn is not None:
        raw_items = ctx.anchor_query_fn(
            anchor_kind=anchor_kind,
            room_id=room_id,
            floor_id=floor_id,
            text_query=text_query,
            top_k=top_k,
        )
        all_matches = [_normalize_anchor_item(item) for item in (raw_items or ())]
        source = "anchor_query_fn"
    else:
        source = "scene_graph_fallback"
        all_matches = []
        graph = getattr(memory, "graph", None) if memory is not None else None
        objects = getattr(graph, "objects", None) if graph is not None else None
        read_meta = getattr(memory, "object_metadata", None) if memory is not None else None
        floors_map = getattr(graph, "floors", None) if graph is not None else None

        if isinstance(objects, Mapping):
            scored: list[tuple[float, dict[str, Any]]] = []
            for obj in objects.values():
                oid = str(getattr(obj, "object_id", ""))
                meta = read_meta(oid) if callable(read_meta) else None
                if meta is not None and (
                    bool(getattr(meta, "stale", False))
                    or bool(getattr(meta, "quarantined_dynamic", False))
                ):
                    continue

                obj_kind = str(
                    getattr(obj, "anchor_kind", None)
                    or getattr(meta, "anchor_kind", None)
                    or "object"
                )
                obj_ocr = str(
                    getattr(obj, "ocr_text", None)
                    or getattr(meta, "ocr_text", None)
                    or ""
                )
                obj_room = str(getattr(obj, "room_id", None) or "")
                obj_floor = room_floor_map.get(obj_room, "")
                if not obj_floor and isinstance(floors_map, Mapping):
                    akf = getattr(obj, "anchor_keyframe_id", None)
                    for fid, fnode in floors_map.items():
                        if akf in (getattr(fnode, "keyframe_ids", ()) or ()):
                            obj_floor = str(fid)
                            break

                if anchor_kind is not None and obj_kind.lower() != anchor_kind.lower():
                    continue
                if room_id is not None and obj_room.lower() != room_id.lower():
                    continue
                if floor_id is not None and obj_floor.lower() != floor_id.lower():
                    continue
                if text_query is not None and not _matches_text_query(
                    text_query,
                    getattr(obj, "label", ""),
                    obj_ocr,
                    oid,
                    obj_room,
                    room_alias_map.get(obj_room, ""),
                    obj_floor,
                ):
                    continue

                conf = float(getattr(obj, "confidence", 0.0) or 0.0)
                wxyz = getattr(obj, "world_center_xyz", (0.0, 0.0, 0.0))
                scored.append(
                    (
                        conf,
                        {
                            "anchor_id": oid,
                            "object_id": oid,
                            "anchor_kind": obj_kind,
                            "label": str(getattr(obj, "label", "")),
                            "room_id": obj_room,
                            "floor_id": obj_floor,
                            "world_center_xyz": [round(float(v), 3) for v in wxyz],
                            "confidence": round(conf, 3),
                            "ocr_text": obj_ocr,
                            "keyframe_id": str(getattr(obj, "anchor_keyframe_id", "")),
                        },
                    )
                )
            scored.sort(key=lambda item: (-item[0], item[1]["anchor_id"]))
            all_matches = [row for _, row in scored]

    total_matches = len(all_matches)
    matches = all_matches[:top_k]
    truncated = total_matches > len(matches)
    matched_room_ids = {
        str(m.get("room_id"))
        for m in matches
        if isinstance(m, Mapping) and m.get("room_id")
    }
    filtered_rooms = [
        dict(r)
        for r in (topo.get("rooms", []) or ())
        if isinstance(r, Mapping)
        and (floor_id is None or str(r.get("f", "")).lower() == floor_id.lower())
        and (room_id is None or str(r.get("id", "")).lower() == room_id.lower())
        and (
            text_query is None
            or _matches_text_query(text_query, r.get("id"), r.get("a"), r.get("f"))
            or str(r.get("id", "")) in matched_room_ids
        )
    ]

    payload: dict[str, Any] = {
        "ok": True,
        "source": source,
        "filters": {
            "anchor_kind": anchor_kind,
            "room_id": room_id,
            "floor_id": floor_id,
            "text_query": text_query,
            "top_k": top_k,
        },
        "map_revision": int(topo.get("rev", 0) or 0),
        "total_matches": total_matches,
        "returned_matches": len(matches),
        "truncated": truncated,
        "matches": matches,
        "floors": filtered_floors,
        "rooms": filtered_rooms,
        "connectivity": {
            "doors": list(topo.get("doors", []) or ()),
            "stairs": list(topo.get("stairs", []) or ()),
        },
    }
    _trim_payload_to_budget(payload)
    return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)


def handle_ask_human(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """在严格查询预算内调用外部或人工常识询问端口，并提供安全离线回退。"""
    question = str(call.arguments.get("question") or "").strip()
    if not question:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "reason": "empty_question", "answer": ""},
            is_error=True,
        )

    context_hint = str(call.arguments.get("context_hint") or "").strip()[:500]
    raw_timeout = call.arguments.get("timeout_s", 5.0)
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "reason": "invalid_timeout_s", "answer": ""},
            is_error=True,
        )
    timeout_f = float(raw_timeout)
    if not math.isfinite(timeout_f) or timeout_f <= 0.0:
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            payload={"ok": False, "reason": "invalid_timeout_s", "answer": ""},
            is_error=True,
        )
    timeout_s = max(0.1, min(60.0, timeout_f))

    max_q = max(0, int(ctx.max_external_queries))
    used = max(0, int(ctx.external_queries_used))
    remaining = max(0, max_q - used)

    if used >= max_q:
        payload = {
            "ok": False,
            "answer": "",
            "queries_used": used,
            "queries_remaining": 0,
            "reason": "external_query_budget_exhausted",
        }
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    if ctx.external_query_port is None:
        payload = {
            "ok": False,
            "answer": "",
            "queries_used": used,
            "queries_remaining": remaining,
            "reason": "external_query_unavailable",
        }
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    # 在实际发起外部调用前扣减预算，防止异常或超时重试绕过预算上限
    ctx.external_queries_used = used + 1
    queries_used = ctx.external_queries_used
    queries_remaining = max(0, max_q - queries_used)

    try:
        resp = ctx.external_query_port.query(
            question,
            context_hint=context_hint,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        payload = _trim_payload_to_budget(
            {
                "ok": False,
                "answer": "",
                "queries_used": queries_used,
                "queries_remaining": queries_remaining,
                "reason": f"external_query_error: {type(exc).__name__}",
            }
        )
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    if not isinstance(resp, Mapping):
        payload = {
            "ok": False,
            "answer": "",
            "queries_used": queries_used,
            "queries_remaining": queries_remaining,
            "reason": "invalid_external_response",
        }
        return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)

    answer = str(resp.get("answer") or "")
    ok = bool(resp.get("ok", bool(answer.strip())))
    payload = {
        "ok": ok,
        "answer": answer,
        "queries_used": queries_used,
        "queries_remaining": queries_remaining,
    }
    if resp.get("reason") is not None:
        payload["reason"] = str(resp["reason"])
    elif not ok:
        payload["reason"] = "external_query_rejected"

    _trim_payload_to_budget(payload)
    return ToolResult(call_id=call.call_id, name=call.name, payload=payload, is_error=False)


def format_playbook_catalog_prompt(
    playbooks: Mapping[str, TacticalPlaybook] | Sequence[TacticalPlaybook] = DEFAULT_TACTICAL_PLAYBOOKS,
) -> str:
    """将预设战术预案目录格式化为 Layer 1 固定前缀文本。"""
    items = list(playbooks.values()) if isinstance(playbooks, Mapping) else list(playbooks)
    lines = ["## [TACTICAL PLAYBOOK CATALOG]"]
    for pb in items:
        flags: list[str] = []
        if pb.reverse:
            flags.append("reverse")
        if pb.requires_clear_side:
            flags.append("clear_side")
        if pb.wakes_slow_brain:
            flags.append("wakes_slow")
        flag_str = f" flags=[{','.join(flags)}]" if flags else ""
        lines.append(
            f"- {pb.playbook_id}: {pb.description} "
            f"(vx={pb.body_forward_mps:.2f}m/s, vy={pb.body_lateral_mps:.2f}m/s, "
            f"wz={pb.yaw_rate_rps:.2f}rad/s, dt={pb.duration_s:.2f}s{flag_str})"
        )
    return "\n".join(lines)


def build_commonsense_tools(ctx: MemoryToolContext) -> list[tuple[ToolSpec, ToolHandler]]:
    """构建常识信息获取与结构化记忆查询工具集（带安全离线回退）。"""
    tools: list[tuple[ToolSpec, ToolHandler]] = [
        (
            ToolSpec(
                name="inspect_signage",
                description=(
                    "Read text from visible signage or a lobby directory board in the current RGB view "
                    "using OCR and optionally persist a structured MemoryAnchorRecord."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "anchor_kind": {
                            "type": "string",
                            "enum": ["signage", "directory"],
                            "default": "signage",
                            "description": "Type of textual anchor: 'signage' or 'directory'.",
                        },
                        "box_xyxy": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "Optional [x1, y1, x2, y2] pixel crop box.",
                        },
                        "label": {
                            "type": "string",
                            "description": "Optional semantic label for the signage or directory.",
                        },
                    },
                },
            ),
            partial(handle_inspect_signage, ctx),
        ),
        (
            ToolSpec(
                name="query_memory_schema",
                description=(
                    "Query structured memory anchors and floor/room topology filtered by "
                    "anchor_kind, room_id, floor_id, or text_query."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "anchor_kind": {
                            "type": "string",
                            "description": "Optional filter: 'object', 'signage', or 'directory'.",
                        },
                        "room_id": {"type": "string"},
                        "floor_id": {"type": "string"},
                        "text_query": {"type": "string"},
                        "top_k": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 32,
                            "default": 8,
                        },
                    },
                },
            ),
            partial(handle_query_memory_schema, ctx),
        ),
        (
            ToolSpec(
                name="ask_human",
                description=(
                    "Ask a concise commonsense or floor-layout question via the external human/API "
                    "query port when local exploration and memory cannot disambiguate (budgeted)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "context_hint": {"type": "string", "default": ""},
                        "timeout_s": {
                            "type": "number",
                            "minimum": 0.1,
                            "maximum": 60.0,
                            "default": 5.0,
                        },
                    },
                    "required": ["question"],
                },
            ),
            partial(handle_ask_human, ctx),
        ),
    ]
    for _spec, handler in tools:
        setattr(handler, "_rank_snapshot_daemon", ctx.daemon)
    return tools


__all__ = [
    "build_commonsense_tools",
    "format_playbook_catalog_prompt",
    "handle_ask_human",
    "handle_inspect_signage",
    "handle_query_memory_schema",
]
