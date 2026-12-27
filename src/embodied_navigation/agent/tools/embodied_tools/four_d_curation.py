"""面向 S2/S3 的 4D 时空事件、物体可动性与地图鬼影受控策展工具。

所有地图软清退提案均经 `recent_lidar_support_fn` 几何安全门控校验并写入可逆台账，
绝不直接篡改前端 ESIKF 位姿或删除近距实测强静态障碍。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
import math
import threading
import time
from typing import Any

from embodied_navigation.agent.contracts.tools import ToolHandler
from embodied_navigation.agent.runtime.types import ToolCall, ToolResult, ToolSpec
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext

VALID_MOVABILITY: tuple[str, ...] = (
    "static_structure",
    "movable_furniture",
    "articulated_part",
    "dynamic_agent",
    "unknown",
)

VALID_OPTICAL_TRUST: tuple[str, ...] = (
    "solid",
    "transmissive_glass",
    "specular_mirror",
    "unknown",
)

VALID_GHOST_KINDS: tuple[str, ...] = (
    "sky_nan",
    "disputed",
    "dynamic_residue",
    "mirror_virtual",
    "other",
)

VALID_SEVERITIES: tuple[str, ...] = ("info", "warning", "critical")


def _parse_xyz(raw: Any) -> tuple[float, float, float] | None:
    """将 `[x, y]` 或 `[x, y, z]` 安全解析为有限三维浮点元组。"""
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return None
    try:
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2]) if len(raw) >= 3 else 0.0
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (round(x, 3), round(y, 3), round(z, 3))


def _json_result(call: ToolCall, payload: dict[str, Any], *, is_error: bool = False) -> ToolResult:
    return ToolResult(
        call_id=call.call_id,
        name=call.name,
        payload=dict(payload),
        is_error=is_error,
    )


class FourDCurationLedger:
    """线程安全的可逆 4D 语义标签、鬼影软清退提案与巡逻事件台账。"""

    def __init__(
        self,
        *,
        recent_lidar_support_fn: Callable[[tuple[float, float, float], float], Mapping[str, Any]] | None = None,
        four_d_tracker: Any | None = None,
        event_sink_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._recent_lidar_support_fn = recent_lidar_support_fn
        self._four_d_tracker = four_d_tracker
        self._event_sink_fn = event_sink_fn
        self._seq = 0
        self.entity_labels: list[dict[str, Any]] = []
        self.ghost_proposals: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}_{self._seq:04d}"

    def _emit_sink(self, kind: str, record: dict[str, Any]) -> None:
        if self._event_sink_fn is not None:
            try:
                self._event_sink_fn({"kind": kind, **record})
            except Exception:
                pass

    def record_entity_label(
        self,
        *,
        entity_id: str | None = None,
        label: str = "",
        xyz_m: tuple[float, float, float] | None = None,
        radius_m: float = 0.5,
        movability: str = "unknown",
        optical_trust: str = "solid",
        reason: str = "",
        kf_id: str | None = None,
        stamp_s: float | None = None,
    ) -> dict[str, Any]:
        """登记物体可动性或光学可信度标注（不直接改写静态碰撞栅格）。"""
        mov = str(movability or "unknown").strip().lower()
        if mov not in VALID_MOVABILITY:
            raise ValueError(f"movability 非法: {movability!r}，允许 {VALID_MOVABILITY}")
        opt = str(optical_trust or "solid").strip().lower()
        if opt not in VALID_OPTICAL_TRUST:
            raise ValueError(f"optical_trust 非法: {optical_trust!r}，允许 {VALID_OPTICAL_TRUST}")
        rad = max(0.05, min(10.0, float(radius_m)))
        with self._lock:
            rec = {
                "record_id": self._next_id("ent"),
                "entity_id": str(entity_id).strip() if entity_id else None,
                "label": str(label or "").strip()[:80],
                "xyz_m": list(xyz_m) if xyz_m is not None else None,
                "radius_m": round(rad, 3),
                "movability": mov,
                "optical_trust": opt,
                "reason": str(reason or "").strip()[:240],
                "kf_id": str(kf_id).strip() if kf_id else None,
                "stamp_s": round(float(stamp_s if stamp_s is not None else time.time()), 3),
            }
            self.entity_labels.append(rec)
        self._emit_sink("entity_label", rec)
        return dict(rec)

    def propose_ghost_removal(
        self,
        *,
        xyz_m: tuple[float, float, float],
        radius_m: float = 0.6,
        ghost_kind: str = "disputed",
        reason: str = "",
        evidence_kf_id: str | None = None,
        stamp_s: float | None = None,
    ) -> dict[str, Any]:
        """提交鬼影软清退提案，并经近期 LiDAR 实测支撑安全门控审核。"""
        kind = str(ghost_kind or "disputed").strip().lower()
        if kind not in VALID_GHOST_KINDS:
            raise ValueError(f"ghost_kind 非法: {ghost_kind!r}，允许 {VALID_GHOST_KINDS}")
        rad = max(0.10, min(5.0, float(radius_m)))
        allowed = True
        gate_reason = "approved_no_conflicting_support"
        support_info: dict[str, Any] = {}

        if self._recent_lidar_support_fn is not None:
            try:
                raw_sup = self._recent_lidar_support_fn(xyz_m, rad)
                if isinstance(raw_sup, Mapping):
                    support_info = dict(raw_sup)
                    close_hits = int(support_info.get("recent_close_hits", 0) or 0)
                    strong_static = bool(support_info.get("is_strong_static_support", False))
                    if close_hits > 0 or strong_static:
                        allowed = False
                        gate_reason = "blocked_by_recent_lidar_support"
            except Exception as exc:
                allowed = False
                gate_reason = f"support_check_error:{type(exc).__name__}"
        elif kind not in ("sky_nan", "disputed", "mirror_virtual"):
            # 未挂支撑校验函数时，仅放行明确的天空/争议/镜面软提案，保守拦截其余删面请求
            allowed = False
            gate_reason = "blocked_missing_lidar_support_checker"

        with self._lock:
            rec = {
                "proposal_id": self._next_id("ghost"),
                "xyz_m": list(xyz_m),
                "radius_m": round(rad, 3),
                "ghost_kind": kind,
                "reason": str(reason or "").strip()[:240],
                "evidence_kf_id": str(evidence_kf_id).strip() if evidence_kf_id else None,
                "allowed": allowed,
                "gate_reason": gate_reason,
                "support_check": support_info,
                "stamp_s": round(float(stamp_s if stamp_s is not None else time.time()), 3),
            }
            self.ghost_proposals.append(rec)
        self._emit_sink("ghost_proposal", rec)
        return dict(rec)

    def record_event(
        self,
        *,
        event_type: str,
        summary: str,
        xyz_m: tuple[float, float, float] | None = None,
        floor_id: str | None = None,
        room_id: str | None = None,
        track_id: str | None = None,
        kf_id: str | None = None,
        severity: str = "info",
        stamp_s: float | None = None,
    ) -> dict[str, Any]:
        """将异常或关键行为事件写入 4D 时空台账。"""
        ev_type = str(event_type or "").strip().lower()
        if not ev_type:
            raise ValueError("event_type 不能为空")
        ev_sum = str(summary or "").strip()
        if not ev_sum:
            raise ValueError("summary 不能为空")
        sev = str(severity or "info").strip().lower()
        if sev not in VALID_SEVERITIES:
            sev = "info"
        with self._lock:
            rec = {
                "event_id": self._next_id("ev"),
                "event_type": ev_type[:64],
                "summary": ev_sum[:320],
                "xyz_m": list(xyz_m) if xyz_m is not None else None,
                "floor_id": str(floor_id).strip() if floor_id else None,
                "room_id": str(room_id).strip() if room_id else None,
                "track_id": str(track_id).strip() if track_id else None,
                "kf_id": str(kf_id).strip() if kf_id else None,
                "severity": sev,
                "stamp_s": round(float(stamp_s if stamp_s is not None else time.time()), 3),
            }
            self.events.append(rec)
        self._emit_sink("event", rec)
        return dict(rec)

    def query_events(
        self,
        *,
        event_type: str | None = None,
        room_id: str | None = None,
        floor_id: str | None = None,
        text_query: str | None = None,
        since_time_s: float | None = None,
        max_results: int = 12,
    ) -> dict[str, Any]:
        """按类型、房间、楼层、时间下界与关键词检索 4D 事件、标签与消失物体记录。"""
        limit = max(1, min(50, int(max_results)))
        et = str(event_type or "").strip().lower()
        rm = str(room_id or "").strip().lower()
        fl = str(floor_id or "").strip().lower()
        tq = str(text_query or "").strip().lower()
        t_min = float(since_time_s) if since_time_s is not None else None

        def _match_time(rec: Mapping[str, Any]) -> bool:
            if t_min is None:
                return True
            ts = rec.get("stamp_s")
            return isinstance(ts, (int, float)) and float(ts) >= t_min

        def _match_text(rec: Mapping[str, Any], fields: Sequence[str]) -> bool:
            if not tq:
                return True
            blob = " ".join(str(rec.get(k) or "") for k in fields).lower()
            return tq in blob

        with self._lock:
            matched_events = [
                dict(e)
                for e in reversed(self.events)
                if _match_time(e)
                and (not et or e["event_type"] == et)
                and (not rm or str(e.get("room_id") or "").lower() == rm)
                and (not fl or str(e.get("floor_id") or "").lower() == fl)
                and _match_text(e, ("event_type", "summary", "track_id", "room_id"))
            ][:limit]
            matched_labels = [
                dict(l)
                for l in reversed(self.entity_labels)
                if _match_time(l)
                and _match_text(l, ("entity_id", "label", "movability", "optical_trust", "reason"))
            ][:limit]
            matched_ghosts = [
                dict(g)
                for g in reversed(self.ghost_proposals)
                if _match_time(g)
                and _match_text(g, ("ghost_kind", "reason", "gate_reason"))
            ][:limit]

        tracker_hits: list[dict[str, Any]] = []
        if self._four_d_tracker is not None:
            for attr in ("query_recent", "export_summary"):
                fn = getattr(self._four_d_tracker, attr, None)
                if callable(fn):
                    try:
                        out = fn()
                        if isinstance(out, list):
                            tracker_hits = out[:limit]
                        elif isinstance(out, dict):
                            tracker_hits = [out]
                    except Exception:
                        pass
                    break

        return {
            "events": matched_events,
            "entity_labels": matched_labels,
            "ghost_proposals": matched_ghosts,
            "tracker_records": tracker_hits,
            "counts": {
                "events": len(matched_events),
                "entity_labels": len(matched_labels),
                "ghost_proposals": len(matched_ghosts),
                "tracker_records": len(tracker_hits),
            },
        }


def _get_ledger(ctx: MemoryToolContext) -> FourDCurationLedger | None:
    ledger = getattr(ctx, "curation_ledger", None)
    return ledger if isinstance(ledger, FourDCurationLedger) else None


def handle_label_4d_entity(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `label_4d_entity` 工具调用。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    xyz = _parse_xyz(args.get("xyz_m")) if args.get("xyz_m") is not None else None
    try:
        rec = ledger.record_entity_label(
            entity_id=args.get("entity_id"),
            label=args.get("label", ""),
            xyz_m=xyz,
            radius_m=float(args.get("radius_m", 0.5)),
            movability=str(args.get("movability", "unknown")),
            optical_trust=str(args.get("optical_trust", "solid")),
            reason=str(args.get("reason", "")),
            kf_id=args.get("kf_id"),
            stamp_s=args.get("stamp_s"),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(call, {"ok": True, "record": rec})


def handle_flag_map_ghost(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `flag_map_ghost` 工具调用（经近期 LiDAR 实测支撑安全门控）。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    xyz = _parse_xyz(args.get("xyz_m"))
    if xyz is None:
        return _json_result(call, {"ok": False, "error": "xyz_m 必须为有限三维坐标 [x, y, z]"}, is_error=True)
    try:
        rec = ledger.propose_ghost_removal(
            xyz_m=xyz,
            radius_m=float(args.get("radius_m", 0.6)),
            ghost_kind=str(args.get("ghost_kind", "disputed")),
            reason=str(args.get("reason", "")),
            evidence_kf_id=args.get("evidence_kf_id"),
            stamp_s=args.get("stamp_s"),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(call, {"ok": True, "allowed": rec["allowed"], "proposal": rec})


def handle_log_4d_event(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `log_4d_event` 工具调用。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    xyz = _parse_xyz(args.get("xyz_m")) if args.get("xyz_m") is not None else None
    try:
        rec = ledger.record_event(
            event_type=str(args.get("event_type", "")),
            summary=str(args.get("summary", "")),
            xyz_m=xyz,
            floor_id=args.get("floor_id"),
            room_id=args.get("room_id"),
            track_id=args.get("track_id"),
            kf_id=args.get("kf_id"),
            severity=str(args.get("severity", "info")),
            stamp_s=args.get("stamp_s"),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(call, {"ok": True, "event": rec})


def handle_query_4d_events(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `query_4d_events` 工具调用。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    try:
        out = ledger.query_events(
            event_type=args.get("event_type"),
            room_id=args.get("room_id"),
            floor_id=args.get("floor_id"),
            text_query=args.get("text_query"),
            since_time_s=args.get("since_time_s"),
            max_results=int(args.get("max_results", 12)),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(call, {"ok": True, **out})


def build_four_d_curation_tools(ctx: MemoryToolContext) -> list[tuple[ToolSpec, ToolHandler]]:
    """构造 4 个 4D 时空事件与受控地图策展 Function-Calling 工具。"""
    return [
        (
            ToolSpec(
                name="label_4d_entity",
                description=(
                    "Tag an observed object/surface with movability (static_structure, "
                    "movable_furniture, articulated_part, dynamic_agent) and optical_trust "
                    "(solid, transmissive_glass, specular_mirror) in the reversible 4D ledger."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "entity_id": {"type": "string"},
                        "label": {"type": "string"},
                        "xyz_m": {"type": "array", "items": {"type": "number"}},
                        "radius_m": {"type": "number", "default": 0.5},
                        "movability": {"type": "string", "enum": list(VALID_MOVABILITY), "default": "unknown"},
                        "optical_trust": {"type": "string", "enum": list(VALID_OPTICAL_TRUST), "default": "solid"},
                        "reason": {"type": "string"},
                        "kf_id": {"type": "string"},
                    },
                    "required": ["movability", "optical_trust"],
                },
            ),
            partial(handle_label_4d_entity, ctx),
        ),
        (
            ToolSpec(
                name="flag_map_ghost",
                description=(
                    "Submit a reversible soft-retirement proposal for a suspected map ghost "
                    "(sky_nan, disputed, dynamic_residue, mirror_virtual). Gated by recent "
                    "LiDAR support so real solid static obstacles are never removed."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "xyz_m": {"type": "array", "items": {"type": "number"}},
                        "radius_m": {"type": "number", "default": 0.6},
                        "ghost_kind": {"type": "string", "enum": list(VALID_GHOST_KINDS), "default": "disputed"},
                        "reason": {"type": "string"},
                        "evidence_kf_id": {"type": "string"},
                    },
                    "required": ["xyz_m", "ghost_kind", "reason"],
                },
            ),
            partial(handle_flag_map_ghost, ctx),
        ),
        (
            ToolSpec(
                name="log_4d_event",
                description=(
                    "Record a notable 4D patrol or anomaly event (fall, spill, blockage, "
                    "missing_item, suspicious_behavior) into the spatio-temporal ledger."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "event_type": {"type": "string"},
                        "summary": {"type": "string"},
                        "xyz_m": {"type": "array", "items": {"type": "number"}},
                        "floor_id": {"type": "string"},
                        "room_id": {"type": "string"},
                        "track_id": {"type": "string"},
                        "kf_id": {"type": "string"},
                        "severity": {"type": "string", "enum": list(VALID_SEVERITIES), "default": "info"},
                    },
                    "required": ["event_type", "summary"],
                },
            ),
            partial(handle_log_4d_event, ctx),
        ),
        (
            ToolSpec(
                name="query_4d_events",
                description=(
                    "Query logged 4D patrol events, entity movability/optical labels, "
                    "ghost proposals, and tracked disappearance records across time and rooms."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "event_type": {"type": "string"},
                        "room_id": {"type": "string"},
                        "floor_id": {"type": "string"},
                        "text_query": {"type": "string"},
                        "since_time_s": {"type": "number"},
                        "max_results": {"type": "integer", "default": 12},
                    },
                },
            ),
            partial(handle_query_4d_events, ctx),
        ),
    ]


__all__ = [
    "FourDCurationLedger",
    "VALID_GHOST_KINDS",
    "VALID_MOVABILITY",
    "VALID_OPTICAL_TRUST",
    "VALID_SEVERITIES",
    "build_four_d_curation_tools",
    "handle_flag_map_ghost",
    "handle_label_4d_entity",
    "handle_log_4d_event",
    "handle_query_4d_events",
]
