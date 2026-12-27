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
_SEVERITY_RANK: dict[str, int] = {"info": 0, "warning": 1, "critical": 2}


def _parse_xyz3(raw: Any) -> tuple[float, float, float] | None:
    """严格将 `[x, y, z]` 解析为精确 3 维有限浮点元组（拒绝 2D 坐标补零）。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    if any(isinstance(v, bool) for v in raw):
        return None
    try:
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (round(x, 3), round(y, 3), round(z, 3))


def _parse_xyz(raw: Any) -> tuple[float, float, float] | None:
    """将 `[x, y]` 或 `[x, y, z]` 安全解析为有限三维浮点元组（仅用于明确允许 2D 兜底场景）。"""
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


def _clean_opt_str(value: Any) -> str | None:
    """规整可选字符串字段，空白字符串统一折算为 None。"""
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _resolve_timestamp(
    sim_time_s: float | None,
    stamp_s: float | None,
) -> tuple[float, str, float | None]:
    """统一解析仿真时间/显式时间戳/墙钟时间并返回 `(eff_ts, time_source, sim_time_s)`。"""
    if sim_time_s is not None:
        if isinstance(sim_time_s, bool):
            raise ValueError(f"sim_time_s 非法: {sim_time_s!r}")
        sim_val = float(sim_time_s)
        if not math.isfinite(sim_val):
            raise ValueError(f"sim_time_s 必须为有限数值: {sim_time_s!r}")
        rounded = round(sim_val, 3)
        return rounded, "sim", rounded
    if stamp_s is not None:
        if isinstance(stamp_s, bool):
            raise ValueError(f"stamp_s 非法: {stamp_s!r}")
        exp_val = float(stamp_s)
        if not math.isfinite(exp_val):
            raise ValueError(f"stamp_s 必须为有限数值: {stamp_s!r}")
        return round(exp_val, 3), "explicit", None
    return round(time.time(), 3), "wall", None


def _normalize_query_item(rec: Mapping[str, Any]) -> dict[str, Any]:
    """补齐查询结果条目的 `evidence_ref` 与 `kf_id` 键，便于 S2 直接传给 `get_evidence`。"""
    item = dict(rec)
    kf = item.get("kf_id") or item.get("evidence_kf_id")
    ev_ref = item.get("evidence_ref") or kf
    item["kf_id"] = kf
    item["evidence_ref"] = ev_ref
    return item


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

    def _emit_sink(self, kind: str, record: dict[str, Any]) -> tuple[bool, str | None]:
        """向外部事件汇写入记录并显式返回 `(sink_ok, sink_error)`，绝不静默吞错。"""
        if self._event_sink_fn is None:
            return True, None
        try:
            self._event_sink_fn({"kind": kind, **record})
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        return True, None

    def record_entity_label(
        self,
        *,
        entity_id: str | None = None,
        label: str = "",
        xyz_m: tuple[float, float, float] | Sequence[float] | None = None,
        radius_m: float = 0.5,
        movability: str = "unknown",
        optical_trust: str = "solid",
        reason: str = "",
        room_id: str | None = None,
        floor_id: str | None = None,
        kf_id: str | None = None,
        evidence_ref: str | None = None,
        sim_time_s: float | None = None,
        stamp_s: float | None = None,
    ) -> dict[str, Any]:
        """登记物体可动性或光学可信度标注（要求至少具备 `entity_id` 或 3D `xyz_m` 锚点）。"""
        clean_entity_id = _clean_opt_str(entity_id)
        parsed_xyz: tuple[float, float, float] | None = None
        if xyz_m is not None:
            parsed_xyz = _parse_xyz3(xyz_m)
            if parsed_xyz is None:
                raise ValueError("xyz_m 必须为精确 3 维有限坐标 [x, y, z]")
        if clean_entity_id is None and parsed_xyz is None:
            raise ValueError("entity_id 与 xyz_m 至少需要提供一个有效锚点，禁止孤立无锚点标注")

        mov = str(movability or "unknown").strip().lower()
        if mov not in VALID_MOVABILITY:
            raise ValueError(f"movability 非法: {movability!r}，允许 {VALID_MOVABILITY}")
        opt = str(optical_trust or "solid").strip().lower()
        if opt not in VALID_OPTICAL_TRUST:
            raise ValueError(f"optical_trust 非法: {optical_trust!r}，允许 {VALID_OPTICAL_TRUST}")
        rad = max(0.05, min(10.0, float(radius_m)))
        eff_ts, time_source, clean_sim_time = _resolve_timestamp(sim_time_s, stamp_s)
        clean_kf = _clean_opt_str(kf_id)
        clean_ev_ref = _clean_opt_str(evidence_ref)

        with self._lock:
            rec = {
                "record_id": self._next_id("ent"),
                "entity_id": clean_entity_id,
                "label": str(label or "").strip()[:80],
                "xyz_m": list(parsed_xyz) if parsed_xyz is not None else None,
                "radius_m": round(rad, 3),
                "movability": mov,
                "optical_trust": opt,
                "reason": str(reason or "").strip()[:240],
                "room_id": _clean_opt_str(room_id),
                "floor_id": _clean_opt_str(floor_id),
                "kf_id": clean_kf,
                "evidence_ref": clean_ev_ref,
                "sim_time_s": clean_sim_time,
                "time_source": time_source,
                "stamp_s": eff_ts,
            }
            self.entity_labels.append(rec)

        sink_ok, sink_error = self._emit_sink("entity_label", rec)
        with self._lock:
            rec["sink_ok"] = sink_ok
            rec["sink_error"] = sink_error
            return dict(rec)

    def propose_ghost_removal(
        self,
        *,
        xyz_m: tuple[float, float, float] | Sequence[float],
        radius_m: float = 0.6,
        ghost_kind: str = "disputed",
        reason: str = "",
        room_id: str | None = None,
        floor_id: str | None = None,
        evidence_kf_id: str | None = None,
        evidence_ref: str | None = None,
        sim_time_s: float | None = None,
        stamp_s: float | None = None,
    ) -> dict[str, Any]:
        """提交鬼影软清退提案，默认保守拦截，仅在实测 LiDAR 门控显式校验通过后放行。"""
        parsed_xyz = _parse_xyz3(xyz_m)
        if parsed_xyz is None:
            raise ValueError("xyz_m 必须为精确 3 维有限坐标 [x, y, z]（禁止 2D [x, y] 补零）")
        kind = str(ghost_kind or "disputed").strip().lower()
        if kind not in VALID_GHOST_KINDS:
            raise ValueError(f"ghost_kind 非法: {ghost_kind!r}，允许 {VALID_GHOST_KINDS}")
        rad = max(0.10, min(5.0, float(radius_m)))
        eff_ts, time_source, clean_sim_time = _resolve_timestamp(sim_time_s, stamp_s)

        allowed = False
        status = "rejected_by_lidar_gate"
        gate_reason = "lidar_support_not_checked"
        support_info: dict[str, Any] = {}

        if self._recent_lidar_support_fn is None:
            status = "queued_pending_lidar_gate"
            gate_reason = "missing_lidar_support_checker"
        else:
            try:
                raw_sup = self._recent_lidar_support_fn(parsed_xyz, rad)
                if isinstance(raw_sup, Mapping):
                    support_info = dict(raw_sup)
                    stale_val = support_info.get("grid_stale")
                    has_grid_stale = (
                        "grid_stale" in support_info and isinstance(stale_val, bool)
                    )
                    has_checked = (
                        "checked" in support_info
                        and isinstance(support_info.get("checked"), bool)
                    )
                    close_hits_val = support_info.get("recent_close_hits")
                    has_close_hits = (
                        "recent_close_hits" in support_info
                        and type(close_hits_val) is int
                        and close_hits_val >= 0
                    )
                    strong_val = support_info.get("is_strong_static_support")
                    has_strong = (
                        "is_strong_static_support" in support_info
                        and isinstance(strong_val, bool)
                    )
                    free_val = support_info.get("observed_free_cells")
                    has_free_int = (
                        "observed_free_cells" in support_info
                        and type(free_val) is int
                        and free_val >= 0
                    )
                    if not has_grid_stale:
                        allowed = False
                        status = "rejected_incomplete_support_check"
                        gate_reason = "incomplete_support_check"
                    elif stale_val is True:
                        allowed = False
                        status = "rejected_incomplete_support_check"
                        gate_reason = "stale_lidar_support"
                    elif not (has_checked and has_close_hits and has_strong and has_free_int):
                        allowed = False
                        status = "rejected_incomplete_support_check"
                        gate_reason = "incomplete_support_check"
                    elif support_info["checked"] is not True:
                        allowed = False
                        status = "rejected_incomplete_support_check"
                        gate_reason = "incomplete_support_check"
                    elif close_hits_val > 0 or strong_val:
                        allowed = False
                        status = "rejected_by_lidar_gate"
                        gate_reason = "blocked_by_recent_lidar_support"
                    elif free_val <= 0:
                        allowed = False
                        status = "rejected_incomplete_support_check"
                        gate_reason = "incomplete_support_check"
                    else:
                        allowed = True
                        status = "approved_soft_retire"
                        gate_reason = "approved_no_conflicting_support"
                else:
                    allowed = False
                    status = "rejected_by_lidar_gate"
                    gate_reason = "support_check_invalid_response"
            except Exception as exc:
                allowed = False
                status = "rejected_by_lidar_gate"
                gate_reason = f"support_check_error:{type(exc).__name__}"

        clean_kf = _clean_opt_str(evidence_kf_id)
        clean_ev_ref = _clean_opt_str(evidence_ref)

        with self._lock:
            rec = {
                "proposal_id": self._next_id("ghost"),
                "xyz_m": list(parsed_xyz),
                "radius_m": round(rad, 3),
                "ghost_kind": kind,
                "reason": str(reason or "").strip()[:240],
                "room_id": _clean_opt_str(room_id),
                "floor_id": _clean_opt_str(floor_id),
                "evidence_kf_id": clean_kf,
                "evidence_ref": clean_ev_ref,
                "allowed": allowed,
                "status": status,
                "gate_reason": gate_reason,
                "support_check": support_info,
                "sim_time_s": clean_sim_time,
                "time_source": time_source,
                "stamp_s": eff_ts,
            }
            self.ghost_proposals.append(rec)

        sink_ok, sink_error = self._emit_sink("ghost_proposal", rec)
        with self._lock:
            rec["sink_ok"] = sink_ok
            rec["sink_error"] = sink_error
            return dict(rec)

    def record_event(
        self,
        *,
        event_type: str,
        summary: str,
        xyz_m: tuple[float, float, float] | Sequence[float] | None = None,
        floor_id: str | None = None,
        room_id: str | None = None,
        track_id: str | None = None,
        kf_id: str | None = None,
        evidence_ref: str | None = None,
        severity: str = "info",
        sim_time_s: float | None = None,
        stamp_s: float | None = None,
        dedup_window_s: float = 5.0,
    ) -> dict[str, Any]:
        """将异常或关键行为事件写入 4D 时空台账，支持时间窗内幂等去重与聚合。"""
        ev_type = str(event_type or "").strip().lower()[:64]
        if not ev_type:
            raise ValueError("event_type 不能为空")
        ev_sum = str(summary or "").strip()[:320]
        if not ev_sum:
            raise ValueError("summary 不能为空")
        parsed_xyz: tuple[float, float, float] | None = None
        if xyz_m is not None:
            parsed_xyz = _parse_xyz3(xyz_m)
            if parsed_xyz is None:
                raise ValueError("xyz_m 必须为精确 3 维有限坐标 [x, y, z]")
        sev = str(severity or "info").strip().lower()
        if sev not in VALID_SEVERITIES:
            sev = "info"

        if isinstance(dedup_window_s, bool):
            raise ValueError(f"dedup_window_s 非法: {dedup_window_s!r}")
        dedup_win = float(dedup_window_s)
        if not math.isfinite(dedup_win):
            raise ValueError(f"dedup_window_s 必须为有限数值: {dedup_window_s!r}")

        eff_ts, time_source, clean_sim_time = _resolve_timestamp(sim_time_s, stamp_s)
        clean_floor = _clean_opt_str(floor_id)
        clean_room = _clean_opt_str(room_id)
        clean_track = _clean_opt_str(track_id)
        clean_kf = _clean_opt_str(kf_id)
        clean_ev_ref = _clean_opt_str(evidence_ref)

        with self._lock:
            matched_prev: dict[str, Any] | None = None
            if dedup_win >= 0.0:
                room_key = (clean_room or "").lower()
                floor_key = (clean_floor or "").lower()
                for prev in reversed(self.events):
                    if prev["event_type"] != ev_type:
                        continue
                    if (prev.get("room_id") or "").lower() != room_key:
                        continue
                    if (prev.get("floor_id") or "").lower() != floor_key:
                        continue
                    if prev.get("track_id") != clean_track:
                        continue
                    if prev.get("time_source") != time_source:
                        continue
                    # 无 track_id 时要求摘要也一致，避免同一房间不同事件被误折叠
                    if clean_track is None and prev.get("summary") != ev_sum:
                        continue
                    if abs(eff_ts - float(prev["stamp_s"])) <= dedup_win:
                        matched_prev = prev
                        break

            if matched_prev is not None:
                matched_prev["repeat_count"] = int(matched_prev.get("repeat_count", 1)) + 1
                prev_last = float(matched_prev.get("last_seen_s", matched_prev["stamp_s"]))
                matched_prev["last_seen_s"] = max(prev_last, eff_ts)
                # 去重命中时按 info < warning < critical 单调提升严重度
                prev_sev = str(matched_prev.get("severity") or "info").strip().lower()
                if _SEVERITY_RANK.get(sev, 0) > _SEVERITY_RANK.get(prev_sev, 0):
                    matched_prev["severity"] = sev
                if matched_prev.get("kf_id") is None and clean_kf is not None:
                    matched_prev["kf_id"] = clean_kf
                if matched_prev.get("evidence_ref") is None and clean_ev_ref is not None:
                    matched_prev["evidence_ref"] = clean_ev_ref
                out = dict(matched_prev)
                out["deduplicated"] = True
                out["sink_ok"] = matched_prev.get("sink_ok", True)
                out["sink_error"] = matched_prev.get("sink_error")
                out["sink_skipped_dedup"] = True
                return out

            target_rec = {
                "event_id": self._next_id("ev"),
                "event_type": ev_type,
                "summary": ev_sum,
                "xyz_m": list(parsed_xyz) if parsed_xyz is not None else None,
                "floor_id": clean_floor,
                "room_id": clean_room,
                "track_id": clean_track,
                "kf_id": clean_kf,
                "evidence_ref": clean_ev_ref,
                "severity": sev,
                "sim_time_s": clean_sim_time,
                "time_source": time_source,
                "stamp_s": eff_ts,
                "last_seen_s": eff_ts,
                "repeat_count": 1,
            }
            self.events.append(target_rec)
            sink_payload = dict(target_rec)
            sink_payload["deduplicated"] = False

        sink_ok, sink_error = self._emit_sink("event", sink_payload)
        with self._lock:
            target_rec["sink_ok"] = sink_ok
            target_rec["sink_error"] = sink_error
            out = dict(target_rec)
        out["deduplicated"] = False
        out["sink_ok"] = sink_ok
        out["sink_error"] = sink_error
        out["sink_skipped_dedup"] = False
        return out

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
        """按类型、房间、楼层、时间下界与关键词检索 4D 记录，并在总预算 `max_results` 内均衡截断。"""
        limit = max(1, min(50, int(max_results)))
        et = str(event_type or "").strip().lower()
        rm = str(room_id or "").strip().lower()
        fl = str(floor_id or "").strip().lower()
        tq = str(text_query or "").strip().lower()
        t_min = float(since_time_s) if since_time_s is not None else None

        def _match_time(rec: Mapping[str, Any], *, require_stamp: bool = True) -> bool:
            if t_min is None:
                return True
            ts: Any = None
            for key in ("last_seen_s", "stamp_s", "timestamp_s"):
                val = rec.get(key)
                if val is not None:
                    ts = val
                    break
            if isinstance(ts, (int, float)) and not isinstance(ts, bool) and math.isfinite(float(ts)):
                return float(ts) >= t_min
            return not require_stamp

        def _match_scope(rec: Mapping[str, Any]) -> bool:
            if rm and str(rec.get("room_id") or "").strip().lower() != rm:
                return False
            if fl and str(rec.get("floor_id") or "").strip().lower() != fl:
                return False
            return True

        def _match_text(rec: Mapping[str, Any], fields: Sequence[str] | None = None) -> bool:
            if not tq:
                return True
            if fields is None:
                blob = " ".join(str(v) for v in rec.values() if v is not None).lower()
            else:
                blob = " ".join(str(rec.get(k) or "") for k in fields).lower()
            return tq in blob

        with self._lock:
            cand_events = [
                _normalize_query_item(e)
                for e in reversed(self.events)
                if _match_time(e)
                and _match_scope(e)
                and (not et or e["event_type"] == et)
                and _match_text(e, ("event_type", "summary", "track_id", "room_id", "floor_id", "kf_id", "evidence_ref"))
            ]
            cand_labels = (
                [
                    _normalize_query_item(lbl)
                    for lbl in reversed(self.entity_labels)
                    if _match_time(lbl)
                    and _match_scope(lbl)
                    and _match_text(
                        lbl,
                        ("entity_id", "label", "movability", "optical_trust", "reason", "room_id", "floor_id", "kf_id", "evidence_ref"),
                    )
                ]
                if not et
                else []
            )
            cand_ghosts = (
                [
                    _normalize_query_item(g)
                    for g in reversed(self.ghost_proposals)
                    if _match_time(g)
                    and _match_scope(g)
                    and _match_text(
                        g,
                        ("ghost_kind", "reason", "gate_reason", "status", "room_id", "floor_id", "evidence_kf_id", "evidence_ref"),
                    )
                ]
                if not et
                else []
            )

        cand_tracker: list[dict[str, Any]] = []
        if self._four_d_tracker is not None:
            for attr in ("query_recent", "export_summary"):
                fn = getattr(self._four_d_tracker, attr, None)
                if callable(fn):
                    try:
                        out = fn()
                        raw_items = out if isinstance(out, list) else ([out] if isinstance(out, dict) else [])
                        for item in raw_items:
                            if not isinstance(item, Mapping):
                                continue
                            if et and str(item.get("event_type") or item.get("state") or "").strip().lower() != et:
                                continue
                            if not _match_time(item, require_stamp=True):
                                continue
                            if not _match_scope(item):
                                continue
                            if not _match_text(item):
                                continue
                            cand_tracker.append(_normalize_query_item(item))
                    except Exception:
                        pass
                    break

        # 在四类候选间按轮询分配单一总预算 limit，避免 4×limit 膨胀并防止单类饿死
        matched_events: list[dict[str, Any]] = []
        matched_labels: list[dict[str, Any]] = []
        matched_ghosts: list[dict[str, Any]] = []
        tracker_hits: list[dict[str, Any]] = []
        buckets: tuple[tuple[list[dict[str, Any]], list[dict[str, Any]]], ...] = (
            (cand_events, matched_events),
            (cand_labels, matched_labels),
            (cand_ghosts, matched_ghosts),
            (cand_tracker, tracker_hits),
        )
        idx = 0
        total_taken = 0
        while total_taken < limit:
            progressed = False
            for src_list, dst_list in buckets:
                if idx < len(src_list):
                    dst_list.append(src_list[idx])
                    total_taken += 1
                    progressed = True
                    if total_taken >= limit:
                        break
            if not progressed:
                break
            idx += 1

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
                "total": total_taken,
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
    xyz: tuple[float, float, float] | None = None
    if args.get("xyz_m") is not None:
        xyz = _parse_xyz3(args.get("xyz_m"))
        if xyz is None:
            return _json_result(call, {"ok": False, "error": "xyz_m 必须为精确 3 维有限坐标 [x, y, z]"}, is_error=True)
    try:
        rec = ledger.record_entity_label(
            entity_id=args.get("entity_id"),
            label=args.get("label", ""),
            xyz_m=xyz,
            radius_m=float(args.get("radius_m", 0.5)),
            movability=str(args.get("movability", "unknown")),
            optical_trust=str(args.get("optical_trust", "solid")),
            reason=str(args.get("reason", "")),
            room_id=args.get("room_id"),
            floor_id=args.get("floor_id"),
            kf_id=args.get("kf_id"),
            evidence_ref=args.get("evidence_ref"),
            sim_time_s=args.get("sim_time_s"),
            stamp_s=args.get("stamp_s"),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(
        call,
        {
            "ok": True,
            "record": rec,
            "sink_ok": rec["sink_ok"],
            "sink_error": rec["sink_error"],
        },
    )


def handle_flag_map_ghost(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `flag_map_ghost` 工具调用（经近期 LiDAR 实测支撑安全门控）。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    xyz = _parse_xyz3(args.get("xyz_m"))
    if xyz is None:
        return _json_result(call, {"ok": False, "error": "xyz_m 必须为精确 3 维有限坐标 [x, y, z]（禁止 2D [x, y] 补零）"}, is_error=True)
    try:
        rec = ledger.propose_ghost_removal(
            xyz_m=xyz,
            radius_m=float(args.get("radius_m", 0.6)),
            ghost_kind=str(args.get("ghost_kind", "disputed")),
            reason=str(args.get("reason", "")),
            room_id=args.get("room_id"),
            floor_id=args.get("floor_id"),
            evidence_kf_id=args.get("evidence_kf_id"),
            evidence_ref=args.get("evidence_ref"),
            sim_time_s=args.get("sim_time_s"),
            stamp_s=args.get("stamp_s"),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(
        call,
        {
            "ok": True,
            "allowed": rec["allowed"],
            "status": rec["status"],
            "proposal": rec,
            "sink_ok": rec["sink_ok"],
            "sink_error": rec["sink_error"],
        },
    )


def handle_log_4d_event(ctx: MemoryToolContext, call: ToolCall) -> ToolResult:
    """处理 `log_4d_event` 工具调用。"""
    ledger = _get_ledger(ctx)
    if ledger is None:
        return _json_result(call, {"ok": False, "error": "curation_ledger_unavailable"}, is_error=True)
    args = call.arguments or {}
    xyz: tuple[float, float, float] | None = None
    if args.get("xyz_m") is not None:
        xyz = _parse_xyz3(args.get("xyz_m"))
        if xyz is None:
            return _json_result(call, {"ok": False, "error": "xyz_m 必须为精确 3 维有限坐标 [x, y, z]"}, is_error=True)
    try:
        rec = ledger.record_event(
            event_type=str(args.get("event_type", "")),
            summary=str(args.get("summary", "")),
            xyz_m=xyz,
            floor_id=args.get("floor_id"),
            room_id=args.get("room_id"),
            track_id=args.get("track_id"),
            kf_id=args.get("kf_id"),
            evidence_ref=args.get("evidence_ref"),
            severity=str(args.get("severity", "info")),
            sim_time_s=args.get("sim_time_s"),
            stamp_s=args.get("stamp_s"),
            dedup_window_s=float(args.get("dedup_window_s", 5.0)),
        )
    except (TypeError, ValueError) as exc:
        return _json_result(call, {"ok": False, "error": str(exc)}, is_error=True)
    return _json_result(
        call,
        {
            "ok": True,
            "event": rec,
            "deduplicated": rec["deduplicated"],
            "sink_ok": rec["sink_ok"],
            "sink_error": rec["sink_error"],
            "sink_skipped_dedup": rec["sink_skipped_dedup"],
        },
    )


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
                    "(solid, transmissive_glass, specular_mirror) in the reversible 4D ledger. "
                    "Requires at least one anchor (entity_id or strict 3D xyz_m [x, y, z])."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "entity_id": {"type": "string"},
                        "label": {"type": "string"},
                        "xyz_m": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Optional strict 3D [x, y, z] world coordinates in meters (2D lists are rejected).",
                        },
                        "radius_m": {"type": "number", "default": 0.5},
                        "movability": {"type": "string", "enum": list(VALID_MOVABILITY), "default": "unknown"},
                        "optical_trust": {"type": "string", "enum": list(VALID_OPTICAL_TRUST), "default": "solid"},
                        "reason": {"type": "string"},
                        "room_id": {"type": "string"},
                        "floor_id": {"type": "string"},
                        "kf_id": {"type": "string"},
                        "evidence_ref": {"type": "string"},
                        "sim_time_s": {"type": "number"},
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
                    "(sky_nan, disputed, dynamic_residue, mirror_virtual) using strict 3D [x, y, z] "
                    "coordinates. Fail-closed by default: queued or rejected unless a LiDAR support "
                    "checker explicitly sets checked=true with zero close hits and no strong static support."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "xyz_m": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Required strict 3D [x, y, z] world coordinates in meters (2D lists are rejected).",
                        },
                        "radius_m": {"type": "number", "default": 0.6},
                        "ghost_kind": {"type": "string", "enum": list(VALID_GHOST_KINDS), "default": "disputed"},
                        "reason": {"type": "string"},
                        "room_id": {"type": "string"},
                        "floor_id": {"type": "string"},
                        "evidence_kf_id": {"type": "string"},
                        "evidence_ref": {"type": "string"},
                        "sim_time_s": {"type": "number"},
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
                    "missing_item, suspicious_behavior) with optional 3D xyz_m, room/floor, "
                    "sim_time_s, and evidence_ref into the spatio-temporal ledger (idempotently "
                    "deduplicated within dedup_window_s)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "event_type": {"type": "string"},
                        "summary": {"type": "string"},
                        "xyz_m": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 3,
                            "maxItems": 3,
                            "description": "Optional strict 3D [x, y, z] world coordinates in meters (2D lists are rejected).",
                        },
                        "floor_id": {"type": "string"},
                        "room_id": {"type": "string"},
                        "track_id": {"type": "string"},
                        "kf_id": {"type": "string"},
                        "evidence_ref": {"type": "string"},
                        "severity": {"type": "string", "enum": list(VALID_SEVERITIES), "default": "info"},
                        "sim_time_s": {"type": "number"},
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
                    "ghost proposals, and tracked disappearance records consistently filtered "
                    "across room_id, floor_id, since_time_s, and text_query under a unified "
                    "max_results budget, returning evidence_ref/kf_id for get_evidence."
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
