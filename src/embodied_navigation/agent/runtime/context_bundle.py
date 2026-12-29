"""面向 95%+ KV-Cache 前缀复用的三段式快选上下文组装器与结果解析器。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DIRECTION_ACTIONS,
    DynamicTrackTagRecord,
    FastProbeSignal,
    FastSelectorVerdict,
    S1IntentContext,
    TacticalPlaybook,
    ThreeSegmentContextBundle,
    VALID_PACES,
    VALID_S1_SIGNALS,
)
from embodied_navigation.common.llm_config import encode_image_part

_DIRECTION_TO_LEGACY_PLAYBOOK: dict[str, str] = {
    "CONT": "CONT",
    "HOLD": "HOLD_WAIT",
    "FWD": "CONT",
    "DIAG_LEFT": "YIELD_LEFT",
    "LEFT": "YIELD_LEFT",
    "BACK_LEFT": "YIELD_LEFT",
    "DIAG_RIGHT": "YIELD_RIGHT",
    "RIGHT": "YIELD_RIGHT",
    "BACK_RIGHT": "YIELD_RIGHT",
    "BACK": "STEP_BACK",
    "TURN_LEFT": "HOLD_WAIT",
    "TURN_RIGHT": "HOLD_WAIT",
}

# 原始字段到紧凑字段的显式映射：(紧凑键, 主源键列表)
_COMPACT_FEASIBILITY_MAPPINGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("status", ("status",)),
    ("safe_m", ("safe_step_m", "safe_m")),
    ("ttc", ("min_ttc_s", "ttc")),
    ("blk", ("blocked_by", "blk")),
    ("ok", ("ok",)),
)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """从原始响应或 Markdown 代码块中提取首个合法 JSON 对象。"""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for index, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _format_playbook_catalog(playbooks: Mapping[str, TacticalPlaybook]) -> str:
    """将预设战术预案库格式化为稳定且紧凑的 Prefix A 目录文本。"""
    lines = ["TACTICAL_PLAYBOOKS:"]
    for pb_id in sorted(playbooks):
        pb = playbooks[pb_id]
        lines.append(
            f"- {pb.playbook_id}: {pb.description} "
            f"(fwd={pb.body_forward_mps:.2f}, lat={pb.body_lateral_mps:.2f}, "
            f"yaw={pb.yaw_rate_rps:.2f}, dur={pb.duration_s:.2f}, "
            f"rev={int(pb.reverse)}, clear_side={int(pb.requires_clear_side)}, "
            f"wake={int(pb.wakes_slow_brain)})"
        )
    return "\n".join(lines)


def _compact_json_block(value: Any, *, default: str = "{}") -> str:
    """以稳定键序序列化结构化块，确保 KV 前缀字节级可复用。"""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip() or default
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normalize_track_delta(
    item: DynamicTrackTagRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """将 2A Track 快照或字典压缩为紧凑增量记录。"""
    if isinstance(item, DynamicTrackTagRecord):
        return {
            "id": item.track_id,
            "lbl": item.semantic_label,
            "life": item.lifecycle,
            "xyz": [round(float(v), 2) for v in item.center_xyz],
            "vel": [round(float(v), 2) for v in item.velocity_xyz],
        }
    out = {
        "id": item.get("track_id"),
        "lbl": item.get("semantic_label", "dynamic_unknown"),
        "life": item.get("lifecycle", "active"),
        "xyz": [round(float(v), 2) for v in (item.get("center_xyz") or (0.0, 0.0, 0.0))[:3]],
        "vel": [round(float(v), 2) for v in (item.get("velocity_xyz") or (0.0, 0.0, 0.0))[:3]],
    }
    for extra_key in ("dist_m", "bearing_deg", "rel_speed_mps", "closing_mps", "closing", "ttc_s"):
        if extra_key in item:
            out[extra_key] = item[extra_key]
    return out


def _compact_action_feasibility(feasibility: Mapping[str, Any]) -> dict[str, Any]:
    """压缩各动作可行性摘要，显式映射上游安全字段并保留关键约束信息。"""
    compact: dict[str, Any] = {}
    for act_key, entry in feasibility.items():
        key_str = str(act_key)
        if isinstance(entry, Mapping):
            item: dict[str, Any] = {}
            for out_key, src_keys in _COMPACT_FEASIBILITY_MAPPINGS:
                present = False
                chosen: Any = None
                for src_key in src_keys:
                    if src_key in entry:
                        present = True
                        chosen = entry[src_key]
                        if chosen is not None:
                            break
                if present:
                    item[out_key] = round(chosen, 2) if isinstance(chosen, float) else chosen
            compact[key_str] = item
        elif entry is not None:
            compact[key_str] = round(entry, 2) if isinstance(entry, float) else entry
    return compact


def _parse_strict_bool(value: Any) -> tuple[bool, bool]:
    """严格解析布尔值：仅接受原生 Python `bool`，拒绝字符串或整型等非布尔类型。"""
    if isinstance(value, bool):
        return True, value
    return False, False


class ThreeSegmentContextBuilder:
    """组装三段式上下文（冻结 Prefix A + 温 Prefix B + 易变 Delta Tail）与消息列表。"""

    def __init__(
        self,
        *,
        playbooks: Mapping[str, TacticalPlaybook] = DEFAULT_TACTICAL_PLAYBOOKS,
        allowed_image_roots: Iterable[str | Path] | None = None,
        compress_max_bytes: int | None = None,
        delta_image_detail: str = "low",
        action_schema: str = "legacy_playbooks",
    ) -> None:
        self.playbooks = dict(playbooks)
        self.allowed_image_roots = (
            tuple(Path(root) for root in allowed_image_roots)
            if allowed_image_roots is not None
            else None
        )
        self.compress_max_bytes = compress_max_bytes
        self.delta_image_detail = str(delta_image_detail or "low").strip().lower()
        schema_norm = str(action_schema or "legacy_playbooks").strip().lower()
        if schema_norm not in ("legacy_playbooks", "direction8", "direction12"):
            raise ValueError(f"不支持的 action_schema: {action_schema!r}")
        self.action_schema = schema_norm
        self._cached_prefix_a_key: tuple[str, str, tuple[str, ...]] | None = None
        self._cached_prefix_a: str = ""
        self._cached_prefix_b_key: tuple[int, str, str] | None = None
        self._cached_prefix_b_text: str = ""
        self._image_part_cache: dict[tuple[str, int, int, bool], dict[str, Any]] = {}
        self.last_prefix_stats: dict[str, Any] = {}

    def _encode_cached_image(
        self,
        image_path: str | Path,
        *,
        cacheable: bool,
        detail: str = "low",
    ) -> dict[str, Any] | None:
        path_obj = Path(image_path)
        cache_key: tuple[str, int, int, bool] | None = None
        if cacheable:
            try:
                st = path_obj.stat()
                cache_key = (str(path_obj), int(st.st_mtime_ns), int(st.st_size), True)
                cached = self._image_part_cache.get(cache_key)
                if cached is not None:
                    return cached
            except OSError:
                cache_key = None

        part = encode_image_part(
            path_obj,
            allowed_roots=self.allowed_image_roots,
            compress_max_bytes=self.compress_max_bytes,
            detail=detail,
        )
        if part is not None and cache_key is not None:
            if len(self._image_part_cache) >= 64:
                self._image_part_cache.clear()
            self._image_part_cache[cache_key] = part
        return part

    def build_bundle(
        self,
        *,
        topology_summary: Mapping[str, Any] | str | None = None,
        submap_summary: Mapping[str, Any] | str | None = None,
        prefix_b_images: Sequence[str | Path] = (),
        delta_tail_image: str | Path | None = None,
        probe_signal: FastProbeSignal | None = None,
        delta_time_s: float | None = None,
        delta_translation_m: float | None = None,
        delta_pose_xyz: Sequence[float] | None = None,
        track_deltas: Sequence[DynamicTrackTagRecord | Mapping[str, Any]] = (),
        action_progress: Mapping[str, Any] | str | None = None,
        prefix_revision: int = 0,
        extra_redlines: Sequence[str] = (),
        robot_state: str | None = None,
        current_goal_rel_m: Sequence[float] | None = None,
        sector_clearance_m: Mapping[str, float | None] | None = None,
        sector8_clearance_m: Mapping[str, float | None] | None = None,
        action_feasibility: Mapping[str, Any] | None = None,
        mode_progress: Mapping[str, Any] | None = None,
        intent_context: S1IntentContext | Mapping[str, Any] | None = None,
        stamp_ns: int | None = None,
    ) -> ThreeSegmentContextBundle:
        """生成带修订号缓存的三段式 `ThreeSegmentContextBundle`。"""
        topo_text = _compact_json_block(topology_summary)
        redlines = tuple(str(r).strip() for r in extra_redlines if str(r).strip())
        # 将 direction8 与 direction12 统一映射到新版 12 动作提示词缓存键
        prompt_schema = "direction12" if self.action_schema in ("direction8", "direction12") else self.action_schema
        a_key = (prompt_schema, topo_text, redlines)
        if self._cached_prefix_a_key != a_key or not self._cached_prefix_a:
            redline_block = "\n".join(f"- {r}" for r in redlines) if redlines else "- 严禁越障碰撞"
            if prompt_schema == "direction12":
                dirs_str = "|".join(DIRECTION_ACTIONS)
                paces_str = "|".join(VALID_PACES)
                signals_str = "|".join(VALID_S1_SIGNALS)
                self._cached_prefix_a = (
                    "你是具身导航 Layer 1 异步快脑（12 固定动作 + 3 档节奏 + 4 态事件信号）。"
                    "只负责 0.5–5s 短时动态安全博弈、局部绕行与状态信号上报。\n"
                    '只回复 1 行紧凑 JSON: {"act":"...","pace":"...","signal":"...","signal_note":"","reason":"short"}\n'
                    f"- act ({dirs_str}): CONT=保持 S2 主路径；HOLD=原地停稳；"
                    "8 平移方向相对车头朝向（FWD=0,DIAG_LEFT=+45,DIAG_RIGHT=-45,LEFT=+90,RIGHT=-90,"
                    "BACK_LEFT=+135,BACK_RIGHT=-135,BACK=180）；"
                    "TURN_LEFT=+45°/TURN_RIGHT=-45° 原地旋转观测（不平移）。\n"
                    f"- pace ({paces_str}): cautious=近人群低速短步；normal=常规巡航；urgent=快速短距离避让（底层按真实净空自动钳位）。\n"
                    f"- signal ({signals_str}): NONE=正常推进；"
                    "SUBGOAL_DONE=已到达子目标附近（普通航点距目标<=0.8m或到达语义目标安全停靠距离），通知慢脑平滑接力；"
                    "NEED_INSPECT=需慢脑精查目标；ANOMALY=仅限真实安全险情（人员跌倒/受伤/打斗/盗窃/烟火泄漏/物品倾倒），"
                    "严禁将静态墙、停放车辆、低净空、常规让行或卡滞标为 ANOMALY（保持 NONE 并用 act 避让绕行）。\n"
                    "- signal_note: <=32 ASCII 字符（无则 \"\"）；reason: <=32 ASCII 字符短因。\n"
                    f"NAVIGATION_REDLINES:\n{redline_block}\n"
                    f"FLOOR_TOPOLOGY:\n{topo_text}"
                )
            else:
                self._cached_prefix_a = (
                    "你是具身导航 Layer 1 异步战术快选器。只能从以下预设预案中选择一项，"
                    "或输出 ESCALATE_SLOW 唤醒慢脑。\n"
                    '只回复 1 行紧凑 JSON: {"playbook_id":"<ID>","risk":0..3,'
                    '"target_id":null|"<ID>","reason_code":"<ASCII<=12>"}\n'
                    f"{_format_playbook_catalog(self.playbooks)}\n"
                    f"NAVIGATION_REDLINES:\n{redline_block}\n"
                    f"FLOOR_TOPOLOGY:\n{topo_text}"
                )
            self._cached_prefix_a_key = a_key

        rev = int(prefix_revision)
        submap_text = _compact_json_block(submap_summary)
        if isinstance(intent_context, S1IntentContext):
            intent_text = _compact_json_block(intent_context.to_dict(), default="")
        elif isinstance(intent_context, Mapping):
            intent_text = _compact_json_block(dict(intent_context), default="")
        else:
            intent_text = ""
        b_key = (rev, submap_text, intent_text)
        if self._cached_prefix_b_key != b_key or not self._cached_prefix_b_text:
            body_parts = [f"[PREFIX_B rev={rev}]\n{submap_text}"]
            if intent_text:
                body_parts.append(f"INTENT_CONTEXT:\n{intent_text}")
            self._cached_prefix_b_text = "\n".join(body_parts)
            self._cached_prefix_b_key = b_key

        imgs = tuple(str(p) for p in prefix_b_images)
        if len(imgs) > 4:
            raise ValueError(f"prefix_b_images 最多允许 4 张图，实际为 {len(imgs)}")

        eff_dt = (
            float(delta_time_s)
            if delta_time_s is not None
            else (probe_signal.delta_time_s if probe_signal is not None else 0.0)
        )
        eff_dp = (
            float(delta_translation_m)
            if delta_translation_m is not None
            else (probe_signal.delta_translation_m if probe_signal is not None else 0.0)
        )
        tail_payload: dict[str, Any] = {
            "delta_t_s": round(eff_dt, 3),
            "delta_p_m": round(eff_dp, 3),
        }
        if delta_pose_xyz is not None and len(delta_pose_xyz) >= 3:
            tail_payload["delta_xyz_m"] = [round(float(v), 3) for v in delta_pose_xyz[:3]]
        if probe_signal is not None:
            tail_payload["fast_probe"] = probe_signal.to_dict()
        if track_deltas:
            tail_payload["track_deltas"] = [
                _normalize_track_delta(item) for item in list(track_deltas)[:12]
            ]
        if action_progress is not None:
            tail_payload["action_progress"] = (
                dict(action_progress) if isinstance(action_progress, Mapping) else str(action_progress)
            )
        if robot_state is not None:
            tail_payload["robot_state"] = str(robot_state)
        if current_goal_rel_m is not None and len(current_goal_rel_m) >= 2:
            tail_payload["current_goal_rel_m"] = [round(float(v), 2) for v in current_goal_rel_m[:3]]
        if action_feasibility is not None:
            tail_payload["action_feasibility"] = _compact_action_feasibility(action_feasibility)
        else:
            if sector_clearance_m is not None:
                tail_payload["sector_clearance_m"] = {
                    str(k): (round(float(v), 2) if v is not None else None)
                    for k, v in sector_clearance_m.items()
                }
            if sector8_clearance_m is not None:
                tail_payload["sector8_clearance_m"] = {
                    str(k): (round(float(v), 2) if v is not None else None)
                    for k, v in sector8_clearance_m.items()
                }
        if mode_progress is not None:
            tail_payload["mode_progress"] = {
                str(k): (round(v, 2) if isinstance(v, float) else v)
                for k, v in mode_progress.items()
            }
        if stamp_ns is not None:
            tail_payload["stamp_ns"] = int(stamp_ns)
        delta_text = json.dumps(
            tail_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

        return ThreeSegmentContextBundle(
            prefix_a_frozen=self._cached_prefix_a,
            prefix_b_warm=self._cached_prefix_b_text,
            prefix_b_images=imgs,
            delta_tail_text=delta_text,
            delta_tail_image=str(delta_tail_image) if delta_tail_image is not None else None,
            prefix_revision=rev,
        )

    def build_messages(
        self,
        bundle: ThreeSegmentContextBundle,
        *,
        supports_vision: bool = True,
        allowed_image_roots: Iterable[str | Path] | None = None,
    ) -> list[dict[str, Any]]:
        """将三段式上下文包转换为前缀缓存友好的 OpenAI Chat 消息列表。"""
        saved_roots = self.allowed_image_roots
        if allowed_image_roots is not None:
            self.allowed_image_roots = tuple(Path(r) for r in allowed_image_roots)
        try:
            prefix_b_parts: list[dict[str, Any]] = []
            if supports_vision:
                for img_path in bundle.prefix_b_images:
                    part = self._encode_cached_image(img_path, cacheable=True)
                    if part is not None:
                        prefix_b_parts.append(part)

            prefix_b_text = bundle.prefix_b_warm or f"[PREFIX_B rev={bundle.prefix_revision}]"
            if prefix_b_parts:
                prefix_b_content: Any = [{"type": "text", "text": prefix_b_text}, *prefix_b_parts]
            else:
                prefix_b_content = prefix_b_text

            delta_parts: list[dict[str, Any]] = []
            if supports_vision and bundle.delta_tail_image is not None:
                part = self._encode_cached_image(
                    bundle.delta_tail_image,
                    cacheable=False,
                    detail=self.delta_image_detail,
                )
                if part is not None:
                    delta_parts.append(part)

            if delta_parts:
                delta_content: Any = [{"type": "text", "text": bundle.delta_tail_text}, *delta_parts]
            else:
                delta_content = bundle.delta_tail_text

            prefix_chars = len(bundle.prefix_a_frozen) + len(prefix_b_text)
            total_chars = max(1, prefix_chars + len(bundle.delta_tail_text))
            self.last_prefix_stats = {
                "prefix_revision": bundle.prefix_revision,
                "prefix_a_chars": len(bundle.prefix_a_frozen),
                "prefix_b_chars": len(prefix_b_text),
                "delta_chars": len(bundle.delta_tail_text),
                "prefix_b_image_count": len(prefix_b_parts),
                "has_delta_image": bool(delta_parts),
                "estimated_prefix_ratio": round(prefix_chars / total_chars, 4),
            }

            return [
                {"role": "system", "content": bundle.prefix_a_frozen},
                {"role": "user", "content": prefix_b_content},
                {"role": "user", "content": delta_content},
            ]
        finally:
            self.allowed_image_roots = saved_roots


def parse_fast_selector_verdict(
    raw_text: str | None,
    *,
    playbooks: Mapping[str, TacticalPlaybook] = DEFAULT_TACTICAL_PLAYBOOKS,
    fallback_playbook_id: str = "NOOP",
    latency_ms: float = 0.0,
    action_epoch: int = 0,
    state_epoch: int = 0,
    frame_seq: int = 0,
    capture_time_s: float = 0.0,
) -> FastSelectorVerdict:
    """解析 Layer 1 快选输出；异常或未知预案安全回退为 `NOOP` 或 `CONT`。"""
    norm_fallback = str(fallback_playbook_id or "NOOP").strip().upper()
    if norm_fallback not in ("NOOP", "CONT") and norm_fallback not in playbooks:
        norm_fallback = "NOOP"
    eff_latency = float(latency_ms) if math.isfinite(float(latency_ms)) else 0.0
    eff_capture = float(capture_time_s) if math.isfinite(float(capture_time_s)) else 0.0

    def _fallback(reason: str) -> FastSelectorVerdict:
        return FastSelectorVerdict(
            playbook_id=norm_fallback,
            risk=0,
            target_id=None,
            reason_code=reason,
            action_epoch=int(action_epoch),
            state_epoch=int(state_epoch),
            frame_seq=int(frame_seq),
            capture_time_s=eff_capture,
            latency_ms=eff_latency,
            escalate=False,
        )

    if not isinstance(raw_text, str) or not raw_text.strip():
        return _fallback("empty_response")

    obj = _extract_json_object(raw_text)
    if obj is None:
        return _fallback("malformed_json")

    if ("playbook_id" in obj or "playbook" in obj) and "act" in obj:
        return _fallback("mixed_protocol")

    raw_id = obj.get("playbook_id")
    if raw_id is None:
        raw_id = obj.get("playbook")
    raw_dir = obj.get("act")

    # 跨协议公共字段严格校验：escalate / pace / signal 在新旧两种协议中均须合法
    parsed_escalate = False
    if "escalate" in obj:
        esc_ok, parsed_escalate = _parse_strict_bool(obj["escalate"])
        if not esc_ok:
            return _fallback("invalid_escalate_type")

    pace_norm = "normal"
    if "pace" in obj:
        raw_pace = obj["pace"]
        if not isinstance(raw_pace, str):
            return _fallback(f"invalid_pace:{raw_pace}")
        pace_cand = raw_pace.strip().lower()
        if pace_cand not in VALID_PACES:
            return _fallback(f"invalid_pace:{raw_pace}")
        pace_norm = pace_cand

    sig_norm = "NONE"
    if "signal" in obj:
        raw_sig = obj["signal"]
        if not isinstance(raw_sig, str):
            return _fallback(f"invalid_signal:{raw_sig}")
        sig_cand = raw_sig.strip().upper()
        if sig_cand not in VALID_S1_SIGNALS:
            return _fallback(f"invalid_signal:{raw_sig}")
        sig_norm = sig_cand

    raw_sig_note = obj.get("signal_note")
    sig_note = str(raw_sig_note).strip()[:32] if raw_sig_note is not None else ""

    # 新版 12 动作 + 节奏 + 4 态信号协议优先判定（当不含 playbook_id 且 act 命中 DIRECTION_ACTIONS）
    if raw_id is None and raw_dir is not None:
        dir_cand = str(raw_dir or "").strip().upper()
        if dir_cand in DIRECTION_ACTIONS:
            escalate = bool(parsed_escalate or sig_norm != "NONE")
            mapped_pb = _DIRECTION_TO_LEGACY_PLAYBOOK.get(dir_cand, "HOLD_WAIT")
            if mapped_pb not in playbooks:
                mapped_pb = norm_fallback
            default_risk = 0 if dir_cand in ("CONT", "FWD") else (2 if escalate else 1)
            raw_risk = obj.get("risk", default_risk)
            try:
                risk_val = int(raw_risk) if not isinstance(raw_risk, bool) else default_risk
            except (TypeError, ValueError):
                risk_val = default_risk
            risk_val = max(0, min(3, risk_val))
            raw_target = obj.get("target_id")
            target_id = (
                raw_target.strip()
                if isinstance(raw_target, str) and raw_target.strip()
                else None
            )
            reason_code = str(obj.get("reason_code") or obj.get("reason") or "").strip()[:64]
            return FastSelectorVerdict(
                playbook_id=mapped_pb,
                risk=risk_val,
                target_id=target_id,
                reason_code=reason_code,
                action_epoch=int(action_epoch),
                state_epoch=int(state_epoch),
                frame_seq=int(frame_seq),
                capture_time_s=eff_capture,
                latency_ms=eff_latency,
                escalate=escalate,
                pace=pace_norm,
                direction_act=dir_cand,
                signal=sig_norm,
                signal_note=sig_note,
            )
        raw_id = raw_dir

    pb_id = str(raw_id or "").strip().upper()
    if pb_id == "ESCALATE_SLOW_BRAIN" and "ESCALATE_SLOW" in playbooks and pb_id not in playbooks:
        pb_id = "ESCALATE_SLOW"
    if not pb_id or pb_id not in playbooks:
        return _fallback(f"unknown_playbook:{pb_id or 'missing'}")

    raw_risk = obj.get("risk", 0)
    try:
        risk_val = int(raw_risk) if not isinstance(raw_risk, bool) else 0
    except (TypeError, ValueError):
        risk_val = 0
    risk_val = max(0, min(3, risk_val))

    raw_target = obj.get("target_id")
    target_id = (
        raw_target.strip()
        if isinstance(raw_target, str) and raw_target.strip()
        else None
    )
    reason_code = str(obj.get("reason_code") or obj.get("reason") or "").strip()[:64]
    escalate = (pb_id == "ESCALATE_SLOW") or parsed_escalate or (sig_norm != "NONE")

    return FastSelectorVerdict(
        playbook_id=pb_id,
        risk=risk_val,
        target_id=target_id,
        reason_code=reason_code,
        action_epoch=int(action_epoch),
        state_epoch=int(state_epoch),
        frame_seq=int(frame_seq),
        capture_time_s=eff_capture,
        latency_ms=eff_latency,
        escalate=escalate,
        pace=pace_norm,
        signal=sig_norm,
        signal_note=sig_note,
    )


__all__ = [
    "ThreeSegmentContextBuilder",
    "parse_fast_selector_verdict",
]
