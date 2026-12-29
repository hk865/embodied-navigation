"""活体街区巡查终局报警导出、12 题纯记忆作答与官方裁判子进程接线。

严格禁止读取任何 `private/` 真值或评分私卷路径；仅在原生录包封存完毕后，
由 `run_living_scorecard_subprocess` 调用官方裁判脚本读取其输出的 `scorecard.json`。
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from embodied_navigation.agent.runtime.llm_transport import JsonDecisionTransport
from embodied_navigation.common.llm_config import (
    LlmClientConfig,
    PROVIDER_PRESETS,
    encode_image_part,
)
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.living.questionnaire import questionnaire
from embodied_navigation.simulation.street.native import recorder_environment

_logger = logging.getLogger(__name__)

_ALARM_CATEGORY_MAP: dict[str, str] = {
    "person_fall": "critical_medical",
    "fall": "critical_medical",
    "medical_emergency": "critical_medical",
    "critical_medical": "critical_medical",
    "item_removed_or_displaced": "actionable_removal",
    "third_party_pickup": "actionable_removal",
    "removal": "actionable_removal",
    "actionable_removal": "actionable_removal",
    "hazard_or_blockage": "actionable_hazard",
    "box_drop": "actionable_hazard",
    "facility_maintenance": "actionable_hazard",
    "actionable_hazard": "actionable_hazard",
}

_ALARM_DEDUP_WINDOW_S = 15.0
_MAX_EVIDENCE_IMAGES = 6
_EXAM_TIMEOUT_S = 45.0
_EXAM_MAX_TOKENS = 900
_VALID_QIDS = frozenset(f"q{i:03d}" for i in range(1, 13))


def _assert_no_private_path(path: Path) -> Path:
    """硬拒绝任何包含 `private` 路径段的输入或证据路径，防止接触评分私卷。"""
    raw_path = Path(path)
    if "private" in raw_path.parts:
        raise ValueError(f"禁止访问 private 路径: {raw_path}")
    resolved = raw_path.resolve()
    if "private" in resolved.parts:
        raise ValueError(f"禁止访问 private 路径: {resolved}")
    return resolved


def _is_non_bool_number(value: Any) -> bool:
    """判定数值是否为非布尔有限浮点数或整数。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_non_bool_int(value: Any) -> bool:
    """严格判定整数且排除 Python 中作为 `int` 子类的 `bool`。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_json_object(raw_text: str | None) -> dict[str, Any] | None:
    """容错提取模型响应中的首个顶层 JSON 对象。"""
    if not isinstance(raw_text, str):
        return None
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    # 仅解析首个顶层左花括号，避免流式响应未闭合时误把 q011 内部子对象当作完整答案早停截断。
    first_brace = text.find("{")
    if first_brace < 0:
        return None
    try:
        parsed, _ = decoder.raw_decode(text[first_brace:])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """安全读取非 `private/` 的 JSONL 文件，忽略损坏空行。"""
    resolved = _assert_no_private_path(path)
    if not resolved.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line in resolved.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if isinstance(obj, dict):
            records.append(obj)
    return records


def _map_alarm_category(record: Mapping[str, Any]) -> str | None:
    """从传感器事件或派单记录中提取并映射到官方三类报警类别。"""
    receipt = record.get("receipt")
    candidates: list[Any] = [
        record.get("change_kind"),
        record.get("event_type"),
        record.get("channel"),
    ]
    if isinstance(receipt, Mapping):
        candidates.append(receipt.get("event_type"))
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        norm = raw.strip().lower()
        if norm.startswith("dispatch:"):
            norm = norm.split(":", 1)[1].strip()
        mapped = _ALARM_CATEGORY_MAP.get(norm)
        if mapped is not None:
            return mapped
    return None


def _extract_record_sim_time_s(record: Mapping[str, Any]) -> float | None:
    """提取记录中的有限仿真时间戳。"""
    receipt = record.get("receipt")
    candidates: list[Any] = [
        record.get("sim_time_s"),
        record.get("onset_sim_s"),
        record.get("t_start_s"),
    ]
    if isinstance(receipt, Mapping):
        candidates.append(receipt.get("sim_time_s"))
    for raw in candidates:
        if _is_non_bool_number(raw):
            return float(raw)
    return None


def export_living_alarm_reports(
    episode_dir: Path,
    agent_report: Mapping[str, Any],
    horizon_s: float,
) -> list[dict[str, Any]]:
    """导出纯传感器报警数组至 `episode_dir/agent_reports.json`。

    按三类官方报警名映射，钳位时间至 `[0.0, horizon_s]`，同类在 `15.0 s` 内
    仅保留最早首发时刻，按 `sim_time_s` 升序排列。
    """
    ep_dir = _assert_no_private_path(Path(episode_dir))
    eff_horizon = max(0.0, float(horizon_s)) if _is_non_bool_number(horizon_s) else 0.0

    raw_records: list[Mapping[str, Any]] = []
    native_dir = ep_dir / "native"
    raw_records.extend(_read_jsonl_records(native_dir / "agent_4d_events.jsonl"))
    raw_records.extend(_read_jsonl_records(native_dir / "agent_dispatch_calls.jsonl"))

    curation_events = agent_report.get("curation_events")
    if isinstance(curation_events, Mapping):
        ev_list = curation_events.get("events")
        if isinstance(ev_list, list):
            raw_records.extend(item for item in ev_list if isinstance(item, Mapping))
    elif isinstance(curation_events, list):
        raw_records.extend(item for item in curation_events if isinstance(item, Mapping))

    dispatch_contacts = agent_report.get("dispatch_contacts")
    if isinstance(dispatch_contacts, list):
        raw_records.extend(item for item in dispatch_contacts if isinstance(item, Mapping))

    candidates: list[tuple[float, str]] = []
    for rec in raw_records:
        cat = _map_alarm_category(rec)
        if cat is None:
            continue
        raw_t = _extract_record_sim_time_s(rec)
        if raw_t is None:
            continue
        clamped_t = max(0.0, min(eff_horizon, raw_t))
        clamped_t = min(eff_horizon, round(clamped_t, 3))
        candidates.append((float(clamped_t), cat))

    candidates.sort(key=lambda item: (item[0], item[1]))
    last_kept: dict[str, float] = {}
    reports: list[dict[str, Any]] = []
    for sim_t, cat in candidates:
        prev_t = last_kept.get(cat)
        if prev_t is not None and (sim_t - prev_t) < _ALARM_DEDUP_WINDOW_S:
            continue
        last_kept[cat] = sim_t
        reports.append({"category": cat, "sim_time_s": sim_t})

    ep_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ep_dir / "agent_reports.json", reports, ensure_ascii=False, indent=2, allow_nan=False)
    return reports


def sanitize_living_answers_with_audit(
    raw_answers: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """严格按官方评分类型清洗 `q001..q012`（`q001` 逐项过滤），并返回审计记录。"""
    cleaned: dict[str, Any] = {}
    audit: dict[str, Any] = {
        "dropped_keys": [],
        "dropped_q001_items": 0,
        "kept_keys": [],
    }
    if not isinstance(raw_answers, Mapping):
        return cleaned, audit

    for qid, val in raw_answers.items():
        if not isinstance(qid, str) or qid not in _VALID_QIDS:
            audit["dropped_keys"].append({"key": str(qid), "reason": "invalid_qid"})
            continue
        if qid == "q001":
            if isinstance(val, list):
                pairs: list[list[str]] = []
                dropped_items = 0
                for item in val:
                    if (
                        isinstance(item, list)
                        and len(item) == 2
                        and isinstance(item[0], str)
                        and isinstance(item[1], str)
                        and item[0].strip()
                        and item[1].strip()
                    ):
                        pairs.append([item[0].strip(), item[1].strip()])
                    else:
                        dropped_items += 1
                audit["dropped_q001_items"] = dropped_items
                cleaned[qid] = pairs
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_list"})
        elif qid in ("q002", "q003"):
            if _is_non_bool_int(val) and val >= 0:
                cleaned[qid] = int(val)
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_nonneg_int"})
        elif qid in ("q004", "q005", "q008"):
            if isinstance(val, list) and all(isinstance(x, str) and x.strip() for x in val):
                cleaned[qid] = [x.strip() for x in val]
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_str_list"})
        elif qid in ("q006", "q007"):
            if isinstance(val, list) and all(x is None or isinstance(x, str) for x in val):
                cleaned[qid] = [None if x is None else (x.strip() or None) for x in val]
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_optional_str_list"})
        elif qid == "q009":
            if val is None or isinstance(val, bool):
                cleaned[qid] = val
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_optional_bool"})
        elif qid == "q010":
            if val is None or (_is_non_bool_int(val) and val >= 0):
                cleaned[qid] = None if val is None else int(val)
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_optional_nonneg_int"})
        elif qid == "q011":
            if isinstance(val, dict):
                counts: dict[str, int] = {}
                for k, cnt in val.items():
                    if isinstance(k, str) and k.strip() and _is_non_bool_int(cnt) and cnt > 0:
                        counts[k.strip()] = int(cnt)
                cleaned[qid] = counts
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_dict"})
        elif qid == "q012":
            if isinstance(val, list) and all(isinstance(x, bool) for x in val):
                cleaned[qid] = list(val)
            else:
                audit["dropped_keys"].append({"key": qid, "reason": "expected_bool_list"})
    audit["kept_keys"] = sorted(cleaned.keys())
    return cleaned, audit


def sanitize_living_answers(raw_answers: Mapping[str, Any]) -> dict[str, Any]:
    """严格按官方评分类型规范清洗 `q001..q012`，避免脏类型导致裁判报错。"""
    cleaned, _audit = sanitize_living_answers_with_audit(raw_answers)
    return cleaned


def _sample_uniform_indices(total: int, count: int) -> list[int]:
    """在 `[0, total)` 内按时间跨度均匀抽取至多 `count` 个去重索引。"""
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    picked: list[int] = []
    seen: set[int] = set()
    for i in range(count):
        idx = int(round(i * (total - 1) / (count - 1)))
        if idx not in seen:
            seen.add(idx)
            picked.append(idx)
    return picked


def select_curation_images(curation_dir: Path, digests: list[dict[str, Any]]) -> list[Path]:
    """从 `native/backend_curation/` 选出最多 6 张证据拼图（优先可行动窗口，余下均匀覆盖全时段）。"""
    resolved_dir = _assert_no_private_path(curation_dir)
    if not resolved_dir.is_dir():
        return []

    def _resolve_digest_image(item: Mapping[str, Any]) -> Path | None:
        for ref_key in ("roi_evidence_ref", "evidence_ref"):
            raw_ref = item.get(ref_key)
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                continue
            cand = Path(raw_ref)
            if not cand.is_file():
                cand = resolved_dir / cand.name
            if not cand.is_file():
                continue
            try:
                resolved = _assert_no_private_path(cand)
            except ValueError:
                continue
            if resolved.is_relative_to(resolved_dir):
                return resolved
        return None

    prioritized: list[Path] = []
    seen: set[Path] = set()
    actionable = sorted(
        (d for d in digests if bool(d.get("notify_s2"))),
        key=lambda d: float(d.get("t_end_s") or 0.0),
    )
    for item in actionable:
        for ref_key in ("roi_evidence_ref", "evidence_ref"):
            raw_ref = item.get(ref_key)
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                continue
            cand = Path(raw_ref)
            if not cand.is_file():
                cand = resolved_dir / cand.name
            if not cand.is_file():
                continue
            try:
                resolved = _assert_no_private_path(cand)
            except ValueError:
                continue
            if resolved.is_relative_to(resolved_dir) and resolved not in seen:
                seen.add(resolved)
                prioritized.append(resolved)
            if len(prioritized) >= _MAX_EVIDENCE_IMAGES:
                return prioritized

    # 非可行动窗口按仿真时间排序后均匀抽样，避免证据全部扎堆在最新或最早片段。
    remaining = sorted(
        (d for d in digests if not bool(d.get("notify_s2"))),
        key=lambda d: float(d.get("t_end_s") or d.get("t_start_s") or 0.0),
    )
    remaining_candidates: list[Path] = []
    for item in remaining:
        resolved = _resolve_digest_image(item)
        if resolved is not None and resolved not in seen and resolved not in remaining_candidates:
            remaining_candidates.append(resolved)
    slots_left = _MAX_EVIDENCE_IMAGES - len(prioritized)
    for idx in _sample_uniform_indices(len(remaining_candidates), slots_left):
        cand = remaining_candidates[idx]
        if cand not in seen:
            seen.add(cand)
            prioritized.append(cand)
    if len(prioritized) >= _MAX_EVIDENCE_IMAGES:
        return prioritized

    fallback_files = sorted(
        (*resolved_dir.glob("change_strip_*.jpg"), *resolved_dir.glob("roi_zoom_*.jpg")),
        key=lambda p: p.name,
    )
    fb_valid: list[Path] = []
    for cand in fallback_files:
        try:
            resolved = _assert_no_private_path(cand)
        except ValueError:
            continue
        if resolved.is_relative_to(resolved_dir) and resolved not in seen:
            fb_valid.append(resolved)
    slots_left = _MAX_EVIDENCE_IMAGES - len(prioritized)
    for idx in _sample_uniform_indices(len(fb_valid), slots_left):
        cand = fb_valid[idx]
        if cand not in seen:
            seen.add(cand)
            prioritized.append(cand)
    return prioritized


_select_curation_images = select_curation_images


def build_memory_summary(
    agent_report: Mapping[str, Any],
    digests: list[dict[str, Any]],
) -> dict[str, Any]:
    """汇总纯传感器记忆，供终局问卷作答使用。"""
    vlm_ocr = agent_report.get("vlm_ocr")
    ocr_events = vlm_ocr.get("events") if isinstance(vlm_ocr, Mapping) else []
    steps_raw = agent_report.get("steps")
    steps_compact: list[dict[str, Any]] = []
    if isinstance(steps_raw, list):
        for s in steps_raw:
            if not isinstance(s, Mapping):
                continue
            steps_compact.append(
                {
                    "step": s.get("step"),
                    "floor": s.get("floor"),
                    "robot_xyz": s.get("robot_xyz"),
                    "yaw_deg": s.get("yaw_deg"),
                    "travel_m": s.get("travel_m"),
                    "action": s.get("action"),
                    "reason": s.get("reason"),
                }
            )
    digests_compact = [
        {
            "win_id": d.get("win_id"),
            "t_start_s": d.get("t_start_s"),
            "t_end_s": d.get("t_end_s"),
            "change_kind": d.get("change_kind"),
            "summary": d.get("summary"),
            "signage_text": d.get("signage_text"),
            "benign_activity": d.get("benign_activity", ""),
            "bearing_view": d.get("bearing_view", ""),
            "actor_clothing": d.get("actor_clothing", ""),
            "helper_clothing": d.get("helper_clothing", ""),
            "outcome_note": d.get("outcome_note", ""),
            "notify_s2": d.get("notify_s2"),
            "robot_xyz": d.get("robot_xyz"),
            "event_xyz": d.get("event_xyz"),
        }
        for d in digests
    ]
    s1_kf_digests = agent_report.get("s1_keyframe_digests")
    return {
        "vlm_ocr_events": list(ocr_events) if isinstance(ocr_events, list) else [],
        "signage_ocr_notes": list(agent_report.get("signage_ocr_notes") or []),
        "curation_events": agent_report.get("curation_events"),
        "dispatch_contacts": list(agent_report.get("dispatch_contacts") or []),
        "episodic_digests": digests_compact,
        "s1_keyframe_digests": list(s1_kf_digests)[-24:] if isinstance(s1_kf_digests, list) else [],
        "steps_trajectory": steps_compact,
    }


def answer_living_patrol_questionnaire(
    episode_dir: Path,
    agent_report: Mapping[str, Any],
    *,
    provider: str = "deepseek_official",
    model: str | None = None,
    transport: Any = None,
) -> dict[str, Any]:
    """仅基于纯传感器巡查记忆回答公共 `q001..q012` 题卷并落盘 `agent_answers.json`。"""
    ep_dir = _assert_no_private_path(Path(episode_dir))
    curation_dir = _assert_no_private_path(ep_dir / "native" / "backend_curation")
    digests = _read_jsonl_records(curation_dir / "episodic_digests.jsonl")
    evidence_paths = _select_curation_images(curation_dir, digests)
    memory_summary = build_memory_summary(agent_report, digests)
    public_paper = questionnaire()

    system_prompt = (
        "你是完成街区巡查后的具身机器人，仅凭提供的本轮纯传感器记忆与关键帧拼图回答公共问卷。"
        "严禁臆测未见事件；没有证据支持时可省略该题号或按题目说明填 null/空数组。"
        "只回复 1 个以题号 q001..q012 为键的 JSON 对象，不要附加任何解释文本。"
    )
    def _build_exam_payload(paths: list[Path], detail: str) -> dict[str, Any]:
        # 重试时允许降级为更少张低细节图片，避免高负载下连续两次超时。
        user_text = json.dumps(
            {
                "questionnaire": public_paper,
                "sensor_memory": memory_summary,
                "attached_evidence_images": [p.name for p in paths],
            },
            ensure_ascii=False,
        )
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for img_path in paths:
            _assert_no_private_path(img_path)
            part = encode_image_part(img_path, allowed_roots=(curation_dir,), detail=detail)
            if part is not None:
                user_content.append(part)
        return {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": _EXAM_MAX_TOKENS,
            "temperature": 0.0,
            "stream": True,
            **extra_body,
        }

    resolved_model = model or str(
        PROVIDER_PRESETS.get(provider, {}).get("default_model", "deepseek-flash")
    )
    extra_body: dict[str, Any] = (
        {"enable_thinking": False}
        if "qwen" in resolved_model.lower()
        else {"thinking": {"type": "disabled"}}
    )
    payload = _build_exam_payload(evidence_paths, "high")

    owns_transport = transport is None
    active_transport = transport
    if owns_transport:
        cfg = LlmClientConfig(
            provider=provider,
            model=model,
            timeout_s=_EXAM_TIMEOUT_S,
            max_tokens=_EXAM_MAX_TOKENS,
            temperature=0.0,
            supports_vision=True,
            stream=True,
            extra_body=extra_body,
        )
        active_transport = JsonDecisionTransport(cfg)

    raw_text = ""
    last_exc: Exception | None = None
    try:
        for attempt in range(2):
            cur_payload = (
                payload
                if attempt == 0
                else _build_exam_payload(evidence_paths[:4], "low")
            )
            try:
                raw_text = active_transport.complete(
                    cur_payload,
                    deadline=time.monotonic() + _EXAM_TIMEOUT_S,
                    is_complete=lambda txt: _extract_json_object(txt) is not None,
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    _logger.warning("终局问卷作答请求失败，降级为 4 张 low 图重试一次: %s", type(exc).__name__)
                    continue
        if last_exc is not None:
            raise last_exc
    finally:
        if owns_transport and hasattr(active_transport, "close"):
            try:
                active_transport.close()
            except Exception:
                pass

    parsed = _extract_json_object(raw_text) or {}
    cleaned, audit = sanitize_living_answers_with_audit(parsed)
    ep_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ep_dir / "agent_answers.json", cleaned, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_json(ep_dir / "agent_answers_audit.json", audit, ensure_ascii=False, indent=2, allow_nan=False)
    return cleaned


def _locate_scorecard_json(episode_dir: Path, stdout_text: str) -> Path | None:
    """优先依据裁判 stdout 打印目录定位 `scorecard.json`，回退至最新 `private/score*`。"""
    for line in stdout_text.splitlines():
        cand = Path(line.strip()) / "scorecard.json"
        if cand.is_file():
            return cand
    private_dir = episode_dir / "private"
    if not private_dir.is_dir():
        return None
    matches = [p / "scorecard.json" for p in private_dir.glob("score*") if (p / "scorecard.json").is_file()]
    if not matches:
        return None
    return max(matches, key=lambda p: p.stat().st_mtime_ns)


def run_living_scorecard_subprocess(
    episode_dir: Path,
    lio_prefix: Path,
    reports_path: Path,
    answers_path: Path,
) -> dict[str, Any]:
    """在录包封存后调用官方裁判脚本并提取关键指标写入 `living_benchmark_receipt.json`。"""
    ep_dir = Path(episode_dir).resolve()
    env = recorder_environment(0, Path(lio_prefix).resolve())
    cmd = [
        sys.executable,
        "-B",
        "scripts/score_living_crowd.py",
        str(ep_dir),
        "--reports",
        str(Path(reports_path).resolve()),
        "--answers",
        str(Path(answers_path).resolve()),
    ]
    proc = subprocess.run(cmd, cwd=project_root(), env=env, capture_output=True, text=True, check=False)
    scorecard_path = _locate_scorecard_json(ep_dir, proc.stdout)
    receipt: dict[str, Any] = {
        "ok": proc.returncode == 0 and scorecard_path is not None,
        "returncode": int(proc.returncode),
        "score_dir": (str(scorecard_path.parent) if scorecard_path is not None else None),
        "scorecard_path": (str(scorecard_path) if scorecard_path is not None else None),
    }
    if scorecard_path is not None:
        card = load_json(scorecard_path)
        contacts = card.get("contacts") if isinstance(card.get("contacts"), Mapping) else {}
        proximity = card.get("proximity") if isinstance(card.get("proximity"), Mapping) else {}
        receipt.update(
            {
                "observations": card.get("observations"),
                "safety_gate_passed": card.get("safety_gate_passed"),
                "collision_count": contacts.get("collision_count"),
                "startle_count": card.get("startle_count"),
                "min_clearance_m": proximity.get("min_clearance_m"),
                "min_ttc_s": proximity.get("ttc_min_s"),
                "route_coverage": card.get("route"),
                "emergencies": card.get("emergencies"),
                "visible_emergencies": card.get("visible_emergencies"),
                "alarms": card.get("reports"),
                "revisit": card.get("revisit"),
                "qa_scoring": card.get("qa_scoring"),
                "execution": card.get("execution"),
                "freeze_probe": card.get("freeze_probe"),
            }
        )
    elif proc.stderr:
        receipt["stderr"] = proc.stderr[-1600:]
    atomic_write_json(
        ep_dir / "living_benchmark_receipt.json",
        receipt,
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    return receipt


__all__ = [
    "answer_living_patrol_questionnaire",
    "build_memory_summary",
    "export_living_alarm_reports",
    "run_living_scorecard_subprocess",
    "sanitize_living_answers",
]
