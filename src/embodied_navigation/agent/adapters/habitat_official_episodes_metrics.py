"""官方基准运行指标合并、分段 token 恢复、字段覆盖与成绩单汇总。"""

from __future__ import annotations

from dataclasses import asdict
import math
import threading
from typing import Any, Mapping, Sequence

from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import EXECUTOR_MODE
from embodied_navigation.agent.runtime.llm_transport import _is_same_model_family
from embodied_navigation.agent.runtime.types import AssistantTurn, TurnUsage
from embodied_navigation.agent.tools.observation_views import detect_ingest_parity_violation
from embodied_navigation.agent.tools.habitat_scorer import (
    BENCHMARK_PROFILES,
    DEFAULT_PARITY_COLUMNS,
    _is_transport_error_termination,
    aggregate_dual_gate_metadata,
    build_academic_protocol,
    build_dual_radius_summary,
    dual_gate_metadata,
    classify_scene_split,
    evaluate_subtask_parity,
    wilson_ci,
)


from .habitat_official_episodes_data import (
    OfficialEpisodeSpec,
    _DEFAULT_PARITY_PROFILE,
    _goal_input_error,
    normalize_benchmark_name,
)


def _normalize_goal_type_bucket(raw_goal_type: Any, *, default: str = "object") -> str:
    """将子任务目标模态归一化为标准统计桶（object / description / image / unknown）。"""
    norm = str(raw_goal_type or "").strip().lower()
    if not norm:
        return default
    if norm == "language":
        return "description"
    return norm


class _StrictSameModelChatClientProxy:
    """在官方严格同模型评测下为每会话客户端强制执行基于期望模型的逐轮响应身份校验。"""

    def __init__(self, inner: Any, *, expected_model: str) -> None:
        self._inner = inner
        self.expected_model = str(expected_model or "").strip()
        self._lock = threading.Lock()
        self._extra_failures: dict[str, int] = {}

    def complete_turn(self, messages: list[dict[str, Any]], tools: Sequence[Any]) -> AssistantTurn:
        turn = self._inner.complete_turn(messages, tools)
        if not isinstance(turn, AssistantTurn):
            # 拒绝非 AssistantTurn 的非规范回执，防止兼容对象绕过严格同模型校验交付工具调用
            raw_served = str(
                getattr(turn, "model_used", "")
                or getattr(turn, "model", "")
                or ""
            ).strip()
            err_msg = (
                f"cross_model_response_mismatch:invalid_turn_type={type(turn).__name__}"
                f":requested={self.expected_model}:served={raw_served}"
            )
            with self._lock:
                self._extra_failures[err_msg] = int(self._extra_failures.get(err_msg, 0)) + 1
            return AssistantTurn(
                content="",
                reasoning_content="",
                tool_calls=(),
                usage=TurnUsage(),
                fallback=True,
                error_reason=err_msg,
                provider_used=str(getattr(turn, "provider_used", "") or ""),
                model_used=raw_served,
            )
        if turn.fallback:
            return turn
        served = str(turn.model_used or "").strip()
        if not served:
            # 缺报模型身份按既定策略允许继续，由运行时与传输层单独记入 served_model_missing_turns
            return turn
        if self.expected_model and not _is_same_model_family(self.expected_model, served):
            err_msg = (
                f"cross_model_response_mismatch:requested={self.expected_model}:served={served}"
            )
            with self._lock:
                self._extra_failures[err_msg] = int(self._extra_failures.get(err_msg, 0)) + 1
            return AssistantTurn(
                content="",
                reasoning_content="",
                tool_calls=(),
                usage=turn.usage,
                fallback=True,
                error_reason=err_msg,
                provider_used=turn.provider_used,
                model_used=served,
            )
        return turn

    @property
    def attempt_failures_by_error(self) -> dict[str, int]:
        merged: dict[str, int] = {}
        raw = getattr(self._inner, "attempt_failures_by_error", None)
        if isinstance(raw, Mapping):
            for k, v in raw.items():
                if not isinstance(v, bool) and isinstance(v, (int, float)):
                    merged[str(k)] = int(v)
        with self._lock:
            for k, v in self._extra_failures.items():
                merged[k] = int(merged.get(k, 0)) + int(v)
        return merged

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


_TRACKED_RUNTIME_COVERAGE_FIELDS: tuple[str, ...] = (
    "provider_counts",
    "model_counts",
    "served_model_missing_turns",
    "fallback_empty_turns",
    "transport_retry_count",
    "client_physical_requests",
    "effective_turns",
    "total_attempts",
    "llm_latency_ms_total",
    "tool_latency_ms_total",
    "total_prompt_tokens",
)


def _compute_raw_field_presence(
    raw_rm: Mapping[str, Any],
    subtasks: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """在落盘补零前记录各指标字段的原始来源状态（episode / all_subtasks / partial_subtasks / missing）。"""
    existing = raw_rm.get("raw_field_presence")
    if isinstance(existing, Mapping):
        return {
            str(k): str(v)
            for k, v in existing.items()
            if str(k) in _TRACKED_RUNTIME_COVERAGE_FIELDS
        }
    sub_maps = [s for s in subtasks if isinstance(s, Mapping)]
    presence: dict[str, str] = {}
    for field_name in _TRACKED_RUNTIME_COVERAGE_FIELDS:
        if field_name in raw_rm:
            presence[field_name] = "episode"
            continue
        if not sub_maps:
            presence[field_name] = "missing"
            continue
        present_subs = sum(
            1
            for s in sub_maps
            if (isinstance(s.get("runtime_metrics"), Mapping) and field_name in s["runtime_metrics"])
            or (isinstance(s.get("context_metrics"), Mapping) and field_name in s["context_metrics"])
        )
        if present_subs == len(sub_maps):
            presence[field_name] = "all_subtasks"
        elif present_subs > 0:
            presence[field_name] = "partial_subtasks"
        else:
            presence[field_name] = "missing"
    return presence


def _merge_runtime_metrics_from_episode(
    rep: Mapping[str, Any],
    subtasks: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """保留并补全 episode 级 ``runtime_metrics``，并在补零前记录原始逐字段覆盖状态。"""
    raw_rm = rep.get("runtime_metrics")
    raw_rm_map: Mapping[str, Any] = raw_rm if isinstance(raw_rm, Mapping) else {}
    raw_presence = _compute_raw_field_presence(raw_rm_map, subtasks)
    merged: dict[str, Any] = dict(raw_rm_map)
    merged["raw_field_presence"] = raw_presence

    def _sum_dict_from_subs(field_name: str) -> dict[str, int]:
        acc: dict[str, int] = {}
        for sub in subtasks:
            if not isinstance(sub, Mapping):
                continue
            src = sub.get("runtime_metrics")
            if not isinstance(src, Mapping) or field_name not in src:
                src = sub.get("context_metrics")
            if not isinstance(src, Mapping):
                continue
            raw_map = src.get(field_name)
            if isinstance(raw_map, Mapping):
                for k, v in raw_map.items():
                    ks = str(k).strip()
                    if ks:
                        acc[ks] = int(acc.get(ks, 0)) + int(v or 0)
        return acc

    def _sum_num_from_subs(field_name: str, *, as_float: bool = False) -> int | float:
        total = 0.0
        for sub in subtasks:
            if not isinstance(sub, Mapping):
                continue
            src = sub.get("runtime_metrics")
            if not isinstance(src, Mapping) or field_name not in src:
                src = sub.get("context_metrics")
            if not isinstance(src, Mapping):
                continue
            val = src.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                total += float(val)
        return round(total, 1) if as_float else int(round(total))

    # 解析请求模型（优先 runtime_metrics，其次 run_config.chat_configs[0] 或 planner_config）
    req_model = str(merged.get("requested_model") or "").strip()
    if not req_model:
        rc = rep.get("run_config")
        if isinstance(rc, Mapping):
            chat_cfgs = rc.get("chat_configs")
            if isinstance(chat_cfgs, list) and chat_cfgs and isinstance(chat_cfgs[0], Mapping):
                req_model = str(chat_cfgs[0].get("model") or "").strip()
            if not req_model and rc.get("requested_model"):
                req_model = str(rc.get("requested_model") or "").strip()
            if not req_model and rc.get("expected_model"):
                req_model = str(rc.get("expected_model") or "").strip()
            if not req_model and rc.get("model"):
                req_model = str(rc.get("model") or "").strip()
    if not req_model:
        pc = rep.get("planner_config")
        if isinstance(pc, Mapping) and pc.get("model"):
            req_model = str(pc.get("model") or "").strip()
    if not req_model:
        for sub in subtasks:
            if not isinstance(sub, Mapping):
                continue
            for src_key in ("runtime_metrics", "context_metrics"):
                src = sub.get(src_key)
                if isinstance(src, Mapping) and str(src.get("requested_model") or "").strip():
                    req_model = str(src["requested_model"]).strip()
                    break
            if req_model:
                break
    if req_model:
        merged["requested_model"] = req_model

    for map_key in ("provider_counts", "model_counts", "failed_attempt_counts"):
        existing_map = merged.get(map_key)
        if isinstance(existing_map, Mapping):
            merged[map_key] = {str(k): int(v or 0) for k, v in existing_map.items() if str(k).strip()}
        else:
            merged[map_key] = _sum_dict_from_subs(map_key)

    def _recover_context_int_from_subs(field_name: str) -> int:
        """按字段保留累计/增量来源语义从子任务恢复 token 与压缩计数。

        独立冷启动（``independent_cold_start`` 或 ``memory_carryover=False``）每子任务重建上下文，
        直接按子任务增量求和；顺序共享上下文下保留 ``context_metrics``（累计）与 ``runtime_metrics``（增量）
        双语义，支持纯累计、纯增量、混合来源（如题 1 累计 100 + 题 2 增量 150/累计 250 -> 250）与中途重置分段累加。
        """
        rc = rep.get("run_config")
        eval_mode = str(
            rep.get("eval_mode")
            or (rc.get("eval_mode") if isinstance(rc, Mapping) else "")
            or ""
        ).strip().lower()
        mem_carry = rep.get("memory_carryover")
        if mem_carry is None and isinstance(rc, Mapping):
            mem_carry = rc.get("memory_carryover")
        independent_ctx = (eval_mode == "independent_cold_start") or (mem_carry is False)

        def _extract_num(src: Any) -> float | None:
            if not isinstance(src, Mapping) or field_name not in src:
                return None
            val = src.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return float(val)
            return None

        sub_pairs: list[tuple[float | None, float | None]] = []
        for sub in subtasks:
            if not isinstance(sub, Mapping):
                continue
            delta_val = _extract_num(sub.get("runtime_metrics"))
            cum_val = _extract_num(sub.get("context_metrics"))
            if delta_val is not None or cum_val is not None:
                sub_pairs.append((delta_val, cum_val))
        if not sub_pairs:
            return 0
        if independent_ctx:
            return int(
                round(
                    sum(
                        (delta_val if delta_val is not None else float(cum_val or 0.0))
                        for delta_val, cum_val in sub_pairs
                    )
                )
            )
        # 分别维护已结束分段总量与当前分段累计下界，防止重置后累计被旧分段压制或被仅增量题漏判重置
        completed_segments_total = 0.0
        current_segment_total = 0.0
        has_segment_data = False
        for delta_val, cum_val in sub_pairs:
            if cum_val is not None:
                if has_segment_data and cum_val < current_segment_total:
                    # 检测到共享上下文重置：归档已结束旧分段总量，并以新分段累计值开启新段
                    completed_segments_total += current_segment_total
                    current_segment_total = cum_val
                else:
                    current_segment_total = max(
                        current_segment_total + (delta_val if delta_val is not None else 0.0),
                        cum_val,
                    )
                has_segment_data = True
            elif delta_val is not None:
                current_segment_total += delta_val
                has_segment_data = True
        return int(round(completed_segments_total + current_segment_total))

    for int_key in (
        "served_model_missing_turns",
        "fallback_empty_turns",
        "transport_retry_count",
        "client_same_route_retries",
        "runtime_transport_retries",
        "client_physical_requests",
        "effective_turns",
        "total_attempts",
        "provider_fallback_switches",
        "provider_fallback_served_turns",
    ):
        if int_key in merged and isinstance(merged[int_key], (int, float)) and not isinstance(merged[int_key], bool):
            merged[int_key] = int(merged[int_key])
        else:
            merged[int_key] = int(_sum_num_from_subs(int_key, as_float=False))

    # 补齐仅由子任务上报时的上下文 token 与压缩计数，确保 coverage 与聚合数值口径一致
    for ctx_int_key in (
        "total_prompt_tokens",
        "total_cached_tokens",
        "total_completion_tokens",
        "total_reasoning_tokens",
        "compactions_count",
        "image_offload_count",
    ):
        if (
            ctx_int_key in merged
            and isinstance(merged[ctx_int_key], (int, float))
            and not isinstance(merged[ctx_int_key], bool)
        ):
            merged[ctx_int_key] = int(merged[ctx_int_key])
        else:
            merged[ctx_int_key] = _recover_context_int_from_subs(ctx_int_key)

    for float_key in ("llm_latency_ms_total", "tool_latency_ms_total", "retry_backoff_ms_total"):
        if (
            float_key in merged
            and isinstance(merged[float_key], (int, float))
            and not isinstance(merged[float_key], bool)
            and math.isfinite(float(merged[float_key]))
        ):
            merged[float_key] = round(float(merged[float_key]), 1)
        else:
            merged[float_key] = float(_sum_num_from_subs(float_key, as_float=True))

    return merged


def _aggregate_runtime_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """跨全部 episode 记录聚合 ``runtime_metrics``，输出可审计的网关占比、跨模型污染、覆盖度与耗时账本。"""
    provider_counts: dict[str, int] = {}
    model_counts: dict[str, int] = {}
    failed_attempt_counts: dict[str, int] = {}
    requested_models: set[str] = set()
    cross_model_fallback_turns = 0
    token_metrics_missing_episodes = 0
    total_episodes = 0
    field_complete_counts: dict[str, int] = {k: 0 for k in _TRACKED_RUNTIME_COVERAGE_FIELDS}
    field_partial_counts: dict[str, int] = {k: 0 for k in _TRACKED_RUNTIME_COVERAGE_FIELDS}
    field_missing_counts: dict[str, int] = {k: 0 for k in _TRACKED_RUNTIME_COVERAGE_FIELDS}
    int_totals = {
        "served_model_missing_turns": 0,
        "fallback_empty_turns": 0,
        "transport_retry_count": 0,
        "client_same_route_retries": 0,
        "runtime_transport_retries": 0,
        "client_physical_requests": 0,
        "effective_turns": 0,
        "total_attempts": 0,
        "provider_fallback_switches": 0,
        "provider_fallback_served_turns": 0,
        "total_prompt_tokens": 0,
        "total_cached_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "compactions_count": 0,
        "image_offload_count": 0,
    }
    llm_latency_ms_total = 0.0
    tool_latency_ms_total = 0.0
    retry_backoff_ms_total = 0.0

    for rec in records:
        if not isinstance(rec, Mapping):
            continue
        total_episodes += 1
        sub_list = rec.get("subtasks") or ()
        rm = _merge_runtime_metrics_from_episode(rec, sub_list)
        raw_presence = rm.get("raw_field_presence") if isinstance(rm.get("raw_field_presence"), Mapping) else {}
        # 严格依据补零前保存的 raw_field_presence 统计逐字段完整/部分/缺失覆盖度
        for cf in _TRACKED_RUNTIME_COVERAGE_FIELDS:
            status = str(raw_presence.get(cf) or "missing")
            if status in ("episode", "all_subtasks"):
                field_complete_counts[cf] += 1
            elif status == "partial_subtasks":
                field_partial_counts[cf] += 1
            else:
                field_missing_counts[cf] += 1
        if str(raw_presence.get("total_prompt_tokens") or "missing") == "missing":
            token_metrics_missing_episodes += 1

        req_model = str(rm.get("requested_model") or "").strip()
        if req_model:
            requested_models.add(req_model)
        for k, v in (rm.get("provider_counts") or {}).items():
            provider_counts[str(k)] = int(provider_counts.get(str(k), 0)) + int(v or 0)
        for k, v in (rm.get("model_counts") or {}).items():
            cnt = int(v or 0)
            model_counts[str(k)] = int(model_counts.get(str(k), 0)) + cnt
            if req_model and cnt > 0 and not _is_same_model_family(req_model, str(k)):
                cross_model_fallback_turns += cnt
        for k, v in (rm.get("failed_attempt_counts") or {}).items():
            failed_attempt_counts[str(k)] = int(failed_attempt_counts.get(str(k), 0)) + int(v or 0)
        for key in int_totals:
            val = rm.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                int_totals[key] += int(val)
        for fk, target in (
            ("llm_latency_ms_total", "llm"),
            ("tool_latency_ms_total", "tool"),
            ("retry_backoff_ms_total", "backoff"),
        ):
            val = rm.get(fk)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                if target == "llm":
                    llm_latency_ms_total += float(val)
                elif target == "tool":
                    tool_latency_ms_total += float(val)
                else:
                    retry_backoff_ms_total += float(val)

    prov_total = sum(provider_counts.values())
    model_total = sum(model_counts.values())
    prompt_total = int_totals["total_prompt_tokens"]
    cache_hit_rate = (
        round(int_totals["total_cached_tokens"] / float(prompt_total), 4)
        if prompt_total > 0
        else 0.0
    )
    return {
        "requested_models": sorted(requested_models),
        "provider_counts": provider_counts,
        "provider_share": (
            {k: round(v / float(prov_total), 4) for k, v in sorted(provider_counts.items())}
            if prov_total > 0
            else {}
        ),
        "model_counts": model_counts,
        "model_share": (
            {k: round(v / float(model_total), 4) for k, v in sorted(model_counts.items())}
            if model_total > 0
            else {}
        ),
        "failed_attempt_counts": failed_attempt_counts,
        "cross_model_fallback_turns": int(cross_model_fallback_turns),
        "contaminated_cross_model_fallback": bool(cross_model_fallback_turns > 0),
        "token_metrics_missing_episodes": int(token_metrics_missing_episodes),
        "field_coverage": {
            k: {
                "present_episodes": int(field_complete_counts[k]),
                "complete_episodes": int(field_complete_counts[k]),
                "partial_episodes": int(field_partial_counts[k]),
                "missing_episodes": int(field_missing_counts[k]),
                "total_episodes": int(total_episodes),
            }
            for k in _TRACKED_RUNTIME_COVERAGE_FIELDS
        },
        **int_totals,
        "cache_hit_rate": cache_hit_rate,
        "retry_backoff_ms_total": round(retry_backoff_ms_total, 1),
        "llm_latency_ms_total": round(llm_latency_ms_total, 1),
        "tool_latency_ms_total": round(tool_latency_ms_total, 1),
    }


def _extract_parity_rows(
    records: Sequence[Mapping[str, Any]],
    *,
    default_benchmark: str = "",
) -> list[dict[str, Any]]:
    """从全部 episode 记录（含 ``ok`` 与 ``crashed``）抽取带 ``scene_status`` 的统一子任务行，供在线与离线共用聚合器消费。"""
    rows: list[dict[str, Any]] = []
    for rec in records:
        rec_status = str(rec.get("status") or "ok")
        run_cfg = rec.get("run_config")
        parity_err = detect_ingest_parity_violation(
            rec,
            run_config=(run_cfg if isinstance(run_cfg, Mapping) else None),
        )
        parity_bad = parity_err is not None
        if parity_bad:
            rec_status = "crashed"
        scene_id = str(rec.get("scene_id") or "")
        ep_id = str(rec.get("episode_id") or "")
        raw_rec_bench = str(
            rec.get("benchmark")
            or (run_cfg.get("benchmark") if isinstance(run_cfg, Mapping) else "")
            or default_benchmark
            or ""
        ).strip()
        try:
            rec_bench = normalize_benchmark_name(raw_rec_bench) if raw_rec_bench else ""
        except ValueError:
            rec_bench = raw_rec_bench.lower()
        raw_goal_types = rec.get("subtask_goal_types")
        if not isinstance(raw_goal_types, Sequence) or isinstance(raw_goal_types, (str, bytes)):
            raw_goal_types = (
                run_cfg.get("subtask_goal_types") if isinstance(run_cfg, Mapping) else ()
            ) or ()
        default_missing_gt = "unknown" if rec_bench == "goat" else "object"
        subs = [sub for sub in (rec.get("subtasks") or ()) if isinstance(sub, Mapping)]
        if subs:
            for idx, sub in enumerate(subs, start=1):
                spec_gt = (
                    raw_goal_types[idx - 1]
                    if (
                        isinstance(raw_goal_types, Sequence)
                        and not isinstance(raw_goal_types, (str, bytes))
                        and idx - 1 < len(raw_goal_types)
                    )
                    else None
                )
                resolved_gt = _normalize_goal_type_bucket(
                    sub.get("goal_type") or spec_gt,
                    default=default_missing_gt,
                )
                rows.append({
                    **sub,
                    "goal_type": resolved_gt,
                    "scene_id": scene_id,
                    "scene_status": rec_status,
                    "force_crashed": parity_bad,
                    "episode_id": ep_id,
                    "subtask_id": str(sub.get("subtask_id") or f"sub_{idx}"),
                    "subtask_index": idx,
                })
        elif rec_status.lower() in ("error", "crashed"):
            n_sub = max(1, int(rec.get("subtasks_count", 1) or 1))
            err = str(rec.get("error") or "crashed")
            for idx in range(1, n_sub + 1):
                inferred_gt = (
                    _normalize_goal_type_bucket(raw_goal_types[idx - 1], default="unknown")
                    if (
                        isinstance(raw_goal_types, Sequence)
                        and not isinstance(raw_goal_types, (str, bytes))
                        and idx - 1 < len(raw_goal_types)
                    )
                    else "unknown"
                )
                rows.append({
                    "goal_type": inferred_gt,
                    "scene_id": scene_id,
                    "scene_status": rec_status,
                    "force_crashed": parity_bad,
                    "episode_id": ep_id,
                    "subtask_id": f"sub_{idx}",
                    "subtask_index": idx,
                    "valid_gt": True,
                    "termination_reason": err,
                })
    return rows


def _is_transport_error_reason(reason: str) -> bool:
    """复用 ``habitat_scorer`` 的统一传输/请求层错误谓词，确保在线与离线 1:1 一致。"""
    return _is_transport_error_termination(reason)


def _format_shared_dual_column(
    dual_summary: Mapping[str, Any],
    column: str,
    *,
    invalid_gt_crashed_receipts: int = 0,
    n_transport_errors: int = 0,
) -> dict[str, Any]:
    """将共享 ``habitat_scorer._aggregate_records`` 列输出格式化为在线 summary 口径，保持分母与指标 1:1 一致。"""
    col_stats = (dual_summary.get("columns") or {}).get(column) or {}
    n_inc = int(dual_summary.get("n_included", 0) or 0)
    n_valid_gt_with_crashed = int(col_stats.get("n_valid_gt_with_crashed", 0) or 0)
    n_crashed_valid_gt = max(0, n_valid_gt_with_crashed - n_inc)
    n_denom = n_valid_gt_with_crashed + int(invalid_gt_crashed_receipts)
    if n_denom <= 0:
        return {}
    hits = int(col_stats.get("sr_hits", 0) or 0)
    osr_hits_ok = int(col_stats.get("osr_hits_completed_ok", col_stats.get("osr_hits", 0)) or 0)
    osr_hits = int(col_stats.get("osr_hits_including_crashed", osr_hits_ok) or 0)
    sr_ok = float(col_stats.get("sr_completed_ok", 0.0) or 0.0)
    sr_all = float(col_stats.get("sr_including_crashed", 0.0) or 0.0)
    osr_ok = float(col_stats.get("osr_completed_ok", 0.0) or 0.0)
    osr_all = float(col_stats.get("osr_including_crashed", 0.0) or 0.0)
    spl_ok = float(col_stats.get("spl_completed_ok", 0.0) or 0.0)
    spl_all = float(col_stats.get("spl_including_crashed", 0.0) or 0.0)
    lo, hi = wilson_ci(hits, n_valid_gt_with_crashed) if n_valid_gt_with_crashed > 0 else (0.0, 0.0)
    non_transport_denom = max(0, n_valid_gt_with_crashed - int(n_transport_errors))
    non_transport_sr = round(hits / non_transport_denom, 4) if non_transport_denom > 0 else 0.0
    osr_exact_ok = bool(col_stats.get("osr_exact_completed_ok", col_stats.get("osr_exact", False)))
    osr_exact_all = bool(col_stats.get("osr_exact_including_crashed", osr_exact_ok))
    return {
        **({"metric_metadata": {"dual_gate_1_8m": dual_gate_metadata(
            str(((dual_summary.get("metric_metadata") or {}).get("dual_gate_1_8m") or {}).get("surface_distance_source", ""))
        )}} if column == "dual_gate_1_8m" else {}),
        "sr": sr_all,
        "sr_including_crashed": sr_all,
        "sr_completed_ok": sr_ok,
        "completed_ok_sr": sr_ok,
        "non_transport_error_sr": non_transport_sr,
        "sr_hits": hits,
        "sr_hits_completed_ok": hits,
        "sr_hits_including_crashed": hits,
        "n_included_ok": n_inc,
        "n_crashed_subtasks": n_crashed_valid_gt + int(invalid_gt_crashed_receipts),
        "n_transport_errors": int(n_transport_errors),
        "n_denominator": n_denom,
        "n_valid_gt_with_crashed": n_valid_gt_with_crashed,
        "sr_wilson_ci95": [lo, hi],
        "osr": osr_all,
        "osr_including_crashed": osr_all,
        "osr_completed_ok": osr_ok,
        "osr_hits": osr_hits,
        "osr_hits_scope": "including_crashed",
        "osr_hits_completed_ok": osr_hits_ok,
        "osr_hits_including_crashed": osr_hits,
        "osr_exact": osr_exact_all,
        "osr_exact_completed_ok": osr_exact_ok,
        "osr_exact_including_crashed": osr_exact_all,
        "spl": spl_all,
        "spl_including_crashed": spl_all,
        "spl_completed_ok": spl_ok,
    }


def _count_invalid_gt_crashed_receipts(records: Sequence[Mapping[str, Any]]) -> int:
    """统计崩溃 episode 回执中无有效真值的子任务数，仅用于保留 ``n_denominator`` 回执口径。"""
    total = 0
    for rec in records:
        if str(rec.get("status") or "").lower() not in ("error", "crashed"):
            continue
        for sub in rec.get("subtasks") or ():
            if isinstance(sub, Mapping) and not bool(sub.get("valid_gt", True)):
                total += 1
    return total


def summarize_official_benchmark_records(
    records: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    total_target_episodes: int,
    parity_profile: str | None = None,
) -> dict[str, Any]:
    """汇总官方基准评测记录，与离线 ``habitat_scorer`` 共用逐子任务分类与聚合逻辑实现 1:1 对账。"""
    bench = normalize_benchmark_name(benchmark)
    profile = BENCHMARK_PROFILES[parity_profile or _DEFAULT_PARITY_PROFILE[bench]]
    parity_rows = _extract_parity_rows(records, default_benchmark=bench)
    run_configs = [r["run_config"] for r in records if isinstance(r.get("run_config"), Mapping)]
    completed_ok = sum(1 for r in records if r.get("status") == "ok")
    crashed = sum(1 for r in records if r.get("status") == "crashed")
    n_transport_errors = sum(
        1
        for r in parity_rows
        if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
    )

    overall_dual = (
        build_dual_radius_summary(
            parity_rows,
            scene_id=str(parity_rows[0].get("scene_id") or bench),
        )
        if parity_rows
        else {}
    )
    invalid_crashed_all = _count_invalid_gt_crashed_receipts(records)

    by_split: dict[str, Any] = {}
    for split_name in ("dev_5scenes", "unseen", "unknown"):
        split_recs = [
            rec
            for rec in records
            if classify_scene_split(str(rec.get("scene_id") or "")) == split_name
        ]
        split_rows = [
            row
            for row in parity_rows
            if classify_scene_split(str(row.get("scene_id") or "")) == split_name
        ]
        split_invalid_crashed = _count_invalid_gt_crashed_receipts(split_recs)
        split_transport_errs = sum(
            1
            for r in split_rows
            if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
        )
        if split_rows:
            split_dual = build_dual_radius_summary(
                split_rows,
                scene_id=str(split_rows[0].get("scene_id") or split_name),
            )
            s_crashed_valid_gt = max(
                0,
                int(((split_dual.get("columns") or {}).get(profile.column) or {}).get("n_valid_gt_with_crashed", 0) or 0)
                - int(split_dual.get("n_included", 0) or 0),
            )
            split_dual["n_crashed_subtasks"] = s_crashed_valid_gt + split_invalid_crashed
            split_dual["n_transport_errors"] = split_transport_errs
            for column, _, _ in DEFAULT_PARITY_COLUMNS:
                split_dual[column] = _format_shared_dual_column(
                    split_dual,
                    column,
                    invalid_gt_crashed_receipts=split_invalid_crashed,
                    n_transport_errors=split_transport_errs,
                )
            split_dual["headline_metrics"] = split_dual[profile.column]
            by_split[split_name] = split_dual

    columns = {
        column: _format_shared_dual_column(
            overall_dual,
            column,
            invalid_gt_crashed_receipts=invalid_crashed_all,
            n_transport_errors=n_transport_errors,
        )
        for column, _, _ in DEFAULT_PARITY_COLUMNS
    }
    headline = columns[profile.column]

    # Episode 级全子任务成功判定；崩溃的 episode 在分母中记为失败（0.0）
    ep_ok_records = [r for r in records if r.get("status") == "ok"]
    ep_sr_vals = [float(r.get("episode_all_subtasks_sr_1_0m", 0.0)) for r in ep_ok_records]
    ep_sr_025_vals = [float(r.get("episode_all_subtasks_sr_0_25m", 0.0)) for r in ep_ok_records]
    n_ep_ok = len(ep_ok_records)
    n_ep_recorded = len(records)

    info_geo_diffs: list[float] = []
    for r in ep_ok_records:
        for sub in r.get("subtasks") or ():
            if (
                isinstance(sub, Mapping)
                and sub.get("official_geodesic_m") is not None
                and sub.get("optimal_geodesic_m") is not None
            ):
                info_geo_diffs.append(
                    abs(float(sub["official_geodesic_m"]) - float(sub["optimal_geodesic_m"]))
                )

    reg_summary_agg = {"calls": 0, "skipped_budget": 0, "prompt_tokens": 0, "completion_tokens": 0}
    observed_views_agg: set[str] = set()
    missing_views_agg: set[str] = set()
    incomplete_frames_agg = 0
    for r in records:
        vm = r.get("vlm_region_summary_metrics")
        if isinstance(vm, Mapping):
            for k in reg_summary_agg:
                reg_summary_agg[k] += int(vm.get(k, 0) or 0)
        for vn in r.get("observed_ingest_view_names") or ():
            observed_views_agg.add(str(vn))
        for vn in r.get("missing_ingest_view_names") or ():
            missing_views_agg.add(str(vn))
        incomplete_frames_agg += int(r.get("incomplete_surround_frames", 0) or 0)

    # 基于与主列完全相同的 parity_rows（official_parity 单一事实源）按模态聚合，
    # 严格保证各模态 sr_hits/osr_hits/分母加和与主列 headline_metrics 100% 一致。
    rows_by_goal_type: dict[str, list[dict[str, Any]]] = {}
    for row in parity_rows:
        gt_bucket = _normalize_goal_type_bucket(row.get("goal_type"))
        rows_by_goal_type.setdefault(gt_bucket, []).append(row)
    # 无效 GT 崩溃回执直接复用已完成 spec 模态恢复的 parity_rows，杜绝与主列模态错位
    invalid_crashed_by_goal_type: dict[str, int] = {}
    for row in parity_rows:
        if (
            str(row.get("scene_status") or "").lower() in ("error", "crashed")
            and not bool(row.get("valid_gt", True))
        ):
            gt_bucket = _normalize_goal_type_bucket(row.get("goal_type"), default="unknown")
            invalid_crashed_by_goal_type[gt_bucket] = (
                int(invalid_crashed_by_goal_type.get(gt_bucket, 0)) + 1
            )
    ordered_goal_types = [
        gt for gt in ("object", "description", "image") if gt in rows_by_goal_type
    ] + sorted(
        gt for gt in rows_by_goal_type if gt not in ("object", "description", "image")
    )
    goal_type_breakdown: dict[str, Any] = {}
    for gt_name in ordered_goal_types:
        gt_rows = rows_by_goal_type[gt_name]
        gt_dual = build_dual_radius_summary(
            gt_rows,
            scene_id=str(gt_rows[0].get("scene_id") or gt_name),
        )
        gt_transport_errs = sum(
            1
            for r in gt_rows
            if r.get("valid_gt", True) and _is_transport_error_reason(str(r.get("termination_reason") or ""))
        )
        gt_col = _format_shared_dual_column(
            gt_dual,
            profile.column,
            invalid_gt_crashed_receipts=int(invalid_crashed_by_goal_type.get(gt_name, 0)),
            n_transport_errors=gt_transport_errs,
        )
        if gt_col:
            goal_type_breakdown[gt_name] = {
                "headline_column": profile.column,
                **gt_col,
            }

    runtime_metrics_agg = _aggregate_runtime_metrics(records)

    return {
        "benchmark": bench,
        "executor_mode": EXECUTOR_MODE,
        "parity_profile": profile.name,
        "official_profile_name": profile.name,
        "official_success_distance_m": profile.success_distance_m,
        "profile_definition": {**asdict(profile), "comparator": profile.comparator},
        "academic_protocol": build_academic_protocol(
            parity_rows, run_configs=run_configs, episode_runs=records, executor_mode=EXECUTOR_MODE,
        ),
        "runtime_metrics": runtime_metrics_agg,
        "vlm_region_summary_metrics": reg_summary_agg,
        "observed_ingest_view_names": sorted(observed_views_agg),
        "missing_ingest_view_names": sorted(missing_views_agg),
        "incomplete_surround_frames": int(incomplete_frames_agg),
        "headline_column": profile.column,
        "episodes_total_requested": int(total_target_episodes),
        "episodes_recorded": n_ep_recorded,
        "subtasks_recorded": sum(int(record.get("subtasks_count", len(record.get("subtasks") or []))) for record in records),
        "subtasks_valid_gt": sum(sub.get("valid_gt") is True for record in records for sub in record.get("subtasks") or ()),
        "episodes_completed_ok": int(completed_ok),
        "episodes_crashed": int(crashed),
        "n_transport_errors": int(n_transport_errors),
        "non_transport_error_sr": headline.get("non_transport_error_sr", 0.0),
        "headline_metrics": headline,
        "goal_type_breakdown": goal_type_breakdown,
        **columns,
        "episode_all_subtasks_sr_0_25m": (
            round(sum(ep_sr_025_vals) / n_ep_recorded, 4) if n_ep_recorded else 0.0
        ),
        "episode_all_subtasks_sr_1_0m": (
            round(sum(ep_sr_vals) / n_ep_recorded, 4) if n_ep_recorded else 0.0
        ),
        "completed_ok_episode_sr_0_25m": (
            round(sum(ep_sr_025_vals) / n_ep_ok, 4) if n_ep_ok else 0.0
        ),
        "completed_ok_episode_sr_1_0m": (
            round(sum(ep_sr_vals) / n_ep_ok, 4) if n_ep_ok else 0.0
        ),
        "episode_sr_1_0m_wilson95": list(
            wilson_ci(int(round(sum(ep_sr_vals))), n_ep_recorded)
        )
        if n_ep_recorded
        else [0.0, 0.0],
        "official_info_geodesic_max_abs_diff_m": (
            round(max(info_geo_diffs), 4) if info_geo_diffs else None
        ),
        "dual_radius_summary": overall_dual,
        "split_breakdown": by_split,
    }


def _enrich_episode_record(
    ep: OfficialEpisodeSpec,
    rep: Mapping[str, Any],
    *,
    resolved_scene: str,
    run_config: Mapping[str, Any],
    effective_episode_id: str | None = None,
    occurrence_index: int = 1,
) -> dict[str, Any]:
    out_ep_id = effective_episode_id or ep.episode_id
    dup_meta: dict[str, Any] = (
        {"source_episode_id": ep.episode_id, "occurrence_index": int(occurrence_index)}
        if (int(occurrence_index) > 1 or out_ep_id != ep.episode_id)
        else {}
    )
    raw_subs = [dict(s) for s in (rep.get("subtasks") or ()) if isinstance(s, Mapping)]
    by_id: dict[str, dict[str, Any]] = {
        str(s.get("subtask_id") or ""): s for s in raw_subs if s.get("subtask_id")
    }
    enriched_subs: list[dict[str, Any]] = []
    episode_parity_records: list[dict[str, Any]] = []
    profile_key = run_config.get("parity_profile", {}).get("name") or _DEFAULT_PARITY_PROFILE[ep.benchmark]
    headline_column = BENCHMARK_PROFILES[profile_key].column
    sr_025_flags: list[bool] = []
    sr_100_flags: list[bool] = []
    aligned = len(raw_subs) == len(ep.subtasks)

    for idx, st in enumerate(ep.subtasks):
        if st.subtask_id in by_id:
            sub_d = dict(by_id[st.subtask_id])
        elif idx < len(raw_subs) and not raw_subs[idx].get("subtask_id"):
            sub_d = dict(raw_subs[idx])
            sub_d["subtask_id"] = st.subtask_id
        else:
            aligned = False
            break
        sub_d["goal_type"] = st.goal_type
        sub_d["official_geodesic_m"] = st.official_geodesic_m
        sub_d["official_euclidean_m"] = st.official_euclidean_m
        sub_d["closest_goal_object_id"] = st.closest_goal_object_id
        parity_record = evaluate_subtask_parity(sub_d, scene_id=ep.scene_id, subtask_index=idx + 1)
        episode_parity_records.append(parity_record)
        metrics = parity_record["metrics"]
        sub_d["official_parity"] = metrics
        sub_d["headline_metrics"] = metrics[headline_column]
        sr_025_flags.append(bool(metrics["vp_geo_0_25m"]["sr"]))
        sr_100_flags.append(bool(metrics["vp_geo_1_0m"]["sr"]))
        enriched_subs.append(sub_d)

    episode_run = {
        **rep,
        "scene_id": ep.scene_id,
        "scene_code": ep.scene_code,
        "episode_id": out_ep_id,
        "subtasks": enriched_subs,
        "run_config": run_config,
    }
    episode_protocol = build_academic_protocol(
        episode_parity_records,
        run_configs=[run_config], episode_runs=[episode_run], executor_mode=EXECUTOR_MODE,
    )

    # 严格先行使用原始未清洗字段做整集一致性校验（共用 detect_ingest_parity_violation，与续跑/离线口径 1:1）
    raw_obs_views = rep.get("observed_ingest_view_names")
    raw_miss_views = rep.get("missing_ingest_view_names")
    raw_inc_frames = rep.get("incomplete_surround_frames")
    parity_violation_err = detect_ingest_parity_violation(rep, run_config=run_config)
    ok_parity = parity_violation_err is None
    parity_reason = (
        parity_violation_err.split(":", 1)[1]
        if (parity_violation_err and ":" in parity_violation_err)
        else (parity_violation_err or "ok")
    )

    safe_obs_views = (
        sorted(str(v) for v in raw_obs_views)
        if isinstance(raw_obs_views, (list, tuple))
        else []
    )
    safe_miss_views = (
        sorted(str(v) for v in raw_miss_views)
        if isinstance(raw_miss_views, (list, tuple))
        else []
    )
    safe_inc_frames = (
        int(raw_inc_frames)
        if (isinstance(raw_inc_frames, int) and not isinstance(raw_inc_frames, bool))
        else 0
    )

    ep_runtime_metrics = _merge_runtime_metrics_from_episode(
        {**rep, "run_config": run_config}, enriched_subs
    )
    if not aligned:
        err_msg = (
            f"ingest_parity_violation:{parity_reason}"
            if not ok_parity
            else f"incomplete_subtasks_mismatch: expected {len(ep.subtasks)}, got {len(raw_subs)}"
        )
        fallback_subs = [
            {
                "subtask_id": st.subtask_id,
                "goal_type": st.goal_type,
                "scene_id": ep.scene_id,
                "scene_code": ep.scene_code,
                "episode_id": out_ep_id,
                "valid_gt": not bool(_goal_input_error(st.goals)),
                "termination_reason": err_msg,
            }
            for st in ep.subtasks
        ]
        return {
            "status": "crashed",
            "executor_mode": EXECUTOR_MODE,
            "benchmark": ep.benchmark,
            "official_profile_name": profile_key,
            "official_success_distance_m": BENCHMARK_PROFILES[profile_key].success_distance_m,
            "academic_protocol": build_academic_protocol(
                fallback_subs,
                run_configs=[run_config],
                episode_runs=[{
                    "scene_id": ep.scene_id, "scene_code": ep.scene_code,
                    "episode_id": out_ep_id, "subtasks": fallback_subs, "run_config": run_config,
                }],
                executor_mode=EXECUTOR_MODE,
            ),
            "episode_id": out_ep_id,
            **dup_meta,
            "scene_id": ep.scene_id,
            "scene_code": ep.scene_code,
            "scene_split": classify_scene_split(ep.scene_id),
            "resolved_scene_path": resolved_scene,
            "run_config": dict(run_config),
            "subtasks_count": len(ep.subtasks),
            "episode_all_subtasks_sr_0_25m": 0.0,
            "episode_all_subtasks_sr_1_0m": 0.0,
            "observed_ingest_view_names": safe_obs_views,
            "missing_ingest_view_names": safe_miss_views,
            "incomplete_surround_frames": safe_inc_frames,
            "runtime_metrics": ep_runtime_metrics,
            "error": err_msg,
            "subtasks": fallback_subs,
        }

    dual_summary = dict(rep.get("dual_radius_summary") or {})
    dual_metadata = dict(dual_summary.get("metric_metadata") or {})
    dual_metadata.setdefault(
        "dual_gate_1_8m",
        aggregate_dual_gate_metadata(episode_parity_records),
    )
    dual_summary["metric_metadata"] = dual_metadata
    out_rec = {
        "status": "ok",
        "executor_mode": EXECUTOR_MODE,
        "benchmark": ep.benchmark,
        "official_profile_name": profile_key,
        "official_success_distance_m": BENCHMARK_PROFILES[profile_key].success_distance_m,
        "academic_protocol": episode_protocol,
        "episode_id": out_ep_id,
        **dup_meta,
        "scene_id": ep.scene_id,
        "scene_code": ep.scene_code,
        "scene_split": classify_scene_split(ep.scene_id),
        "resolved_scene_path": resolved_scene,
        "run_config": dict(run_config),
        "start_position_hab": list(ep.start_position_hab),
        "start_rotation_xyzw": list(ep.start_rotation_xyzw),
        "episode_all_subtasks_sr_0_25m": (1.0 if (sr_025_flags and all(sr_025_flags)) else 0.0),
        "episode_all_subtasks_sr_1_0m": (1.0 if (sr_100_flags and all(sr_100_flags)) else 0.0),
        "episode_headline_sr": float(bool(enriched_subs) and all(sub["headline_metrics"]["sr"] for sub in enriched_subs)),
        "subtasks_count": len(enriched_subs),
        "observed_ingest_view_names": safe_obs_views,
        "missing_ingest_view_names": safe_miss_views,
        "incomplete_surround_frames": safe_inc_frames,
        "sr": rep.get("sr", 0.0),
        "first_stop_sr": rep.get("first_stop_sr", 0.0),
        "osr": rep.get("osr", 0.0),
        "spl": rep.get("spl", 0.0),
        "false_stops": rep.get("false_stops", 0),
        "total_traveled_m": rep.get("total_traveled_m", 0.0),
        "total_primitives": rep.get("total_primitives", 0),
        "wall_s": rep.get("wall_s", 0.0),
        "runtime_metrics": ep_runtime_metrics,
        "vlm_region_summary_metrics": dict(rep.get("vlm_region_summary_metrics") or {}),
        "dual_radius_summary": dual_summary,
        "subtasks": enriched_subs,
    }
    if not ok_parity:
        violation_err = f"ingest_parity_violation:{parity_reason}"
        out_rec["status"] = "crashed"
        out_rec["error"] = violation_err
        out_rec["sr"] = 0.0
        out_rec["first_stop_sr"] = 0.0
        out_rec["osr"] = 0.0
        out_rec["spl"] = 0.0
        out_rec["episode_all_subtasks_sr_0_25m"] = 0.0
        out_rec["episode_all_subtasks_sr_1_0m"] = 0.0
        out_rec["episode_headline_sr"] = 0.0
        for idx, sub in enumerate(enriched_subs, start=1):
            sub["termination_reason"] = violation_err
            sub["sr"] = 0.0
            sub["first_stop_sr"] = 0.0
            sub["osr"] = 0.0
            sub["spl"] = 0.0
            crashed_parity = evaluate_subtask_parity(
                sub, scene_id=ep.scene_id, subtask_index=idx,
                scene_status="crashed", force_crashed=True,
            )["metrics"]
            sub["official_parity"] = crashed_parity
            sub["headline_metrics"] = crashed_parity[headline_column]
        out_rec["dual_radius_summary"] = build_dual_radius_summary(
            [
                {**sub, "scene_id": ep.scene_id, "scene_status": "crashed", "force_crashed": True}
                for sub in enriched_subs
            ],
            scene_id=ep.scene_id,
        )
    return out_rec
