"""在线整集报告与离线成绩单共用的运行指标归并。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


TRACKED_RUNTIME_COVERAGE_FIELDS: tuple[str, ...] = (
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


def compute_raw_field_presence(
    raw_rm: Mapping[str, Any],
    subtasks: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """在落盘补零前记录各指标字段的原始来源状态（episode / all_subtasks / partial_subtasks / missing）。"""
    existing = raw_rm.get("raw_field_presence")
    if isinstance(existing, Mapping):
        return {
            str(k): str(v)
            for k, v in existing.items()
            if str(k) in TRACKED_RUNTIME_COVERAGE_FIELDS
        }
    sub_maps = [s for s in subtasks if isinstance(s, Mapping)]
    presence: dict[str, str] = {}
    for field_name in TRACKED_RUNTIME_COVERAGE_FIELDS:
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


def merge_runtime_metrics_from_episode(
    rep: Mapping[str, Any],
    subtasks: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """保留并补全 episode 级 ``runtime_metrics``，并在补零前记录原始逐字段覆盖状态。"""
    raw_rm = rep.get("runtime_metrics")
    raw_rm_map: Mapping[str, Any] = raw_rm if isinstance(raw_rm, Mapping) else {}
    raw_presence = compute_raw_field_presence(raw_rm_map, subtasks)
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

    rc = rep.get("run_config")
    eval_mode = str(
        rep.get("eval_mode")
        or (rc.get("eval_mode") if isinstance(rc, Mapping) else "")
        or ""
    ).strip().lower()
    mem_carry = rep.get("memory_carryover")
    if mem_carry is None and isinstance(rc, Mapping):
        mem_carry = rc.get("memory_carryover")
    reset_context_per_subtask = (eval_mode == "independent_cold_start") or (mem_carry is False)

    def _recover_context_int_from_subs(field_name: str) -> int:
        """按字段保留累计/增量来源语义从子任务恢复 token 与压缩计数。

        独立冷启动（``independent_cold_start`` 或 ``memory_carryover=False``）每子任务重建上下文，
        直接按子任务增量求和；顺序共享上下文下保留 ``context_metrics``（累计）与 ``runtime_metrics``（增量）
        双语义，支持纯累计、纯增量、混合来源（如题 1 累计 100 + 题 2 增量 150/累计 250 -> 250）与中途重置分段累加。
        """
        def _extract_num(src: Any) -> int | float | None:
            if not isinstance(src, Mapping) or field_name not in src:
                return None
            val = src.get(field_name)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return val
            return None

        sub_pairs: list[tuple[int | float | None, int | float | None]] = []
        for sub in subtasks:
            if not isinstance(sub, Mapping):
                continue
            delta_val = _extract_num(sub.get("runtime_metrics"))
            cum_val = _extract_num(sub.get("context_metrics"))
            if delta_val is not None or cum_val is not None:
                sub_pairs.append((delta_val, cum_val))
        if not sub_pairs:
            return 0
        if reset_context_per_subtask:
            return int(
                round(
                    sum(
                        (delta_val if delta_val is not None else (cum_val or 0))
                        for delta_val, cum_val in sub_pairs
                    )
                )
            )
        # 分别维护已结束分段总量与当前分段累计下界，防止重置后累计被旧分段压制或被仅增量题漏判重置
        completed_segments_total = 0
        current_segment_total = 0
        has_segment_data = False
        for delta_val, cum_val in sub_pairs:
            if cum_val is not None:
                if has_segment_data and cum_val < current_segment_total:
                    # 检测到共享上下文重置：归档已结束旧分段总量，并以新分段累计值开启新段
                    completed_segments_total += current_segment_total
                    current_segment_total = cum_val
                else:
                    current_segment_total = max(
                        current_segment_total + (delta_val or 0),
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
            if reset_context_per_subtask:
                # 旧冷启动报告的整集字段可能仅含末题；逐题计数给出可核验的整集下界。
                merged[ctx_int_key] = max(merged[ctx_int_key], _recover_context_int_from_subs(ctx_int_key))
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

    if reset_context_per_subtask:
        peaks = [sub.get("context_metrics") for sub in subtasks if isinstance(sub, Mapping)]
        peaks.append(raw_rm_map)
        peak_values = [
            row["max_prompt_tokens_seen"] for row in peaks
            if isinstance(row, Mapping) and isinstance(row.get("max_prompt_tokens_seen"), int)
        ]
        if peak_values:
            merged["max_prompt_tokens_seen"] = max(peak_values)
    if "cache_hit_rate" in merged or merged["total_prompt_tokens"]:
        prompt = merged["total_prompt_tokens"]
        merged["cache_hit_rate"] = round(merged["total_cached_tokens"] / prompt, 4) if prompt else 0.0
    return merged


def daemon_episode_metrics(daemon: Any) -> dict[str, Any]:
    """汇总整集守护进程的摄入、检索与视觉遥测。"""
    return {
        "observed_ingest_view_names": sorted(daemon.observed_ingest_view_names),
        "missing_ingest_view_names": sorted(daemon.missing_ingest_view_names),
        "incomplete_surround_frames": int(daemon.incomplete_surround_frames),
        "pose_revision": daemon.pose_revision,
        "tree_graph_diagnostics": {
            "queries": daemon.total_tree_queries,
            "fallbacks": daemon.total_tree_fallbacks,
            "candidate_queries": int(
                getattr(daemon, "total_tree_candidate_queries", 0)
            ),
            "appearance_recompute_count": (
                daemon.tree_retriever.appearance_index.recompute_count
                if daemon.tree_retriever is not None
                else 0
            ),
        },
        "vision_tools": {
            "enabled": bool(daemon.vision_client is not None and daemon.vision_ok),
            "backend": daemon.vision_backend,
            "embed_model": str(daemon.vision_health.get("embed_model", "")),
            "total_detections": daemon.total_vision_dets,
            "total_fused": daemon.total_vision_fused,
            "total_deferred_hits": daemon.total_deferred_hits,
            "total_refutations": daemon.total_refutations,
        },
        "motion_index_frames": len(daemon.motion_index),
        "keyframes_total": len(daemon.memory.graph.keyframe_poses),
        "scene_graph_rooms": len(daemon.memory.graph.rooms),
        "scene_graph_doorways": len(daemon.memory.graph.doorways),
        "scene_graph_stairs": len(daemon.memory.graph.stairs),
        "texture_keyframe_metrics": daemon.texture_selector.diagnostic_metrics(),
        "vlm_region_summaries": daemon.total_vlm_region_summaries,
        "global_regions": daemon.region_memory.region_summaries(),
    }
