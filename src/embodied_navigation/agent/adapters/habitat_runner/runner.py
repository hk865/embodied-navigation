"""由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器。"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.adapters.habitat_runner.sim_helpers import (
    EXECUTOR_MODE,
    EXECUTOR_MODE_NOTE,
    compute_geodesic_dist,
    create_habitat_sim,
    eval_gt_proximity,
    empty_radius_flags,
    render_reference_goal_image,
    run_on_sim,
)
from embodied_navigation.agent.adapters.habitat_runner.stepping import EpisodeStepper
from embodied_navigation.agent.prompts import (
    build_agent_system_prompt,
    build_vlm_region_summarizer as _build_vlm_region_summarizer,
)
from embodied_navigation.agent.prompts.embodied_prompts import (
    build_subtask_prompt,
    resolve_stop_contract,
)
from embodied_navigation.agent.runtime import (
    AgentRunResult,
    EmbodiedAgentRuntime,
    FinishCheckResult,
    ImageAttachment,
    OpenCodeToolChatClient,
    PrefixStableContextManager,
    ToolResult,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    build_agent_tools,
    build_compact_map_digest,
    build_dual_radius_summary,
    evaluate_subtask_parity,
    normalize_approach_profile,
    normalize_ingest_views,
    normalize_map_feed_mode,
    normalize_memory_backend,
    normalize_surround_mode,
    render_map_attachments,
    render_surround_images,
    resolve_ingest_and_surround_modes,
    update_surround_occupancy,
)
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    enrich_candidates_for_tool,
    resolve_target_reference,
)
from embodied_navigation.agent.tools.observation_views import ObservationFrameStore
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    classify_target_morphology,
    confusable_sets_for_target,
    is_confusable_label,
    label_morphology_match,
    normalize_label_tokens,
)
from embodied_navigation.perception.vision_tools import VisionToolClient
from embodied_navigation.planning.exploration.habitat_memory_runner import (
    HabitatObjectGT,
    HabitatSubtaskSpec,
    build_private_hm3d_gt,
    compute_spl,
)


_SUBTASK_FRESH_VERIFICATION_TOOLS: frozenset[str] = frozenset(
    {
        "inspect_vision",
        "query_pixel_3d",
        "scan_surroundings",
        "observe_landmark",
        "navigate_to",
        "goto_pixel",
        "maneuver",
        "traverse_stairs",
    }
)
_MOTION_VERIFICATION_TOOLS: frozenset[str] = frozenset(
    {"navigate_to", "goto_pixel", "maneuver", "traverse_stairs", "scan_surroundings"}
)
_FINISH_LATCH_RECHECK_TOOLS: frozenset[str] = frozenset(
    {"inspect_vision", "query_pixel_3d", "get_evidence", "query_world", "scan_surroundings"}
)
_FAILED_TOOL_STATUSES: frozenset[str] = frozenset(
    {
        "error",
        "failed",
        "blocked",
        "blocked_by_blacklist",
        "out_of_map",
        "invalid",
        "refute_blocked_unverified",
        "rejected",
    }
)


def reset_subtask_rank_bindings(daemon: Any, *, subtask_key: str = "") -> None:
    """在跨子任务切换时清理展示槽位 M* 绑定快照，避免新任务首个槽位与旧任务串比。"""
    reset_cand_fn = getattr(daemon, "reset_candidate_rank_bindings", None)
    if callable(reset_cand_fn):
        reset_cand_fn(subtask_key=str(subtask_key or ""))
        return
    reset_fn = getattr(daemon, "reset_rank_bindings", None)
    if callable(reset_fn):
        reset_fn()
        return
    rank_bindings = getattr(daemon, "_emitted_rank_bindings", None)
    if isinstance(rank_bindings, dict):
        rank_bindings.clear()
    obj_coords = getattr(daemon, "_emitted_object_coords", None)
    if isinstance(obj_coords, dict):
        obj_coords.clear()


def _ensure_belief_revision_log(daemon: Any) -> list[dict[str, Any]]:
    """获取或初始化挂载在 daemon 上的跨子任务信念降级事件日志（用于前缀回放与幂等同步）。"""
    log = getattr(daemon, "_subtask_belief_revision_log", None)
    if not isinstance(log, list):
        log = []
        setattr(daemon, "_subtask_belief_revision_log", log)
    return log


def _ensure_synced_belief_event_ids(daemon: Any) -> set[str]:
    """获取或初始化已同步因果账本的确定性事件 ID 去重集合。"""
    synced = getattr(daemon, "_subtask_belief_synced_event_ids", None)
    if not isinstance(synced, set):
        synced = set()
        setattr(daemon, "_subtask_belief_synced_event_ids", synced)
    return synced


def _allocate_demotion_causal_ns(daemon: Any) -> int:
    """向因果账本申请严格递增的新事件时间戳，确保降级前后时间点完全可区分。"""
    next_ns_fn = getattr(daemon, "_next_event_ns", None)
    memory = getattr(daemon, "memory", None)
    alloc_seq_fn = getattr(memory, "allocate_step_seq", None) if memory is not None else None
    if callable(next_ns_fn) and callable(alloc_seq_fn):
        return int(next_ns_fn(alloc_seq_fn()))
    ledger = getattr(daemon, "causal_ledger", None)
    max_ns = int(getattr(daemon, "_last_ledger_ts_ns", 0) or 0)
    if ledger is not None:
        links = getattr(ledger, "_instance_links", None)
        if isinstance(links, dict):
            for lnk in links.values():
                lns = int(getattr(lnk, "learned_ns", 0) or 0)
                if lns > max_ns:
                    max_ns = lns
        obs_map = getattr(ledger, "_observations", None)
        if isinstance(obs_map, dict):
            for obs in obs_map.values():
                tns = int(getattr(obs, "timestamp_ns", 0) or 0)
                if tns > max_ns:
                    max_ns = tns
    new_ns = (max_ns + 1) if max_ns > 0 else time.time_ns()
    if hasattr(daemon, "_last_ledger_ts_ns"):
        daemon._last_ledger_ts_ns = new_ns
    return new_ns


def _call_sync_belief_to_ledger(
    sync_fn: Callable[..., Any],
    object_id: str,
    *,
    status: str,
    note: str,
    event_id: str,
    source_revision: int,
    event_ns: int,
) -> Any:
    """向因果账本同步接口透传 event_id、source_revision 与原始 event_ns，同时兼容旧签名桩函数。"""
    kwargs: dict[str, Any] = {"status": status, "note": note}
    try:
        sig = inspect.signature(sync_fn)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_varkw or "event_id" in params:
            kwargs["event_id"] = event_id
        if has_varkw or "source_revision" in params:
            kwargs["source_revision"] = int(source_revision)
        if has_varkw or "event_ns" in params:
            kwargs["event_ns"] = int(event_ns)
    except (TypeError, ValueError):
        kwargs["event_id"] = event_id
        kwargs["source_revision"] = int(source_revision)
        kwargs["event_ns"] = int(event_ns)
    return sync_fn(object_id, **kwargs)


def query_belief_status_as_of(
    daemon: Any,
    object_id: str,
    *,
    as_of_ns: int | None = None,
    map_revision: int | None = None,
) -> str | None:
    """按历史时间点或修订号回放对象信念状态，优先读取因果账本权威信念时间线并兼容降级日志回退。"""
    memory = getattr(daemon, "memory", None)
    meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
    meta = meta_map.get(object_id) if isinstance(meta_map, dict) else None
    live_status = getattr(meta, "epistemic_status", None) if meta is not None else None
    if as_of_ns is None and map_revision is None:
        return live_status

    ledger = getattr(daemon, "causal_ledger", None)
    if as_of_ns is not None and ledger is not None:
        belief_as_of_fn = getattr(ledger, "belief_status_as_of", None)
        if callable(belief_as_of_fn):
            ledger_status = belief_as_of_fn(object_id, int(as_of_ns))
            if isinstance(ledger_status, str) and ledger_status:
                return ledger_status

    # 构建完整有序时间线：跨题降级事件（confirmed -> tentative）+ 因果账本后续反证事件（identity_swapped -> refuted）
    timeline: list[tuple[int, int | None, str | None, str]] = []
    for ev in _ensure_belief_revision_log(daemon):
        if ev.get("object_id") != object_id:
            continue
        timeline.append(
            (
                int(ev.get("as_of_ns", 0)),
                int(ev.get("after_map_revision", 0)),
                str(ev.get("from_status") or "confirmed"),
                str(ev.get("to_status") or "tentative"),
            )
        )

    if ledger is not None:
        links = getattr(ledger, "_instance_links", None)
        if isinstance(links, dict):
            for lnk in links.values():
                if getattr(lnk, "instance_id", None) != object_id:
                    continue
                if getattr(lnk, "existence_status", None) == "identity_swapped":
                    timeline.append(
                        (
                            int(getattr(lnk, "learned_ns", 0) or 0),
                            None,
                            None,
                            "refuted",
                        )
                    )

    if not timeline:
        return live_status
    timeline.sort(key=lambda item: (item[0], -1 if item[1] is None else item[1]))

    if as_of_ns is not None:
        req_ns = int(as_of_ns)
        first_demote = next((item for item in timeline if item[2] is not None), None)
        if first_demote is not None and req_ns < first_demote[0]:
            return first_demote[2]
        resolved: str | None = None
        for ev_ns, _ev_rev, _from_st, to_st in timeline:
            if ev_ns <= req_ns:
                resolved = to_st
        return resolved if resolved is not None else live_status

    # map_revision 维度回放
    assert map_revision is not None
    req_rev = int(map_revision)
    rev_events = [item for item in timeline if item[1] is not None]
    if rev_events and req_rev < int(rev_events[0][1] or 0):
        return rev_events[0][2]
    resolved_rev: str | None = None
    for _ev_ns, ev_rev, _from_st, to_st in rev_events:
        if ev_rev is not None and ev_rev <= req_rev:
            resolved_rev = to_st
    if (
        meta is not None
        and live_status == "refuted"
        and req_rev >= int(getattr(meta, "map_revision", 0) or 0)
    ):
        return "refuted"
    return resolved_rev if resolved_rev is not None else live_status


def invalidate_subtask_confirmed_beliefs(
    daemon: Any,
    *,
    subtask_id: str = "",
) -> int:
    """跨子任务切换时持锁按期望旧状态与修订号原子降级 confirmed -> tentative，并向账本原子去重透传事件元信息。"""
    memory = getattr(daemon, "memory", None)
    if memory is None:
        return 0
    meta_map = getattr(memory, "_object_meta", None)
    if not isinstance(meta_map, dict):
        return 0

    update_fn = getattr(memory, "update_object_belief", None)
    sync_fn = getattr(daemon, "sync_object_belief_to_causal_ledger", None)
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    rev_log = _ensure_belief_revision_log(daemon)
    synced_ids = _ensure_synced_belief_event_ids(daemon)
    sub_tag = str(subtask_id or "").strip()
    reset_note = f"subtask_switch_reset:{sub_tag}" if sub_tag else "subtask_switch_reset"

    # 先按原始 event_id / source_revision / event_ns 幂等重放未完成的历史降级事件；
    # 即使对象后续已被 refuted，也按原始 event_ns 归档进账本（账本按时序有序归档且绝不覆写后续 refuted）
    if callable(sync_fn):
        for pending in rev_log:
            ev_id = str(pending.get("event_id") or "")
            if pending.get("ledger_synced", False) or (ev_id and ev_id in synced_ids):
                pending["ledger_synced"] = True
                continue
            p_oid = str(pending["object_id"])
            p_src_rev = int(pending.get("source_revision", pending.get("before_map_revision", 0)) or 0)
            p_ns = int(pending.get("as_of_ns", 0) or 0)
            _call_sync_belief_to_ledger(
                sync_fn,
                p_oid,
                status="tentative",
                note=str(pending.get("note") or reset_note),
                event_id=ev_id or f"subtask_demote:{sub_tag or 'switch'}:{p_oid}:rev{p_src_rev}",
                source_revision=p_src_rev,
                event_ns=p_ns,
            )
            pending["ledger_synced"] = True
            if ev_id:
                synced_ids.add(ev_id)

    lock = getattr(memory, "_lock", None)
    existing_keys = {
        (str(ev.get("object_id") or ""), int(ev.get("source_revision", -1)))
        for ev in rev_log
    }

    def _collect_and_demote() -> list[dict[str, Any]]:
        """在锁保护下枚举并按期望状态/修订号条件降级，避免覆盖并发写入的 refuted。"""
        candidates: list[tuple[str, int]] = [
            (oid, int(getattr(meta, "map_revision", 0) or 0))
            for oid, meta in list(meta_map.items())
            if getattr(meta, "epistemic_status", None) == "confirmed"
        ]
        committed: list[dict[str, Any]] = []
        for oid, expected_rev in candidates:
            if (oid, expected_rev) in existing_keys:
                continue
            meta_now = meta_map.get(oid)
            if meta_now is None:
                continue
            # 严格条件校验：仅当当前仍为 confirmed 且修订号未变时才执行降级，绝不覆盖并发 refuted
            if getattr(meta_now, "epistemic_status", None) != "confirmed":
                continue
            if int(getattr(meta_now, "map_revision", 0) or 0) != expected_rev:
                continue
            obj = objects_map.get(oid) if isinstance(objects_map, dict) else None
            before_global_rev = int(getattr(memory, "map_revision", 0) or 0)
            trans_step_seq: int | None = None
            if callable(update_fn) and obj is not None:
                # 纯降级绝不传 new_label，防止误改对象标签或覆写检测器 producer
                upd_ret = update_fn(oid, status="tentative", note=reset_note)
                if isinstance(upd_ret, Mapping) and isinstance(upd_ret.get("step_seq"), int):
                    trans_step_seq = int(upd_ret["step_seq"])
                else:
                    latest_tr_fn = getattr(memory, "latest_belief_transition", None)
                    if callable(latest_tr_fn):
                        tr = latest_tr_fn(oid, status="tentative", source_revision=before_global_rev)
                        if isinstance(tr, Mapping) and isinstance(tr.get("step_seq"), int):
                            trans_step_seq = int(tr["step_seq"])
            else:
                meta_now.epistemic_status = "tentative"
                if hasattr(memory, "map_revision"):
                    memory.map_revision = before_global_rev + 1
                    meta_now.map_revision = memory.map_revision
                alloc_seq_fn = getattr(memory, "allocate_step_seq", None)
                if callable(alloc_seq_fn):
                    try:
                        trans_step_seq = int(alloc_seq_fn())
                    except Exception:
                        trans_step_seq = None
            after_global_rev = int(getattr(memory, "map_revision", before_global_rev) or before_global_rev)
            ev_id = f"subtask_demote:{sub_tag or 'switch'}:{oid}:rev{expected_rev}"
            # 与普通 update_object_belief 共用 store._lock 内固定的单调 step_seq -> event_ns 确定性映射，杜绝逆序反转
            if trans_step_seq is not None and trans_step_seq > 0:
                seq_map_fn = getattr(daemon, "event_ns_for_step_seq", None)
                if callable(seq_map_fn):
                    ev_ns = int(seq_map_fn(trans_step_seq))
                else:
                    ev_ns = int(trans_step_seq) * 1_000_000_000
                if hasattr(daemon, "_last_ledger_ts_ns"):
                    daemon._last_ledger_ts_ns = max(
                        int(getattr(daemon, "_last_ledger_ts_ns", 0) or 0),
                        ev_ns,
                    )
            else:
                ev_ns = _allocate_demotion_causal_ns(daemon)
            event = {
                "event_id": ev_id,
                "subtask_id": sub_tag,
                "object_id": oid,
                "source_revision": expected_rev,
                "from_status": "confirmed",
                "to_status": "tentative",
                "before_map_revision": before_global_rev,
                "after_map_revision": after_global_rev,
                "as_of_ns": ev_ns,
                "note": reset_note,
                "ledger_synced": False,
            }
            rev_log.append(event)
            existing_keys.add((oid, expected_rev))
            committed.append(event)
        return committed

    if lock is not None:
        with lock:
            committed_events = _collect_and_demote()
    else:
        committed_events = _collect_and_demote()

    # 降级完成后透传 event_id/source_revision/event_ns 同步因果账本；写后抛错重试时由账本原子去重
    if callable(sync_fn):
        for ev in committed_events:
            ev_id = str(ev["event_id"])
            if ev_id in synced_ids:
                ev["ledger_synced"] = True
                continue
            _call_sync_belief_to_ledger(
                sync_fn,
                str(ev["object_id"]),
                status="tentative",
                note=str(ev["note"]),
                event_id=ev_id,
                source_revision=int(ev["source_revision"]),
                event_ns=int(ev["as_of_ns"]),
            )
            ev["ledger_synced"] = True
            synced_ids.add(ev_id)
    else:
        for ev in committed_events:
            ev["ledger_synced"] = True
            synced_ids.add(str(ev["event_id"]))

    if committed_events and hasattr(daemon, "_retriever_dirty"):
        daemon._retriever_dirty = True
    return len(committed_events)


_OWNERSHIP_AMBIGUITY_MARGIN_M = 0.25
_MODAL_SIMILARITY_MIN = 0.55
_BASIC_COLOR_WORDS: frozenset[str] = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "black",
        "white",
        "brown",
        "gray",
        "grey",
        "orange",
        "purple",
        "pink",
        "beige",
        "tan",
        "gold",
        "silver",
        "navy",
        "teal",
        "cyan",
        "maroon",
    }
)
_DESC_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "near",
        "next",
        "beside",
        "this",
        "that",
        "these",
        "those",
        "is",
        "are",
        "be",
        "and",
        "or",
        "find",
        "go",
        "stop",
        "approach",
        "locate",
        "target",
        "object",
        "instance",
        "exact",
        "within",
        "meter",
        "meters",
        "m",
    }
)


def _confusables_for_target_with_base(target_category: str) -> frozenset[str]:
    """统一委托 retrieval.confusable_sets_for_target，同时覆盖 CONFUSABLE_FOR_TARGET 与 COMPETING_LABEL_GROUPS。"""
    _target_norm, conf_set, competing_labels = confusable_sets_for_target(target_category)
    return frozenset(conf_set | competing_labels)


def _is_confusable_label_for_target(label: str, target_category: str) -> bool:
    """统一委托 retrieval.is_confusable_label 判定高混淆与同组竞争标签（如 pillow vs cushion）。"""
    lbl = str(label or "").strip()
    if not lbl:
        return False
    return bool(is_confusable_label(target_category, lbl))


def _det_has_competing_candidate_score(det: Any, target_category: str) -> bool:
    """检查单条检测自身的 candidate_scores 是否存在与目标竞争的高置信度混淆标签（对齐正式停门 -0.08 判据）。"""
    cand_scores = getattr(det, "candidate_scores", None)
    if cand_scores is None and isinstance(det, Mapping):
        cand_scores = det.get("candidate_scores")
    if not isinstance(cand_scores, Mapping) or not cand_scores:
        return False
    det_score = float(
        det.get("score", 0.0) if isinstance(det, Mapping) else (getattr(det, "score", 0.0) or 0.0)
    )
    for clbl, csc in cand_scores.items():
        if not _is_confusable_label_for_target(str(clbl), target_category):
            continue
        try:
            score_val = float(csc)
        except (TypeError, ValueError):
            continue
        if score_val >= det_score - 0.08:
            return True
    return False


def _has_competing_confusor_detection(
    detections: Sequence[Any],
    target_category: str,
    best_target_score: float,
) -> bool:
    """判定当前帧是否存在足以构成反证的高置信度混淆类别检测或单检测内部竞争分，用于 finish_latch 武装与解除。"""
    confusables = _confusables_for_target_with_base(target_category)
    if not confusables:
        return False
    for det in detections or ():
        if bool(getattr(det, "abstain", False)):
            continue
        lbl = str(getattr(det, "label", "") or "").strip()
        if not lbl:
            continue
        if label_morphology_match(target_category, lbl) and not _is_confusable_label_for_target(
            lbl, target_category
        ):
            if _det_has_competing_candidate_score(det, target_category):
                return True
            continue
        sc = float(getattr(det, "score", 0.0) or 0.0)
        if sc < max(0.35, float(best_target_score) - 0.10):
            continue
        if _is_confusable_label_for_target(lbl, target_category):
            return True
    return False


def _matching_target_detections(
    detections: Sequence[Any],
    target_category: str,
    *,
    min_score: float = 0.25,
) -> list[Any]:
    """筛出当前帧中非 abstain、非混淆、达置信度且形态学匹配当前目标类别的检测列表。"""
    matched: list[Any] = []
    for det in detections or ():
        if bool(getattr(det, "abstain", False)):
            continue
        score = float(getattr(det, "score", 0.0) or 0.0)
        if score < float(min_score):
            continue
        lbl = str(getattr(det, "label", "") or "").strip()
        if (
            lbl
            and label_morphology_match(target_category, lbl)
            and not _is_confusable_label_for_target(lbl, target_category)
            and not _det_has_competing_candidate_score(det, target_category)
        ):
            matched.append(det)
    return matched


def _pixel_hits_detection(
    det: Any,
    u: float,
    v: float,
    *,
    require_mask: bool = True,
) -> bool:
    """判定点击像素 (u, v) 是否真正落入该目标检测的有效二维掩码内；要求掩码时绝不回退整框背景像素。"""
    mask = getattr(det, "mask", None)
    if mask is not None and hasattr(mask, "shape") and len(mask.shape) >= 2:
        h, w = int(mask.shape[0]), int(mask.shape[1])
        if h <= 0 or w <= 0:
            return False
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.ndim > 2:
            mask_arr = np.any(mask_arr, axis=-1)
        if not bool(np.any(mask_arr)):
            return False
        ix = int(round(u))
        iy = int(round(v))
        if 0 <= iy < h and 0 <= ix < w:
            return bool(mask_arr[iy, ix])
        return False
    if require_mask:
        return False
    box = getattr(det, "box_xyxy", None)
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        x1, y1, x2, y2 = [float(val) for val in box[:4]]
        return x1 <= u <= x2 and y1 <= v <= y2
    return False


def _safe_xyz_tuple(raw: Any) -> tuple[float, float, float] | None:
    """将三维坐标安全转换为有限浮点三元组，非法输入返回 None。"""
    if raw is None:
        return None
    try:
        arr = [float(raw[0]), float(raw[1]), float(raw[2])]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in arr):
        return None
    return (arr[0], arr[1], arr[2])


def _is_object_belief_active_for_target(
    daemon: Any,
    object_id: str | None,
    target_category: str,
) -> bool:
    """校验对象在当前记忆图中存在、未被标记 stale/refuted，且当前标签与目标一致且非混淆类。"""
    oid = str(object_id or "").strip()
    if not oid or daemon is None:
        return False
    memory = getattr(daemon, "memory", None)
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or oid not in objects_map:
        return False
    node = objects_map[oid]
    meta_map = getattr(memory, "_object_meta", None)
    meta = meta_map.get(oid) if isinstance(meta_map, dict) else None
    if meta is not None:
        if bool(getattr(meta, "stale", False)):
            return False
        if str(getattr(meta, "epistemic_status", "") or "").strip().lower() == "refuted":
            return False
        refuted_fn = getattr(memory, "_is_object_refuted_for_query", None)
        if callable(refuted_fn) and bool(refuted_fn(node, meta, target_category)):
            return False
    lbl = str(getattr(node, "label", "") or "").strip()
    if not lbl or not label_morphology_match(target_category, lbl):
        return False
    if _is_confusable_label_for_target(lbl, target_category):
        return False
    return True


def _detection_world_xyz(
    daemon: Any,
    det: Any,
    kf_id: str | None,
) -> tuple[float, float, float] | None:
    """使用关键帧位姿（或当前帧位姿）将检测局部坐标 local_xyz 变换到世界系；无有效检测坐标时返回 None。"""
    local = _safe_xyz_tuple(
        det.get("local_xyz") if isinstance(det, Mapping) else getattr(det, "local_xyz", None)
    )
    if local is None:
        return None
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    kf_poses = getattr(getattr(memory, "graph", None), "keyframe_poses", None)
    kf_pose = kf_poses.get(kf_id) if (isinstance(kf_poses, dict) and kf_id) else None
    if kf_pose is not None:
        try:
            pose_arr = np.asarray(kf_pose, dtype=np.float64)
            if pose_arr.shape == (4, 4) and bool(np.all(np.isfinite(pose_arr))):
                w_pt = pose_arr[:3, :3] @ np.asarray(local, dtype=np.float64) + pose_arr[:3, 3]
                return (float(w_pt[0]), float(w_pt[1]), float(w_pt[2]))
        except (TypeError, ValueError):
            pass
    if daemon is not None and callable(getattr(daemon, "agent_pose", None)):
        try:
            r_mem, yaw_rad, _ = daemon.agent_pose()
            rob = _safe_xyz_tuple(r_mem)
            if rob is not None and math.isfinite(float(yaw_rad)):
                cos_y = math.cos(float(yaw_rad))
                sin_y = math.sin(float(yaw_rad))
                return (
                    rob[0] + cos_y * local[0] - sin_y * local[1],
                    rob[1] + sin_y * local[0] + cos_y * local[1],
                    rob[2] + local[2],
                )
        except Exception:
            return None
    return None


def _object_anchor_world_xyz(daemon: Any, oid: str, kf_id: str | None) -> tuple[float, float, float] | None:
    """读取对象在当前关键帧（优先）或全局记忆中的世界坐标。"""
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or oid not in objects_map:
        return None
    node = objects_map[oid]
    meta_map = getattr(memory, "_object_meta", None)
    meta = meta_map.get(oid) if isinstance(meta_map, dict) else None
    if (
        kf_id
        and meta is not None
        and isinstance(getattr(meta, "keyframe_verified_obs", None), dict)
        and kf_id in meta.keyframe_verified_obs
    ):
        item = meta.keyframe_verified_obs[kf_id]
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            xyz = _safe_xyz_tuple(item[1])
            if xyz is not None:
                return xyz
    return _safe_xyz_tuple(getattr(node, "world_center_xyz", None))


def _resolve_unique_object_by_world_xyz(
    daemon: Any,
    target_category: str,
    *,
    kf_id: str | None,
    query_xyz: tuple[float, float, float],
) -> str | None:
    """按检测/像素三维世界坐标在全部同类记忆对象（含 stale/refuted 竞争者）中寻找唯一归属对象，绝不回退机器人位置。"""
    memory = getattr(daemon, "memory", None) if daemon is not None else None
    objects_map = getattr(getattr(memory, "graph", None), "objects", None)
    if not isinstance(objects_map, dict) or not objects_map:
        return None
    hits: list[tuple[float, str]] = []
    for oid, node in objects_map.items():
        lbl = str(getattr(node, "label", "") or "").strip()
        if not lbl or not label_morphology_match(target_category, lbl):
            continue
        if _is_confusable_label_for_target(lbl, target_category):
            continue
        anchor_xyz = _object_anchor_world_xyz(daemon, oid, kf_id)
        if anchor_xyz is None:
            continue
        ext = _safe_xyz_tuple(getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0))) or (0.0, 0.0, 0.0)
        tol_xy = max(0.75, 0.5 * max(abs(ext[0]), abs(ext[1])) + 0.35)
        tol_z = max(0.65, 0.5 * abs(ext[2]) + 0.35)
        xy_d = math.hypot(query_xyz[0] - anchor_xyz[0], query_xyz[1] - anchor_xyz[1])
        z_d = abs(query_xyz[2] - anchor_xyz[2])
        if xy_d <= tol_xy and z_d <= tol_z:
            hits.append((math.dist(query_xyz, anchor_xyz), str(oid)))
    if not hits:
        return None
    hits.sort(key=lambda item: item[0])
    if len(hits) >= 2 and (hits[1][0] - hits[0][0]) <= _OWNERSHIP_AMBIGUITY_MARGIN_M:
        return None
    best_oid = hits[0][1]
    if not _is_object_belief_active_for_target(daemon, best_oid, target_category):
        return None
    return best_oid


def _resolve_unique_detection_object_id(
    daemon: Any,
    target_category: str,
    *,
    kf_id: str | None,
    det: Any = None,
    world_xyz: Sequence[float] | None = None,
    explicit_object_id: str | None = None,
) -> str | None:
    """按显式归属、因果账本本帧入库边及检测/像素三维坐标做联合唯一归属；提供 world_xyz 时必复核其一致性。"""
    if daemon is None:
        return None

    arg_wxyz = _safe_xyz_tuple(world_xyz)
    oid_from_arg: str | None = None
    if arg_wxyz is not None:
        oid_from_arg = _resolve_unique_object_by_world_xyz(
            daemon, target_category, kf_id=kf_id, query_xyz=arg_wxyz
        )
        # 显式传入像素三维点却无法唯一归属任何有效同类对象时直接拒签，绝不跳过像素深度复核
        if oid_from_arg is None:
            return None

    # 1) 显式 object_id 优先且严格校验：非法/已反证/与像素三维归属冲突时一律拒绝
    cand_explicit = str(explicit_object_id or "").strip()
    if not cand_explicit and det is not None:
        raw_det_oid = (
            det.get("object_id") or det.get("matched_object_id")
            if isinstance(det, Mapping)
            else (getattr(det, "object_id", None) or getattr(det, "matched_object_id", None))
        )
        cand_explicit = str(raw_det_oid or "").strip()
    if cand_explicit:
        if not _is_object_belief_active_for_target(daemon, cand_explicit, target_category):
            return None
        if oid_from_arg is not None and cand_explicit != oid_from_arg:
            return None
        return cand_explicit

    # 2) 本帧因果账本精确入库/重关联匹配：按 (observation_id == kf_id, local_center_xyz) 反查唯一 instance_id
    det_local = (
        _safe_xyz_tuple(det.get("local_xyz") if isinstance(det, Mapping) else getattr(det, "local_xyz", None))
        if det is not None
        else None
    )
    ledger = getattr(daemon, "causal_ledger", None)
    if det_local is not None and kf_id and ledger is not None:
        links = getattr(ledger, "_instance_links", None)
        if isinstance(links, dict):
            matched_inst_ids: set[str] = set()
            for lnk in links.values():
                if str(getattr(lnk, "observation_id", "") or "") != str(kf_id):
                    continue
                if getattr(lnk, "existence_status", None) == "identity_swapped":
                    continue
                lnk_lbl = str(getattr(lnk, "label", "") or "").strip()
                if not lnk_lbl or not label_morphology_match(target_category, lnk_lbl):
                    continue
                lnk_local = _safe_xyz_tuple(getattr(lnk, "local_center_xyz", None))
                if lnk_local is not None and math.dist(det_local, lnk_local) <= 0.15:
                    inst_id = str(getattr(lnk, "instance_id", "") or "").strip()
                    if inst_id:
                        matched_inst_ids.add(inst_id)
            if len(matched_inst_ids) == 1:
                only_oid = next(iter(matched_inst_ids))
                if not _is_object_belief_active_for_target(daemon, only_oid, target_category):
                    return None
                # 即使存在入库边，若同时给定了像素 3D 坐标且属于另一实例，绝不提前放行错实例
                if oid_from_arg is not None and only_oid != oid_from_arg:
                    return None
                return only_oid
            if len(matched_inst_ids) > 1:
                return None

    # 3) 基于检测/像素三维世界坐标唯一空间归属（严禁使用机器人位置补选近邻对象）
    det_wxyz = _detection_world_xyz(daemon, det, kf_id) if det is not None else None
    oid_from_det = (
        _resolve_unique_object_by_world_xyz(daemon, target_category, kf_id=kf_id, query_xyz=det_wxyz)
        if det_wxyz is not None
        else None
    )
    if det_wxyz is not None and arg_wxyz is not None:
        if oid_from_det is None or oid_from_arg is None or oid_from_det != oid_from_arg:
            return None
        return oid_from_det
    if det_wxyz is not None:
        return oid_from_det
    if arg_wxyz is not None:
        return oid_from_arg
    return None


def _cosine_sim(vec_a: Sequence[float] | None, vec_b: Sequence[float] | None) -> float | None:
    """计算两个有限实数向量的余弦相似度；维度不匹配或零向量返回 None。"""
    if vec_a is None or vec_b is None:
        return None
    try:
        a = np.asarray(vec_a, dtype=np.float64).ravel()
        b = np.asarray(vec_b, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    if a.size == 0 or a.size != b.size:
        return None
    if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


def _load_rgb_array(img_path: Path | str | None) -> np.ndarray | None:
    """安全加载 RGB 图像为 HxWx3 uint8 数组，文件缺失或解码失败返回 None。"""
    if img_path is None:
        return None
    try:
        p = Path(img_path)
        if not p.is_file():
            return None
        from PIL import Image

        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] > 0 and arr.shape[1] > 0:
            return arr
    except Exception:
        return None
    return None


def _resolve_localized_reference_crop(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> tuple[np.ndarray, np.ndarray] | None:
    """严格唯一定位参考图中的目标前景区域；多实例同类歧义或无明确前景来源时一律保守返回 None。"""
    rh, rw = int(ref_rgb.shape[0]), int(ref_rgb.shape[1])
    if rh <= 0 or rw <= 0:
        return None
    # 1) 优先使用显式参考目标前景掩码
    if reference_image_mask is not None:
        rm = np.asarray(reference_image_mask, dtype=bool)
        if rm.ndim > 2:
            rm = np.any(rm, axis=-1)
        if rm.shape[:2] == (rh, rw) and bool(np.any(rm)):
            return ref_rgb[rm].astype(np.float64), rm
        return None

    # 2) 无显式掩码时，仅当视觉分割在参考图中唯一命中 1 个目标类别前景掩码时才采信（多实例同类歧义一律返回 None）
    vclient = getattr(daemon, "vision_client", None) if daemon is not None else None
    if (
        vclient is not None
        and target_category
        and callable(getattr(vclient, "segment_text", None))
    ):
        try:
            ref_dets = vclient.segment_text(
                ref_rgb,
                [target_category],
                score_threshold=0.25,
                max_detections=8,
                include_masks=True,
            )
            plausible_count = 0
            valid_masks: list[np.ndarray] = []
            for rd in ref_dets or ():
                rlbl = str(getattr(rd, "label", "") or "").strip()
                if not rlbl or not label_morphology_match(target_category, rlbl):
                    continue
                if _is_confusable_label_for_target(rlbl, target_category):
                    continue
                if bool(getattr(rd, "abstain", False)):
                    continue
                rsc = float(getattr(rd, "score", 0.0) or 0.0)
                rbox = getattr(rd, "box_xyxy", None)
                has_valid_box = (
                    isinstance(rbox, (list, tuple))
                    and len(rbox) >= 4
                    and float(rbox[2]) > float(rbox[0])
                    and float(rbox[3]) > float(rbox[1])
                )
                rmask = getattr(rd, "mask", None)
                has_valid_mask = False
                rm_arr: np.ndarray | None = None
                if rmask is not None:
                    rm_arr = np.asarray(rmask, dtype=bool)
                    if rm_arr.ndim > 2:
                        rm_arr = np.any(rm_arr, axis=-1)
                    has_valid_mask = bool(rm_arr.shape[:2] == (rh, rw) and bool(np.any(rm_arr)))
                # 先统计全部有依据的同类候选实例（含仅有有效框而缺掩码的候选），避免因另一实例缺掩码而丢失歧义
                if has_valid_mask or has_valid_box or rsc >= 0.25:
                    plausible_count += 1
                if has_valid_mask and rm_arr is not None:
                    valid_masks.append(rm_arr)
            if plausible_count == 1 and len(valid_masks) == 1:
                return ref_rgb[valid_masks[0]].astype(np.float64), valid_masks[0]
        except Exception:
            pass

    # 无显式参考前景掩码且无法唯一分割定位参考目标时，严禁拿整图或最高分干扰实例冒充目标前景，保守返回 None
    return None


def _extract_reference_foreground_pixels(
    ref_rgb: np.ndarray,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> np.ndarray | None:
    """提取参考图中唯一精确定位的目标前景像素；归属不明或背景主导时返回 None 暂缓签发。"""
    loc = _resolve_localized_reference_crop(
        ref_rgb,
        reference_image_mask=reference_image_mask,
        daemon=daemon,
        target_category=target_category,
    )
    return loc[0] if loc is not None else None


def _save_localized_reference_crop(
    ref_rgb: np.ndarray,
    fg_mask: np.ndarray,
    ref_path: Path | str,
) -> Path | None:
    """按唯一前景掩码裁切并屏蔽背景后落盘，确保参考图嵌入仅编码目标自身而非整图干扰实例。"""
    ys, xs = np.where(fg_mask)
    if ys.size == 0 or xs.size == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = ref_rgb[y0:y1, x0:x1].copy()
    sub_mask = fg_mask[y0:y1, x0:x1]
    crop[~sub_mask] = 0
    src_p = Path(ref_path)
    crop_p = src_p.with_name(f"{src_p.stem}_localized_crop.png")
    try:
        from PIL import Image

        Image.fromarray(crop.astype(np.uint8), mode="RGB").save(crop_p)
        return crop_p
    except Exception:
        return None


def _masked_rgb_matches_reference(
    ref_path: Path | str | None,
    cur_rgb_path: Path | str | None,
    mask: Any,
    *,
    reference_image_mask: Any = None,
    daemon: Any = None,
    target_category: str = "",
) -> bool | None:
    """基于参考图目标前景与当前帧目标掩码前景的颜色色度与亮度对比，判定参考图实例匹配（无法分离前景返回 None）。"""
    if mask is None or ref_path is None or cur_rgb_path is None:
        return None
    ref_rgb = _load_rgb_array(ref_path)
    cur_rgb = _load_rgb_array(cur_rgb_path)
    if ref_rgb is None or cur_rgb is None:
        return None
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim > 2:
        mask_arr = np.any(mask_arr, axis=-1)
    if mask_arr.shape[:2] != cur_rgb.shape[:2] or not bool(np.any(mask_arr)):
        return None
    det_px = cur_rgb[mask_arr].astype(np.float64)
    ref_px = _extract_reference_foreground_pixels(
        ref_rgb,
        reference_image_mask=reference_image_mask,
        daemon=daemon,
        target_category=target_category,
    )
    if det_px.size == 0 or ref_px is None or ref_px.size == 0:
        return None

    ref_mean = ref_px.mean(axis=0)
    det_mean = det_px.mean(axis=0)
    rgb_cos = _cosine_sim(ref_mean, det_mean)
    if rgb_cos is None:
        return None
    ref_sum = float(np.sum(ref_mean)) + 1e-6
    det_sum = float(np.sum(det_mean)) + 1e-6
    chroma_l1 = float(np.sum(np.abs((ref_mean / ref_sum) - (det_mean / det_sum))))
    lum_diff = abs(float(np.mean(ref_mean)) - float(np.mean(det_mean))) / 255.0
    return bool(rgb_cos >= 0.88 and chroma_l1 <= 0.30 and lum_diff <= 0.35)


_ATTR_SYNONYM_MAP: dict[str, str] = {
    "grey": "gray",
    "wood": "wooden",
    "timber": "wooden",
    "oak": "wooden",
    "walnut": "wooden",
    "metallic": "metal",
    "steel": "metal",
    "iron": "metal",
    "aluminum": "metal",
    "aluminium": "metal",
    "brass": "metal",
    "chrome": "metal",
    "cloth": "fabric",
    "upholstered": "fabric",
    "velvet": "fabric",
    "linen": "fabric",
    "cotton": "fabric",
    "suede": "fabric",
    "faux": "leather",
    "marble": "stone",
    "granite": "stone",
    "porcelain": "ceramic",
    "rattan": "wicker",
    "circular": "round",
    "rect": "rectangular",
    "tiny": "small",
    "mini": "small",
    "compact": "small",
    "big": "large",
    "huge": "large",
    "oversized": "large",
    "high": "tall",
    "low": "short",
    "thin": "narrow",
    "antique": "vintage",
}

_MUTUALLY_EXCLUSIVE_ATTR_GROUPS: tuple[frozenset[str], ...] = (
    # 颜色互斥群
    frozenset(
        {
            "red",
            "blue",
            "green",
            "yellow",
            "black",
            "white",
            "brown",
            "gray",
            "orange",
            "purple",
            "pink",
            "beige",
            "tan",
            "gold",
            "silver",
            "navy",
            "teal",
            "cyan",
            "maroon",
        }
    ),
    # 材质互斥群（如 wooden vs metal/plastic/glass/fabric/leather）
    frozenset(
        {
            "wooden",
            "metal",
            "plastic",
            "glass",
            "fabric",
            "leather",
            "wicker",
            "stone",
            "ceramic",
            "bamboo",
            "concrete",
            "brick",
            "cardboard",
            "paper",
        }
    ),
    # 图案互斥群
    frozenset({"striped", "plaid", "checkered", "floral", "spotted", "polka", "solid", "plain"}),
    # 形状互斥群
    frozenset({"round", "oval", "square", "rectangular", "triangular", "hexagonal", "curved"}),
    # 尺寸/高矮/宽窄/开合/风格极性互斥群
    frozenset({"small", "large"}),
    frozenset({"tall", "short"}),
    frozenset({"wide", "narrow"}),
    frozenset({"long", "short"}),
    frozenset({"open", "closed"}),
    frozenset({"modern", "vintage"}),
    frozenset({"folding", "fixed"}),
    frozenset({"swivel", "stationary"}),
)
_ALL_DISCRIMINATING_ATTRS: frozenset[str] = frozenset().union(*_MUTUALLY_EXCLUSIVE_ATTR_GROUPS)


_NEIGHBOR_SPATIAL_CLAUSE_RE = re.compile(
    r"\b(?:next\s+to|beside|near|nearby|behind|in\s+front\s+of|on\s+top\s+of|"
    r"underneath|under|beneath|below|above|over|against|alongside|between|"
    r"across\s+from|by\s+(?:a|an|the))\b.*$",
    flags=re.IGNORECASE,
)


def _strip_neighbor_spatial_clauses(text: str) -> str:
    """剥离自然句中指向邻物的空间介词从句（如 'next to a wooden table'），防止邻物属性污染目标自身材质与颜色。"""
    cleaned = str(text or "").strip()
    if not cleaned:
        return ""
    return _NEIGHBOR_SPATIAL_CLAUSE_RE.sub("", cleaned).strip(" ,.;:")


def _canonicalize_attr_tokens(tokens: Sequence[str]) -> list[str]:
    """将颜色、材质、形状与尺寸等属性词归一化为规范词根，便于做显式互斥反证校验。"""
    return [_ATTR_SYNONYM_MAP.get(t, t) for t in tokens]


def _masked_rgb_matches_color(
    cur_rgb_path: Path | str | None,
    mask: Any,
    color_word: str,
) -> bool | None:
    """按掩码前景像素均值校验基础颜色词（如 red/blue/green/black/white），无法判定返回 None。"""
    if mask is None or cur_rgb_path is None:
        return None
    cur_rgb = _load_rgb_array(cur_rgb_path)
    if cur_rgb is None:
        return None
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.ndim > 2:
        mask_arr = np.any(mask_arr, axis=-1)
    if mask_arr.shape[:2] != cur_rgb.shape[:2] or not bool(np.any(mask_arr)):
        return None
    px = cur_rgb[mask_arr].astype(np.float64)
    if px.size == 0:
        return None
    r, g, b = [float(v) for v in px.mean(axis=0)]
    cw = color_word.strip().lower()
    if cw == "red":
        return bool(r >= 110.0 and r > g + 35.0 and r > b + 35.0)
    if cw == "blue":
        return bool(b >= 110.0 and b > r + 35.0 and b > g + 35.0)
    if cw == "green":
        return bool(g >= 100.0 and g > r + 30.0 and g > b + 30.0)
    if cw == "yellow":
        return bool(r >= 130.0 and g >= 130.0 and b <= min(r, g) - 45.0)
    if cw == "white":
        return bool(min(r, g, b) >= 185.0 and (max(r, g, b) - min(r, g, b)) <= 35.0)
    if cw == "black":
        return bool(max(r, g, b) <= 65.0)
    if cw in ("gray", "grey"):
        return bool(65.0 < (r + g + b) / 3.0 < 195.0 and (max(r, g, b) - min(r, g, b)) <= 28.0)
    return None


def _get_instance_embedding(daemon: Any, verified_object_id: str, det: Any = None) -> Sequence[float] | None:
    """优先提取当前检测裁切向量，其次提取绑定对象元数据或因果账本中的外观特征向量。"""
    det_emb = getattr(det, "embedding", None) if det is not None else None
    if det_emb is not None:
        return det_emb
    if daemon is None:
        return None
    memory = getattr(daemon, "memory", None)
    meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
    meta = meta_map.get(verified_object_id) if isinstance(meta_map, dict) else None
    if meta is not None and getattr(meta, "embedding", None) is not None:
        return meta.embedding
    return None


def _verify_instance_modality_match(
    *,
    goal_modality: str,
    daemon: Any,
    target_category: str,
    verified_object_id: str,
    det: Any = None,
    matched_item: Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | None = None,
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_mask: Any = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    min_det_score: float = 0.25,
) -> bool:
    """针对 image 与 description 模态消费绑定该实例的参考图/属性匹配证据；显式属性矛盾或缺乏正向匹配一律闭门拒签。"""
    modality_norm = str(goal_modality or "object").strip().lower()
    if modality_norm not in ("image", "description"):
        return True

    # 1) 显式模态回执校验：负向标志一律否决；正向肯定必须严格匹配当前目标模态、帧、对象 ID 与检测 ID 归属
    cur_kf_for_modal = str(getattr(daemon, "current_kf_id", "") or "").strip() if daemon is not None else ""
    cur_det_id_for_modal = str(getattr(det, "det_id", "") or "").strip() if det is not None else ""
    modal_bool_keys = (
        ("modality_matched", "reference_image_matched")
        if modality_norm == "image"
        else ("modality_matched", "description_matched")
    )
    modal_score_keys = (
        ("reference_image_score",)
        if modality_norm == "image"
        else ("description_match_score",)
    )
    payload_dets_len = (
        len(payload.get("detections"))
        if isinstance(payload, Mapping) and isinstance(payload.get("detections"), Sequence)
        else 0
    )

    def _explicit_receipt_bound_to_instance(src: Mapping[str, Any], *, is_whole_payload: bool) -> bool:
        """检查显式模态肯定来源是否严格绑定到当前目标模态、当前帧、目标对象与检测 ID，杜绝跨实例或跨模态套用。"""
        src_mod = str(src.get("goal_modality") or src.get("modality") or "").strip().lower()
        if src_mod and src_mod != modality_norm:
            return False
        src_kf = str(src.get("keyframe_id") or src.get("source_keyframe_id") or "").strip()
        if cur_kf_for_modal and src_kf and src_kf != cur_kf_for_modal:
            return False
        if modality_norm == "image" and reference_image_path is not None:
            src_ref = str(src.get("reference_image_path") or "").strip()
            if src_ref and Path(src_ref).name != Path(reference_image_path).name:
                return False
        src_oid = str(
            src.get("matched_object_id") or src.get("object_id") or ""
        ).strip()
        src_did = str(
            src.get("matched_det_id") or src.get("det_id") or src.get("id") or ""
        ).strip()
        if src_oid and src_oid != str(verified_object_id):
            return False
        if cur_det_id_for_modal and src_did and src_did != cur_det_id_for_modal:
            return False
        if is_whole_payload:
            # 整份回执级肯定标志必须显式绑定到本帧对象 ID 与检测 ID，多检测回执或无归属肯定一律拒签
            if not src_oid or src_oid != str(verified_object_id):
                return False
            if cur_det_id_for_modal and src_did != cur_det_id_for_modal:
                return False
            if cur_kf_for_modal and src_kf != cur_kf_for_modal:
                return False
            if payload_dets_len > 1 and not src_did:
                return False
            return True
        # 检测条目级肯定标志至少需显式匹配本对象 ID 或本检测 ID
        return bool(
            (src_oid and src_oid == str(verified_object_id))
            or (cur_det_id_for_modal and src_did == cur_det_id_for_modal)
        )

    explicit_pos = False
    for src, is_whole in ((matched_item, False), (payload, True)):
        if not isinstance(src, Mapping):
            continue
        for neg_key in modal_bool_keys:
            if src.get(neg_key) is False:
                return False
            if src.get(neg_key) is True and _explicit_receipt_bound_to_instance(src, is_whole_payload=is_whole):
                explicit_pos = True
        for sc_key in modal_score_keys:
            raw_sc = src.get(sc_key)
            if isinstance(raw_sc, (int, float)) and not isinstance(raw_sc, bool):
                if float(raw_sc) < _MODAL_SIMILARITY_MIN:
                    return False
                if _explicit_receipt_bound_to_instance(src, is_whole_payload=is_whole):
                    explicit_pos = True

    if modality_norm == "image":
        # 图像正证据必须来自唯一精确定位的参考目标（显式掩码/唯一分割裁切）或显式实例匹配回执，严禁拿整图或多实例歧义图放行
        ref_rgb_loaded = _load_rgb_array(reference_image_path) if reference_image_path is not None else None
        ref_loc = (
            _resolve_localized_reference_crop(
                ref_rgb_loaded,
                reference_image_mask=reference_image_mask,
                daemon=daemon,
                target_category=target_category,
            )
            if ref_rgb_loaded is not None
            else None
        )
        # 仅在目标已唯一定位（或未传参考图路径、仅传入已预定位嵌入）时允许使用嵌入相似度
        allow_emb = bool(reference_image_path is None or ref_loc is not None)
        if allow_emb:
            ref_emb = reference_image_embedding
            if (
                ref_emb is None
                and reference_image_path is not None
                and ref_loc is not None
                and ref_rgb_loaded is not None
                and daemon is not None
                and getattr(daemon, "vision_client", None) is not None
                and callable(getattr(daemon.vision_client, "embed_image", None))
            ):
                crop_p = _save_localized_reference_crop(ref_rgb_loaded, ref_loc[1], reference_image_path)
                if crop_p is not None:
                    try:
                        ref_emb = daemon.vision_client.embed_image(crop_p)
                    except Exception:
                        ref_emb = None
            inst_emb = _get_instance_embedding(daemon, verified_object_id, det=det)
            cos_img = _cosine_sim(ref_emb, inst_emb)
            if cos_img is not None:
                return bool(cos_img >= _MODAL_SIMILARITY_MIN)

        # 其次仅在能唯一分离参考图前景目标时执行前景对比；多实例歧义或背景主导返回 None -> 保守暂缓签发
        if ref_loc is not None and det is not None:
            cur_rgb_path = getattr(daemon, "current_raw_rgb_path", None) if daemon is not None else None
            det_mask = getattr(det, "mask", None)
            rgb_match = _masked_rgb_matches_reference(
                reference_image_path,
                cur_rgb_path,
                det_mask,
                reference_image_mask=ref_loc[1],
                daemon=daemon,
                target_category=target_category,
            )
            if rgb_match is not None:
                return bool(rgb_match)

        return bool(explicit_pos)

    # description 模态：分离结构化目标自身属性与剥离邻物从句后的自由描述，先以结构化自身属性一票否决互斥冲突
    desc_text = str(target_description or "").strip()
    cat_toks = set(_canonicalize_attr_tokens(normalize_label_tokens(target_category)))
    raw_desc_toks = normalize_label_tokens(desc_text)
    desc_toks = [
        ct
        for ct in _canonicalize_attr_tokens(raw_desc_toks)
        if ct not in cat_toks and ct not in _DESC_STOP_WORDS
    ]
    if not desc_toks:
        return True
    desc_token_set = set(desc_toks)
    req_colors = desc_token_set & _MUTUALLY_EXCLUSIVE_ATTR_GROUPS[0]
    req_discrim = desc_token_set & _ALL_DISCRIMINATING_ATTRS

    # 严格分层收集属性来源：① 权威对象自身属性（meta.attributes/last_verified_label/主标签），② 候选标签，③ 剥离邻物从句后的自由描述
    auth_text_parts: list[str] = []
    cand_label_parts: list[str] = []
    free_desc_parts: list[str] = []
    if det is not None:
        det_lbl = str(getattr(det, "label", "") or "").strip()
        if det_lbl:
            auth_text_parts.append(det_lbl)
        det_score = float(getattr(det, "score", 0.0) or 0.0)
        cand_scores = getattr(det, "candidate_scores", None)
        if isinstance(cand_scores, Mapping):
            for clbl, csc in cand_scores.items():
                try:
                    sc_f = float(csc)
                except (TypeError, ValueError):
                    continue
                if sc_f >= max(float(min_det_score), det_score - 0.10):
                    cand_label_parts.append(str(clbl))
    if isinstance(matched_item, Mapping):
        v_lbl = str(matched_item.get("label") or "").strip()
        if v_lbl:
            auth_text_parts.append(v_lbl)
        v_desc = _strip_neighbor_spatial_clauses(str(matched_item.get("description") or ""))
        if v_desc:
            free_desc_parts.append(v_desc)
        attrs = matched_item.get("attributes")
        if isinstance(attrs, (list, tuple)):
            auth_text_parts.extend(str(a) for a in attrs if a)
    if daemon is not None:
        memory = getattr(daemon, "memory", None)
        objs = getattr(getattr(memory, "graph", None), "objects", None)
        node = objs.get(verified_object_id) if isinstance(objs, dict) else None
        if node is not None:
            auth_text_parts.append(str(getattr(node, "label", "") or ""))
        meta_map = getattr(memory, "_object_meta", None) if memory is not None else None
        meta = meta_map.get(verified_object_id) if isinstance(meta_map, dict) else None
        if meta is not None:
            # 对象自身已核验属性（attributes / last_verified_label）独占最高权威；spatial_context 绝不混入
            lv_lbl = str(getattr(meta, "last_verified_label", "") or "").strip()
            if lv_lbl:
                auth_text_parts.append(lv_lbl)
            for a in getattr(meta, "attributes", ()) or ():
                if a:
                    auth_text_parts.append(str(a))
            raw_m_desc = _strip_neighbor_spatial_clauses(str(getattr(meta, "description", "") or ""))
            if raw_m_desc:
                free_desc_parts.append(raw_m_desc)

    auth_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(auth_text_parts))))
    cand_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(cand_label_parts))))
    free_tokens = set(_canonicalize_attr_tokens(normalize_label_tokens(" ".join(free_desc_parts))))

    # 第一级一票否决：先单独用对象自身已核验属性判定互斥冲突（如 attributes=('red','metal') 必否决 wooden，绝不被候选标签覆盖）
    for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
        req_g = desc_token_set & grp
        if not req_g:
            continue
        auth_g = auth_tokens & grp
        if auth_g and not req_g.issubset(auth_g):
            return False

    # 仅在对象自身属性缺失的维度上，才允许候选标签或剥离邻物后的自由描述做补充
    inst_tokens: set[str] = set(auth_tokens)
    for supp_tok in cand_tokens | free_tokens:
        blocked_by_auth_group = False
        for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
            if supp_tok in grp and bool(auth_tokens & grp):
                blocked_by_auth_group = True
                break
        if not blocked_by_auth_group:
            inst_tokens.add(supp_tok)
    inst_colors = inst_tokens & _MUTUALLY_EXCLUSIVE_ATTR_GROUPS[0]

    # 第二级互斥反证校验（覆盖自身属性缺失时，候选/自由描述内部给出的显式冲突）
    for grp in _MUTUALLY_EXCLUSIVE_ATTR_GROUPS:
        req_g = desc_token_set & grp
        if not req_g:
            continue
        inst_g = inst_tokens & grp
        if inst_g and not req_g.issubset(inst_g):
            return False

    # 正向属性文本匹配：全部区分属性词必须同时满足，杜绝仅命中部分属性（如 red wooden 误放 red metal/red）
    matched_desc_toks = [t for t in desc_toks if t in inst_tokens]
    all_discrim_matched = req_discrim.issubset(inst_tokens)
    required_count = len(desc_toks) if len(desc_toks) <= 2 else max(2, math.ceil(len(desc_toks) * 0.75))
    if all_discrim_matched and len(matched_desc_toks) >= required_count:
        return True

    # 文本-图像嵌入匹配（仅在无显式属性矛盾时启用）
    desc_emb = target_description_embedding
    if (
        desc_emb is None
        and desc_text
        and daemon is not None
        and getattr(daemon, "vision_client", None) is not None
        and callable(getattr(daemon.vision_client, "embed_text", None))
    ):
        try:
            desc_emb = daemon.vision_client.embed_text(desc_text)
        except Exception:
            desc_emb = None
    inst_emb = _get_instance_embedding(daemon, verified_object_id, det=det)
    cos_desc = _cosine_sim(desc_emb, inst_emb)
    if cos_desc is not None:
        return bool(cos_desc >= _MODAL_SIMILARITY_MIN)

    # 颜色词掩码前景校验（仅当全部非颜色区分属性均已满足、且实例文本不含颜色标注时启用）
    non_color_discrim = req_discrim - req_colors
    if req_colors and not inst_colors and non_color_discrim.issubset(inst_tokens) and det is not None:
        cur_rgb_path = getattr(daemon, "current_raw_rgb_path", None) if daemon is not None else None
        color_checks = [
            _masked_rgb_matches_color(cur_rgb_path, getattr(det, "mask", None), cw)
            for cw in req_colors
        ]
        if all(chk is not None for chk in color_checks):
            return all(bool(chk) for chk in color_checks)

    return bool(explicit_pos)


def _lookup_current_detection_by_id(
    current_detections: Sequence[Any],
    det_id: str,
) -> Any | None:
    """在当前帧真实 GroundedDetection 列表中按 det_id 精确查找检测对象。"""
    wanted = str(det_id or "").strip()
    if not wanted:
        return None
    for det in current_detections or ():
        if str(getattr(det, "det_id", "") or "").strip() == wanted:
            return det
    return None


def _clear_daemon_disambiguation(daemon: Any) -> None:
    """统一清空 daemon 上临时发布的消歧状态，防止错帧/失败/无绑定回执残留给正式停门误读。"""
    if daemon is None:
        return
    try:
        daemon.latest_disambiguated_ok = False
        daemon.latest_disambiguated_kf = None
        daemon.latest_disambiguated_target = None
        daemon.latest_disambiguated_object_id = None
        daemon.latest_disambiguated_det_id = None
    except Exception:
        pass


def _extract_disambiguation_binding(
    payload: Mapping[str, Any],
    call_arguments: Mapping[str, Any] | None,
    daemon: Any,
    *,
    cur_kf_id: str | None = None,
    target_category: str = "",
) -> tuple[bool, str | None, str | None]:
    """解析本次 inspect_vision 实际执行模式与完整非空三元组绑定 (kf==cur_kf, bound_oid, bound_det_id)；缺任一项一律关闭低分豁免。"""
    if not cur_kf_id:
        return False, None, None
    if payload.get("disambiguated") is False:
        return False, None, None
    payload_mode = str(payload.get("mode") or "").strip().lower()
    if payload_mode:
        if payload_mode != "disambiguate":
            return False, None, None
    else:
        # 仅兼容未显式回填 payload['mode'] 的轻量化单测桩：调用参数必须显式传入 mode='disambiguate'
        arg_mode = str((call_arguments or {}).get("mode") or "").strip().lower()
        if arg_mode != "disambiguate":
            return False, None, None

    # 核对回执关键帧：若回执带关键帧必须精确等于当前帧；且至少有一个肯定来源显式确认当前帧
    payload_kf = str(payload.get("keyframe_id") or payload.get("source_keyframe_id") or "").strip()
    if payload_kf and payload_kf != str(cur_kf_id):
        return False, None, None

    p_affirm = payload.get("disambiguated") is True
    p_kf_ok = bool(payload_kf and payload_kf == str(cur_kf_id))
    p_oid = str(payload.get("disambiguated_object_id") or "").strip() or None
    p_did = str(
        payload.get("disambiguated_det_id") or payload.get("disambiguated_detection_id") or ""
    ).strip() or None

    d_ok = False
    d_oid: str | None = None
    d_did: str | None = None
    if daemon is not None and bool(getattr(daemon, "latest_disambiguated_ok", False)):
        d_kf = str(getattr(daemon, "latest_disambiguated_kf", "") or "").strip()
        d_tgt = str(getattr(daemon, "latest_disambiguated_target", "") or "").strip()
        if (
            d_kf == str(cur_kf_id)
            and (not target_category or (bool(d_tgt) and label_morphology_match(target_category, d_tgt)))
        ):
            d_ok = True
            d_oid = str(getattr(daemon, "latest_disambiguated_object_id", "") or "").strip() or None
            d_did = str(getattr(daemon, "latest_disambiguated_det_id", "") or "").strip() or None

    # 肯定结论必须带显式当前帧确认（回执自带匹配关键帧或处理器绑定当前帧）
    has_confirmed_affirm = bool((p_affirm and p_kf_ok) or d_ok)
    if not has_confirmed_affirm:
        return False, None, None
    # 若回执与处理器均给出绑定对象/检测且相互冲突，直接拒绝低分豁免
    if p_oid is not None and d_oid is not None and p_oid != d_oid:
        return False, None, None
    if p_did is not None and d_did is not None and p_did != d_did:
        return False, None, None
    bound_oid = p_oid or d_oid
    bound_det_id = p_did or d_did
    # 严禁将缺失的对象 ID 或检测 ID 当作通配符：必须三元组齐全才允许发布低分消歧豁免
    if not bound_oid or not bound_det_id:
        return False, None, None
    return True, bound_oid, bound_det_id


def _is_executed_disambiguation_receipt(
    payload: Mapping[str, Any],
    call_arguments: Mapping[str, Any] | None,
    daemon: Any,
    *,
    cur_kf_id: str | None = None,
    target_category: str = "",
) -> bool:
    """兼容入口：判断是否具备本次调用严格绑定的完整肯定消歧三元组。"""
    is_disambig, _, _ = _extract_disambiguation_binding(
        payload,
        call_arguments,
        daemon,
        cur_kf_id=cur_kf_id,
        target_category=target_category,
    )
    return is_disambig


def _evaluate_inspect_vision_receipt(
    *,
    daemon: Any,
    tool_res: Any,
    target_category: str,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    min_det_score: float,
    call_arguments: Mapping[str, Any] | None = None,
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """单次 inspect_vision 统一评估器：先读后清处理器临时状态，以本帧真实检测分数/标签与完整三元组执行签发。"""
    payload = getattr(tool_res, "payload", None)
    # 先采集本次处理器输出，再立即清除其临时写入 daemon 的状态，确保任意提前返回都不残留未核验消歧标志
    if (
        not bool(getattr(tool_res, "is_error", False))
        and cur_kf_id
        and isinstance(payload, Mapping)
        and payload.get("ok") is not False
        and not payload.get("error")
    ):
        is_disambig, disambig_bound_oid, disambig_bound_det_id = _extract_disambiguation_binding(
            payload,
            call_arguments,
            daemon,
            cur_kf_id=cur_kf_id,
            target_category=target_category,
        )
    else:
        is_disambig, disambig_bound_oid, disambig_bound_det_id = False, None, None
    _clear_daemon_disambiguation(daemon)

    if bool(getattr(tool_res, "is_error", False)) or not cur_kf_id:
        return None
    if not isinstance(payload, Mapping) or payload.get("ok") is False or payload.get("error"):
        return None
    payload_kf = str(payload.get("keyframe_id") or payload.get("source_keyframe_id") or "").strip()
    if payload_kf and payload_kf != str(cur_kf_id):
        return None
    payload_dets = payload.get("detections")
    if not isinstance(payload_dets, Sequence):
        return None

    live_dets = (
        current_detections
        if current_detections
        else (getattr(daemon, "current_detections", ()) if daemon is not None else ())
    )
    low_disambig_min = min(float(min_det_score), 0.15)
    modality_norm = str(goal_modality or "object").strip().lower()
    candidates: list[tuple[int, float, Mapping[str, Any], Any, str, bool]] = []
    for item in payload_dets:
        if not isinstance(item, Mapping):
            continue
        if bool(item.get("abstain", False)):
            continue
        det_id = str(item.get("id") or item.get("det_id") or "").strip()
        if not det_id:
            continue
        # 严格先反查本帧真实检测 det_obj，以真实检测的标签、分数与弃权/竞争状态作为唯一签发准入依据
        det_obj = _lookup_current_detection_by_id(live_dets, det_id)
        if det_obj is None:
            continue
        if (
            bool(getattr(det_obj, "abstain", False))
            or _det_has_competing_candidate_score(det_obj, target_category)
            or _det_has_competing_candidate_score(item, target_category)
        ):
            continue
        live_lbl = str(getattr(det_obj, "label", "") or "").strip()
        item_lbl = str(item.get("label") or "").strip()
        if (
            not live_lbl
            or not label_morphology_match(target_category, live_lbl)
            or _is_confusable_label_for_target(live_lbl, target_category)
        ):
            continue
        if item_lbl and (
            not label_morphology_match(target_category, item_lbl)
            or _is_confusable_label_for_target(item_lbl, target_category)
            or not label_morphology_match(live_lbl, item_lbl)
        ):
            continue
        live_sc = float(getattr(det_obj, "score", 0.0) or 0.0)
        raw_item_sc = item.get("score")
        item_sc = float(raw_item_sc) if isinstance(raw_item_sc, (int, float)) and not isinstance(raw_item_sc, bool) else live_sc
        # 严禁回执虚报高分替代真实低分检测：回执分数与实测分数显著冲突时直接拒签，且阈值严格按真实分数判定
        if item_sc > live_sc + 0.15:
            continue
        eff_sc = min(live_sc, item_sc)
        det_disambig_eligible = bool(
            is_disambig
            and disambig_bound_det_id is not None
            and disambig_bound_oid is not None
            and item.get("disambiguated") is not False
            and det_id == disambig_bound_det_id
        )
        if eff_sc < float(min_det_score) and not (det_disambig_eligible and eff_sc >= low_disambig_min):
            continue
        pref_rank = 1 if det_disambig_eligible else 0
        candidates.append((pref_rank, eff_sc, item, det_obj, det_id, det_disambig_eligible))
    candidates.sort(key=lambda tup: (tup[0], tup[1]), reverse=True)

    for _pref, eff_sc, matched_item, det_obj, det_id, det_disambig_eligible in candidates:
        verified_oid = _resolve_unique_detection_object_id(
            daemon,
            target_category,
            kf_id=cur_kf_id,
            det=det_obj,
            world_xyz=matched_item.get("world_xyz"),
            explicit_object_id=matched_item.get("object_id"),
        )
        if not verified_oid or str(verified_oid) in excluded_object_ids:
            continue
        # 低分消歧豁免严格校验完整非空三元组匹配：(cur_kf_id, verified_oid, det_id) == (kf, bound_oid, bound_det_id)
        item_disambig_ok = bool(
            det_disambig_eligible
            and disambig_bound_oid is not None
            and str(verified_oid) == disambig_bound_oid
        )
        if eff_sc < float(min_det_score) and not item_disambig_ok:
            continue
        eff_min_cand = low_disambig_min if item_disambig_ok else float(min_det_score)
        # 每次签发前都检查本回执是否存在针对拟签对象的明确反证（无论旧凭据是否已空），保证重复投递幂等拦截
        if _detect_explicit_visual_contradiction_for_object(
            tool_name="inspect_vision",
            tool_res=tool_res,
            daemon=daemon,
            target_category=target_category,
            bound_object_id=str(verified_oid),
            bound_det_id=det_id,
            cur_kf_id=cur_kf_id,
            current_detections=live_dets,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=eff_min_cand,
        ):
            continue
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=verified_oid,
            det=det_obj,
            matched_item=matched_item,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=eff_min_cand,
        ):
            continue
        if item_disambig_ok and daemon is not None:
            daemon.latest_disambiguated_ok = True
            daemon.latest_disambiguated_kf = str(cur_kf_id)
            daemon.latest_disambiguated_target = str(target_category)
            daemon.latest_disambiguated_object_id = str(verified_oid)
            daemon.latest_disambiguated_det_id = det_id
        return {
            "source_tool": "inspect_vision",
            "view": "front",
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(verified_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
            "disambiguated": bool(item_disambig_ok),
        }

    return None


def _publish_disambiguation_credential(
    *,
    daemon: Any,
    tool_res: Any,
    target_category: str,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    min_det_score: float,
    call_arguments: Mapping[str, Any] | None = None,
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> tuple[str, str] | None:
    """兼容包装入口：委托单次统一评估器 _evaluate_inspect_vision_receipt 仅在肯定消歧时返回 (oid, det_id)。"""
    res = _evaluate_inspect_vision_receipt(
        daemon=daemon,
        tool_res=tool_res,
        target_category=target_category,
        cur_kf_id=cur_kf_id,
        current_detections=current_detections,
        min_det_score=min_det_score,
        call_arguments=call_arguments,
        goal_modality=goal_modality,
        target_description=target_description,
        reference_image_path=reference_image_path,
        reference_image_embedding=reference_image_embedding,
        target_description_embedding=target_description_embedding,
        excluded_object_ids=excluded_object_ids,
    )
    if res is not None and bool(res.get("disambiguated", False)):
        return (str(res["verified_object_id"]), str(res["verified_detection_id"]))
    return None


def _detect_explicit_visual_contradiction_for_object(
    *,
    tool_name: str,
    tool_res: Any,
    daemon: Any,
    target_category: str,
    bound_object_id: str,
    bound_det_id: str | None,
    cur_kf_id: str | None,
    current_detections: Sequence[Any],
    goal_modality: str = "object",
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    min_det_score: float = 0.25,
) -> bool:
    """区分普通未命中与针对已签发对象 A 的同帧明确视觉反证（强竞争分/abstain/重叠混淆/模态失配），命中则立即撤销旧凭据。"""
    if not bound_object_id or daemon is None or bool(getattr(tool_res, "is_error", False)):
        return False
    payload = getattr(tool_res, "payload", None)
    if not isinstance(payload, Mapping):
        return False

    anchor_xyz = _object_anchor_world_xyz(daemon, bound_object_id, cur_kf_id)
    memory = getattr(daemon, "memory", None)
    objs = getattr(getattr(memory, "graph", None), "objects", None)
    node = objs.get(bound_object_id) if isinstance(objs, dict) else None
    ext = (
        _safe_xyz_tuple(getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0)))
        if node is not None
        else (0.0, 0.0, 0.0)
    ) or (0.0, 0.0, 0.0)
    tol_xy = max(0.75, 0.5 * max(abs(ext[0]), abs(ext[1])) + 0.35)
    tol_z = max(0.65, 0.5 * abs(ext[2]) + 0.35)

    def _det_targets_bound_object(det_like: Any, det_id_str: str = "") -> bool:
        raw_oid = (
            det_like.get("object_id") or det_like.get("matched_object_id")
            if isinstance(det_like, Mapping)
            else (getattr(det_like, "object_id", None) or getattr(det_like, "matched_object_id", None))
        )
        if isinstance(raw_oid, str) and raw_oid.strip():
            return raw_oid.strip() == bound_object_id
        if bound_det_id and det_id_str and det_id_str == bound_det_id:
            return True
        if anchor_xyz is not None:
            d_wxyz = _detection_world_xyz(daemon, det_like, cur_kf_id)
            if d_wxyz is None and isinstance(det_like, Mapping):
                d_wxyz = _safe_xyz_tuple(det_like.get("world_xyz"))
            if d_wxyz is not None:
                return (
                    math.hypot(d_wxyz[0] - anchor_xyz[0], d_wxyz[1] - anchor_xyz[1]) <= tol_xy
                    and abs(d_wxyz[2] - anchor_xyz[2]) <= tol_z
                )
        return False

    if tool_name == "inspect_vision":
        payload_dets = payload.get("detections")
        if not isinstance(payload_dets, Sequence):
            return False
        for item in payload_dets:
            if not isinstance(item, Mapping):
                continue
            did = str(item.get("id") or item.get("det_id") or "").strip()
            det_obj = _lookup_current_detection_by_id(current_detections, did) if did else None
            probe = det_obj if det_obj is not None else item
            if not _det_targets_bound_object(probe, did):
                continue
            lbl = str(item.get("label") or (getattr(det_obj, "label", "") if det_obj is not None else "")).strip()
            sc = float(item.get("score", getattr(det_obj, "score", 0.0) if det_obj is not None else 0.0) or 0.0)
            if bool(item.get("abstain", False)) or (det_obj is not None and bool(getattr(det_obj, "abstain", False))):
                return True
            if _det_has_competing_candidate_score(item, target_category) or (
                det_obj is not None and _det_has_competing_candidate_score(det_obj, target_category)
            ):
                return True
            if lbl and _is_confusable_label_for_target(lbl, target_category) and sc >= 0.35:
                return True
            if (
                str(goal_modality or "object").strip().lower() in ("image", "description")
                and lbl
                and label_morphology_match(target_category, lbl)
                and not _verify_instance_modality_match(
                    goal_modality=goal_modality,
                    daemon=daemon,
                    target_category=target_category,
                    verified_object_id=bound_object_id,
                    det=det_obj,
                    matched_item=item,
                    payload=payload,
                    target_description=target_description,
                    reference_image_path=reference_image_path,
                    reference_image_embedding=reference_image_embedding,
                    target_description_embedding=target_description_embedding,
                    min_det_score=min_det_score,
                )
            ):
                return True
        return False

    if tool_name == "query_pixel_3d":
        resolved_px = payload.get("resolved_pixel_xy") or payload.get("pixel_xy")
        if not isinstance(resolved_px, (list, tuple)) or len(resolved_px) < 2:
            return False
        u, v = float(resolved_px[0]), float(resolved_px[1])
        for det in current_detections or ():
            if not _pixel_hits_detection(det, u, v, require_mask=True):
                continue
            did = str(getattr(det, "det_id", "") or "").strip()
            if not _det_targets_bound_object(det, did):
                continue
            lbl = str(getattr(det, "label", "") or "").strip()
            if bool(getattr(det, "abstain", False)) or _det_has_competing_candidate_score(det, target_category):
                return True
            if lbl and _is_confusable_label_for_target(lbl, target_category):
                return True
            if (
                str(goal_modality or "object").strip().lower() in ("image", "description")
                and lbl
                and label_morphology_match(target_category, lbl)
                and not _verify_instance_modality_match(
                    goal_modality=goal_modality,
                    daemon=daemon,
                    target_category=target_category,
                    verified_object_id=bound_object_id,
                    det=det,
                    payload=payload,
                    target_description=target_description,
                    reference_image_path=reference_image_path,
                    reference_image_embedding=reference_image_embedding,
                    target_description_embedding=target_description_embedding,
                    min_det_score=min_det_score,
                )
            ):
                return True
        return False

    if tool_name == "observe_landmark":
        obs_oid = str(payload.get("object_id") or "").strip()
        obs_det_id = str(payload.get("det_id") or payload.get("detection_id") or "").strip()
        obs_lbl = str(payload.get("label") or "").strip()
        det_obj = _lookup_current_detection_by_id(current_detections, obs_det_id) if obs_det_id else None
        targets_bound = bool(
            (obs_oid and obs_oid == bound_object_id)
            or (bound_det_id and obs_det_id and obs_det_id == bound_det_id)
            or (det_obj is not None and _det_targets_bound_object(det_obj, obs_det_id))
        )
        if not targets_bound:
            return False
        if payload.get("grounded") is False and str(payload.get("reason") or "").strip() == "refuted_label_suppressed":
            return True
        if obs_lbl and _is_confusable_label_for_target(obs_lbl, target_category):
            return True
        if det_obj is not None and (
            bool(getattr(det_obj, "abstain", False))
            or _det_has_competing_candidate_score(det_obj, target_category)
            or _is_confusable_label_for_target(str(getattr(det_obj, "label", "") or ""), target_category)
        ):
            return True
        if (
            str(goal_modality or "object").strip().lower() in ("image", "description")
            and obs_lbl
            and label_morphology_match(target_category, obs_lbl)
            and not _verify_instance_modality_match(
                goal_modality=goal_modality,
                daemon=daemon,
                target_category=target_category,
                verified_object_id=bound_object_id,
                det=det_obj,
                payload=payload,
                target_description=target_description,
                reference_image_path=reference_image_path,
                reference_image_embedding=reference_image_embedding,
                target_description_embedding=target_description_embedding,
                min_det_score=min_det_score,
            )
        ):
            return True
        return False

    return False


def _evaluate_subtask_verification_tool(
    *,
    tool_name: str,
    tool_res: Any,
    target_category: str,
    prev_prims: int,
    cur_prims: int,
    prev_kf_id: str | None,
    cur_kf_id: str | None,
    subtask_observed_kf_ids: set[str],
    current_detections: Sequence[Any] = (),
    min_det_score: float = 0.25,
    vision_enabled: bool = True,
    daemon: Any = None,
    goal_modality: str = "object",
    call_arguments: Mapping[str, Any] | None = None,
    target_description: str | None = None,
    reference_image_path: Path | str | None = None,
    reference_image_embedding: Sequence[float] | None = None,
    target_description_embedding: Sequence[float] | None = None,
    excluded_object_ids: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """判定工具回执是否满足当前子任务独立核验凭据签发条件；严格绑定有限三维点、全前景遮挡仲裁与真实模态。"""
    del vision_enabled
    if bool(getattr(tool_res, "is_error", False)):
        return None
    payload = getattr(tool_res, "payload", None)
    if not isinstance(payload, Mapping):
        return None
    if payload.get("ok") is False or payload.get("valid") is False:
        return None
    if payload.get("error"):
        return None
    status_norm = str(payload.get("status") or "").strip().lower()
    if status_norm in _FAILED_TOOL_STATUSES:
        return None
    if not cur_kf_id or str(cur_kf_id) not in subtask_observed_kf_ids:
        return None

    target_dets = _matching_target_detections(
        current_detections, target_category, min_score=min_det_score
    )
    is_floor_target = classify_target_morphology(target_category) == "flat_floor"
    modality_norm = str(goal_modality or "object").strip().lower()

    if tool_name == "query_pixel_3d":
        if payload.get("valid") is not True:
            return None
        if payload.get("within_observed_map") is False:
            return None
        # 严格要求 source_keyframe_id 存在且等于当前最新关键帧，拒绝缺帧或旧帧像素
        src_kf = payload.get("source_keyframe_id")
        if src_kf is None or str(src_kf) != str(cur_kf_id):
            return None
        # 掩码仅属于前视相机，必须核对 resolved_view == 'front'，防止后/侧视图墙面像素误命中前视掩码
        resolved_view = str(payload.get("resolved_view") or payload.get("view") or "").strip().lower()
        if resolved_view != "front":
            return None
        surf_class = str(payload.get("surface_class") or "").strip().lower()
        surf_warn = str(payload.get("surface_warning") or "").strip()
        if surf_class in ("ceiling", "far_wall_or_background", "distant_wall"):
            return None
        if surf_class == "floor" and not is_floor_target:
            return None
        if surf_warn and surf_class != "near_vertical_wall" and not (is_floor_target and surf_class == "floor"):
            return None

        resolved_px = payload.get("resolved_pixel_xy") or payload.get("pixel_xy")
        if not isinstance(resolved_px, (list, tuple)) or len(resolved_px) < 2:
            return None
        # 像素入口先验有限 3D 点：缺失或含 NaN/inf 直接拒签，绝不落回入库边单独签发
        pixel_wxyz = _safe_xyz_tuple(payload.get("world_xyz"))
        if pixel_wxyz is None:
            return None
        u, v = float(resolved_px[0]), float(resolved_px[1])

        # 先在同帧前视全部检测（不先按目标类过滤）中收集全部掩码命中，执行前景遮挡仲裁
        all_mask_hits = [
            d for d in (current_detections or ()) if _pixel_hits_detection(d, u, v, require_mask=True)
        ]
        if not all_mask_hits:
            return None
        target_det_ids_obj = {id(d) for d in target_dets}
        target_mask_hits = [d for d in all_mask_hits if id(d) in target_det_ids_obj]
        if not target_mask_hits:
            return None

        def _hit_px_dist(det_obj: Any) -> float:
            dw = _detection_world_xyz(daemon, det_obj, cur_kf_id)
            return math.dist(dw, pixel_wxyz) if dw is not None else float("inf")

        def _hit_surf(det_obj: Any) -> float:
            raw_s = getattr(det_obj, "surface_distance_m", float("inf"))
            try:
                val = float(raw_s)
                return val if math.isfinite(val) else float("inf")
            except (TypeError, ValueError):
                return float("inf")

        best_target_px_dist = min(_hit_px_dist(d) for d in target_mask_hits)
        best_target_surf = min(_hit_surf(d) for d in target_mask_hits)
        for cand_occ in all_mask_hits:
            if id(cand_occ) in target_det_ids_obj:
                continue
            occ_px_d = _hit_px_dist(cand_occ)
            occ_surf = _hit_surf(cand_occ)
            # 先在全部命中表面中确立唯一前景所有者：非目标检测更近或与目标差距落入测量容差时均判归属不确定拒签
            if math.isfinite(occ_px_d):
                if occ_px_d <= best_target_px_dist + 0.05:
                    return None
                if (
                    math.isfinite(occ_surf)
                    and math.isfinite(best_target_surf)
                    and occ_surf <= best_target_surf + 0.15
                    and occ_px_d <= max(0.65, best_target_px_dist + 0.25)
                ):
                    return None
            else:
                if not math.isfinite(occ_surf) or not math.isfinite(best_target_surf):
                    return None
                if occ_surf <= best_target_surf + 0.15:
                    return None

        consistent_hits: list[tuple[Any, str, str]] = []
        for cand_det in target_mask_hits:
            cand_det_id = str(getattr(cand_det, "det_id", "") or "").strip()
            if not cand_det_id:
                continue
            cand_oid = _resolve_unique_detection_object_id(
                daemon,
                target_category,
                kf_id=cur_kf_id,
                det=cand_det,
                world_xyz=pixel_wxyz,
            )
            if cand_oid and str(cand_oid) not in excluded_object_ids:
                consistent_hits.append((cand_det, str(cand_oid), cand_det_id))
        distinct_oids = {oid for _, oid, _ in consistent_hits}
        if len(distinct_oids) != 1:
            return None
        hit_det, verified_oid, det_id = max(
            consistent_hits,
            key=lambda item: float(getattr(item[0], "score", 0.0) or 0.0),
        )
        # 复核全局记忆中是否存在更近或直接重合的非目标对象解释该像素三维点（防前景遮挡物落入容差误签给目标）
        memory = getattr(daemon, "memory", None)
        all_objs = getattr(getattr(memory, "graph", None), "objects", None)
        target_anchor = _object_anchor_world_xyz(daemon, verified_oid, cur_kf_id)
        if isinstance(all_objs, dict) and target_anchor is not None:
            d_target_px = math.dist(pixel_wxyz, target_anchor)
            for other_oid, other_node in all_objs.items():
                if other_oid == verified_oid:
                    continue
                other_lbl = str(getattr(other_node, "label", "") or "").strip()
                if other_lbl and label_morphology_match(target_category, other_lbl) and not _is_confusable_label_for_target(
                    other_lbl, target_category
                ):
                    continue
                o_anchor = _object_anchor_world_xyz(daemon, other_oid, cur_kf_id)
                if o_anchor is None:
                    continue
                d_other_px = math.dist(pixel_wxyz, o_anchor)
                if (d_other_px < d_target_px - 0.10 and d_other_px <= 0.45) or (
                    d_other_px <= 0.05 and d_other_px <= d_target_px + 0.05
                ):
                    return None
        if _detect_explicit_visual_contradiction_for_object(
            tool_name=tool_name,
            tool_res=tool_res,
            daemon=daemon,
            target_category=target_category,
            bound_object_id=str(verified_oid),
            bound_det_id=det_id,
            cur_kf_id=cur_kf_id,
            current_detections=current_detections,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=verified_oid,
            det=hit_det,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        return {
            "source_tool": tool_name,
            "view": resolved_view,
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(verified_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
        }

    if tool_name == "inspect_vision":
        return _evaluate_inspect_vision_receipt(
            daemon=daemon,
            tool_res=tool_res,
            target_category=target_category,
            cur_kf_id=cur_kf_id,
            current_detections=current_detections,
            min_det_score=min_det_score,
            call_arguments=call_arguments,
            goal_modality=modality_norm,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            excluded_object_ids=excluded_object_ids,
        )

    if tool_name == "observe_landmark":
        if payload.get("grounded") is False:
            return None
        obs_kf = payload.get("keyframe_id")
        if obs_kf is not None and str(obs_kf) != str(cur_kf_id):
            return None
        obs_lbl = str(payload.get("label") or "").strip()
        if (
            not obs_lbl
            or not label_morphology_match(target_category, obs_lbl)
            or _is_confusable_label_for_target(obs_lbl, target_category)
        ):
            return None
        explicit_oid = str(payload.get("object_id") or "").strip()
        if (
            not explicit_oid
            or explicit_oid in excluded_object_ids
            or not _is_object_belief_active_for_target(daemon, explicit_oid, target_category)
        ):
            return None
        # observe_landmark 必须绑定本帧真实存在且唯一归属 explicit_oid 的检测（绝不接受错配 det_B 或用账本 link_id 冒充 det_id）
        matched_det: Any | None = None
        det_id = str(payload.get("det_id") or payload.get("detection_id") or "").strip()
        if det_id:
            cand_det = _lookup_current_detection_by_id(current_detections, det_id)
            if cand_det is None or bool(getattr(cand_det, "abstain", False)):
                return None
            cand_lbl = str(getattr(cand_det, "label", "") or "").strip()
            if (
                not cand_lbl
                or not label_morphology_match(target_category, cand_lbl)
                or _is_confusable_label_for_target(cand_lbl, target_category)
                or _det_has_competing_candidate_score(cand_det, target_category)
            ):
                return None
            cand_oid = _resolve_unique_detection_object_id(
                daemon, target_category, kf_id=cur_kf_id, det=cand_det
            )
            if cand_oid != explicit_oid:
                return None
            matched_det = cand_det
        else:
            for d in sorted(target_dets, key=lambda x: float(getattr(x, "score", 0.0) or 0.0), reverse=True):
                d_oid = _resolve_unique_detection_object_id(
                    daemon, target_category, kf_id=cur_kf_id, det=d
                )
                d_id = str(getattr(d, "det_id", "") or "").strip()
                if d_oid == explicit_oid and d_id:
                    matched_det = d
                    det_id = d_id
                    break
        if matched_det is None or not det_id:
            return None
        if not _verify_instance_modality_match(
            goal_modality=modality_norm,
            daemon=daemon,
            target_category=target_category,
            verified_object_id=explicit_oid,
            det=matched_det,
            payload=payload,
            target_description=target_description,
            reference_image_path=reference_image_path,
            reference_image_embedding=reference_image_embedding,
            target_description_embedding=target_description_embedding,
            min_det_score=min_det_score,
        ):
            return None
        return {
            "source_tool": tool_name,
            "view": "front",
            "keyframe_id": str(cur_kf_id),
            "verified_object_id": str(explicit_oid),
            "verified_detection_id": det_id,
            "goal_modality": modality_norm,
            "modality_matched": True,
        }

    if tool_name in _MOTION_VERIFICATION_TOOLS:
        # 单纯原地转向、无目标正检的纯平移均不可签发凭据；description/image 须经视觉/像素核验
        motion_type = str(payload.get("motion_type") or "").strip().lower()
        traveled_raw = payload.get("traveled_m")
        traveled = float(traveled_raw) if isinstance(traveled_raw, (int, float)) else 0.0
        moved_to_new_frame = bool(
            motion_type != "turn_in_place"
            and tool_name != "scan_surroundings"
            and traveled > 0.0
            and cur_prims > prev_prims
            and cur_kf_id != prev_kf_id
        )
        if not moved_to_new_frame:
            return None
        if modality_norm in ("description", "image"):
            return None
        if not target_dets:
            return None
        # 严格按本次检测的唯一归属签发 (det_id, object_id)，绝不按机器人位置补选近邻对象 A
        sorted_dets = sorted(
            target_dets,
            key=lambda d: float(getattr(d, "score", 0.0) or 0.0),
            reverse=True,
        )
        for cand_det in sorted_dets:
            det_id = str(getattr(cand_det, "det_id", "") or "").strip()
            if not det_id:
                continue
            verified_oid = _resolve_unique_detection_object_id(
                daemon,
                target_category,
                kf_id=cur_kf_id,
                det=cand_det,
            )
            if verified_oid:
                return {
                    "source_tool": tool_name,
                    "view": "front",
                    "keyframe_id": str(cur_kf_id),
                    "verified_object_id": str(verified_oid),
                    "verified_detection_id": det_id,
                    "goal_modality": modality_norm,
                    "modality_matched": True,
                }
        return None

    return None


class HabitatAgentRunner:
    """由独立 EmbodiedAgentRuntime 驱动的闭环 Habitat-Sim HM3D 评测器。"""

    def __init__(
        self,
        *,
        scene_dataset_config: str | Path,
        scene_id: str | Path,
        chat_client: OpenCodeToolChatClient,
        output_dir: str | Path,
        stop_radius_m: float = 1.8,
        memory_carryover: bool = True,
        stop_advances_subtask: bool = False,
        pre_stop_sensor_gate: bool = False,
        stop_gate_mode: str = "strict",
        max_pre_stop_rejects: int = 2,
        reset_occupancy_per_subtask: bool = False,
        vision_client: VisionToolClient | None = None,
        vision_enhance_overlay: bool = True,
        vision_score_threshold: float = 0.25,
        vision_fuse_threshold: float = 0.35,
        max_context_tokens: int = 1_000_000,
        soft_compaction_tokens: int = 350_000,
        max_active_images: int | None = 50,
        max_payload_bytes: int | None = 14 * 1024 * 1024,
        image_offload_batch: int = 20,
        image_compress_max_bytes: int | None = 200_000,
        image_jpeg_quality: int = 85,
        enable_vlm_region_summary: bool = True,
        memory_backend: str = "legacy",
        ingest_views: str = "front",
        surround_mode: str | None = "none",
        strict_ingest_parity: bool = False,
        map_feed_mode: str = "global_only",
        enable_pixel_goal: bool = True,
        approach_profile: str = "standard",
        turn_angle_deg: float = 30.0,
        gpu_device_id: int = 0,
        seed: int = 42,
    ) -> None:
        if stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(f"stop_gate_mode must be strict or soft_confirm, got {stop_gate_mode!r}")
        self.scene_dataset_config = str(scene_dataset_config)
        self.scene_id = str(scene_id)
        self.chat_client = chat_client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stop_radius_m = float(stop_radius_m)
        self.memory_carryover = bool(memory_carryover)
        self.stop_advances_subtask = bool(stop_advances_subtask)
        self.pre_stop_sensor_gate = bool(pre_stop_sensor_gate)
        self.stop_gate_mode = str(stop_gate_mode)
        self.max_pre_stop_rejects = max(0, int(max_pre_stop_rejects))
        self.reset_occupancy_per_subtask = bool(reset_occupancy_per_subtask)
        self.vision_client = vision_client
        self.vision_enhance_overlay = bool(vision_enhance_overlay)
        self.vision_score_threshold = float(vision_score_threshold)
        self.vision_fuse_threshold = float(vision_fuse_threshold)
        self.max_context_tokens = int(max_context_tokens)
        self.soft_compaction_tokens = int(soft_compaction_tokens)
        self.max_active_images = max_active_images
        self.max_payload_bytes = max_payload_bytes
        self.image_offload_batch = max(1, int(image_offload_batch))
        self.image_compress_max_bytes = image_compress_max_bytes
        self.image_jpeg_quality = int(image_jpeg_quality)
        self.enable_vlm_region_summary = bool(enable_vlm_region_summary)
        self.memory_backend = normalize_memory_backend(memory_backend)
        self.ingest_views, self.surround_mode = resolve_ingest_and_surround_modes(
            ingest_views,
            surround_mode,
            strict_match=bool(strict_ingest_parity),
        )
        self.strict_ingest_parity = bool(strict_ingest_parity)
        self.map_feed_mode = normalize_map_feed_mode(map_feed_mode)
        self.enable_pixel_goal = bool(enable_pixel_goal)
        self.approach_profile = normalize_approach_profile(approach_profile)
        turn_deg = float(turn_angle_deg)
        if not math.isfinite(turn_deg) or turn_deg <= 0.0:
            raise ValueError(f"turn_angle_deg must be > 0, got {turn_angle_deg!r}")
        self.turn_angle_deg = turn_deg
        self.gpu_device_id = int(gpu_device_id)
        self.seed = int(seed)

    def _create_sim(self) -> Any:
        return create_habitat_sim(
            scene_dataset_config=self.scene_dataset_config,
            scene_id=self.scene_id,
            surround_mode=self.surround_mode,
            turn_angle_deg=self.turn_angle_deg,
            gpu_device_id=self.gpu_device_id,
            ingest_views=self.ingest_views,
        )

    @staticmethod
    def _on_sim(sim_obj: Any, fn: Callable[[Any], Any]) -> Any:
        return run_on_sim(sim_obj, fn)

    @staticmethod
    def _geodesic_dist(sim: Any, start_hab: Sequence[float], end_hab: Sequence[float]) -> float:
        return compute_geodesic_dist(sim, start_hab, end_hab)

    def _eval_gt_proximity(
        self,
        sim: Any,
        robot_hab: Sequence[float],
        gt_list: Sequence[HabitatObjectGT],
        stop_radius_m: float,
    ) -> tuple[float, float, bool, HabitatObjectGT | None, dict[str, bool]]:
        return eval_gt_proximity(
            sim,
            robot_hab,
            gt_list,
            stop_radius_m,
            on_sim_fn=self._on_sim,
            geodesic_dist_fn=self._geodesic_dist,
        )

    def _render_reference_goal_image(
        self,
        sim: Any,
        *,
        cam_pos_hab: Sequence[float],
        cam_rot_xyzw: Sequence[float],
        hfov_deg: float | None = None,
        out_path: Path,
    ) -> Path | None:
        """渲染私有 GOAT 参考图像位姿，且不改变机器人状态或地图。"""
        return render_reference_goal_image(
            sim,
            cam_pos_hab=cam_pos_hab,
            cam_rot_xyzw=cam_rot_xyzw,
            hfov_deg=hfov_deg,
            out_path=out_path,
            image_jpeg_quality=self.image_jpeg_quality,
            on_sim_fn=self._on_sim,
        )

    def run_sequential_episode(
        self,
        subtasks: Sequence[HabitatSubtaskSpec],
        *,
        start_hab: Sequence[float] | None = None,
        start_rot_xyzw: Sequence[float] | None = None,
        private_gt_override: dict[str, list[HabitatObjectGT]] | None = None,
        private_ref_poses_by_subtask_id: Mapping[
            str,
            tuple[Sequence[float], Sequence[float]]
            | tuple[Sequence[float], Sequence[float], float | None],
        ] | None = None,
        independent_subtasks: bool = False,
        shared_scene_host: Any = None,
        session_id: str | None = None,
        eval_mode_label: str | None = None,
        stop_gate_mode: str | None = None,
    ) -> dict[str, Any]:
        import quaternion

        episode_stop_gate_mode = self.stop_gate_mode if stop_gate_mode is None else str(stop_gate_mode)
        if episode_stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(
                f"stop_gate_mode must be strict or soft_confirm, got {episode_stop_gate_mode!r}"
            )

        t_ep = time.perf_counter()
        owns_sim = shared_scene_host is None
        sid = str(session_id or f"sess_{self.seed}_{int(time.time() * 1000) % 100000}").strip()
        fb_switches_start = int(getattr(self.chat_client, "fallback_switches", 0))
        fb_served_start = int(getattr(self.chat_client, "fallback_served_turns", 0))
        if owns_sim:
            sim: Any = self._create_sim()
        else:
            sim = shared_scene_host.create_session(sid)

        try:
            cot_log_path = self.output_dir / "agent_cot_traces.jsonl"
            cot_log_path.write_text("", encoding="utf-8")

            target_cats = sorted({st.target_category.strip().lower() for st in subtasks})
            max_stop_r = max((float(st.stop_radius_m) for st in subtasks), default=self.stop_radius_m)
            if private_gt_override is not None:
                private_gt = private_gt_override
            elif not owns_sim and bool(getattr(shared_scene_host, "gt_precomputed", False)):
                private_gt = shared_scene_host.private_gt
            else:
                private_gt = self._on_sim(
                    sim,
                    lambda raw_sim: build_private_hm3d_gt(
                        raw_sim,
                        target_categories=target_cats,
                        num_samples=260,
                        seed=self.seed,
                        max_view_dist_m=max_stop_r,
                    ),
                )

            reg_summarizer = (
                _build_vlm_region_summarizer(self.chat_client.config, self.output_dir)
                if self.enable_vlm_region_summary
                else None
            )
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=self.output_dir,
                stop_radius_m=self.stop_radius_m,
                vision_client=self.vision_client,
                vision_enhance_overlay=self.vision_enhance_overlay,
                vision_score_threshold=self.vision_score_threshold,
                vision_fuse_threshold=self.vision_fuse_threshold,
                memory_backend=self.memory_backend,
                ingest_views=self.ingest_views,
                approach_profile=self.approach_profile,
                strict_ingest_parity=self.strict_ingest_parity,
                region_summarizer_fn=reg_summarizer,
            )

            # 每个会话独占一个 NavMesh。只有精确位置与同一冻结实例集合
            # 完全一致时才可复用结果（包括跨 RPC 封装调用）。
            cached_targets = None
            cached_key = None
            cached_result = None

            def proximity(sim_obj, position, targets, radius):
                nonlocal cached_targets, cached_key, cached_result
                key = (tuple(position), radius)
                if targets is not cached_targets or key != cached_key:
                    cached_result = self._eval_gt_proximity(sim_obj, position, targets, radius)
                    cached_targets, cached_key = targets, key
                return cached_result

            active_state: dict[str, Any] = {
                "target": "",
                "gt_list": [],
                "stop_radius_m": self.stop_radius_m,
                "max_prim_budget": 500,
                "traveled_m": 0.0,
                "primitives_used": 0,
                "oracle_reached": False,
                "min_gt_geo_m": float("inf"),
                "min_gt_euc_m": float("inf"),
                "reached_by_radius": empty_radius_flags(),
                "first_stop_attempted": False,
                "first_stop_success": False,
                "first_stop_gt_geo_m": None,
                "first_stop_gt_euc_m": None,
                "first_stop_traveled_m": None,
                "first_stop_reached_by_radius": None,
                "false_stops": 0,
                "stop_verified_gt": False,
            }
            stepper = EpisodeStepper(
                sim=sim,
                daemon=daemon,
                seed=self.seed,
                approach_profile=self.approach_profile,
                active_state=active_state,
                on_sim_fn=self._on_sim,
                eval_gt_proximity_fn=proximity,
            )

            def _sample_init_pose(raw_sim: Any) -> np.ndarray:
                stepper.seed_pathfinder(raw_sim, 1)
                if start_hab is not None:
                    pt = np.asarray(start_hab, dtype=np.float32)
                else:
                    avail_cats = [c for c in target_cats if private_gt.get(c)]
                    pt = np.asarray(raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32)
                    for _ in range(40):
                        cand_pt = np.asarray(
                            raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                        )
                        if all(
                            math.isfinite(
                                proximity(
                                    raw_sim, cand_pt, private_gt.get(c, []), max_stop_r
                                )[1]
                            )
                            for c in avail_cats
                        ):
                            pt = cand_pt
                            break
                st0 = raw_sim.agents[0].get_state()
                st0.position = pt
                if start_rot_xyzw is not None and len(start_rot_xyzw) >= 4:
                    rx, ry, rz, rw = [float(v) for v in start_rot_xyzw[:4]]
                    st0.rotation = quaternion.quaternion(rw, rx, ry, rz)
                else:
                    st0.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
                raw_sim.agents[0].set_state(st0)
                return pt

            init_pt = self._on_sim(sim, _sample_init_pose)

            shared_context: PrefixStableContextManager | None = None
            runtime: EmbodiedAgentRuntime | None = None

            frame_store = ObservationFrameStore()
            tools = build_agent_tools(
                frame_store=frame_store,
                daemon=daemon,
                active_target_getter=lambda: str(active_state["target"]),
                step_goal_fn=stepper.step_goal,
                step_primitives_fn=stepper.step_prims,
                step_stairs_fn=stepper.step_stairs,
                record_zone_annotation_fn=stepper.record_zone_note,
                surround_mode=self.surround_mode,
                map_feed_mode=self.map_feed_mode,
                enable_pixel_goal=self.enable_pixel_goal,
                approach_profile=self.approach_profile,
                turn_step_deg=self.turn_angle_deg,
            )

            eff_memory_carryover = (not independent_subtasks) and bool(self.memory_carryover)
            eff_occupancy_carryover = eff_memory_carryover and (not self.reset_occupancy_per_subtask)
            subtask_reports: list[dict[str, Any]] = []
            raw_parity_reports: list[dict[str, Any]] = []
            init_obs_seq = [0]
            for sub_idx, subtask in enumerate(subtasks, start=1):
                confirmed_demoted = 0
                if sub_idx > 1 and not eff_memory_carryover:
                    frame_store.clear_history()
                if independent_subtasks and sub_idx > 1:
                    daemon.reset_world(
                        keep_memory=False,
                        keep_occupancy=False,
                        preserve_ingest_telemetry=True,
                    )
                    shared_context = None
                    runtime = None
                    cat_gts = (
                        private_gt[subtask.subtask_id]
                        if subtask.subtask_id in private_gt
                        else private_gt.get(subtask.target_category.strip().lower(), [])
                    )

                    def _respawn(raw_sim: Any) -> None:
                        stepper.seed_pathfinder(raw_sim, 3)
                        sub_init_pt = init_pt
                        for _ in range(40):
                            cand_pt = np.asarray(
                                raw_sim.pathfinder.get_random_navigable_point(), dtype=np.float32
                            )
                            if not cat_gts:
                                sub_init_pt = cand_pt
                                break
                            _, dg, _, _, _ = proximity(
                                raw_sim, cand_pt, cat_gts, subtask.stop_radius_m
                            )
                            if math.isfinite(dg) and dg >= 1.5:
                                sub_init_pt = cand_pt
                                break
                        st_r = raw_sim.agents[0].get_state()
                        st_r.position = sub_init_pt
                        st_r.rotation = quaternion.from_rotation_vector([0.0, 0.0, 0.0])
                        raw_sim.agents[0].set_state(st_r)

                    self._on_sim(sim, _respawn)
                elif sub_idx > 1:
                    if not eff_memory_carryover:
                        # 冷启动消融臂在跨子任务时同步清空占据图与运动索引，但保留整集级视角入库遥测
                        daemon.reset_world(
                            keep_memory=False,
                            keep_occupancy=False,
                            preserve_ingest_telemetry=True,
                        )
                        shared_context = None
                        runtime = None
                    else:
                        if not eff_occupancy_carryover:
                            daemon.reset_world(
                                keep_memory=True,
                                keep_occupancy=False,
                                preserve_ingest_telemetry=True,
                            )
                        # 保留跨任务拓扑与候选坐标，经规范接口作废旧 confirmed 并隔离新任务展示槽绑定
                        confirmed_demoted = invalidate_subtask_confirmed_beliefs(
                            daemon,
                            subtask_id=subtask.subtask_id,
                        )
                        reset_subtask_rank_bindings(daemon, subtask_key=subtask.subtask_id)

                category = subtask.target_category.strip()
                description = (getattr(subtask, 'description', None) or '').strip()
                instruction = (getattr(subtask, 'instruction', None) or '').strip()
                target_description = next((
                    text for text in (description, instruction)
                    if text and text.rstrip('.!?').strip().casefold() != category.casefold()
                ), None)
                if target_description is None and getattr(subtask, 'goal_modality', None) == 'description':
                    target_description = description or instruction or category
                daemon.set_active_target(category, target_description=target_description)
                gt_list = (
                    private_gt[subtask.subtask_id]
                    if subtask.subtask_id in private_gt
                    else private_gt.get(subtask.target_category.strip().lower(), [])
                )
                _, _, sub_start_h = daemon.agent_pose()
                init_euc_m, optimal_geo_m, reached_init, _, init_flags = proximity(
                    sim, sub_start_h, gt_list, subtask.stop_radius_m
                )
                if not gt_list or not math.isfinite(optimal_geo_m):
                    invalid_row = {
                        "subtask_id": subtask.subtask_id,
                        "target_category": subtask.target_category,
                        "valid_gt": bool(gt_list),
                        "skipped_reason": "unreachable_from_start" if gt_list else "missing_gt",
                        "first_stop_attempted": False,
                        "first_stop_status": "not_attempted",
                        "first_stop_reached_by_radius": None,
                        "sr": 0.0,
                        "first_stop_sr": 0.0,
                        "osr": 0.0,
                        "spl": 0.0,
                        "optimal_geodesic_m": None,
                        "traveled_m": 0.0,
                        "stop_called": False,
                        "steps_used": 0,
                        "memory_diagnostics": daemon.memory.diagnostic_metrics(),
                    }
                    subtask_reports.append(invalid_row)
                    raw_parity_reports.append(invalid_row)
                    continue

                active_state.update(
                    {
                        "target": subtask.target_category,
                        "gt_list": gt_list,
                        "stop_radius_m": float(subtask.stop_radius_m),
                        "max_prim_budget": max(1, int(subtask.max_primitive_steps)),
                        "traveled_m": 0.0,
                        "primitives_used": 0,
                        "oracle_reached": bool(reached_init),
                        "min_gt_geo_m": float(optimal_geo_m),
                        "min_gt_euc_m": float(init_euc_m),
                        "reached_by_radius": dict(init_flags),
                        "first_stop_attempted": False,
                        "first_stop_success": False,
                        "first_stop_radius_flags": None,
                        "first_stop_gt_geo_m": None,
                        "first_stop_gt_euc_m": None,
                        "first_stop_traveled_m": None,
                        "first_stop_reached_by_radius": None,
                        "false_stops": 0,
                        "stop_verified_gt": False,
                        "subtask_confirmed_beliefs_reset": int(confirmed_demoted),
                        "subtask_fresh_verification_rejects": 0,
                        "stop_gate_exhausted_events": 0,
                        "stop_gate_replan_exhausted": False,
                    }
                )

                stop_contract = resolve_stop_contract(
                    eval_mode_label=eval_mode_label,
                    approach_profile=self.approach_profile,
                    stop_radius_m=float(subtask.stop_radius_m),
                )
                daemon.stop_radius_m = float(stop_contract.verifier_stop_radius_m)
                daemon.memory.default_stop_radius_m = float(stop_contract.verifier_stop_radius_m)
                ing0 = daemon.ingest_sensor_frame(
                    force_keyframe=True,
                    run_baseline_vision=True,
                    active_target=subtask.target_category,
                )
                init_obs_raw = sim.get_sensor_observations()
                if self.surround_mode != "none" and self.ingest_views != "surround4":
                    update_surround_occupancy(daemon, init_obs_raw)
                init_obs_seq[0] += 1
                init_imgs: list[ImageAttachment] = []
                ref_imgs: list[ImageAttachment] = []
                subtask_ref_path: Path | None = None
                if (
                    private_ref_poses_by_subtask_id is not None
                    and subtask.subtask_id in private_ref_poses_by_subtask_id
                ):
                    import re as _re

                    ref_spec = private_ref_poses_by_subtask_id[subtask.subtask_id]
                    ref_pos = ref_spec[0]
                    ref_rot = ref_spec[1]
                    ref_hfov = float(ref_spec[2]) if len(ref_spec) >= 3 and ref_spec[2] is not None else None
                    safe_sid = _re.sub(r"[^A-Za-z0-9._-]+", "_", subtask.subtask_id).strip("._-") or "ref"
                    ref_path = self._render_reference_goal_image(
                        sim,
                        cam_pos_hab=ref_pos,
                        cam_rot_xyzw=ref_rot,
                        hfov_deg=ref_hfov,
                        out_path=daemon.frames_dir / f"goal_ref_{safe_sid}.jpg",
                    )
                    if ref_path is None:
                        raise RuntimeError(f"reference_image_render_failed: {subtask.subtask_id}")
                    subtask_ref_path = ref_path
                    att_ref = ImageAttachment(
                        ref_path,
                        "TARGET_REFERENCE_IMAGE (find this exact target object instance)",
                    )
                    ref_imgs.append(att_ref)
                    init_imgs.append(att_ref)
                init_imgs.extend(
                    render_surround_images(
                        obs=init_obs_raw,
                        frames_dir=daemon.frames_dir,
                        seq=init_obs_seq[0],
                        surround_mode=self.surround_mode,
                        front_vis_path=daemon.current_vis_rgb_path,
                        front_raw_path=daemon.current_raw_rgb_path,
                        prefix="init",
                        frame_store=frame_store,
                        robot_pose=daemon.agent_pose()[:2],
                        keyframe_id=daemon.current_kf_id,
                        sensor_poses=capture_sensor_poses(sim),
                    )
                )
                init_imgs.extend(
                    render_map_attachments(
                        daemon,
                        subtask.target_category,
                        frames_dir=daemon.frames_dir,
                        seq=init_obs_seq[0],
                        map_feed_mode=self.map_feed_mode,
                        include_floorplan=True,
                        force_floorplan=True,
                        prefix="init",
                    )
                )

                raw_cands0 = daemon.current_candidates(subtask.target_category)
                cands0 = enrich_candidates_for_tool(
                    daemon,
                    raw_cands0,
                    robot_xyz=ing0["robot_mem"],
                    record_bindings=True,
                )
                subtask_goal_modality = (
                    "image"
                    if ref_imgs
                    else (
                        "description"
                        if (
                            getattr(subtask, "goal_modality", None) == "description"
                            or bool(description)
                        )
                        else "object"
                    )
                )
                subtask_ref_embedding: Sequence[float] | None = None
                if (
                    subtask_goal_modality == "image"
                    and subtask_ref_path is not None
                    and getattr(daemon, "vision_client", None) is not None
                    and callable(getattr(daemon.vision_client, "embed_image", None))
                ):
                    # 仅在参考目标经唯一精确定位后对裁切前景计算嵌入，严禁直接对含多实例/背景的整张参考图求嵌入
                    ref_rgb_init = _load_rgb_array(subtask_ref_path)
                    ref_loc_init = (
                        _resolve_localized_reference_crop(
                            ref_rgb_init,
                            daemon=daemon,
                            target_category=subtask.target_category,
                        )
                        if ref_rgb_init is not None
                        else None
                    )
                    if ref_rgb_init is not None and ref_loc_init is not None:
                        crop_path_init = _save_localized_reference_crop(
                            ref_rgb_init, ref_loc_init[1], subtask_ref_path
                        )
                        if crop_path_init is not None:
                            try:
                                subtask_ref_embedding = daemon.vision_client.embed_image(crop_path_init)
                            except Exception:
                                subtask_ref_embedding = None
                subtask_desc_embedding: Sequence[float] | None = None
                if (
                    subtask_goal_modality == "description"
                    and target_description
                    and getattr(daemon, "vision_client", None) is not None
                    and callable(getattr(daemon.vision_client, "embed_text", None))
                ):
                    try:
                        subtask_desc_embedding = daemon.vision_client.embed_text(target_description)
                    except Exception:
                        subtask_desc_embedding = None
                # 跨子任务核验凭据与表面门及拒停预算彻底解耦；图像/描述模态同样强制实例级模态核验
                has_carried_memory_state = bool(
                    confirmed_demoted > 0 or len(daemon.memory.graph.objects) > 0
                )
                fresh_verification_required = bool(
                    subtask_goal_modality in ("image", "description")
                    or (
                        sub_idx > 1
                        and eff_memory_carryover
                        and (
                            self.pre_stop_sensor_gate
                            or (not self.stop_advances_subtask)
                            or has_carried_memory_state
                        )
                    )
                )
                init_obs = {
                    "subtask": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "robot_xyz": ing0["robot_mem"],
                    "yaw_deg": ing0["yaw_deg"],
                    "region_id": ing0["zone_id"],
                    "region_label": ing0.get("region_label", "open_area"),
                    "keyframe_id": ing0["keyframe_id"],
                    "map_revision": daemon.memory.map_revision,
                    "stop_contract": stop_contract.to_prompt_dict(),
                    "confirmed_beliefs_reset": int(confirmed_demoted),
                    "requires_fresh_verification": fresh_verification_required,
                    "map_digest": build_compact_map_digest(daemon, subtask.target_category),
                    "candidates": cands0,
                    "detections": [g.to_prompt_dict() for g in daemon.current_detections[:8]],
                    "global_region_memory": daemon.region_memory.region_summaries(ing0["robot_mem"]),
                }

                is_transition = shared_context is not None
                if is_transition and shared_context is not None:
                    shared_context.set_active_reference_images(())
                    if shared_context.needs_token_compaction():
                        shared_context.compact(daemon.milestone_summary(subtask.target_category))
                    elif shared_context.needs_image_offload():
                        shared_context.offload_oldest_images()
                        if (
                            shared_context._exceeds_image_or_payload_limits()
                            and len(shared_context._turn_groups) > 1
                        ):
                            shared_context.compact(daemon.milestone_summary(subtask.target_category))
                if shared_context is None:
                    shared_context = PrefixStableContextManager(
                        system_prompt=build_agent_system_prompt(
                            surround_mode=self.surround_mode,
                            map_feed_mode=self.map_feed_mode,
                            enable_pixel_goal=self.enable_pixel_goal,
                            approach_profile=self.approach_profile,
                            eval_mode_label=eval_mode_label,
                            stop_radius_m=float(subtask.stop_radius_m),
                            stop_gate_mode=episode_stop_gate_mode,
                        ),
                        initial_task_prompt=build_subtask_prompt(
                            subtask_index=sub_idx,
                            total_subtasks=len(subtasks),
                            target_category=subtask.target_category,
                            instruction=subtask.instruction,
                            stop_radius_m=float(subtask.stop_radius_m),
                            max_primitive_steps=int(subtask.max_primitive_steps),
                            eval_mode_label=eval_mode_label,
                            approach_profile=self.approach_profile,
                            enable_pixel_goal=self.enable_pixel_goal,
                            is_transition=False,
                            goal_modality=subtask_goal_modality,
                            requires_fresh_verification=fresh_verification_required,
                        ),
                        allowed_image_roots=[self.output_dir.resolve()],
                        max_context_tokens=self.max_context_tokens,
                        soft_compaction_tokens=self.soft_compaction_tokens,
                        keep_recent_groups=4,
                        max_active_images=self.max_active_images,
                        max_payload_bytes=self.max_payload_bytes,
                        image_offload_batch=self.image_offload_batch,
                        image_compress_max_bytes=self.image_compress_max_bytes,
                        image_jpeg_quality=self.image_jpeg_quality,
                    )

                from .sim_helpers import record_accepted_viewpoint_stop

                def _on_stop_attempt(ver: FinishCheckResult) -> None:
                    is_first = not active_state["first_stop_attempted"]
                    active_state["first_stop_attempted"] = True
                    _, _, r_hab = daemon.agent_pose()
                    euc_now, geo_now, _, _, fs_flags = proximity(
                        sim, r_hab, gt_list, subtask.stop_radius_m
                    )
                    if is_first:
                        active_state["first_stop_gt_geo_m"] = float(geo_now)
                        active_state["first_stop_gt_euc_m"] = float(euc_now)
                        active_state["first_stop_traveled_m"] = float(active_state["traveled_m"])
                        active_state["first_stop_radius_flags"] = dict(fs_flags)
                        active_state["first_stop_reached_by_radius"] = {
                            k: bool(active_state["reached_by_radius"].get(k, False) or fs_flags.get(k, False))
                            for k in fs_flags
                        }
                    if ver.allowed:
                        record_accepted_viewpoint_stop(
                            active_state, geo_now, subtask.stop_radius_m, is_first=is_first,
                        )

                _min_clearance_by_profile = {"stretch_viewpoint": 0.25}
                verifier = ObjectNavFinishVerifier(
                    daemon=daemon,
                    target_category=subtask.target_category,
                    stop_radius_m=stop_contract.verifier_stop_radius_m,
                    max_surface_distance_m=stop_contract.online_surface_proxy_m,
                    min_forward_clearance_m=_min_clearance_by_profile.get(self.approach_profile, 0.40),
                    stop_advances_subtask=self.stop_advances_subtask,
                    pre_stop_sensor_gate=self.pre_stop_sensor_gate,
                    stop_gate_mode=episode_stop_gate_mode,
                    max_pre_stop_rejects=self.max_pre_stop_rejects,
                    enable_pixel_goal=self.enable_pixel_goal,
                    on_attempt_cb=_on_stop_attempt,
                )
                if episode_stop_gate_mode == "soft_confirm":
                    verifier.set_soft_context(
                        subtask_id=subtask.subtask_id,
                        goal_modality=subtask_goal_modality,
                        subtask_index=sub_idx,
                        reference_image_path=subtask_ref_path,
                    )

                # 按子任务维护独立核验凭据、finish_latch 与停门耗尽重规划状态机
                subtask_observed_kf_ids: set[str] = (
                    {str(ing0["keyframe_id"])} if ing0.get("keyframe_id") else set()
                )
                subtask_credential: dict[str, Any] = {
                    "required": fresh_verification_required,
                    "issued": False,
                    "ever_issued": False,
                    "source_tool": None,
                    "view": None,
                    "keyframe_id": None,
                    "issued_map_revision": None,
                    "verified_object_id": None,
                    "verified_detection_id": None,
                    "subtask_id": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "goal_modality": subtask_goal_modality,
                    "modality_matched": False,
                    "revoked_reason": "",
                    "active_fresh_claim_key": None,
                    "consecutive_fresh_rejects": 0,
                }
                raw_subtask_cap = int(getattr(verifier, "max_subtask_pre_stop_rejects", 0) or 0)
                max_subtask_reject_budget = (
                    raw_subtask_cap
                    if raw_subtask_cap > 0
                    else max(6, int(self.max_pre_stop_rejects) * 3)
                )
                stop_gate_state: dict[str, Any] = {
                    "consecutive_claim_exhausted": 0,
                    "subtask_total_rejects": 0,
                    "subtask_budget_exhausted": False,
                    "last_exhausted_sig": None,
                    "last_claim_key": None,
                    "force_replan_notice": "",
                }
                finish_latch_state: dict[str, Any] = {
                    "armed": False,
                    "turns_since_armed": 0,
                    "armed_turns_total": 0,
                    "recheck_calls_used": 0,
                    "recheck_calls_blocked": 0,
                    "surface_m": None,
                    "keyframe_id": None,
                }

                def _revoke_subtask_credential(reason: str = "") -> None:
                    """在换帧、反证或改标时立即撤销当前已签发凭据，防止失效凭据在同帧继续放行正式 STOP。"""
                    subtask_credential["issued"] = False
                    subtask_credential["verified_object_id"] = None
                    subtask_credential["verified_detection_id"] = None
                    subtask_credential["issued_map_revision"] = None
                    subtask_credential["modality_matched"] = False
                    if reason:
                        subtask_credential["revoked_reason"] = reason

                def _clear_disambiguation_if_matches(oid: str | None) -> None:
                    """若同帧反证/改标命中已消歧实例，立即清除 daemon 上的消歧凭据。"""
                    cur_d_oid = getattr(daemon, "latest_disambiguated_object_id", None)
                    if not oid or (cur_d_oid is not None and str(cur_d_oid) == str(oid)):
                        daemon.latest_disambiguated_ok = False
                        daemon.latest_disambiguated_object_id = None
                        daemon.latest_disambiguated_det_id = None

                def _disarm_finish_latch() -> None:
                    """出现反证、竞争类、无有效记忆或条件失效时立即解除 finish_latch 并清零复核计数。"""
                    finish_latch_state["armed"] = False
                    finish_latch_state["turns_since_armed"] = 0
                    finish_latch_state["recheck_calls_used"] = 0
                    finish_latch_state["surface_m"] = None
                    finish_latch_state["keyframe_id"] = None

                def _sync_verifier_credential(
                    cred_oid: str | None,
                    *,
                    map_revision: int | None = None,
                    keyframe_id: str | None = None,
                    detection_id: str | None = None,
                    modality_matched: bool | None = None,
                ) -> None:
                    """仅经可信属性/方法向 verifier 同步完整凭据（对象、修订、帧、检测 ID、模态结论）。"""
                    set_cred_fn = getattr(verifier, "set_verified_credential_object_id", None)
                    if callable(set_cred_fn):
                        try:
                            sig = inspect.signature(set_cred_fn)
                            params = sig.parameters
                            has_varkw = any(
                                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                            )
                            cred_kw: dict[str, Any] = {}
                            if has_varkw or "map_revision" in params:
                                cred_kw["map_revision"] = map_revision
                            if has_varkw or "keyframe_id" in params:
                                cred_kw["keyframe_id"] = keyframe_id
                            if has_varkw or "detection_id" in params:
                                cred_kw["detection_id"] = detection_id
                            if has_varkw or "modality_matched" in params:
                                cred_kw["modality_matched"] = modality_matched
                            set_cred_fn(cred_oid, **cred_kw)
                        except (TypeError, ValueError):
                            set_cred_fn(cred_oid)
                    else:
                        setattr(verifier, "verified_credential_object_id", cred_oid)

                def _refresh_finish_latch(*, advance_turn: bool = False) -> None:
                    """向只读 verifier 同步完整凭据（含签发修订）并判定 finish_latch；凭据过期立即解除武装释放复核额度。"""
                    if episode_stop_gate_mode == "soft_confirm":
                        return
                    cur_kf = daemon.current_kf_id
                    cur_map_rev = int(getattr(daemon.memory, "map_revision", 0) or 0)
                    cred_oid_now: str | None = None
                    if subtask_credential["required"]:
                        cand_cred_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                        raw_issued_rev = subtask_credential.get("issued_map_revision")
                        rev_expired = bool(
                            raw_issued_rev is not None and int(raw_issued_rev) != cur_map_rev
                        )
                        if (
                            not subtask_credential["issued"]
                            or subtask_credential["keyframe_id"] != cur_kf
                            or rev_expired
                            or not cand_cred_oid
                            or not subtask_credential.get("modality_matched")
                            or not _is_object_belief_active_for_target(
                                daemon, cand_cred_oid, subtask.target_category
                            )
                        ):
                            if rev_expired and subtask_credential["issued"]:
                                _revoke_subtask_credential("credential_map_revision_stale")
                            _sync_verifier_credential(None)
                            _disarm_finish_latch()
                            return
                        cred_oid_now = cand_cred_oid
                        _sync_verifier_credential(
                            cred_oid_now,
                            map_revision=(int(raw_issued_rev) if raw_issued_rev is not None else None),
                            keyframe_id=(
                                str(subtask_credential["keyframe_id"])
                                if subtask_credential.get("keyframe_id") is not None
                                else None
                            ),
                            detection_id=(
                                str(subtask_credential["verified_detection_id"]).strip() or None
                                if subtask_credential.get("verified_detection_id") is not None
                                else None
                            ),
                            modality_matched=bool(subtask_credential.get("modality_matched", False)),
                        )
                    else:
                        _sync_verifier_credential(None)

                    hard_limit = (
                        stop_contract.online_surface_proxy_m
                        if stop_contract.online_surface_proxy_m is not None
                        else stop_contract.verifier_stop_radius_m
                    )
                    best_surf: float | None = None
                    eval_latch_fn = getattr(verifier, "evaluate_finish_latch_readiness", None)
                    can_arm_fn = getattr(verifier, "can_arm_finish_latch", None)
                    if callable(eval_latch_fn):
                        latch_info = eval_latch_fn(
                            verified_object_id=cred_oid_now,
                            min_det_score=self.vision_score_threshold,
                            hard_limit_m=float(hard_limit),
                        )
                        if not bool(latch_info.get("can_arm", False)):
                            _disarm_finish_latch()
                            return
                        raw_s = latch_info.get("surface_m")
                        best_surf = float(raw_s) if isinstance(raw_s, (int, float)) else 0.0
                    elif callable(can_arm_fn):
                        if not bool(
                            can_arm_fn(
                                verified_object_id=cred_oid_now,
                                min_det_score=self.vision_score_threshold,
                                hard_limit_m=float(hard_limit),
                            )
                        ):
                            _disarm_finish_latch()
                            return
                        all_dets = getattr(daemon, "current_detections", ())
                        dets = _matching_target_detections(
                            all_dets,
                            subtask.target_category,
                            min_score=self.vision_score_threshold,
                        )
                        best_surf = min(
                            (float(getattr(d, "surface_distance_m", float("inf"))) for d in dets),
                            default=0.0,
                        )
                    else:
                        all_dets = getattr(daemon, "current_detections", ())
                        dets = _matching_target_detections(
                            all_dets,
                            subtask.target_category,
                            min_score=self.vision_score_threshold,
                        )
                        close_dets = [
                            d
                            for d in dets
                            if float(getattr(d, "surface_distance_m", float("inf"))) <= float(hard_limit)
                        ]
                        if not close_dets:
                            _disarm_finish_latch()
                            return
                        matched_close = [
                            d
                            for d in close_dets
                            if (
                                (oid_d := _resolve_unique_detection_object_id(
                                    daemon, subtask.target_category, kf_id=cur_kf, det=d
                                ))
                                is not None
                                and (cred_oid_now is None or oid_d == cred_oid_now)
                            )
                        ]
                        if not matched_close:
                            _disarm_finish_latch()
                            return
                        best_target_score = max(
                            float(getattr(d, "score", 0.0) or 0.0) for d in matched_close
                        )
                        if _has_competing_confusor_detection(
                            all_dets, subtask.target_category, best_target_score
                        ):
                            _disarm_finish_latch()
                            return
                        best_surf = min(
                            float(getattr(d, "surface_distance_m", float("inf"))) for d in matched_close
                        )

                    if finish_latch_state["armed"]:
                        if advance_turn:
                            finish_latch_state["turns_since_armed"] = (
                                int(finish_latch_state["turns_since_armed"]) + 1
                            )
                    else:
                        finish_latch_state["armed"] = True
                        finish_latch_state["turns_since_armed"] = 0
                        finish_latch_state["recheck_calls_used"] = 0
                    if advance_turn:
                        finish_latch_state["armed_turns_total"] = (
                            int(finish_latch_state["armed_turns_total"]) + 1
                        )
                    finish_latch_state["surface_m"] = best_surf
                    finish_latch_state["keyframe_id"] = cur_kf

                def _tail_status_hook(_t_idx: int) -> str:
                    _refresh_finish_latch(advance_turn=True)
                    rid = daemon.region_memory.current_region_id or daemon.current_zone_id or "R?"
                    reg_obj = daemon.region_memory.regions.get(str(rid))
                    rlbl = reg_obj.primary_label if reg_obj is not None else "open_area"
                    tex_m = daemon.texture_selector.diagnostic_metrics()
                    parts = [
                        f"[map_rev={daemon.memory.map_revision} | region={rid}({rlbl}) | "
                        f"regions={len(daemon.region_memory.regions)} | "
                        f"tex_kfs={tex_m['retained_texture_keyframes']}/{tex_m['total_candidates_admitted']} | "
                        f"atomic={active_state['primitives_used']}/{active_state['max_prim_budget']}]"
                    ]
                    notice = str(stop_gate_state.get("force_replan_notice") or "").strip()
                    if notice:
                        parts.append(notice)
                    elif finish_latch_state["armed"]:
                        surf_v = float(finish_latch_state["surface_m"] or 0.0)
                        if (
                            int(finish_latch_state["turns_since_armed"]) <= 0
                            and int(finish_latch_state["recheck_calls_used"]) < 1
                        ):
                            parts.append(
                                f"[FINISH_LATCH_ARMED: target identity & distance satisfied "
                                f"(surface={surf_v:.2f}m); perform at most 1 quick contrastive "
                                "check or call finish_task immediately — do NOT back off for framing.]"
                            )
                        else:
                            parts.append(
                                "[FINISH_LATCH_FINAL: verification budget reached; call "
                                "finish_task now unless target was refuted.]"
                            )
                    return "\n".join(parts)

                def _consume_stop_gate_exhaustion(res_chk: FinishCheckResult) -> None:
                    """全入口统一记一次整题拒停计数，并独立消费单声明连续耗尽与整题总上限（绝不因换声明绕过整题上限）。"""
                    if episode_stop_gate_mode == "soft_confirm":
                        return
                    cur_sig = (daemon.current_kf_id, int(active_state["primitives_used"]))
                    if (
                        stop_gate_state["last_exhausted_sig"] is not None
                        and stop_gate_state["last_exhausted_sig"] != cur_sig
                    ):
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = None
                        if not stop_gate_state["subtask_budget_exhausted"]:
                            stop_gate_state["force_replan_notice"] = ""
                    if res_chk.allowed:
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = None
                        stop_gate_state["force_replan_notice"] = ""
                        return

                    # 所有实际处理的 finish_task 拒绝（含缺凭据前置拦截、冲突引用与 verifier 拒绝）共用整题总计数
                    stop_gate_state["subtask_total_rejects"] = (
                        int(stop_gate_state["subtask_total_rejects"]) + 1
                    )
                    meta = res_chk.metadata if isinstance(res_chk.metadata, Mapping) else {}
                    claim_key = str(
                        meta.get("claim_key")
                        or meta.get("resolved_object_id")
                        or res_chk.reason
                        or ""
                    ).strip()
                    subtask_exhausted = bool(
                        meta.get("subtask_budget_exhausted")
                        or (
                            max_subtask_reject_budget > 0
                            and int(stop_gate_state["subtask_total_rejects"]) >= max_subtask_reject_budget
                        )
                    )
                    if isinstance(res_chk.metadata, dict):
                        res_chk.metadata["subtask_total_reject_count"] = int(
                            stop_gate_state["subtask_total_rejects"]
                        )
                        res_chk.metadata["max_subtask_pre_stop_rejects"] = int(
                            max_subtask_reject_budget
                        )
                        if subtask_exhausted:
                            res_chk.metadata["subtask_budget_exhausted"] = True
                            res_chk.metadata["budget_exhausted"] = True
                            res_chk.metadata["reject_exhausted"] = True
                            res_chk.metadata["gate_state"] = "reject_exhausted"
                            res_chk.metadata["force_replan_or_abort"] = True

                    is_exhausted = bool(
                        subtask_exhausted
                        or meta.get("force_replan_or_abort")
                        or meta.get("reject_exhausted")
                        or str(meta.get("gate_state") or "").strip() == "reject_exhausted"
                        or str(meta.get("stop_decision") or "").strip() == "reject_exhausted"
                    )
                    if not is_exhausted:
                        # 遇到普通拒绝（reject_retry）断开上一次连续声明耗尽序列，避免 A,A,B,B 在第 4 次提前误杀
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                        stop_gate_state["last_claim_key"] = claim_key
                        if not stop_gate_state["subtask_budget_exhausted"]:
                            stop_gate_state["force_replan_notice"] = ""
                        return

                    active_state["stop_gate_exhausted_events"] = (
                        int(active_state["stop_gate_exhausted_events"]) + 1
                    )
                    stop_gate_state["last_exhausted_sig"] = cur_sig
                    # 整题总预算耗尽独立消费：达到整题上限后即使交替切换声明 A/B 或冲突引用也立即锁止退出
                    if subtask_exhausted:
                        stop_gate_state["subtask_budget_exhausted"] = True
                        stop_gate_state["last_claim_key"] = claim_key
                        stop_gate_state["force_replan_notice"] = (
                            "[FORCE_ABORT_SUBTASK_STOP_BUDGET: subtask total stop-gate reject budget "
                            "exhausted; further finish_task attempts are blocked.]"
                        )
                        active_state["stop_gate_replan_exhausted"] = True
                        return

                    if (
                        stop_gate_state["last_claim_key"] is not None
                        and claim_key
                        and stop_gate_state["last_claim_key"] != claim_key
                    ):
                        stop_gate_state["consecutive_claim_exhausted"] = 0
                    stop_gate_state["last_claim_key"] = claim_key
                    stop_gate_state["consecutive_claim_exhausted"] = (
                        int(stop_gate_state["consecutive_claim_exhausted"]) + 1
                    )
                    stop_gate_state["force_replan_notice"] = (
                        "[FORCE_REPLAN_REQUIRED: stop gate rejected on exhausted evidence; "
                        "do NOT repeat finish_task without moving or acquiring fresh visual evidence, "
                        "or this subtask will abort.]"
                    )
                    if int(stop_gate_state["consecutive_claim_exhausted"]) >= 2:
                        active_state["stop_gate_replan_exhausted"] = True

                def _resolve_finish_claimed_oid(args_map: Mapping[str, Any]) -> tuple[str | None, str | None]:
                    """统一解析 finish_task 的 object_id / target_object_id / target_id 三参数并校验冲突。"""
                    raw_oid = str(args_map.get("object_id") or "").strip()
                    raw_toid = str(args_map.get("target_object_id") or "").strip()
                    raw_tid = str(args_map.get("target_id") or "").strip()
                    resolved_set: list[str] = []
                    cands_now = daemon.current_candidates(subtask.target_category)
                    for raw_ref, as_target_id in (
                        (raw_oid, False),
                        (raw_toid, False),
                        (raw_tid, True),
                    ):
                        if not raw_ref:
                            continue
                        ref_info = resolve_target_reference(
                            daemon,
                            object_id=(None if as_target_id else raw_ref),
                            target_id=(raw_ref if as_target_id else None),
                            candidates=cands_now,
                            target_label=subtask.target_category,
                        )
                        cand_oid = str(ref_info.get("resolved_object_id") or "").strip() or raw_ref
                        if cand_oid not in resolved_set:
                            resolved_set.append(cand_oid)
                    if len(resolved_set) > 1:
                        return None, "conflicting_target_references"
                    return (resolved_set[0] if resolved_set else None), None

                def _subtask_before_finish_hook(call: Any) -> FinishCheckResult:
                    if episode_stop_gate_mode == "soft_confirm":
                        return verifier(call)
                    # 若整题停门预算已耗尽，立即短路拦截，避免同轮批调用或交替切换声明继续消耗 STOP 尝试
                    if bool(active_state["stop_gate_replan_exhausted"]) or bool(
                        stop_gate_state["subtask_budget_exhausted"]
                    ):
                        return FinishCheckResult(
                            allowed=False,
                            reason="subtask_stop_budget_exhausted",
                            metadata={
                                "stop_decision": "reject",
                                "gate_state": "reject_exhausted",
                                "reject_exhausted": True,
                                "subtask_budget_exhausted": True,
                                "budget_exhausted": True,
                                "force_replan_or_abort": True,
                                "reason_code": "subtask_stop_budget_exhausted",
                                "next_action": "REACQUIRE_TARGET",
                                "hint": "Subtask stop-gate reject budget already exhausted.",
                            },
                        )

                    args_map = call.arguments if isinstance(getattr(call, "arguments", None), Mapping) else {}
                    claimed_oid, claim_err = _resolve_finish_claimed_oid(args_map)
                    if claim_err is not None:
                        # 冲突引用是一次独立的实际处理声明，必须打断前一个缺凭据声明的连续序列，同时照常计入整题总上限
                        subtask_credential["active_fresh_claim_key"] = None
                        subtask_credential["consecutive_fresh_rejects"] = 0
                        res_conf = FinishCheckResult(
                            allowed=False,
                            reason=claim_err,
                            metadata={
                                "stop_decision": "reject",
                                "reason_code": claim_err,
                                "next_action": "REACQUIRE_TARGET",
                                "hint": "Conflicting object_id / target_object_id / target_id passed to finish_task.",
                            },
                        )
                        if not self.stop_advances_subtask:
                            _on_stop_attempt(res_conf)
                        _consume_stop_gate_exhaustion(res_conf)
                        return res_conf

                    cred_oid_for_verifier: str | None = None
                    cred_rev_for_verifier: int | None = None
                    cred_kf_for_verifier: str | None = None
                    cred_det_for_verifier: str | None = None
                    cred_mod_for_verifier: bool | None = None
                    if subtask_credential["required"]:
                        cur_kf = daemon.current_kf_id
                        cred_stale = bool(
                            subtask_credential["issued"]
                            and subtask_credential["keyframe_id"] != cur_kf
                        )
                        if cred_stale:
                            _revoke_subtask_credential("frame_changed")

                        cred_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                        cred_revoked_belief = False
                        if subtask_credential["issued"] and cred_oid:
                            if not _is_object_belief_active_for_target(
                                daemon, cred_oid, subtask.target_category
                            ):
                                _revoke_subtask_credential("belief_refuted_or_relabeled")
                                _clear_disambiguation_if_matches(cred_oid)
                                cred_oid = ""
                                cred_revoked_belief = True

                        cur_map_rev = int(getattr(daemon.memory, "map_revision", 0) or 0)
                        raw_issued_rev = subtask_credential.get("issued_map_revision")
                        cred_rev_stale = bool(
                            subtask_credential["issued"]
                            and raw_issued_rev is not None
                            and int(raw_issued_rev) != cur_map_rev
                        )
                        if cred_rev_stale:
                            _revoke_subtask_credential("credential_map_revision_stale")
                            cred_stale = True

                        oid_mismatch = bool(
                            subtask_credential["issued"]
                            and claimed_oid
                            and cred_oid
                            and claimed_oid != cred_oid
                        )
                        cred_invalid = bool(
                            not subtask_credential["issued"]
                            or not cred_oid
                            or not subtask_credential.get("modality_matched")
                            or oid_mismatch
                        )

                        if cred_invalid:
                            fresh_claim_key = (
                                f"fresh:{subtask.subtask_id}:"
                                f"{claimed_oid or cred_oid or subtask.target_category}"
                            )
                            # 缺凭据分支按当前 claim_key 隔离单声明连续数（换声明从 1 起算），整题总计数继续单调递增
                            if fresh_claim_key == subtask_credential.get("active_fresh_claim_key"):
                                subtask_credential["consecutive_fresh_rejects"] = (
                                    int(subtask_credential["consecutive_fresh_rejects"]) + 1
                                )
                            else:
                                subtask_credential["active_fresh_claim_key"] = fresh_claim_key
                                subtask_credential["consecutive_fresh_rejects"] = 1
                            active_state["subtask_fresh_verification_rejects"] = (
                                int(active_state["subtask_fresh_verification_rejects"]) + 1
                            )
                            fresh_limit = max(2, int(self.max_pre_stop_rejects))
                            exhausted_fresh = (
                                int(subtask_credential["consecutive_fresh_rejects"]) >= fresh_limit
                            )
                            if oid_mismatch:
                                guard_reason = "subtask_verification_object_mismatch"
                            elif (
                                cred_revoked_belief
                                or subtask_credential.get("revoked_reason") == "belief_refuted_or_relabeled"
                            ):
                                guard_reason = "subtask_verification_revoked_belief"
                            elif cred_stale or subtask_credential["ever_issued"]:
                                guard_reason = "subtask_verification_stale_frame"
                            else:
                                guard_reason = "subtask_requires_fresh_verification"
                            meta_guard: dict[str, Any] = {
                                "stop_decision": "reject",
                                "gate_state": "reject_exhausted" if exhausted_fresh else "active",
                                "reject_exhausted": exhausted_fresh,
                                "reason_code": guard_reason,
                                "claim_key": fresh_claim_key,
                                "next_action": "REACQUIRE_TARGET",
                                "confirmed_beliefs_reset": int(confirmed_demoted),
                                "fresh_verification_reject_count": int(
                                    subtask_credential["consecutive_fresh_rejects"]
                                ),
                                "verified_keyframe_id": subtask_credential.get("keyframe_id"),
                                "current_keyframe_id": cur_kf,
                                "verified_object_id": cred_oid or None,
                                "claimed_object_id": claimed_oid,
                                "budget_exhausted": exhausted_fresh,
                                "force_replan_or_abort": exhausted_fresh,
                                "hint": (
                                    "STOP rejected: fresh current-frame target verification "
                                    "credential is missing, revoked after belief refutation, stale "
                                    "after frame change, or mismatched with the claimed instance. "
                                    "Verify the target on the current frame before calling finish_task."
                                ),
                            }
                            if exhausted_fresh:
                                meta_guard["terminal_guidance"] = "abort_or_replan"
                            res_guard = FinishCheckResult(
                                allowed=False,
                                reason=guard_reason,
                                metadata=meta_guard,
                            )
                            if not self.stop_advances_subtask:
                                _on_stop_attempt(res_guard)
                            _consume_stop_gate_exhaustion(res_guard)
                            return res_guard
                        cred_oid_for_verifier = cred_oid
                        subtask_credential["active_fresh_claim_key"] = None
                        subtask_credential["consecutive_fresh_rejects"] = 0
                        raw_cred_rev = subtask_credential.get("issued_map_revision")
                        cred_rev_for_verifier = int(raw_cred_rev) if raw_cred_rev is not None else None
                        cred_kf_for_verifier = (
                            str(subtask_credential["keyframe_id"])
                            if subtask_credential.get("keyframe_id") is not None
                            else None
                        )
                        cred_det_for_verifier = (
                            str(subtask_credential["verified_detection_id"]).strip() or None
                            if subtask_credential.get("verified_detection_id") is not None
                            else None
                        )
                        cred_mod_for_verifier = bool(subtask_credential.get("modality_matched", False))

                    _sync_verifier_credential(
                        cred_oid_for_verifier,
                        map_revision=cred_rev_for_verifier,
                        keyframe_id=cred_kf_for_verifier,
                        detection_id=cred_det_for_verifier,
                        modality_matched=cred_mod_for_verifier,
                    )

                    res_ver = verifier(call)
                    _consume_stop_gate_exhaustion(res_ver)
                    return res_ver

                runtime = EmbodiedAgentRuntime(
                    chat_client=self.chat_client,
                    context=shared_context,
                    before_turn_hook=_tail_status_hook,
                    before_finish_hook=_subtask_before_finish_hook,
                    world_milestone_fn=daemon.milestone_summary,
                    budget_exhausted_fn=lambda: (
                        int(active_state["primitives_used"]) >= int(active_state["max_prim_budget"])
                        or bool(active_state["stop_gate_replan_exhausted"])
                    ),
                    motion_progress_fn=lambda: int(active_state["primitives_used"]),
                    max_consecutive_zero_motion_turns=12,
                )
                for spec, handler in tools:
                    def _wrap_subtask_tool(
                        fn: Callable[[Any], Any],
                        t_name: str = spec.name,
                    ) -> Callable[[Any], Any]:
                        def _wrapped(call_arg: Any) -> Any:
                            # 分派前先按最新地图修订与凭据状态刷新 latch，确保异步/批内修订推进时立即解除旧武装并释放复核额度
                            if finish_latch_state["armed"] and t_name in _FINISH_LATCH_RECHECK_TOOLS:
                                _refresh_finish_latch(advance_turn=False)
                            # finish_latch 武装后，在工具分派层真正兑现“最多 1 次复核工具额度”（允许 update_belief 反证与 finish_task）
                            if finish_latch_state["armed"] and t_name in _FINISH_LATCH_RECHECK_TOOLS:
                                if int(finish_latch_state["recheck_calls_used"]) >= 1:
                                    finish_latch_state["recheck_calls_blocked"] = (
                                        int(finish_latch_state["recheck_calls_blocked"]) + 1
                                    )
                                    return ToolResult(
                                        call_id=getattr(call_arg, "call_id", "latch_block"),
                                        name=t_name,
                                        payload={
                                            "ok": False,
                                            "blocked_by_finish_latch": True,
                                            "reason": "finish_latch_recheck_quota_exhausted",
                                            "recheck_calls_used": int(finish_latch_state["recheck_calls_used"]),
                                            "next_action": "CALL_FINISH_TASK_OR_REFUTE",
                                            "hint": (
                                                "finish_latch is armed and the 1 allowed contrastive "
                                                "re-check has been consumed. Call finish_task immediately "
                                                "(or update_belief(status='refuted') if disproven)."
                                            ),
                                        },
                                        is_error=False,
                                    )
                                finish_latch_state["recheck_calls_used"] = (
                                    int(finish_latch_state["recheck_calls_used"]) + 1
                                )

                            prev_prims = int(active_state["primitives_used"])
                            prev_kf = daemon.current_kf_id
                            # 在执行 inspect_vision 前清空旧消歧标志，保证仅本次调用新产生的肯定消歧结论才可生效
                            if t_name == "inspect_vision":
                                daemon.latest_disambiguated_ok = False
                                daemon.latest_disambiguated_kf = None
                                daemon.latest_disambiguated_target = None
                                daemon.latest_disambiguated_object_id = None
                                daemon.latest_disambiguated_det_id = None
                            tool_res = fn(call_arg)
                            if episode_stop_gate_mode == "soft_confirm":
                                verifier.invalidate_soft_challenge_if_moved()
                            cur_prims = int(active_state["primitives_used"])
                            cur_kf = daemon.current_kf_id
                            call_args_map = (
                                call_arg.arguments
                                if isinstance(getattr(call_arg, "arguments", None), Mapping)
                                else None
                            )
                            if cur_kf:
                                subtask_observed_kf_ids.add(str(cur_kf))
                            # 一旦真实移动或新关键帧入库，清除上一位姿的单声明耗尽状态（整题总上限不清除）并使旧帧凭据失效
                            if cur_prims > prev_prims or (cur_kf and cur_kf != prev_kf):
                                stop_gate_state["consecutive_claim_exhausted"] = 0
                                stop_gate_state["last_claim_key"] = None
                                if not stop_gate_state["subtask_budget_exhausted"]:
                                    stop_gate_state["force_replan_notice"] = ""
                                if (
                                    subtask_credential["issued"]
                                    and cur_kf != subtask_credential["keyframe_id"]
                                ):
                                    _revoke_subtask_credential("frame_changed")
                            # 同帧 update_belief 反证或改标立即撤销对应实例的核验与消歧凭据，绝不等换帧
                            if t_name == "update_belief" and not bool(getattr(tool_res, "is_error", False)):
                                ub_payload = getattr(tool_res, "payload", None)
                                if (
                                    isinstance(ub_payload, Mapping)
                                    and ub_payload.get("ok") is True
                                    and ub_payload.get("updated") is True
                                ):
                                    ub_oid = str(
                                        ub_payload.get("resolved_object_id")
                                        or ub_payload.get("object_id")
                                        or ""
                                    ).strip()
                                    ub_status = str(
                                        ub_payload.get("requested_status")
                                        or (call_args_map or {}).get("status")
                                        or ""
                                    ).strip().lower()
                                    ub_new_lbl = str((call_args_map or {}).get("new_label") or "").strip()
                                    if ub_status == "refuted" or bool(ub_new_lbl):
                                        _clear_disambiguation_if_matches(ub_oid or None)
                                        cred_bound_oid = str(
                                            subtask_credential.get("verified_object_id") or ""
                                        ).strip()
                                        if subtask_credential["issued"] and (
                                            not ub_oid
                                            or ub_oid == cred_bound_oid
                                            or not _is_object_belief_active_for_target(
                                                daemon, cred_bound_oid, subtask.target_category
                                            )
                                        ):
                                            _revoke_subtask_credential("belief_refuted_or_relabeled")
                                            _sync_verifier_credential(None)

                            # P0-3：先检查本次视觉/地标回执是否包含针对已签发对象/检测的明确反证，命中先撤销再评估是否允许独立重签
                            contradicted_oids: set[str] = set()
                            if t_name in ("inspect_vision", "query_pixel_3d", "observe_landmark"):
                                check_pairs: list[tuple[str, str | None]] = []
                                if subtask_credential["issued"]:
                                    c_oid = str(subtask_credential.get("verified_object_id") or "").strip()
                                    c_did = str(subtask_credential.get("verified_detection_id") or "").strip() or None
                                    if c_oid:
                                        check_pairs.append((c_oid, c_did))
                                d_oid = str(getattr(daemon, "latest_disambiguated_object_id", "") or "").strip()
                                d_did = str(getattr(daemon, "latest_disambiguated_det_id", "") or "").strip() or None
                                if d_oid and all(p[0] != d_oid for p in check_pairs):
                                    check_pairs.append((d_oid, d_did))
                                for chk_oid, chk_did in check_pairs:
                                    if _detect_explicit_visual_contradiction_for_object(
                                        tool_name=t_name,
                                        tool_res=tool_res,
                                        daemon=daemon,
                                        target_category=subtask.target_category,
                                        bound_object_id=chk_oid,
                                        bound_det_id=chk_did,
                                        cur_kf_id=cur_kf,
                                        current_detections=getattr(daemon, "current_detections", ()),
                                        goal_modality=subtask_goal_modality,
                                        target_description=target_description,
                                        reference_image_path=subtask_ref_path,
                                        reference_image_embedding=subtask_ref_embedding,
                                        target_description_embedding=subtask_desc_embedding,
                                        min_det_score=self.vision_score_threshold,
                                    ):
                                        contradicted_oids.add(chk_oid)
                                        if (
                                            subtask_credential["issued"]
                                            and str(subtask_credential.get("verified_object_id") or "").strip() == chk_oid
                                        ):
                                            _revoke_subtask_credential("belief_refuted_or_relabeled")
                                            _sync_verifier_credential(None)
                                        _clear_disambiguation_if_matches(chk_oid)

                            # P0-2：单次 inspect_vision 统一只做一次评估（首题与跨题共用同一结果对象，消除双次签发）
                            excl_frozen = frozenset(contradicted_oids)
                            issued_cred: dict[str, Any] | None = None
                            if t_name == "inspect_vision":
                                issued_cred = _evaluate_inspect_vision_receipt(
                                    daemon=daemon,
                                    tool_res=tool_res,
                                    target_category=subtask.target_category,
                                    cur_kf_id=cur_kf,
                                    current_detections=getattr(daemon, "current_detections", ()),
                                    min_det_score=self.vision_score_threshold,
                                    call_arguments=call_args_map,
                                    goal_modality=subtask_goal_modality,
                                    target_description=target_description,
                                    reference_image_path=subtask_ref_path,
                                    reference_image_embedding=subtask_ref_embedding,
                                    target_description_embedding=subtask_desc_embedding,
                                    excluded_object_ids=excl_frozen,
                                )
                            elif (
                                subtask_credential["required"]
                                and t_name in _SUBTASK_FRESH_VERIFICATION_TOOLS
                            ):
                                issued_cred = _evaluate_subtask_verification_tool(
                                    tool_name=t_name,
                                    tool_res=tool_res,
                                    target_category=subtask.target_category,
                                    prev_prims=prev_prims,
                                    cur_prims=cur_prims,
                                    prev_kf_id=prev_kf,
                                    cur_kf_id=cur_kf,
                                    subtask_observed_kf_ids=subtask_observed_kf_ids,
                                    current_detections=getattr(daemon, "current_detections", ()),
                                    min_det_score=self.vision_score_threshold,
                                    vision_enabled=bool(self.vision_client is not None),
                                    daemon=daemon,
                                    goal_modality=subtask_goal_modality,
                                    call_arguments=call_args_map,
                                    target_description=target_description,
                                    reference_image_path=subtask_ref_path,
                                    reference_image_embedding=subtask_ref_embedding,
                                    target_description_embedding=subtask_desc_embedding,
                                    excluded_object_ids=excl_frozen,
                                )

                            if subtask_credential["required"] and issued_cred is not None:
                                subtask_credential["issued"] = True
                                subtask_credential["ever_issued"] = True
                                subtask_credential["source_tool"] = issued_cred["source_tool"]
                                subtask_credential["view"] = issued_cred.get("view")
                                subtask_credential["keyframe_id"] = issued_cred["keyframe_id"]
                                subtask_credential["issued_map_revision"] = int(
                                    getattr(daemon.memory, "map_revision", 0) or 0
                                )
                                subtask_credential["verified_object_id"] = issued_cred.get(
                                    "verified_object_id"
                                )
                                subtask_credential["verified_detection_id"] = issued_cred.get(
                                    "verified_detection_id"
                                )
                                subtask_credential["modality_matched"] = bool(
                                    issued_cred.get("modality_matched", False)
                                )
                                subtask_credential["revoked_reason"] = ""
                                subtask_credential["active_fresh_claim_key"] = None
                                subtask_credential["consecutive_fresh_rejects"] = 0
                                stop_gate_state["consecutive_claim_exhausted"] = 0
                                stop_gate_state["last_claim_key"] = None
                                if not stop_gate_state["subtask_budget_exhausted"]:
                                    stop_gate_state["force_replan_notice"] = ""
                            # 任意工具调用后若已签发凭据对象已失效（如被外部反证/淘汰），立即撤销
                            if subtask_credential["issued"]:
                                bound_oid = str(
                                    subtask_credential.get("verified_object_id") or ""
                                ).strip()
                                if not _is_object_belief_active_for_target(
                                    daemon, bound_oid, subtask.target_category
                                ):
                                    _revoke_subtask_credential("belief_refuted_or_relabeled")
                                    _clear_disambiguation_if_matches(bound_oid or None)
                                    _sync_verifier_credential(None)
                            # 每次工具调用后及时同步刷新 latch 状态（遇反证、竞争分、修订过期或 refuted 立即解除）
                            _refresh_finish_latch(advance_turn=False)
                            return tool_res

                        rank_daemon = getattr(fn, "_rank_snapshot_daemon", None)
                        if rank_daemon is not None:
                            setattr(_wrapped, "_rank_snapshot_daemon", rank_daemon)
                        return _wrapped

                    runtime.register_tool(spec, _wrap_subtask_tool(handler))

                import json as _json

                shared_context.set_active_reference_images(tuple(ref_imgs))
                res: AgentRunResult = runtime.run_task(
                    task_label=subtask.target_category,
                    initial_observation_text=_json.dumps(init_obs, ensure_ascii=False, separators=(",", ":")),
                    initial_images=tuple(init_imgs),
                    max_turns=subtask.max_steps,
                    append_transition=is_transition,
                    transition_prompt=build_subtask_prompt(
                        subtask_index=sub_idx,
                        total_subtasks=len(subtasks),
                        target_category=subtask.target_category,
                        instruction=subtask.instruction,
                        stop_radius_m=float(subtask.stop_radius_m),
                        max_primitive_steps=int(subtask.max_primitive_steps),
                        eval_mode_label=eval_mode_label,
                        approach_profile=self.approach_profile,
                        enable_pixel_goal=self.enable_pixel_goal,
                        is_transition=True,
                        confirmed_beliefs_reset=confirmed_demoted,
                        goal_modality=subtask_goal_modality,
                        requires_fresh_verification=fresh_verification_required,
                    ),
                )

                with cot_log_path.open("a", encoding="utf-8") as cf:
                    for tr in res.traces:
                        cf.write(
                            _json.dumps(
                                {
                                    "subtask_id": subtask.subtask_id,
                                    "target": subtask.target_category,
                                    **tr,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                _, _, end_h = daemon.agent_pose()
                end_euc, end_geo, _, _, end_flags = proximity(
                    sim, end_h, gt_list, subtask.stop_radius_m
                )
                min_geo_seen = min(float(active_state["min_gt_geo_m"]), float(end_geo))
                min_euc_seen = min(float(active_state["min_gt_euc_m"]), float(end_euc))
                reached_by_radius = dict(active_state["reached_by_radius"])
                for k, v in end_flags.items():
                    if v:
                        reached_by_radius[k] = True
                raw_traveled_m = float(active_state["traveled_m"])
                sr = 1.0 if active_state["stop_verified_gt"] else 0.0
                first_sr = 1.0 if active_state["first_stop_success"] else 0.0
                osr = 1.0 if active_state["oracle_reached"] else 0.0
                spl = compute_spl(
                    bool(active_state["stop_verified_gt"]),
                    optimal_geo_m,
                    raw_traveled_m,
                )
                print(
                    f"[AgentRT sub {sub_idx}:{subtask.target_category}] sr={sr} osr={osr} spl={spl:.3f} "
                    f"turns={res.turns_used} prims={active_state['primitives_used']} "
                    f"false_stops={active_state['false_stops']} end_geo={end_geo:.2f}m "
                    f"term={res.termination_reason} cache_hit={res.context_metrics.get('cache_hit_rate')}",
                    flush=True,
                )
                fs_geo_raw = active_state.get("first_stop_gt_geo_m")
                fs_euc_raw = active_state.get("first_stop_gt_euc_m")
                fs_trav_raw = active_state.get("first_stop_traveled_m")
                fs_reached_map = active_state.get("first_stop_reached_by_radius")
                surface_sources = {bool(getattr(gt, "surface_points_mem", ())) for gt in gt_list}
                surface_distance_source = (
                    "measured_surface" if surface_sources == {True}
                    else "center_fallback" if surface_sources == {False}
                    else "mixed" if surface_sources == {True, False}
                    else "no_evidence"
                )
                eff_term_reason = (
                    "stop_gate_replan_exhausted"
                    if (
                        bool(active_state["stop_gate_replan_exhausted"])
                        and not res.completed
                        and res.termination_reason == "environment_budget_exhausted"
                    )
                    else res.termination_reason
                )
                raw_parity_row: dict[str, Any] = {
                    "subtask_id": subtask.subtask_id,
                    "target_category": subtask.target_category,
                    "valid_gt": True,
                    "sr": sr,
                    "first_stop_sr": first_sr,
                    "osr": osr,
                    "stop_radius_m": float(subtask.stop_radius_m),
                    "stop_called": bool(res.completed),
                    "optimal_geodesic_m": float(optimal_geo_m),
                    "traveled_m": raw_traveled_m,
                    "false_stops": int(active_state["false_stops"]),
                    "end_gt_euc_m": (None if not math.isfinite(end_euc) else float(end_euc)),
                    "surface_distance_source": surface_distance_source,
                    "end_gt_geo_m": (None if not math.isfinite(end_geo) else float(end_geo)),
                    "min_gt_euc_m": (None if not math.isfinite(min_euc_seen) else float(min_euc_seen)),
                    "min_gt_geo_m": (None if not math.isfinite(min_geo_seen) else float(min_geo_seen)),
                    "first_stop_gt_geo_m": (
                        None if (fs_geo_raw is None or not math.isfinite(float(fs_geo_raw))) else float(fs_geo_raw)
                    ),
                    "first_stop_gt_euc_m": (
                        None if (fs_euc_raw is None or not math.isfinite(float(fs_euc_raw))) else float(fs_euc_raw)
                    ),
                    "first_stop_traveled_m": (
                        None if fs_trav_raw is None else float(fs_trav_raw)
                    ),
                    "end_radius_flags": end_flags,
                    "reached_by_radius": reached_by_radius,
                    "first_stop_attempted": bool(active_state["first_stop_attempted"]),
                    "first_stop_status": (
                        "not_attempted" if fs_geo_raw is None else
                        "reachable" if math.isfinite(fs_geo_raw) else "unreachable"
                    ),
                    "first_stop_radius_flags": active_state["first_stop_radius_flags"],
                    "first_stop_reached_by_radius": fs_reached_map,
                    "termination_reason": eff_term_reason,
                }
                parity_res = evaluate_subtask_parity(
                    raw_parity_row, scene_id=self.scene_id, subtask_index=sub_idx
                )
                sub_row: dict[str, Any] = {
                    **raw_parity_row,
                    "spl": spl,
                    "steps_used": res.turns_used,
                    "primitives_used": int(active_state["primitives_used"]),
                    "max_primitive_steps": int(active_state["max_prim_budget"]),
                    "pre_stop_gate_rejects": int(verifier.pre_stop_rejects),
                    "pre_stop_gate_reasons": list(verifier.pre_stop_reject_reasons),
                    "front_evidence_gate_rejects": int(verifier.front_evidence_rejects),
                    "front_evidence_gate_reasons": list(verifier.front_evidence_reject_reasons),
                    "subtask_confirmed_beliefs_reset": int(active_state["subtask_confirmed_beliefs_reset"]),
                    "subtask_fresh_verification_rejects": int(active_state["subtask_fresh_verification_rejects"]),
                    "stop_gate_exhausted_events": int(active_state["stop_gate_exhausted_events"]),
                    "stop_gate_replan_exhausted": bool(active_state["stop_gate_replan_exhausted"]),
                    "finish_latch_armed_turns": int(finish_latch_state["armed_turns_total"]),
                    "finish_latch_rechecks_blocked": int(finish_latch_state["recheck_calls_blocked"]),
                    "context_metrics": res.context_metrics,
                    "memory_diagnostics": daemon.memory.diagnostic_metrics(),
                    "official_parity": parity_res["metrics"],
                }
                subtask_reports.append(sub_row)
                raw_parity_reports.append(raw_parity_row)

            valid_reports = [r for r in subtask_reports if r.get("valid_gt", True)]
            denom = max(1, len(valid_reports))
            ctx_final = shared_context.metrics_dict() if shared_context is not None else {}
            ctx_final["provider_fallback_switches"] = max(
                0, int(getattr(self.chat_client, "fallback_switches", 0)) - fb_switches_start
            )
            ctx_final["provider_fallback_served_turns"] = max(
                0, int(getattr(self.chat_client, "fallback_served_turns", 0)) - fb_served_start
            )
            resolved_eval_mode = (
                str(eval_mode_label)
                if eval_mode_label
                else ("independent_cold_start" if independent_subtasks else "sequential_multi_task")
            )
            summary = {
                "scene_id": self.scene_id,
                "session_id": sid,
                "seed": self.seed,
                "executor_mode": EXECUTOR_MODE,
                "executor_mode_note": EXECUTOR_MODE_NOTE,
                "stop_advances_subtask": self.stop_advances_subtask,
                "pre_stop_sensor_gate": self.pre_stop_sensor_gate,
                "stop_gate_mode": episode_stop_gate_mode,
                "max_pre_stop_rejects": self.max_pre_stop_rejects,
                "runtime": "standalone_embodied_agent_runtime_v1",
                "eval_mode": resolved_eval_mode,
                "memory_backend": self.memory_backend,
                "ingest_views": self.ingest_views,
                "surround_mode": self.surround_mode,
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
                "map_feed_mode": self.map_feed_mode,
                "enable_pixel_goal": self.enable_pixel_goal,
                "approach_profile": self.approach_profile,
                "turn_angle_deg": self.turn_angle_deg,
                "memory_carryover": eff_memory_carryover,
                "occupancy_carryover": eff_occupancy_carryover,
                "vision_tools": {
                    "enabled": bool(daemon.vision_client is not None and daemon.vision_ok),
                    "backend": daemon.vision_backend,
                    "embed_model": str(daemon.vision_health.get("embed_model", "")),
                    "total_detections": daemon.total_vision_dets,
                    "total_fused": daemon.total_vision_fused,
                    "total_deferred_hits": daemon.total_deferred_hits,
                    "total_refutations": daemon.total_refutations,
                },
                "runtime_metrics": ctx_final,
                "planner_config": self.chat_client.config.to_safe_dict(),
                "fallback_configs": [
                    fc.to_safe_dict() for fc in getattr(self.chat_client, "fallback_configs", ())
                ],
                "vlm_region_summary_route_policy": "primary_route_only",
                "vlm_region_summary_metrics": (
                    reg_summarizer.metrics_dict()
                    if reg_summarizer is not None and hasattr(reg_summarizer, "metrics_dict")
                    else {
                        "calls": 0,
                        "max_calls": 0,
                        "skipped_budget": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
                ),
                "subtasks_count": len(subtask_reports),
                "valid_subtasks_count": len(valid_reports),
                "invalid_subtasks_count": len(subtask_reports) - len(valid_reports),
                "sr": round(sum(r["sr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "first_stop_sr": (
                    round(sum(r["first_stop_sr"] for r in valid_reports) / denom, 4)
                    if valid_reports
                    else 0.0
                ),
                "osr": round(sum(r["osr"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "spl": round(sum(r["spl"] for r in valid_reports) / denom, 4) if valid_reports else 0.0,
                "false_stops": sum(int(r.get("false_stops", 0)) for r in valid_reports),
                "total_traveled_m": round(sum(r["traveled_m"] for r in valid_reports), 2),
                "total_steps": sum(r["steps_used"] for r in valid_reports),
                "total_primitives": sum(int(r.get("primitives_used", 0)) for r in valid_reports),
                "motion_index_frames": len(daemon.motion_index),
                "keyframes_total": len(daemon.memory.graph.keyframe_poses),
                "scene_graph_rooms": len(daemon.memory.graph.rooms),
                "scene_graph_doorways": len(daemon.memory.graph.doorways),
                "scene_graph_stairs": len(daemon.memory.graph.stairs),
                "texture_keyframe_metrics": daemon.texture_selector.diagnostic_metrics(),
                "vlm_region_summaries": daemon.total_vlm_region_summaries,
                "global_regions": daemon.region_memory.region_summaries(),
                "wall_s": round(time.perf_counter() - t_ep, 2),
                "private_gt_counts": {k: len(v) for k, v in private_gt.items()},
                "dual_radius_summary": build_dual_radius_summary(
                    raw_parity_reports, scene_id=self.scene_id
                ),
                "subtasks": subtask_reports,
            }
            daemon.memory.save(self.output_dir / "habitat_hierarchical_memory.json")
            atomic_write_json(self.output_dir / "habitat_eval_report.json", summary)
            return summary
        finally:
            if owns_sim:
                sim.close()
            elif hasattr(sim, "drop"):
                sim.drop()
            else:
                shared_scene_host.drop_session(sid)
