"""跨子任务信念状态降级同步、账本时间映射与时点回放辅助函数。"""

from __future__ import annotations

import inspect
import time
from typing import Any, Callable, Mapping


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
