"""跨子任务信念状态降级同步、账本时间映射与时点回放辅助函数。"""

from __future__ import annotations

from typing import Any


def reset_subtask_rank_bindings(daemon: Any, *, subtask_key: str = "") -> None:
    """在跨子任务切换时清理展示槽位 M* 绑定快照，避免新任务首个槽位与旧任务串比。"""
    reset_cand_fn = getattr(daemon, "reset_candidate_rank_bindings", None)
    if callable(reset_cand_fn):
        reset_cand_fn(subtask_key=str(subtask_key or ""))
        return
    reset_fn = getattr(daemon, "reset_rank_bindings", None)
    if callable(reset_fn):
        reset_fn()


def query_belief_status_as_of(
    daemon: Any, object_id: str, *, as_of_ns: int | None = None, map_revision: int | None = None,
) -> str | None:
    """按事件时间从账本读取信念，按地图修订则回放跨题降级的前后状态。"""
    meta = daemon.memory.object_metadata(object_id)
    live = meta.epistemic_status if meta else None
    if as_of_ns is not None:
        status = daemon.causal_ledger.belief_status_as_of(object_id, as_of_ns)
        if status is not None:
            return status
    if as_of_ns is None and map_revision is None:
        return live
    events = [ev for ev in daemon.subtask_belief_history if ev["object_id"] == object_id]
    if not events:
        return live
    if as_of_ns is None and live == "refuted" and map_revision >= meta.map_revision:
        return live
    field, cap = ("as_of_ns", as_of_ns) if as_of_ns is not None else ("after_map_revision", map_revision)
    visible = [ev for ev in events if ev[field] <= cap]
    return max(visible, key=lambda ev: ev[field])["to_status"] if visible else events[0]["from_status"]


def invalidate_subtask_confirmed_beliefs(daemon: Any, *, subtask_id: str = "") -> int:
    """在地图锁内收集已确认对象并定序降级，锁外投递并幂等重试未完成事件。"""
    memory = getattr(daemon, "memory", None)
    if not hasattr(memory, "object_metadata_items"):
        return 0
    sub_tag = str(subtask_id or "").strip()
    note = f"subtask_switch_reset:{sub_tag}" if sub_tag else "subtask_switch_reset"
    with memory.transaction():
        demoted = 0
        for oid, meta in memory.object_metadata_items():
            if meta.epistemic_status != "confirmed":
                continue
            source_revision = meta.map_revision
            result = memory.update_object_belief(oid, status="tentative", note=note)
            ts_ns = daemon.event_ns_for_step_seq(result["step_seq"])
            daemon.record_belief_clock(ts_ns)
            daemon.subtask_belief_history.append({
                "event_id": f"subtask_demote:{sub_tag or 'switch'}:{oid}:rev{source_revision}",
                "subtask_id": sub_tag, "object_id": oid, "source_revision": source_revision,
                "from_status": "confirmed", "to_status": "tentative", "as_of_ns": ts_ns,
                "before_map_revision": result["source_revision"], "after_map_revision": result["map_revision"],
                "note": note, "ledger_synced": False,
            })
            demoted += 1
        pending = [ev for ev in daemon.subtask_belief_history if not ev["ledger_synced"]]
    for ev in pending:
        daemon.sync_object_belief_to_causal_ledger(
            ev["object_id"], status="tentative", note=ev["note"], event_id=ev["event_id"],
            source_revision=ev["source_revision"], event_ns=ev["as_of_ns"],
        )
        ev["ledger_synced"] = True
    return demoted
