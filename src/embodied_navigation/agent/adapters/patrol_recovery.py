"""巡查自恢复动作助手：依据已观测自由扇区与黑名单执行有界脱困与状态重置。"""

from __future__ import annotations

import math
import time
from typing import Any

from embodied_navigation.agent.adapters.ego_bev_renderer import DIRECTION_ANGLES_DEG

_VALID_STRATEGIES = (
    "escape_open_sector",
    "back_and_turn",
    "realign_scan",
    "clear_blacklist_replan",
)
_BACK_SECTORS = ("BACK", "BACK_LEFT", "BACK_RIGHT")


def _is_confirmed_success(res: Any) -> bool:
    """仅在邮箱回执显式返回 completed 且 success 为布尔 True 时判定成功。"""
    return (
        isinstance(res, dict)
        and str(res.get("status")) == "completed"
        and res.get("success") is True
    )


def _pick_open_sector(
    feas: dict[str, Any],
    candidates: tuple[str, ...],
    *,
    min_safe_step_m: float = 0.45,
) -> str | None:
    """从给定扇区候选集中选取已观测自由且安全步长最大的方向。"""
    best_dir: str | None = None
    best_step = -1.0
    for sec in candidates:
        entry = feas.get(sec)
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status", "")) != "observed_free":
            continue
        raw_step = entry.get("safe_step_m")
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)):
            continue
        step_m = float(raw_step)
        if math.isfinite(step_m) and step_m >= min_safe_step_m and step_m > best_step:
            best_step = step_m
            best_dir = sec
    return best_dir


def _reset_recovery_state(runner: Any) -> None:
    """清空连续抢占计数、紧急唤醒标记并重置快探针卡滞计时锚点。"""
    runner._consec_preempt_hits = 0
    runner._urgent_s1_wakeup = False
    bridge = getattr(runner, "bridge", None)
    fast_probe = getattr(bridge, "fast_probe", None) if bridge is not None else None
    if fast_probe is not None:
        fast_probe.reset_stuck_timer(time.monotonic_ns())


def execute_patrol_self_recovery(
    runner: Any,
    run_id: str,
    step: int,
    strategy: str | None,
) -> dict[str, Any]:
    """按指定策略执行一次有界巡查自恢复动作并返回结构化结果。"""
    strat = str(strategy or "escape_open_sector").strip().lower()
    if strat not in _VALID_STRATEGIES:
        strat = "escape_open_sector"

    if strat == "clear_blacklist_replan":
        runner._blacklist.clear()
        _reset_recovery_state(runner)
        return {
            "status": "recovered",
            "success": True,
            "strategy": strat,
            "chosen_sector": "blacklist_cleared",
        }

    chosen: str | None = None
    if strat == "realign_scan":
        chosen = "realign_scan"
        res = runner._run_maneuver_pulse(
            run_id,
            forward=0.0,
            yaw_rate=(0.15 if step % 2 == 0 else -0.15),
            duration_s=1.8,
            pump_fast=False,
        )
    else:
        feas_raw = getattr(runner, "_latest_action_feasibility", None)
        feas = feas_raw if isinstance(feas_raw, dict) else {}
        all_dirs = tuple(sorted(DIRECTION_ANGLES_DEG))
        if strat == "back_and_turn":
            chosen = _pick_open_sector(feas, _BACK_SECTORS)
        if chosen is None:
            chosen = _pick_open_sector(feas, all_dirs)

        if chosen in ("FWD", "DIAG_LEFT", "DIAG_RIGHT"):
            yaw_rate = (
                0.12 if chosen == "DIAG_LEFT" else (-0.12 if chosen == "DIAG_RIGHT" else 0.0)
            )
            res = runner._run_maneuver_pulse(
                run_id,
                forward=0.32,
                yaw_rate=yaw_rate,
                duration_s=1.4,
                pump_fast=False,
            )
        elif chosen in ("LEFT", "RIGHT"):
            res = runner._run_maneuver_pulse(
                run_id,
                forward=0.0,
                yaw_rate=(0.15 if chosen == "LEFT" else -0.15),
                duration_s=1.8,
                pump_fast=False,
            )
        else:
            chosen = chosen or "BACK_FALLBACK"
            res = runner._run_maneuver_pulse(
                run_id,
                forward=-0.28,
                yaw_rate=(0.15 if step % 2 == 0 else -0.15),
                duration_s=1.3,
                pump_fast=False,
            )

    ok = _is_confirmed_success(res)
    _reset_recovery_state(runner)
    return {
        "status": "recovered" if ok else "recovery_failed",
        "success": ok,
        "strategy": strat,
        "chosen_sector": chosen,
    }


__all__ = ["execute_patrol_self_recovery"]
