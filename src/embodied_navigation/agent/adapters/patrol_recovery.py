"""巡查自恢复动作助手：依据已观测自由扇区与黑名单执行有界脱困与状态重置。"""

from __future__ import annotations

import math
import time
from typing import Any

from embodied_navigation.agent.adapters.ego_bev_renderer import DIRECTION_ANGLES_DEG
from embodied_navigation.agent.contracts.fast_harness import DEFAULT_TACTICAL_PLAYBOOKS
from embodied_navigation.common.geometry import wrap_angle
from embodied_navigation.planning.exploration import waypoint_mailbox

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
    runner._s1_subgoal_done_wakeup = False
    runner._consecutive_stalled_preempts = 0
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
            sec4 = getattr(runner, "_latest_sector_clearance", None) or {}
            tc_safe = bool(getattr(runner, "_last_turning_circle_safe", True))
            left_c = float(sec4.get("left") or 0.0)
            right_c = float(sec4.get("right") or 0.0)
            front_c = float(sec4.get("front") or 0.0)
            if strat != "back_and_turn" and tc_safe and max(left_c, right_c, front_c) >= 1.2:
                turn_left = left_c >= right_c
                chosen = "TURN_LEFT_SCAN" if turn_left else "TURN_RIGHT_SCAN"
                res = runner._run_maneuver_pulse(
                    run_id,
                    forward=0.0,
                    yaw_rate=(0.15 if turn_left else -0.15),
                    duration_s=1.8,
                    pump_fast=False,
                )
            else:
                sec4_b = getattr(runner, "_latest_sector_clearance", None) or {}
                back_c = sec4_b.get("back")
                back_tight = (
                    isinstance(back_c, (int, float))
                    and not isinstance(back_c, bool)
                    and math.isfinite(float(back_c))
                    and float(back_c) < 0.75
                )
                if back_tight:
                    chosen = chosen or "TURN_FALLBACK"
                    res = runner._run_maneuver_pulse(
                        run_id,
                        forward=0.0,
                        yaw_rate=(0.15 if step % 2 == 0 else -0.15),
                        duration_s=1.4,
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


def run_yield_drill_helper(runner: Any, run_id: str) -> dict[str, Any]:
    """向真实 Go2 狗下发 `YIELD_LEFT` 有界让行预案并记录物理位移与收据。"""
    before = runner._wait_for_pose(timeout_s=10.0)
    pb = DEFAULT_TACTICAL_PLAYBOOKS["YIELD_LEFT"]
    extra = pb.to_maneuver_params()
    extra.pop("reverse", None)
    t0 = time.monotonic()
    req = waypoint_mailbox.submit(
        runner.mailbox,
        action="maneuver",
        ttl_s=15.0,
        pose_source=runner.pose_source,
        run_id=run_id,
        extra=extra,
    )
    res = runner._wait_for_action(int(req["seq"]), run_id, timeout_s=20.0, pump_fast_selector=False)
    elapsed_s = time.monotonic() - t0
    after = runner._wait_for_pose(timeout_s=5.0)
    disp_m = None
    dyaw_deg = None
    if before is not None and after is not None:
        disp_m = round(math.dist(before[1], after[1]), 4)
        dyaw_deg = round(math.degrees(after[2] - before[2]), 2)
    return {
        "playbook_id": pb.playbook_id,
        "params": extra,
        "seq": req["seq"],
        "status": res.get("status"),
        "success": bool(res.get("success")),
        "event": res.get("event"),
        "reason": res.get("reason"),
        "elapsed_s": round(elapsed_s, 2),
        "displacement_m": disp_m,
        "delta_yaw_deg": dyaw_deg,
    }


def align_yaw_helper(
    runner: Any,
    run_id: str,
    target_yaw: float,
    *,
    max_pulses: int = 24,
) -> bool:
    """优先用原生 `yaw` 动作快速对准大角度，再用有界微调脉冲精对准（仅使用测量位姿）。"""
    pose = runner._wait_for_pose(timeout_s=5.0)
    if pose is None:
        return False
    err = wrap_angle(float(target_yaw) - float(pose[2]))
    if abs(err) <= 0.14:
        return True
    if abs(err) > 0.25:
        runner._action_epoch += 1
        req = waypoint_mailbox.submit(
            runner.mailbox,
            action="yaw",
            ttl_s=60.0,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={"delta_yaw_rad": err, "action_epoch": runner._action_epoch},
        )
        runner._wait_for_action(
            int(req["seq"]),
            run_id,
            timeout_s=65.0,
            pump_fast_selector=False,
            allow_preemption=False,
        )
    for _ in range(max_pulses):
        pose = runner._wait_for_pose(timeout_s=5.0)
        if pose is None:
            return False
        err = wrap_angle(float(target_yaw) - float(pose[2]))
        if abs(err) <= 0.14:
            return True
        rate = 0.15 if err > 0.0 else -0.15
        dur = min(2.0, max(0.45, abs(err) / 0.15))
        runner._run_maneuver_pulse(run_id, forward=0.0, yaw_rate=rate, duration_s=dur, pump_fast=False)
    return False


def _sidestep_toward_open_sector(runner: Any, run_id: str) -> bool:
    """在窄缝中原地旋转受限或失败时，先向已观测自由扇区短距横移再重试转向。"""
    feas_raw = getattr(runner, "_latest_action_feasibility", None)
    feas = feas_raw if isinstance(feas_raw, dict) else {}
    chosen = _pick_open_sector(
        feas,
        ("DIAG_LEFT", "DIAG_RIGHT", "FWD", "LEFT", "RIGHT", "BACK_LEFT", "BACK_RIGHT"),
        min_safe_step_m=0.50,
    )
    if chosen is None:
        return False
    pose = runner._wait_for_pose(timeout_s=2.0)
    if pose is None:
        return False
    raw_safe = feas[chosen].get("safe_step_m", 0.55)
    step_m = max(0.45, min(0.75, float(raw_safe)))
    ang_rad = float(pose[2]) + math.radians(DIRECTION_ANGLES_DEG[chosen])
    gx = float(pose[1][0]) + step_m * math.cos(ang_rad)
    gy = float(pose[1][1]) + step_m * math.sin(ang_rad)
    gz = float(pose[1][2]) if len(pose[1]) >= 3 else 0.0
    runner._action_epoch += 1
    req = waypoint_mailbox.submit(
        runner.mailbox,
        action="goto",
        goal=[round(gx, 3), round(gy, 3), round(gz, 3)],
        ttl_s=6.0,
        pose_source=runner.pose_source,
        run_id=run_id,
        extra={
            "action_epoch": runner._action_epoch,
            "pace": "cautious",
            "speed_limit_mps": 0.45,
        },
    )
    res = runner._wait_for_action(
        int(req["seq"]),
        run_id,
        timeout_s=6.5,
        pump_fast_selector=False,
        allow_preemption=False,
    )
    return _is_confirmed_success(res)


def run_panoramic_scan_helper(
    runner: Any,
    run_id: str,
    *,
    steps: int = 6,
    step_deg: float = 60.0,
) -> int:
    """在净空安全处分段旋转以补全建图；窄缝转向失败时自动向开阔扇区短移后重试一次。"""
    ok = 0
    did_sidestep = False
    sec4 = getattr(runner, "_latest_sector_clearance", None) or {}
    min_sec = min(
        (float(v) for v in sec4.values() if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))),
        default=99.0,
    )
    if (not getattr(runner, "_last_turning_circle_safe", True)) or min_sec < 0.58:
        did_sidestep = _sidestep_toward_open_sector(runner, run_id)

    cfg = getattr(runner, "patrol_config", None)
    yaw_ttl = float(cfg.motion.yaw_scan_ttl_s) if cfg is not None else 45.0
    yaw_retry_ttl = float(cfg.motion.yaw_scan_retry_ttl_s) if cfg is not None else 40.0
    for _ in range(steps):
        if getattr(runner, "_past_patrol_deadline", lambda: False)():
            break
        runner._action_epoch += 1
        req = waypoint_mailbox.submit(
            runner.mailbox,
            action="yaw",
            ttl_s=yaw_ttl,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={"delta_yaw_rad": math.radians(step_deg), "action_epoch": runner._action_epoch},
        )
        res = runner._wait_for_action(
            int(req["seq"]),
            run_id,
            timeout_s=yaw_ttl + 3.0,
            pump_fast_selector=True,
            allow_preemption=False,
        )
        if res.get("status") in ("patrol_time_budget", "cancel_unconfirmed"):
            break
        step_ok = _is_confirmed_success(res)
        if not step_ok and not did_sidestep:
            did_sidestep = _sidestep_toward_open_sector(runner, run_id)
            if did_sidestep:
                if getattr(runner, "_past_patrol_deadline", lambda: False)():
                    break
                retry_deg = 45.0 if step_deg >= 0 else -45.0
                runner._action_epoch += 1
                r_req = waypoint_mailbox.submit(
                    runner.mailbox,
                    action="yaw",
                    ttl_s=yaw_retry_ttl,
                    pose_source=runner.pose_source,
                    run_id=run_id,
                    extra={"delta_yaw_rad": math.radians(retry_deg), "action_epoch": runner._action_epoch},
                )
                r_res = runner._wait_for_action(
                    int(r_req["seq"]),
                    run_id,
                    timeout_s=yaw_retry_ttl + 3.0,
                    pump_fast_selector=False,
                    allow_preemption=False,
                )
                if r_res.get("status") in ("patrol_time_budget", "cancel_unconfirmed"):
                    break
                step_ok = _is_confirmed_success(r_res)
        ok += int(
            step_ok
            or _is_confirmed_success(
                runner._run_maneuver_pulse(
                    run_id,
                    forward=0.0,
                    yaw_rate=0.15 if step_deg >= 0 else -0.15,
                    duration_s=min(2.0, max(0.6, abs(math.radians(step_deg)) / 0.15)),
                    pump_fast=False,
                )
            )
        )
    runner._scans_executed += 1
    return ok


def climb_stairs_to_floor2_helper(
    runner: Any,
    run_id: str,
    origin_xyz: list[float],
) -> dict[str, Any]:
    """沿测量位姿与 RGB 快照分三段直通爬升至二楼（零真值、全有界 `maneuver`）。"""
    x0, y0, z0 = origin_xyz
    pulses = 0
    # 阶段 A：分段返回一楼楼梯口附近待命点（居中对齐 0.6 m 以内，单跳 <= 5.0 m）
    for hop in range(8):
        pose = runner._wait_for_pose(timeout_s=5.0)
        if pose is None:
            break
        cur = pose[1]
        dx = x0 - cur[0]
        dy = y0 - cur[1]
        dist_xy = math.hypot(dx, dy)
        if dist_xy <= 0.60 and abs(cur[2] - z0) <= 0.6:
            break
        step_len = min(5.0, dist_xy)
        hop_goal = [
            cur[0] + dx * (step_len / dist_xy),
            cur[1] + dy * (step_len / dist_xy),
            z0,
        ]
        runner._action_epoch += 1
        req = waypoint_mailbox.submit(
            runner.mailbox,
            action="goto",
            goal=hop_goal,
            ttl_s=60.0,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={"action_epoch": runner._action_epoch},
        )
        res = runner._wait_for_action(int(req["seq"]), run_id, timeout_s=60.0, pump_fast_selector=True)
        if res.get("success") and step_len >= dist_xy - 0.1:
            break
        if not res.get("success"):
            runner._run_stuck_recovery(run_id, hop)
    runner._capture_snapshot("stair_staging")
    start_pose = runner._wait_for_pose(timeout_s=5.0)
    start_xyz = list(start_pose[1]) if start_pose else list(origin_xyz)

    # 阶段 B：沿 y=y0 中轴对准 -X 爬升第一段楼梯直至稳踏中间平台
    runner._align_yaw(run_id, math.pi)
    for p_idx in range(16):
        pose = runner._wait_for_pose(timeout_s=5.0)
        if pose is None or (pose[1][2] >= z0 + 1.55 and pose[1][0] <= x0 - 6.8):
            break
        ct_bias = max(-0.20, min(0.20, 0.30 * (pose[1][1] - y0)))
        err = wrap_angle(math.pi + ct_bias - float(pose[2]))
        yr = max(-0.10, min(0.10, 0.35 * err))
        prev_xyz = pose[1]
        runner._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
        pulses += 1
        after = runner._wait_for_pose(timeout_s=3.0)
        if after and math.dist(after[1], prev_xyz) < 0.08:
            runner._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
            runner._align_yaw(run_id, math.pi, max_pulses=6)
    runner._capture_snapshot("stair_landing")
    landing_pose = runner._wait_for_pose(timeout_s=5.0)
    landing_xyz = list(landing_pose[1]) if landing_pose else None

    # 阶段 C：沿 x=x0-7.4 中轴对准 +Y 穿越中间平台至第二段楼梯口
    runner._align_yaw(run_id, 0.5 * math.pi)
    for p_idx in range(16):
        pose = runner._wait_for_pose(timeout_s=5.0)
        if pose is None or pose[1][1] >= y0 + 8.7:
            break
        ct_bias = max(-0.20, min(0.20, 0.30 * (pose[1][0] - (x0 - 7.4))))
        err = wrap_angle(0.5 * math.pi + ct_bias - float(pose[2]))
        yr = max(-0.10, min(0.10, 0.35 * err))
        prev_xyz = pose[1]
        runner._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
        pulses += 1
        after = runner._wait_for_pose(timeout_s=3.0)
        if after and math.dist(after[1], prev_xyz) < 0.08:
            runner._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
            runner._align_yaw(run_id, 0.5 * math.pi, max_pulses=6)
    runner._capture_snapshot("stair_flight2_base")

    # 阶段 D：沿 y=y0+9.0 中轴对准 +X 爬升第二段楼梯直登二楼（停在 x0+1.8 安全出口，避开大厅行人巡逻线）
    runner._align_yaw(run_id, 0.0)
    for p_idx in range(22):
        pose = runner._wait_for_pose(timeout_s=5.0)
        if pose is None or (pose[1][2] >= z0 + 3.00 and pose[1][0] >= x0 + 1.8):
            break
        ct_bias = max(-0.20, min(0.20, -0.30 * (pose[1][1] - (y0 + 9.0))))
        err = wrap_angle(ct_bias - float(pose[2]))
        yr = max(-0.10, min(0.10, 0.35 * err))
        prev_xyz = pose[1]
        runner._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
        pulses += 1
        after = runner._wait_for_pose(timeout_s=3.0)
        if after and math.dist(after[1], prev_xyz) < 0.08:
            runner._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
            runner._align_yaw(run_id, 0.0, max_pulses=6)
    runner._capture_snapshot("stair_floor2_top")
    top_pose = runner._wait_for_pose(timeout_s=5.0)
    top_xyz = list(top_pose[1]) if top_pose else list(start_xyz)
    delta_z = round(top_xyz[2] - z0, 3)
    return {
        "success": delta_z >= 2.6,
        "pulses": pulses,
        "start_xyz": [round(v, 3) for v in start_xyz],
        "landing_xyz": ([round(v, 3) for v in landing_xyz] if landing_xyz else None),
        "top_xyz": [round(v, 3) for v in top_xyz],
        "delta_z_m": delta_z,
    }


def run_maneuver_pulse_helper(
    runner: Any,
    run_id: str,
    *,
    forward: float,
    yaw_rate: float,
    duration_s: float,
    pump_fast: bool = True,
) -> dict[str, Any]:
    """下发单次有界 `maneuver` 脉冲（用于楼梯直通与脱困），下发前按实测扇区净空钳位。"""
    fwd = max(-0.45, min(0.50, float(forward)))
    yr = max(-0.15, min(0.15, float(yaw_rate)))
    dur = max(0.1, min(2.0, float(duration_s)))
    sec4 = getattr(runner, "_latest_sector_clearance", None) or {}
    if isinstance(sec4, dict) and sec4:
        if fwd < 0.0:
            raw_b = sec4.get("back")
            if isinstance(raw_b, (int, float)) and not isinstance(raw_b, bool) and math.isfinite(float(raw_b)):
                back_clr = float(raw_b)
                if back_clr < 0.85:
                    fwd = 0.0
                else:
                    dur = min(dur, max(0.2, (back_clr - 0.55) / abs(fwd)))
            else:
                # 已有扇区遥测但 back 缺失或非有限时禁止盲倒车。
                fwd = 0.0
        elif fwd > 0.0:
            raw_f = sec4.get("front")
            if isinstance(raw_f, (int, float)) and not isinstance(raw_f, bool) and math.isfinite(float(raw_f)):
                front_clr = float(raw_f)
                if front_clr < 0.85:
                    fwd = 0.0
                else:
                    dur = min(dur, max(0.2, (front_clr - 0.60) / abs(fwd)))
    if abs(fwd) < 1e-6 and abs(yr) > 1e-6 and not bool(getattr(runner, "_last_turning_circle_safe", True)):
        yr = 0.0
    # 若近身 1.25m 内存在实测动态轨迹，禁止开环平移脉冲，仅保留原地微转。
    dyn_tracks = getattr(runner, "_latest_dynamic_tracks_body", None) or ()
    if abs(fwd) > 1e-6 and isinstance(dyn_tracks, (list, tuple)):
        for tr in dyn_tracks:
            if not isinstance(tr, dict):
                continue
            raw_d = tr.get("dist_m")
            if isinstance(raw_d, (int, float)) and not isinstance(raw_d, bool) and math.isfinite(float(raw_d)):
                if float(raw_d) < 1.25:
                    fwd = 0.0
                    break
    if abs(fwd) < 1e-6 and abs(yr) < 1e-6:
        return {
            "status": "blocked_by_clearance",
            "success": False,
            "reason": "maneuver_clearance_clamped",
        }
    runner._action_epoch += 1
    req = waypoint_mailbox.submit(
        runner.mailbox,
        action="maneuver",
        ttl_s=15.0,
        pose_source=runner.pose_source,
        run_id=run_id,
        extra={
            "body_forward_mps": fwd,
            "body_lateral_mps": 0.0,
            "yaw_rate_rps": yr,
            "duration_s": dur,
            "action_epoch": runner._action_epoch,
        },
    )
    return runner._wait_for_action(
        int(req["seq"]),
        run_id,
        timeout_s=max(10.0, dur + 12.0),
        pump_fast_selector=pump_fast,
        allow_preemption=False,
    )


def run_stuck_recovery_helper(runner: Any, run_id: str, step: int) -> dict[str, Any]:
    """航点受阻时优先向已观测自由扇区脱困，缺失栅格信息时退回短距后退微转或原地微转。"""
    feas_raw = getattr(runner, "_latest_action_feasibility", None)
    if isinstance(feas_raw, dict) and _pick_open_sector(feas_raw, tuple(DIRECTION_ANGLES_DEG), min_safe_step_m=0.50):
        return execute_patrol_self_recovery(runner, run_id, step, "escape_open_sector")
    yaw_rate = 0.15 if (step % 2 == 0) else -0.15
    sec4 = getattr(runner, "_latest_sector_clearance", None) or {}
    has_sec4 = isinstance(sec4, dict) and bool(sec4)
    back_c = sec4.get("back") if has_sec4 else None
    back_known_safe = (
        isinstance(back_c, (int, float))
        and not isinstance(back_c, bool)
        and math.isfinite(float(back_c))
        and float(back_c) >= 0.85
    )
    if has_sec4 and not back_known_safe:
        if bool(getattr(runner, "_last_turning_circle_safe", True)):
            return runner._run_maneuver_pulse(
                run_id, forward=0.0, yaw_rate=yaw_rate, duration_s=1.4, pump_fast=False
            )
        return {
            "status": "blocked_by_clearance",
            "success": False,
            "reason": "unknown_or_tight_back_clearance",
        }
    return runner._run_maneuver_pulse(
        run_id, forward=-0.35, yaw_rate=yaw_rate, duration_s=1.2, pump_fast=False
    )


def filter_exploration_candidates_helper(
    runner: Any,
    candidates: list[dict[str, Any]],
    robot_xyz: list[float],
    step: int,
) -> list[dict[str, Any]]:
    """统一标记黑名单并优先保留远离近期轨迹的未访问前沿，避免单层与双层探索反复卡死旧目标。"""
    if not candidates:
        return candidates
    cfg = getattr(runner, "patrol_config", None)
    heading_bonus = float(cfg.slow_brain.forward_heading_bonus) if cfg is not None else 1.0
    yaw_raw = getattr(runner, "_latest_yaw_rad", None)
    has_yaw = (
        isinstance(yaw_raw, (int, float))
        and not isinstance(yaw_raw, bool)
        and math.isfinite(float(yaw_raw))
    )
    active_bl = {k for k, exp in runner._blacklist.items() if exp >= step}
    annotated: list[dict[str, Any]] = []
    for cand in candidates:
        item = dict(cand)
        item["blacklisted"] = str(item.get("id", "")) in active_bl
        if has_yaw:
            goal = item.get("goal_xyz_m") or [*item.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
            if len(goal) >= 2:
                ang = math.atan2(float(goal[1]) - float(robot_xyz[1]), float(goal[0]) - float(robot_xyz[0]))
                item["heading_err_deg"] = round(abs(math.degrees(wrap_angle(ang - float(yaw_raw)))), 1)
        annotated.append(item)
    def _sort_key(c: dict[str, Any]) -> tuple[int, int, int, int, float]:
        dist_m = float(c.get("dist_m", 0.0) or 0.0)
        cid = str(c.get("id", ""))
        is_frontier = str(c.get("kind", "")).lower() == "frontier" or cid.startswith("F")
        heading_err = float(c.get("heading_err_deg", 180.0))
        if has_yaw and heading_bonus > 0.0:
            heading_tier = 0 if heading_err <= 60.0 else (1 if heading_err <= 90.0 else 2)
        else:
            heading_tier = 0
        if is_frontier and 4.5 <= dist_m <= 10.8:
            reach_tier = 0
        elif 2.0 <= dist_m <= 12.0:
            reach_tier = 1
        else:
            reach_tier = 2
        type_tier = 0 if is_frontier else 1
        return (
            heading_tier,
            reach_tier,
            type_tier,
            -int(c.get("frontier_cells", 0) or 0),
            -min(dist_m, 12.0),
        )

    if not active_bl and len(runner._visited_xyz) < 2 and not runner.two_floor_explore:
        if has_yaw and heading_bonus > 0.0:
            annotated.sort(key=_sort_key)
        return annotated

    non_bl = [c for c in annotated if not c["blacklisted"]]
    pool = non_bl if non_bl else annotated
    recent = runner._visited_xyz[-8:]
    fresh: list[dict[str, Any]] = []
    for cand in pool:
        goal = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
        if len(goal) >= 2 and all(
            abs(robot_xyz[2] - vz) > 1.2 or math.hypot(float(goal[0]) - vx, float(goal[1]) - vy) > 1.6
            for vx, vy, vz in recent
        ):
            fresh.append(cand)
    pool_out = fresh if fresh else pool
    pool_out.sort(key=_sort_key)
    if runner.two_floor_explore:
        return pool_out
    # 单层巡查保留其余候选置于尾部，确保 S2 可见完整列表且不误选黑名单项
    seen_ids = {id(c) for c in pool_out}
    return [*pool_out, *(c for c in annotated if id(c) not in seen_ids)]


__all__ = [
    "align_yaw_helper",
    "climb_stairs_to_floor2_helper",
    "execute_patrol_self_recovery",
    "filter_exploration_candidates_helper",
    "run_maneuver_pulse_helper",
    "run_panoramic_scan_helper",
    "run_stuck_recovery_helper",
    "run_yield_drill_helper",
]
