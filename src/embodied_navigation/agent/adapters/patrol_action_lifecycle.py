"""巡查动作生命周期辅助函数：封装快选抢占仲裁、冷却/紧急绕过与动作等待循环。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import time
from typing import Any

from embodied_navigation.agent.adapters.dynanav_streaming import (
    extract_observation_sim_time_s,
)
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    clamp_direction_action_to_safe_goal,
)
from embodied_navigation.agent.adapters.s1_patrol_handoff import (
    handle_s1_verdict_side_effects,
    handle_urgent_wakeup_helper,
    maybe_resume_goto_after_preempt,
)
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastSelectorVerdict,
)
from embodied_navigation.planning.exploration import waypoint_mailbox

PREEMPT_PLAYBOOKS = ("HOLD_WAIT", "YIELD_LEFT", "YIELD_RIGHT", "STEP_BACK")


def is_action_confirmed_success(res: Mapping[str, Any] | None) -> bool:
    """仅当邮箱回执显式返回 completed 且 success 为布尔 True 时确认成功。"""
    return (
        isinstance(res, Mapping)
        and str(res.get("status")) == "completed"
        and res.get("success") is True
    )


def _angle_diff(target_rad: float, current_rad: float) -> float:
    """将偏航角误差归一化到 `[-pi, pi]`。"""
    return (float(target_rad) - float(current_rad) + math.pi) % (2.0 * math.pi) - math.pi


def _is_finite_number(val: Any) -> bool:
    """判断值是否为排除 bool 的有限数值。"""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _has_urgent_dynamic_track(tracks_body: Sequence[Mapping[str, Any]]) -> bool:
    """判断前向或侧向（|bearing|<=105°）是否存在需绕过冷却与连击门的紧急动态目标。"""
    for tr in tracks_body:
        if not isinstance(tr, Mapping):
            continue
        bearing_raw = tr.get("bearing_deg")
        dist_raw = tr.get("dist_m")
        if not (_is_finite_number(bearing_raw) and _is_finite_number(dist_raw)):
            continue
        bearing_deg = float(bearing_raw)
        dist_m = float(dist_raw)
        if abs(bearing_deg) > 105.0:
            continue
        closing_mps = float(tr["closing_mps"]) if _is_finite_number(tr.get("closing_mps")) else 0.0
        ttc_raw = tr.get("ttc_s")
        ttc_s = float(ttc_raw) if _is_finite_number(ttc_raw) else None
        if dist_m <= 1.05:
            return True
        if dist_m <= 1.45 and closing_mps >= 0.25:
            return True
        if ttc_s is not None and ttc_s <= 2.0 and dist_m <= 2.5:
            return True
    return False


def execute_preemption_helper(
    runner: Any,
    run_id: str,
    verdict: FastSelectorVerdict,
    *,
    active_goto: bool = True,
) -> dict[str, Any]:
    """收到高风险快选指令后经统一仲裁器收紧安全约束并执行有界避让。"""
    effective_pb_id = runner._select_safe_preempt_playbook(verdict.playbook_id)
    pb = DEFAULT_TACTICAL_PLAYBOOKS[effective_pb_id]
    upstream_tightened_to_hold = (
        verdict.playbook_id != "HOLD_WAIT" and effective_pb_id == "HOLD_WAIT"
    )
    # 未被上游收紧为 HOLD_WAIT 且位姿可用时，CONT 必须在 cancel 之前直接放行
    if (
        not upstream_tightened_to_hold
        and effective_pb_id != "HOLD_WAIT"
        and verdict.direction_act == "CONT"
    ):
        pre_before = runner._wait_for_pose(timeout_s=0.5)
        if pre_before is not None:
            pre_clamped = clamp_direction_action_to_safe_goal(
                verdict.direction_act,
                verdict.pace,
                runner._latest_sector8_clearance,
                pre_before[1],
                pre_before[2],
                action_feasibility=(runner._latest_action_feasibility or None),
                turning_circle_safe=runner._last_turning_circle_safe,
            )
            if pre_clamped.get("mode") == "continue":
                runner._preemption_events.append(
                    {
                        "status": "no_preempt_continue",
                        "playbook_id": effective_pb_id,
                        "requested_playbook_id": verdict.playbook_id,
                        "direction_act": verdict.direction_act,
                        "pace": verdict.pace,
                        "clamped_goal": pre_clamped,
                        "risk": verdict.risk,
                        "reason_code": verdict.reason_code,
                        "frame_seq": verdict.frame_seq,
                    }
                )
                return {
                    "status": "no_preempt_continue",
                    "success": True,
                    "preempted": False,
                    "playbook_id": effective_pb_id,
                    "reason": f"no_preempt_continue:{verdict.reason_code}",
                }

    runner._last_preempt_time = time.monotonic()
    runner._consec_preempt_hits = 0
    runner._action_epoch += 1
    cancel_status = "skipped_idle"
    cancel_confirmed = not active_goto
    if active_goto:
        cancel_req = waypoint_mailbox.submit(
            runner.mailbox,
            action="cancel",
            ttl_s=5.0,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={"action_epoch": runner._action_epoch},
        )
        cancel_res = runner._wait_for_action(
            int(cancel_req["seq"]),
            run_id,
            timeout_s=3.5,
            pump_fast_selector=False,
            allow_preemption=False,
        )
        cancel_status = str(cancel_res.get("status") or cancel_res.get("event") or "unknown")
        cancel_confirmed = is_action_confirmed_success(cancel_res)
    before = runner._wait_for_pose(timeout_s=2.0)
    stale_after_wait = not runner._is_verdict_time_fresh(verdict, max_age_s=2.0)
    clamped_goal: dict[str, Any] | None = None
    if not cancel_confirmed:
        # 取消未确认时严禁继续下发任何新运动指令
        clamped_goal = {
            "mode": "hold",
            "direction": "HOLD",
            "pace": verdict.pace,
            "duration_s": 0.0,
            "redirected_from": verdict.direction_act,
            "reason": "cancel_unconfirmed_abort",
        }
    elif upstream_tightened_to_hold or before is None or stale_after_wait:
        # 统一执行仲裁：上游收紧、阻塞等待后过期或位姿缺失时强制 HOLD
        clamped_goal = {
            "mode": "hold",
            "direction": "HOLD",
            "pace": verdict.pace,
            "duration_s": pb.duration_s,
            "redirected_from": verdict.direction_act,
            "reason": (
                "upstream_hold_wait_override"
                if upstream_tightened_to_hold
                else ("stale_verdict_after_wait" if stale_after_wait else "pose_unavailable_hold")
            ),
        }
    elif verdict.direction_act is not None:
        clamped_goal = clamp_direction_action_to_safe_goal(
            verdict.direction_act,
            verdict.pace,
            runner._latest_sector8_clearance,
            before[1],
            before[2],
            action_feasibility=(runner._latest_action_feasibility or None),
            turning_circle_safe=runner._last_turning_circle_safe,
        )
        c_mode_check = clamped_goal.get("mode")
        is_safe_explicit_turn = (
            not upstream_tightened_to_hold
            and c_mode_check == "turn"
            and runner._last_turning_circle_safe
        )
        if c_mode_check == "continue" or (
            effective_pb_id == "HOLD_WAIT"
            and c_mode_check != "hold"
            and not is_safe_explicit_turn
        ):
            clamped_goal = {
                "mode": "hold",
                "direction": "HOLD",
                "pace": verdict.pace,
                "duration_s": pb.duration_s,
                "redirected_from": verdict.direction_act,
                "reason": "upstream_hold_wait_override",
            }

    maneuver_status = "hold_complete"
    dispatched = False
    short_hop = False
    unconfirmed_motion_risk = False
    action_confirmed = False
    act_res: Mapping[str, Any] | None = None
    c_mode = clamped_goal.get("mode") if clamped_goal is not None else None
    hop_ttl = runner.short_hop_ttl_s
    hop_wait = max(1.5, hop_ttl - 0.5)
    if not cancel_confirmed:
        maneuver_status = "hold_unconfirmed_cancel_failed"
        unconfirmed_motion_risk = True
        action_confirmed = False
    elif (
        c_mode == "turn"
        and not upstream_tightened_to_hold
        and not stale_after_wait
        and runner._last_turning_circle_safe
        and clamped_goal is not None
    ):
        # waypoint_mailbox 对 maneuver 限幅为 ±0.15 rad/s / 2.0s，原地 ±45° 旋转统一走有界 yaw 动作
        yaw_deg = float(clamped_goal.get("yaw_deg", 45.0))
        t_req = waypoint_mailbox.submit(
            runner.mailbox,
            action="yaw",
            ttl_s=hop_ttl,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={
                "delta_yaw_rad": math.radians(yaw_deg),
                "action_epoch": runner._action_epoch,
            },
        )
        dispatched = True
        short_hop = True
        act_res = runner._wait_for_action(
            int(t_req["seq"]),
            run_id,
            timeout_s=hop_wait,
            pump_fast_selector=False,
            allow_preemption=False,
        )
        maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
    elif (
        c_mode == "local_waypoint"
        and not upstream_tightened_to_hold
        and not stale_after_wait
        and clamped_goal is not None
    ):
        # 本短跳闭环内关闭再次抢占（allow_preemption=False），防止递归重入死循环
        g_req = waypoint_mailbox.submit(
            runner.mailbox,
            action="goto",
            goal=clamped_goal["xyz_m"],
            ttl_s=hop_ttl,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={
                "action_epoch": runner._action_epoch,
                "pace": clamped_goal["pace"],
                "speed_limit_mps": clamped_goal["speed_limit_mps"],
            },
        )
        dispatched = True
        short_hop = True
        act_res = runner._wait_for_action(
            int(g_req["seq"]),
            run_id,
            timeout_s=hop_wait,
            pump_fast_selector=True,
            allow_preemption=False,
        )
        maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
    elif (
        c_mode == "maneuver"
        and not upstream_tightened_to_hold
        and not stale_after_wait
        and clamped_goal is not None
    ):
        m_req = waypoint_mailbox.submit(
            runner.mailbox,
            action="maneuver",
            ttl_s=4.5,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={
                "body_forward_mps": clamped_goal["forward_mps"],
                "body_lateral_mps": 0.0,
                "yaw_rate_rps": clamped_goal["yaw_rate_rps"],
                "duration_s": clamped_goal["duration_s"],
                "action_epoch": runner._action_epoch,
            },
        )
        dispatched = True
        short_hop = True
        act_res = runner._wait_for_action(
            int(m_req["seq"]),
            run_id,
            timeout_s=4.0,
            pump_fast_selector=False,
            allow_preemption=False,
        )
        maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
    elif (
        c_mode == "hold"
        or upstream_tightened_to_hold
        or before is None
        or stale_after_wait
        or effective_pb_id == "HOLD_WAIT"
    ):
        hold_dur = float(clamped_goal.get("duration_s", pb.duration_s)) if clamped_goal else pb.duration_s
        hold_end = time.monotonic() + max(0.2, hold_dur)
        dispatched = True
        while time.monotonic() < hold_end:
            waypoint_mailbox.write_heartbeat(runner.mailbox)
            time.sleep(0.1)
        action_confirmed = True
    else:
        extra = pb.to_maneuver_params()
        extra.pop("reverse", None)
        extra["action_epoch"] = runner._action_epoch
        m_req = waypoint_mailbox.submit(
            runner.mailbox,
            action="maneuver",
            ttl_s=10.0,
            pose_source=runner.pose_source,
            run_id=run_id,
            extra=extra,
        )
        dispatched = True
        act_res = runner._wait_for_action(
            int(m_req["seq"]),
            run_id,
            timeout_s=12.0,
            pump_fast_selector=False,
            allow_preemption=False,
        )
        maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
        action_confirmed = is_action_confirmed_success(act_res)
        unconfirmed_motion_risk = not action_confirmed

    timeout_cancel_status: str | None = None
    if short_hop:
        if is_action_confirmed_success(act_res):
            action_confirmed = True
        else:
            tc_req = waypoint_mailbox.submit(
                runner.mailbox,
                action="cancel",
                ttl_s=2.0,
                pose_source=runner.pose_source,
                run_id=run_id,
                extra={"action_epoch": runner._action_epoch},
            )
            tc_res = runner._wait_for_action(
                int(tc_req["seq"]),
                run_id,
                timeout_s=1.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            timeout_cancel_status = str(tc_res.get("status") or tc_res.get("event") or "unknown")
            unconfirmed_motion_risk = not is_action_confirmed_success(tc_res)
            action_confirmed = False
    if not cancel_confirmed:
        unconfirmed_motion_risk = True

    if (
        dispatched
        and runner.hedged_dispatcher is not None
        and cancel_confirmed
        and action_confirmed
        and not stale_after_wait
    ):
        runner.hedged_dispatcher.commit_executed_obs_seq(verdict.frame_seq)

    after = runner._wait_for_pose(timeout_s=2.0)
    disp_m = round(math.dist(before[1], after[1]), 4) if (before and after) else None
    dyaw_deg = round(math.degrees(_angle_diff(after[2], before[2])), 2) if (before and after) else None
    event = {
        "playbook_id": effective_pb_id,
        "requested_playbook_id": verdict.playbook_id,
        "direction_act": verdict.direction_act,
        "pace": verdict.pace,
        "clamped_goal": clamped_goal,
        "risk": verdict.risk,
        "reason_code": verdict.reason_code,
        "frame_seq": verdict.frame_seq,
        "latency_ms": round(verdict.latency_ms, 1),
        "rgb_path": runner._last_fast_rgb_path,
        "turning_circle_safe": runner._last_turning_circle_safe,
        "active_goto": active_goto,
        "sector_clearance_m": dict(runner._latest_sector_clearance),
        "cancel_status": cancel_status,
        "maneuver_status": maneuver_status,
        "timeout_cancel_status": timeout_cancel_status,
        "unconfirmed_motion_risk": unconfirmed_motion_risk,
        "stale_after_wait": stale_after_wait,
        "displacement_m": disp_m,
        "delta_yaw_deg": dyaw_deg,
        "robot_xyz": ([round(v, 3) for v in after[1]] if after else None),
    }
    runner._preemption_events.append(event)
    return {
        "status": "preempted",
        "success": False,
        "preempted": True,
        "playbook_id": effective_pb_id,
        "maneuver_status": maneuver_status,
        "displacement_m": disp_m,
        "unconfirmed_motion_risk": unconfirmed_motion_risk,
        "reason": f"preempted:{effective_pb_id}:{verdict.reason_code}",
    }


def poll_and_preempt_helper(
    runner: Any,
    run_id: str,
    *,
    active_goto: bool,
    extract_pose_fn: Callable[[dict[str, Any] | None, str], tuple[list[float], float] | None],
) -> dict[str, Any] | None:
    """检查最新异步快选结论；登记 S1 信号并在满足条件或紧急冲突绕过时执行避让。"""
    if runner._fast_runner is None and runner.hedged_dispatcher is None:
        return None
    now = time.monotonic()
    verdict: FastSelectorVerdict | None = None
    if runner.hedged_dispatcher is not None:
        outcome = runner.hedged_dispatcher.poll_latest_outcome()
        if outcome is not None and outcome.verdict is not None:
            verdict = outcome.verdict
            runner._fast_verdicts.append(verdict)
    elif runner._fast_runner is not None:
        polled = runner._fast_runner.poll_latest()
        if isinstance(polled, FastSelectorVerdict):
            verdict = polled

    if isinstance(verdict, FastSelectorVerdict):
        if verdict.action_epoch != runner._action_epoch:
            return None
        if not runner._is_verdict_time_fresh(verdict, max_age_s=2.0):
            return None
    if isinstance(verdict, FastSelectorVerdict) and verdict.frame_seq > runner._last_preempt_verdict_seq:
        runner._last_preempt_verdict_seq = verdict.frame_seq
        runner._record_s1_signal(verdict)
        obs_now = waypoint_mailbox.read_observation(runner.mailbox)
        arb_verdict, arb_tag = handle_s1_verdict_side_effects(
            verdict=verdict,
            active_goto=active_goto,
            resume_subgoal_on_preempt=runner.resume_subgoal_on_preempt,
            pose_now=extract_pose_fn(obs_now, runner.pose_source),
            sim_time_s=extract_observation_sim_time_s(obs_now),
            floor_id=runner._current_floor_id,
            rgb_path=runner._last_fast_rgb_path,
            keyframe_buf=runner._s1_keyframe_buf,
            ledger=runner.curation_ledger,
            curation_lock=runner._curation_lock,
            curator=runner.backend_curator,
            dynamic_tracks_body=runner._latest_dynamic_tracks_body,
            action_feasibility=runner._latest_action_feasibility,
            measured_points_xyz=runner._last_measured_pts,
            static_grid=runner._latest_static_grid,
            nearby_track_dist_m=(runner.patrol_config.fast_brain.nearby_track_dist_m if runner.patrol_config else 2.4),
            nearby_track_max_bearing_deg=(
                runner.patrol_config.fast_brain.nearby_track_max_bearing_deg if runner.patrol_config else 100.0
            ),
        )
        if arb_tag == "suppressed_false_static_hold":
            runner._consec_preempt_hits = 0
            runner._consecutive_boxed_holds = 0
            return None
        if not runner.enable_fast_preemption:
            return None
        if arb_verdict.direction_act is not None:
            is_preempt_verdict = (
                arb_verdict.direction_act not in ("CONT", "FWD")
                or (arb_verdict.playbook_id in PREEMPT_PLAYBOOKS and arb_verdict.risk >= 2)
            )
            is_continue_verdict = arb_verdict.direction_act in ("CONT", "FWD") and not is_preempt_verdict
        else:
            is_preempt_verdict = arb_verdict.playbook_id in PREEMPT_PLAYBOOKS and arb_verdict.risk >= 2
            is_continue_verdict = arb_verdict.playbook_id in ("CONT", "NOOP")

        if is_preempt_verdict:
            runner._consec_preempt_hits += 1
        elif is_continue_verdict:
            runner._consec_preempt_hits = 0
            runner._consecutive_boxed_holds = 0

        urgent_track = _has_urgent_dynamic_track(runner._latest_dynamic_tracks_body)
        min_hits = 1 if (arb_verdict.risk >= 3 or urgent_track) else runner.preemption_min_hits
        bypass_cooldown = arb_verdict.risk >= 3 or urgent_track
        cooldown_ok = bypass_cooldown or ((now - runner._last_preempt_time) >= runner.preemption_cooldown_s)
        if runner._consec_preempt_hits >= min_hits and is_preempt_verdict and cooldown_ok:
            res = runner._execute_preemption(run_id, arb_verdict, active_goto=active_goto)
            res["verdict"] = arb_verdict
            res["arb_tag"] = arb_tag
            return res
    return None


def wait_for_action_helper(
    runner: Any,
    seq: int,
    run_id: str,
    *,
    timeout_s: float,
    pump_fast_selector: bool = False,
    fallback_rgb: str | None = None,
    allow_preemption: bool = False,
    resume_goal_xyz: Sequence[float] | None = None,
    abort_on_deadline: bool = True,
    extract_pose_fn: Callable[[dict[str, Any] | None, str], tuple[list[float], float] | None],
) -> dict[str, Any]:
    """等待指定序号动作回执；优先检查巡查截止时间，再泵送快选与抢占续走原目标。"""
    cursor = waypoint_mailbox.ReceiptCursor(runner.mailbox)
    deadline = time.monotonic() + float(timeout_s)
    period_s = 1.0 / runner.fast_selector_hz
    last_pump = 0.0
    resume_count = 0
    while time.monotonic() < deadline:
        waypoint_mailbox.write_heartbeat(runner.mailbox)
        receipts = cursor.poll()
        res = waypoint_mailbox.match_action_result(receipts, seq, run_id)
        if res is not None:
            return res
        # 截止时间优先于任何抢占、短跳或续走动作，确保及时取消并进入收尾。
        if abort_on_deadline and runner._past_patrol_deadline():
            wake_res = handle_urgent_wakeup_helper(
                runner, run_id, mailbox_mod=waypoint_mailbox, abort_on_deadline=True, only_deadline=True
            )
            if wake_res is not None:
                return wake_res
        now = time.monotonic()
        has_fast = runner._fast_runner is not None or runner.hedged_dispatcher is not None
        if pump_fast_selector and has_fast and (now - last_pump) >= period_s:
            runner._pump_fast_selector_once(fallback_rgb=fallback_rgb)
            last_pump = now
        if allow_preemption:
            preempt_res = runner._poll_and_preempt_if_needed(run_id, active_goto=True)
            if preempt_res is not None:
                if runner.resume_subgoal_on_preempt and resume_goal_xyz is not None:
                    resumed, seq, resume_count, done_res = maybe_resume_goto_after_preempt(
                        runner=runner,
                        preempt_res=preempt_res,
                        seq=seq,
                        run_id=run_id,
                        deadline=deadline,
                        resume_count=resume_count,
                        resume_goal_xyz=resume_goal_xyz,
                        extract_pose_fn=extract_pose_fn,
                        mailbox_mod=waypoint_mailbox,
                    )
                    if done_res is not None:
                        return done_res
                    if resumed:
                        continue
                return preempt_res
            wake_res = handle_urgent_wakeup_helper(
                runner, run_id, mailbox_mod=waypoint_mailbox, abort_on_deadline=abort_on_deadline
            )
            if wake_res is not None:
                return wake_res
        elif runner.hedged_dispatcher is not None:
            # 非抢占等待阶段仍持续回收对冲结果并提取同代际新鲜 S1 信号，避免状态信号积压丢失
            outcome = runner.hedged_dispatcher.poll_latest_outcome()
            if outcome is not None and outcome.verdict is not None:
                ov = outcome.verdict
                if ov.action_epoch == runner._action_epoch and runner._is_verdict_time_fresh(ov, max_age_s=2.0):
                    runner._fast_verdicts.append(ov)
                    if ov.frame_seq > runner._last_preempt_verdict_seq:
                        runner._last_preempt_verdict_seq = ov.frame_seq
                        runner._record_s1_signal(ov)
        time.sleep(min(0.05, period_s * 0.25))
    return waypoint_mailbox.timeout_result(seq, timeout_s, run_id)


__all__ = [
    "PREEMPT_PLAYBOOKS",
    "execute_preemption_helper",
    "is_action_confirmed_success",
    "poll_and_preempt_helper",
    "wait_for_action_helper",
]
