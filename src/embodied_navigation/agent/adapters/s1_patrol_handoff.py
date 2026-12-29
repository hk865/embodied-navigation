"""S1 内环续航仲裁、沿途关键帧交接、3D 事件坐标投影与 4D 沙盘重访卡片辅助模块。

严格只消费纯传感器位姿、实测点云、静态栅格、动态簇与台账记录，
绝不读取任何 `private/` 或仿真真值文件。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.dynanav_streaming import (
    extract_observation_sim_time_s,
)

from embodied_navigation.agent.adapters.ego_bev_renderer import (
    StaticFloorGrid,
    load_measured_map_points_and_stamps,
    load_recent_measured_points,
    load_static_grid_for_floor,
    sanitize_static_grid_with_live_points,
)
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastSelectorVerdict,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    MemoryAnchorRecord,
)
from embodied_navigation.planning.exploration.visual_map_overlay import (
    extract_visual_candidates,
    render_annotated_2d_maps,
)

_LATERAL_BYPASS_ORDER: tuple[str, ...] = ("DIAG_LEFT", "DIAG_RIGHT", "LEFT", "RIGHT")
_HINT_KEYWORDS: tuple[str, ...] = (
    "fall",
    "down",
    "lie",
    "lying",
    "drop",
    "box",
    "bag",
    "parcel",
    "spill",
    "hazard",
    "crouch",
)
_ACTIONABLE_PIN_TYPES: frozenset[str] = frozenset(
    (
        "person_fall",
        "item_removed_or_displaced",
        "hazard_or_blockage",
        "fall",
        "hazard",
        "parcel_taken",
        "s1_anomaly",
        "s1_inspect",
    )
)


def _wrap_angle_rad(angle: float) -> float:
    """将弧度角归一化至 `[-pi, pi]`。"""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _is_finite_num(value: Any) -> bool:
    """判断值是否为非布尔有限数值。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_valid_xyz3(raw: Any) -> bool:
    """校验输入是否为长度为 3 的有限坐标序列。"""
    return (
        isinstance(raw, (list, tuple))
        and len(raw) >= 3
        and all(_is_finite_num(v) for v in raw[:3])
    )


def _extract_yaw_bearing_deg(
    robot_xyz: Sequence[float],
    yaw_rad: float,
    target_xyz: Sequence[float],
) -> float:
    """计算世界目标点相对于机器人航向的方位角（度，左正右负）。"""
    dx = float(target_xyz[0]) - float(robot_xyz[0])
    dy = float(target_xyz[1]) - float(robot_xyz[1])
    if math.hypot(dx, dy) <= 1e-6:
        return 0.0
    rel_rad = _wrap_angle_rad(math.atan2(dy, dx) - float(yaw_rad))
    return round(math.degrees(rel_rad), 1)


def estimate_target_event_xyz(
    robot_xyz: Sequence[float],
    yaw_rad: float,
    *,
    bearing_deg: float | None = None,
    roi_box_norm: Sequence[float] | None = None,
    dynamic_tracks_body: Sequence[Mapping[str, Any]] = (),
    measured_points_xyz: np.ndarray | None = None,
    static_grid: StaticFloorGrid | None = None,
    hfov_deg: float = 85.0,
) -> list[float] | None:
    """仅依据纯传感器观测估算事件或地标的 3D 世界坐标 `[x, y, z]`。"""
    if not _is_valid_xyz3(robot_xyz) or not _is_finite_num(yaw_rad):
        return None
    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    yaw = float(yaw_rad)

    eff_bearing_deg: float | None = None
    if _is_finite_num(bearing_deg):
        eff_bearing_deg = float(bearing_deg)  # type: ignore[arg-type]
    elif (
        isinstance(roi_box_norm, (list, tuple))
        and len(roi_box_norm) == 4
        and all(_is_finite_num(v) for v in roi_box_norm)
    ):
        cx = 0.5 * (float(roi_box_norm[0]) + float(roi_box_norm[2]))
        eff_bearing_deg = (0.5 - cx) * float(hfov_deg)

    # 1) 优先匹配方向一致（<= 22°）或最近的动态跟踪簇三维中心
    if dynamic_tracks_body:
        matched_center: list[float] | None = None
        best_key: tuple[float, float] = (float("inf"), float("inf"))
        for tr in dynamic_tracks_body:
            if not isinstance(tr, Mapping):
                continue
            center = tr.get("center_xyz")
            if not _is_valid_xyz3(center):
                continue
            dist_val = float(tr["dist_m"]) if _is_finite_num(tr.get("dist_m")) else math.hypot(
                float(center[0]) - rx, float(center[1]) - ry
            )
            tr_bear = float(tr["bearing_deg"]) if _is_finite_num(tr.get("bearing_deg")) else _extract_yaw_bearing_deg(
                robot_xyz, yaw, center
            )
            if eff_bearing_deg is not None:
                ang_err = abs(math.degrees(_wrap_angle_rad(math.radians(tr_bear - eff_bearing_deg))))
                if ang_err > 22.0:
                    continue
                key = (ang_err, dist_val)
            else:
                key = (dist_val, 0.0)
            if key < best_key:
                best_key = key
                matched_center = [round(float(v), 3) for v in center[:3]]
        if matched_center is not None:
            return matched_center

    if eff_bearing_deg is not None:
        ray_yaw = yaw + math.radians(eff_bearing_deg)
        ux, uy = math.cos(ray_yaw), math.sin(ray_yaw)

        # 2) 次选最新实测点云锥形扇区（±10°, 0.45..9.5m）25 分位距离与中位高度
        if isinstance(measured_points_xyz, np.ndarray) and measured_points_xyz.ndim == 2 and measured_points_xyz.shape[0] >= 3 and measured_points_xyz.shape[1] >= 3:
            pts = measured_points_xyz[:, :3]
            finite = np.isfinite(pts).all(axis=1)
            pts = pts[finite]
            if pts.shape[0] >= 3:
                dx = pts[:, 0] - rx
                dy = pts[:, 1] - ry
                dists = np.hypot(dx, dy)
                angs = np.abs((np.arctan2(dy, dx) - ray_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                mask = (
                    (dists >= 0.45)
                    & (dists <= 9.5)
                    & (pts[:, 2] >= rz - 0.25)
                    & (pts[:, 2] <= rz + 1.75)
                    & (angs <= math.radians(10.0))
                )
                if int(np.sum(mask)) >= 3:
                    d_est = float(np.percentile(dists[mask], 25))
                    z_est = float(np.median(pts[mask, 2]))
                    return [
                        round(rx + d_est * ux, 3),
                        round(ry + d_est * uy, 3),
                        round(z_est, 3),
                    ]

        # 3) 回退静态占据栅格 ±9° 射线最近占据格
        if static_grid is not None and static_grid.ix.size > 0:
            occ = static_grid.code == 1
            if np.any(occ):
                res = float(static_grid.resolution_m)
                ox = (static_grid.ix[occ].astype(np.float64) + 0.5) * res
                oy = (static_grid.iy[occ].astype(np.float64) + 0.5) * res
                dx = ox - rx
                dy = oy - ry
                dists = np.hypot(dx, dy)
                angs = np.abs((np.arctan2(dy, dx) - ray_yaw + math.pi) % (2.0 * math.pi) - math.pi)
                mask = (dists >= 0.45) & (dists <= 9.5) & (angs <= math.radians(9.0))
                if np.any(mask):
                    d_occ = float(np.min(dists[mask]))
                    return [
                        round(rx + d_occ * ux, 3),
                        round(ry + d_occ * uy, 3),
                        round(rz, 3),
                    ]

        # 4) 仅知方位但暂无激光命中时按保守 2.0m 投影
        return [
            round(rx + 2.0 * ux, 3),
            round(ry + 2.0 * uy, 3),
            round(rz, 3),
        ]

    return [round(rx, 3), round(ry, 3), round(rz, 3)]


_EMERGENCY_HAZARD_KEYWORDS: tuple[str, ...] = (
    "fall",
    "fallen",
    "collapse",
    "injur",
    "lying",
    "bleed",
    "fire",
    "smoke",
    "spill",
    "leak",
    "fight",
    "theft",
    "steal",
    "unconscious",
    "topple",
    "overturn",
    "跌倒",
    "摔倒",
    "倒地",
    "受伤",
    "泄漏",
    "倾倒",
    "起火",
)

_NAVIGATION_CHATTER_KEYWORDS: tuple[str, ...] = (
    "stuck",
    "low_clearance",
    "low clearance",
    "fwd blocked",
    "cont unknown",
    "all moves occupied",
    "all forward sectors",
    "front wall",
    "rear_wall",
    "clearance 0.",
    "low forward clearance",
)


def has_emergency_hazard_keyword(text: str) -> bool:
    """判断文本是否包含明确的人员/环境安全险情关键词。"""
    low = str(text or "").lower()
    return any(tok in low for tok in _EMERGENCY_HAZARD_KEYWORDS)


def is_navigation_chatter_anomaly(verdict: FastSelectorVerdict) -> bool:
    """识别被误标为 `ANOMALY` 的纯导航/净空/卡滞唠叨，避免打断 S2 子目标。"""
    combined = f"{verdict.signal_note or ''} {verdict.reason_code or ''}".lower()
    if has_emergency_hazard_keyword(combined):
        return False
    return any(tok in combined for tok in _NAVIGATION_CHATTER_KEYWORDS)


def should_trigger_urgent_s1_wakeup(verdict: FastSelectorVerdict | None) -> bool:
    """仅对 `SUBGOAL_DONE` 或经核验的真实险情 `ANOMALY` 触发立即唤醒 S2。"""
    if verdict is None:
        return False
    sig = str(getattr(verdict, "signal", "NONE") or "NONE").strip().upper()
    if sig == "SUBGOAL_DONE":
        return True
    if sig != "ANOMALY" or is_navigation_chatter_anomaly(verdict):
        return False
    combined = f"{verdict.signal_note or ''} {verdict.reason_code or ''}"
    return int(verdict.risk) >= 3 or has_emergency_hazard_keyword(combined)


_DYNAMIC_AGENT_KEYWORDS: tuple[str, ...] = (
    "person",
    "ped",
    "human",
    "worker",
    "man",
    "woman",
    "child",
    "kid",
    "crowd",
    "runner",
    "cyclist",
    "bike",
    "dog",
    "cart",
    "stroller",
    "npc",
    "someone",
    "walker",
    "moving",
    "approaching",
    "crossing",
    "行人",
    "人员",
    "工人",
)


def arbitrate_s1_verdict_for_inner_loop(
    verdict: FastSelectorVerdict,
    *,
    active_goto: bool,
    dynamic_tracks_body: Sequence[Mapping[str, Any]],
    action_feasibility: Mapping[str, Mapping[str, Any]],
    consecutive_stationary_holds: int = 0,
    nearby_track_dist_m: float = 2.40,
    nearby_track_max_bearing_deg: float = 100.0,
) -> tuple[FastSelectorVerdict, str]:
    """区分动态逼近冲突与静止阻挡/静态墙误报，避免 S1 在静止场景反复 `HOLD`/绕行打断主路径。"""
    del consecutive_stationary_holds
    if not active_goto:
        return verdict, "passthrough"
    if verdict.signal != "NONE" and not (
        verdict.signal == "ANOMALY" and is_navigation_chatter_anomaly(verdict)
    ):
        return verdict, "passthrough"
    if verdict.direction_act in ("CONT", "FWD") or (
        verdict.direction_act is None and verdict.playbook_id in ("CONT", "NOOP")
    ):
        return verdict, "passthrough"

    is_hold = verdict.direction_act == "HOLD" or (
        verdict.direction_act is None and verdict.playbook_id == "HOLD_WAIT"
    )

    # 先统一评估动态轨迹与语义动态线索，再决定 HOLD 或非 HOLD 绕行是否放行。
    has_closing_conflict = False
    fwd_stationary_bearings: list[float] = []
    has_any_nearby_track = False
    for tr in dynamic_tracks_body:
        if not isinstance(tr, Mapping):
            continue
        dist_m = float(tr["dist_m"]) if _is_finite_num(tr.get("dist_m")) else 99.0
        rel_spd = float(tr["rel_speed_mps"]) if _is_finite_num(tr.get("rel_speed_mps")) else 0.0
        closing = bool(tr.get("closing"))
        ttc_raw = tr.get("ttc_s")
        ttc_ok = (ttc_raw is None) or (_is_finite_num(ttc_raw) and float(ttc_raw) <= 3.0)
        if (closing and ttc_ok and dist_m <= 4.0) or (dist_m <= 1.25 and rel_spd >= 0.12):
            has_closing_conflict = True
        bear_deg = float(tr["bearing_deg"]) if _is_finite_num(tr.get("bearing_deg")) else 99.0
        if (dist_m <= float(nearby_track_dist_m) and abs(bear_deg) <= float(nearby_track_max_bearing_deg)) or (
            closing and dist_m <= 4.0
        ):
            has_any_nearby_track = True
        if abs(bear_deg) <= 32.0 and dist_m <= 1.95:
            fwd_stationary_bearings.append(bear_deg)
    has_forward_stationary_track = bool(fwd_stationary_bearings)
    combined_text = f"{verdict.signal_note or ''} {verdict.reason_code or ''}".lower()
    mentions_dynamic_agent = any(tok in combined_text for tok in _DYNAMIC_AGENT_KEYWORDS)
    fwd_info = action_feasibility.get("FWD") if isinstance(action_feasibility, Mapping) else None
    fwd_clear_ok = (
        isinstance(fwd_info, Mapping)
        and str(fwd_info.get("status", "")) == "observed_free"
        and _is_finite_num(fwd_info.get("safe_step_m"))
        and float(fwd_info["safe_step_m"]) >= 0.85
    )
    mentions_ahead = any(tok in combined_text for tok in ("ahead", "front", "fwd", "前方"))
    valid_tracks = [tr for tr in dynamic_tracks_body if isinstance(tr, Mapping)]
    all_tracks_strictly_behind = bool(valid_tracks) and all(
        _is_finite_num(tr.get("bearing_deg"))
        and abs(float(tr["bearing_deg"])) > 105.0
        and not bool(tr.get("closing"))
        for tr in valid_tracks
    )
    # 仅当每条轨迹都严格位于后方且未逼近、前方实测净空充足、无前方措辞且 risk < 3 时，才允许放行。
    behind_only = (
        (not has_closing_conflict)
        and int(verdict.risk) < 3
        and not mentions_ahead
        and fwd_clear_ok
        and (
            (("behind" in combined_text) and (not valid_tracks or all_tracks_strictly_behind))
            or all_tracks_strictly_behind
        )
    )
    if behind_only:
        mentions_dynamic_agent = False

    if not is_hold:
        if (
            int(verdict.risk) >= 3
            or has_closing_conflict
            or has_forward_stationary_track
            or has_any_nearby_track
            or mentions_dynamic_agent
        ):
            return verdict, "passthrough"
        rewritten_cont = FastSelectorVerdict(
            playbook_id="CONT",
            risk=0,
            target_id=verdict.target_id,
            reason_code=f"keep_goto:{verdict.reason_code}"[:64],
            action_epoch=verdict.action_epoch,
            state_epoch=verdict.state_epoch,
            frame_seq=verdict.frame_seq,
            capture_time_s=verdict.capture_time_s,
            latency_ms=verdict.latency_ms,
            escalate=False,
            pace=verdict.pace,
            direction_act="CONT",
            signal="NONE",
            signal_note="",
        )
        return rewritten_cont, "suppressed_false_static_hold"

    if has_closing_conflict:
        return verdict, "closing_conflict_hold"

    fwd_info = action_feasibility.get("FWD") if isinstance(action_feasibility, Mapping) else None
    fwd_free = (
        isinstance(fwd_info, Mapping)
        and str(fwd_info.get("status", "")) == "observed_free"
        and _is_finite_num(fwd_info.get("safe_step_m"))
        and float(fwd_info["safe_step_m"]) >= 0.65
    )
    if fwd_free and not has_forward_stationary_track:
        rewritten_cont = FastSelectorVerdict(
            playbook_id="CONT",
            risk=0,
            target_id=verdict.target_id,
            reason_code=f"keep_goto:{verdict.reason_code}"[:64],
            action_epoch=verdict.action_epoch,
            state_epoch=verdict.state_epoch,
            frame_seq=verdict.frame_seq,
            capture_time_s=verdict.capture_time_s,
            latency_ms=verdict.latency_ms,
            escalate=False,
            pace=verdict.pace,
            direction_act="CONT",
            signal="NONE",
            signal_note="",
        )
        return rewritten_cont, "suppressed_false_static_hold"

    # 前方受静止目标或低净空阻挡时，优先选择可通行的斜前/侧向绕行短跳
    prefer_right = has_forward_stationary_track and (
        sum(fwd_stationary_bearings) / len(fwd_stationary_bearings) >= 0.0
    )
    ordered_dirs = (
        ("DIAG_RIGHT", "RIGHT", "DIAG_LEFT", "LEFT")
        if prefer_right
        else _LATERAL_BYPASS_ORDER
    )
    viable: list[tuple[str, float]] = []
    for d in ordered_dirs:
        entry = action_feasibility.get(d) if isinstance(action_feasibility, Mapping) else None
        if not isinstance(entry, Mapping):
            continue
        if str(entry.get("status", "")) != "observed_free":
            continue
        raw_step = entry.get("safe_step_m")
        if _is_finite_num(raw_step) and float(raw_step) >= 0.50:
            viable.append((d, float(raw_step)))
    if viable:
        diag_viable = [(d, s) for d, s in viable if d.startswith("DIAG_") and s >= 0.75]
        pool = diag_viable if diag_viable else viable
        # 若前方确有静止阻挡且避让侧可行（safe_step_m >= 0.75），优先遵循避让侧，避免 5cm 栅格偏移把狗引向行人同侧。
        pref_dir = ordered_dirs[0]
        if has_forward_stationary_track:
            pref_hit = next(((d, s) for d, s in pool if d == pref_dir and s >= 0.75), None)
            if pref_hit is not None:
                best_dir = pref_hit[0]
            else:
                pref_rank = {d: idx for idx, d in enumerate(ordered_dirs)}
                best_dir, _best_step = max(pool, key=lambda item: (round(item[1], 2), -pref_rank.get(item[0], 99)))
        else:
            pref_rank = {d: idx for idx, d in enumerate(ordered_dirs)}
            best_dir, _best_step = max(pool, key=lambda item: (round(item[1], 2), -pref_rank.get(item[0], 99)))
        pb_id = "YIELD_LEFT" if "LEFT" in best_dir else "YIELD_RIGHT"
        rewritten_bypass = FastSelectorVerdict(
            playbook_id=pb_id,
            risk=max(2, verdict.risk),
            target_id=verdict.target_id,
            reason_code=f"bypass_stationary:{verdict.reason_code}"[:64],
            action_epoch=verdict.action_epoch,
            state_epoch=verdict.state_epoch,
            frame_seq=verdict.frame_seq,
            capture_time_s=verdict.capture_time_s,
            latency_ms=verdict.latency_ms,
            escalate=False,
            pace="cautious",
            direction_act=best_dir,
            signal="NONE",
            signal_note="",
        )
        return rewritten_bypass, "stationary_lateral_bypass"

    return verdict, "stationary_boxed_in_hold"


def should_handoff_preempt_to_s2(
    *,
    verdict: FastSelectorVerdict | None,
    preempt_res: Mapping[str, Any],
    urgent_s1_wakeup: bool,
    urgent_backend_wakeup: bool,
    resume_count: int,
    max_resumes: int,
    consecutive_boxed_holds: int,
    consecutive_stalled_preempts: int = 0,
) -> tuple[bool, str]:
    """判定 S1 避让/短跳后是否需要结束当前子目标并移交 S2，否则留在内环续走原 `goto`。"""
    if preempt_res.get("unconfirmed_motion_risk") is True:
        return True, "unconfirmed_motion_risk"
    if urgent_backend_wakeup:
        return True, "urgent_backend_wakeup"
    if urgent_s1_wakeup:
        return True, "urgent_s1_wakeup"
    if should_trigger_urgent_s1_wakeup(verdict):
        return True, f"s1_signal:{verdict.signal}"  # type: ignore[union-attr]
    pb_id = str(preempt_res.get("playbook_id") or "")
    pb = DEFAULT_TACTICAL_PLAYBOOKS.get(pb_id)
    if pb is not None and pb.wakes_slow_brain:
        return True, "playbook_wakes_slow_brain"
    if int(consecutive_boxed_holds) >= 2:
        return True, "stationary_boxed_in_escalate"
    if int(consecutive_stalled_preempts) >= 2:
        return True, "s1_short_hop_stalled_escalate"
    if int(resume_count) >= int(max_resumes):
        return True, "subgoal_preempt_budget_exhausted"
    return False, "resume_goto_in_s1_loop"


def _nearest_track_summary(
    dynamic_tracks_body: Sequence[Mapping[str, Any]],
) -> tuple[str | None, float | None, float | None, bool]:
    """提取距离最近的动态目标 `(track_id, dist_m, bearing_deg, closing)`。"""
    best_dist = float("inf")
    best: tuple[str | None, float | None, float | None, bool] = (None, None, None, False)
    for tr in dynamic_tracks_body:
        if not isinstance(tr, Mapping):
            continue
        dist_m = float(tr["dist_m"]) if _is_finite_num(tr.get("dist_m")) else float("inf")
        if dist_m < best_dist:
            best_dist = dist_m
            tid_raw = tr.get("track_id")
            tid = str(tid_raw).strip() if tid_raw else None
            bear = round(float(tr["bearing_deg"]), 1) if _is_finite_num(tr.get("bearing_deg")) else None
            best = (tid, (round(dist_m, 2) if math.isfinite(dist_m) else None), bear, bool(tr.get("closing")))
    return best


class S1SubgoalKeyframeBuffer:
    """在单次 S2 子目标期间按动作/信号变化与空间基线采样最多 4 帧沿途关键帧及第一人称简述。"""

    def __init__(
        self,
        frames_dir: str | Path,
        *,
        max_keyframes: int = 4,
        baseline_dist_m: float = 3.2,
        baseline_yaw_deg: float = 60.0,
        maneuver_dedup_s: float = 4.0,
        maneuver_dedup_m: float = 1.2,
        max_episode_digests: int = 48,
    ) -> None:
        self.frames_dir = Path(frames_dir)
        self.max_keyframes = max(1, int(max_keyframes))
        self.baseline_dist_m = max(0.5, float(baseline_dist_m))
        self.baseline_yaw_rad = math.radians(max(10.0, float(baseline_yaw_deg)))
        self.maneuver_dedup_s = max(0.5, float(maneuver_dedup_s))
        self.maneuver_dedup_m = max(0.2, float(maneuver_dedup_m))
        self.max_episode_digests = max(8, int(max_episode_digests))

        self._step_index = 0
        self._sample_seq = 0
        self._last_sample_xyz: list[float] | None = None
        self._last_sample_yaw: float | None = None
        self._last_maneuver_key: tuple[str, str] | None = None
        self._last_maneuver_sim_s: float = -1e9
        self._last_maneuver_xyz: list[float] | None = None
        self._items: list[dict[str, Any]] = []
        self._episode_digests: list[dict[str, Any]] = []

    def reset(
        self,
        *,
        step_index: int,
        start_xyz: Sequence[float] | None = None,
        start_yaw_rad: float | None = None,
        start_sim_s: float = 0.0,
    ) -> None:
        """切换至新 S2 子目标时重置采样游标与空间基线起点。"""
        del start_sim_s
        self._step_index = int(step_index)
        self._sample_seq = 0
        self._last_sample_xyz = [float(v) for v in start_xyz[:3]] if _is_valid_xyz3(start_xyz) else None
        self._last_sample_yaw = float(start_yaw_rad) if _is_finite_num(start_yaw_rad) else None
        self._last_maneuver_key = None
        self._last_maneuver_sim_s = -1e9
        self._last_maneuver_xyz = None
        self._items = []

    def maybe_sample(
        self,
        *,
        rgb_path: str | Path | None,
        verdict: FastSelectorVerdict | None,
        robot_xyz: Sequence[float],
        yaw_rad: float,
        sim_time_s: float,
        dynamic_tracks_body: Sequence[Mapping[str, Any]] = (),
        event_xyz: Sequence[float] | None = None,
    ) -> dict[str, Any] | None:
        """按非 `CONT`/信号变化首帧（去重）或 `3.2m/60°` 基线采样并持久化 `384×216` JPEG。"""
        if rgb_path is None or not _is_valid_xyz3(robot_xyz):
            return None
        src = Path(rgb_path)
        if not src.is_file():
            return None

        act = (
            str(verdict.direction_act or verdict.playbook_id or "CONT").upper()
            if verdict is not None
            else "CONT"
        )
        pace = str(verdict.pace if verdict is not None else "normal")
        signal = str(verdict.signal if verdict is not None else "NONE").upper()
        reason_code = str(verdict.reason_code if verdict is not None else "")
        signal_note = str(verdict.signal_note if verdict is not None else "")
        sim_s = float(sim_time_s) if _is_finite_num(sim_time_s) else 0.0
        cur_xyz = [float(v) for v in robot_xyz[:3]]
        cur_yaw = float(yaw_rad) if _is_finite_num(yaw_rad) else 0.0

        is_event_trigger = (act not in ("CONT", "FWD", "NOOP")) or (signal != "NONE")
        triggered = False
        trigger_kind = "baseline"

        if is_event_trigger:
            m_key = (act, signal)
            same_key = m_key == self._last_maneuver_key
            dt = abs(sim_s - self._last_maneuver_sim_s)
            moved = (
                math.dist(cur_xyz, self._last_maneuver_xyz)
                if self._last_maneuver_xyz is not None
                else float("inf")
            )
            if (not same_key) or dt >= self.maneuver_dedup_s or moved >= self.maneuver_dedup_m:
                triggered = True
                trigger_kind = "signal" if signal != "NONE" else "action"
                self._last_maneuver_key = m_key
                self._last_maneuver_sim_s = sim_s
                self._last_maneuver_xyz = list(cur_xyz)
        else:
            dist_moved = (
                math.dist(cur_xyz, self._last_sample_xyz)
                if self._last_sample_xyz is not None
                else 0.0
            )
            yaw_moved = (
                abs(_wrap_angle_rad(cur_yaw - self._last_sample_yaw))
                if self._last_sample_yaw is not None
                else 0.0
            )
            if dist_moved >= self.baseline_dist_m or yaw_moved >= self.baseline_yaw_rad:
                triggered = True
                trigger_kind = "baseline"

        if not triggered:
            return None

        # 容量已满时仅允许高优先级事件替换最早的纯 baseline 帧
        replace_idx: int | None = None
        if len(self._items) >= self.max_keyframes:
            if is_event_trigger:
                for idx, existing in enumerate(self._items):
                    if existing.get("trigger_kind") == "baseline":
                        replace_idx = idx
                        break
            if replace_idx is None:
                return None

        self._sample_seq += 1
        dst = self.frames_dir / f"s1_enroute_s{self._step_index:03d}_k{self._sample_seq:02d}.jpg"
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as img:
                img.convert("RGB").resize((384, 216), Image.BILINEAR).save(dst, format="JPEG", quality=80)
        except OSError:
            return None

        _tid, dist_m, bearing_deg, _closing = _nearest_track_summary(dynamic_tracks_body)
        ev_xyz_clean = [round(float(v), 3) for v in event_xyz[:3]] if _is_valid_xyz3(event_xyz) else None
        item: dict[str, Any] = {
            "kf_tag": f"S1_KF{self._sample_seq}",
            "trigger_kind": trigger_kind,
            "sim_time_s": round(sim_s, 2),
            "robot_xyz": [round(v, 2) for v in cur_xyz],
            "yaw_deg": round(math.degrees(cur_yaw), 1),
            "act": act,
            "pace": pace,
            "signal": signal,
            "reason_code": reason_code[:64],
            "signal_note": signal_note[:48],
            "dist_m": dist_m,
            "bearing_deg": bearing_deg,
            "event_xyz": ev_xyz_clean,
            "image_path": str(dst),
        }
        if replace_idx is not None:
            self._items.pop(replace_idx)
        self._items.append(item)
        self._last_sample_xyz = list(cur_xyz)
        self._last_sample_yaw = cur_yaw
        return dict(item)

    def drain_handoff(self) -> tuple[list[dict[str, Any]], list[Path]]:
        """取出当前子目标期间采样的关键帧简述与图片路径，同时沉淀至全局摘要列表。"""
        items = list(self._items)
        self._items = []
        captions: list[dict[str, Any]] = []
        paths: list[Path] = []
        for idx, item in enumerate(items, start=1):
            p = Path(str(item.get("image_path") or ""))
            caption = {
                "kf_tag": f"S1_KF{idx}",
                "sim_time_s": item.get("sim_time_s"),
                "robot_xyz": item.get("robot_xyz"),
                "yaw_deg": item.get("yaw_deg"),
                "act": item.get("act"),
                "pace": item.get("pace"),
                "signal": item.get("signal"),
                "reason_code": item.get("reason_code"),
                "signal_note": item.get("signal_note"),
                "dist_m": item.get("dist_m"),
                "bearing_deg": item.get("bearing_deg"),
                "event_xyz": item.get("event_xyz"),
            }
            captions.append(caption)
            if p.is_file():
                paths.append(p)
            self._episode_digests.append({**caption, "step": self._step_index})
        if len(self._episode_digests) > self.max_episode_digests:
            del self._episode_digests[: -self.max_episode_digests]
        return captions, paths

    def export_episode_digests(self) -> list[dict[str, Any]]:
        """导出全集累计的 S1 沿途关键帧简述，供运行报告与终局问答使用。"""
        return list(self._episode_digests)


def record_s1_event_to_ledger_and_curator(
    *,
    ledger: Any,
    curation_lock: Any,
    curator: Any,
    verdict: FastSelectorVerdict,
    sim_time_s: float,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    floor_id: str,
    dynamic_tracks_body: Sequence[Mapping[str, Any]] = (),
    measured_points_xyz: np.ndarray | None = None,
    static_grid: StaticFloorGrid | None = None,
    evidence_ref: str | None = None,
    dedup_window_s: float = 8.0,
) -> dict[str, Any] | None:
    """将非 `CONT` S1 避让/绕行/状态信号去重折叠写入 `FourDCurationLedger` 并提示后台策展器。"""
    if ledger is None:
        return None
    act = str(verdict.direction_act or verdict.playbook_id or "CONT").upper()
    signal = str(verdict.signal or "NONE").upper()
    is_non_cont = act not in ("CONT", "FWD", "NOOP") or verdict.playbook_id in (
        "HOLD_WAIT",
        "YIELD_LEFT",
        "YIELD_RIGHT",
        "STEP_BACK",
    )
    if not is_non_cont and signal == "NONE":
        return None
    if is_navigation_chatter_anomaly(verdict) and not dynamic_tracks_body:
        return None

    track_id, dist_m, bearing_deg, _closing = _nearest_track_summary(dynamic_tracks_body)
    event_xyz = estimate_target_event_xyz(
        robot_xyz,
        yaw_rad,
        bearing_deg=bearing_deg,
        dynamic_tracks_body=dynamic_tracks_body,
        measured_points_xyz=measured_points_xyz,
        static_grid=static_grid,
    )
    # 全部落入 s1_* 命名空间，避免未经后端四帧研判的快选瞬态误触官方三类报警
    if signal == "ANOMALY":
        event_type = "s1_anomaly"
        severity = "warning"
    elif signal == "NEED_INSPECT":
        event_type = "s1_inspect"
        severity = "info"
    elif signal == "SUBGOAL_DONE":
        event_type = "s1_subgoal_done"
        severity = "info"
    elif act in ("DIAG_LEFT", "DIAG_RIGHT", "LEFT", "RIGHT", "YIELD_LEFT", "YIELD_RIGHT"):
        event_type = "s1_bypass"
        severity = "info"
    else:
        event_type = "s1_avoidance"
        severity = "info"

    detail_parts = [f"act={act}", f"pace={verdict.pace}"]
    if signal != "NONE":
        detail_parts.append(f"signal={signal}")
    if verdict.signal_note:
        detail_parts.append(f"note={verdict.signal_note}")
    if verdict.reason_code:
        detail_parts.append(f"reason={verdict.reason_code}")
    if dist_m is not None:
        detail_parts.append(f"dist={dist_m:.2f}m")
    if bearing_deg is not None:
        detail_parts.append(f"bearing={bearing_deg:.1f}deg")
    summary = " ".join(detail_parts)[:240]

    sim_s = float(sim_time_s) if _is_finite_num(sim_time_s) else 0.0
    xyz_arg = tuple(event_xyz) if event_xyz is not None else None
    if curation_lock is not None:
        with curation_lock:
            receipt = ledger.record_event(
                event_type=event_type,
                summary=summary,
                xyz_m=xyz_arg,
                floor_id=floor_id,
                room_id=floor_id,
                track_id=track_id,
                evidence_ref=evidence_ref,
                severity=severity,
                sim_time_s=sim_s,
                dedup_window_s=dedup_window_s,
            )
    else:
        receipt = ledger.record_event(
            event_type=event_type,
            summary=summary,
            xyz_m=xyz_arg,
            floor_id=floor_id,
            room_id=floor_id,
            track_id=track_id,
            evidence_ref=evidence_ref,
            severity=severity,
            sim_time_s=sim_s,
            dedup_window_s=dedup_window_s,
        )

    # 将高相关线索（显式信号或近距关键词命中且非重复）转发给后台变化策展器
    text_blob = f"{verdict.reason_code} {verdict.signal_note}".lower()
    keyword_hit = (
        not receipt.get("deduplicated")
        and dist_m is not None
        and dist_m <= 4.5
        and bearing_deg is not None
        and abs(bearing_deg) <= 55.0
        and any(kw in text_blob for kw in _HINT_KEYWORDS)
    )
    if curator is not None and (signal in ("ANOMALY", "NEED_INSPECT") or keyword_hit):
        hint_fn = getattr(curator, "notify_external_hint", None)
        if callable(hint_fn):
            tag = signal if signal != "NONE" else act
            d_txt = f"{dist_m:.1f}m" if dist_m is not None else "n/a"
            b_txt = f"{bearing_deg:.0f}deg" if bearing_deg is not None else "n/a"
            hint_fn(
                f"{tag}:{verdict.reason_code or verdict.signal_note or 's1_hint'}@{d_txt}/{b_txt}"[:64],
                sim_s,
            )
    return receipt


def _collect_floor_pins(
    *,
    ledger: Any,
    anchor_index: Any,
    floor_id: str,
    max_event_pins: int = 12,
    max_anchor_pins: int = 10,
) -> list[dict[str, Any]]:
    """从 4D 台账与静态锚点索引收集当前楼层的历史 pin（`E#`/`A#`）。"""
    pins: list[dict[str, Any]] = []
    if ledger is not None and hasattr(ledger, "events"):
        raw_events = list(getattr(ledger, "events", ()))
        # 优先保留可行动/显著异常事件，其次保留多次折叠的 S1 绕行/避让点
        ordered = sorted(
            raw_events,
            key=lambda e: (
                0 if str(e.get("event_type", "")).lower() in _ACTIONABLE_PIN_TYPES else 1,
                -int(e.get("repeat_count", 1) or 1),
                -float(e.get("last_seen_s", e.get("stamp_s", 0.0)) or 0.0),
            ),
        )
        kept_ev: list[dict[str, Any]] = []
        for ev in ordered:
            if not isinstance(ev, Mapping):
                continue
            ev_floor = str(ev.get("floor_id") or floor_id)
            if ev_floor != floor_id:
                continue
            xyz = ev.get("xyz_m")
            if not _is_valid_xyz3(xyz):
                continue
            ev_type = str(ev.get("event_type") or "").strip().lower()
            rep = int(ev.get("repeat_count", 1) or 1)
            if ev_type not in _ACTIONABLE_PIN_TYPES and not (ev_type in ("s1_bypass", "s1_avoidance") and rep >= 2):
                continue
            px, py, pz = float(xyz[0]), float(xyz[1]), float(xyz[2])
            if any(
                prev["event_type"] == ev_type and math.hypot(px - prev["xyz"][0], py - prev["xyz"][1]) < 1.5
                for prev in kept_ev
            ):
                continue
            ev_sim = (
                float(ev["sim_time_s"])
                if _is_finite_num(ev.get("sim_time_s"))
                else (float(ev["stamp_s"]) if _is_finite_num(ev.get("stamp_s")) else 0.0)
            )
            kept_ev.append(
                {
                    "id": f"E{len(kept_ev) + 1}",
                    "pin_kind": "event",
                    "event_type": ev_type,
                    "label": ev_type,
                    "severity": str(ev.get("severity") or "info").lower(),
                    "summary": str(ev.get("summary") or ev_type)[:160],
                    "xyz": [round(px, 3), round(py, 3), round(pz, 3)],
                    "sim_time_s": round(ev_sim, 2),
                    "repeat_count": rep,
                    "evidence_ref": ev.get("evidence_ref"),
                }
            )
            if len(kept_ev) >= max_event_pins:
                break
        pins.extend(kept_ev)

    if anchor_index is not None and hasattr(anchor_index, "query_anchors"):
        hits = anchor_index.query_anchors(floor_id=floor_id, top_k=max_anchor_pins)
        a_idx = 0
        for h in hits:
            anc = getattr(h, "anchor", None)
            if anc is None:
                continue
            xyz = getattr(anc, "world_center_xyz", None)
            if not _is_valid_xyz3(xyz):
                continue
            a_idx += 1
            label_txt = str(getattr(anc, "ocr_text", None) or getattr(anc, "label", "") or "anchor")[:48]
            pins.append(
                {
                    "id": f"A{a_idx}",
                    "pin_kind": "anchor",
                    "event_type": str(getattr(anc, "anchor_kind", "signage")),
                    "label": label_txt,
                    "severity": "info",
                    "summary": label_txt,
                    "xyz": [round(float(v), 3) for v in xyz[:3]],
                    "sim_time_s": 0.0,
                    "repeat_count": 1,
                    "evidence_ref": None,
                }
            )
    return pins


def build_sandtable_and_revisit_cards(
    *,
    run_dir: str | Path,
    frames_dir: str | Path,
    step: int,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    sim_time_s: float,
    floor_id: str,
    visited_xyz: Sequence[tuple[float, float, float]],
    ledger: Any,
    anchor_index: Any,
    active_chart_npz: str | Path | None = None,
    fallback_local_map_path: str | None = None,
    static_grid: StaticFloorGrid | None = None,
    revisit_radius_m: float = 8.0,
    min_revisit_dt_s: float = 12.0,
) -> tuple[str | None, list[dict[str, Any]], list[str]]:
    """生成带蓝色轨迹、高度带与 `E#/A#` pin 的 4D 沙盘图，并在重访 `<8m` 时浮现 `Before -> After` 卡。"""
    pins = _collect_floor_pins(ledger=ledger, anchor_index=anchor_index, floor_id=floor_id)
    cur_sim = float(sim_time_s) if _is_finite_num(sim_time_s) else 0.0

    # 检索 < 8m 的历史 pin 并生成 Before -> After 状态核验卡片
    revisit_cards: list[dict[str, Any]] = []
    if _is_valid_xyz3(robot_xyz):
        rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
        for pin in pins:
            pin_sim = float(pin.get("sim_time_s") or 0.0)
            if pin["pin_kind"] == "event" and cur_sim > 0.0 and pin_sim > 0.0:
                if (cur_sim - pin_sim) < min_revisit_dt_s:
                    continue
            elif pin["pin_kind"] == "anchor" and step < 3:
                continue
            px, py, pz = pin["xyz"]
            dist_xy = math.hypot(px - rx, py - ry)
            if dist_xy >= revisit_radius_m:
                continue
            bearing_now = _extract_yaw_bearing_deg(robot_xyz, yaw_rad, pin["xyz"])
            revisit_cards.append(
                {
                    "pin_id": pin["id"],
                    "kind": pin["event_type"],
                    "label": pin["label"],
                    "event_xyz": [px, py, pz],
                    "dist_now_m": round(dist_xy, 2),
                    "bearing_now_deg": bearing_now,
                    "before_sim_s": round(pin_sim, 1),
                    "before_state": pin["summary"],
                    "evidence_ref": pin.get("evidence_ref"),
                    "check_hint": (
                        "Compare current front view/LiDAR at this bearing with BEFORE state "
                        "for 4D changes (recovered/left/removed/cleared)."
                    ),
                }
            )
    revisit_cards.sort(key=lambda c: float(c["dist_now_m"]))
    revisit_cards = revisit_cards[:4]

    revisit_imgs: list[str] = []
    for card in revisit_cards:
        if card["pin_id"].startswith("E") and float(card["dist_now_m"]) < 6.5 and abs(float(card["bearing_now_deg"])) <= 80.0:
            ev_ref = card.get("evidence_ref")
            if isinstance(ev_ref, str) and ev_ref and Path(ev_ref).is_file():
                revisit_imgs.append(ev_ref)
                break

    # 渲染 4D 沙盘图（蓝色已走轨迹 + 高度带 + E#/A# pin）
    eff_grid = static_grid
    if eff_grid is None and _is_valid_xyz3(robot_xyz):
        eff_grid = load_static_grid_for_floor(
            run_dir,
            float(robot_xyz[2]),
            active_chart_npz=active_chart_npz,
        )
    if eff_grid is None or eff_grid.ix.size == 0 or not _is_valid_xyz3(robot_xyz):
        return fallback_local_map_path, revisit_cards, revisit_imgs

    measured_pts, _stamp_ns = load_recent_measured_points(run_dir, window_s=8.0)
    trace_arr = (
        np.asarray(visited_xyz, dtype=np.float64)
        if visited_xyz
        else np.asarray([list(robot_xyz[:3])], dtype=np.float64)
    )
    out_dir = Path(frames_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    global_path = out_dir / f"sandtable_step_{int(step):03d}_global.png"
    local_path = out_dir / f"sandtable_step_{int(step):03d}_local.png"
    try:
        rendered = render_annotated_2d_maps(
            eff_grid.ix,
            eff_grid.iy,
            eff_grid.code,
            float(eff_grid.resolution_m),
            robot_xyz=list(robot_xyz[:3]),
            yaw=float(yaw_rad),
            level_z_m=float(eff_grid.level_z_m),
            global_path=global_path,
            local_path=local_path,
            title=f"4D Sandtable {floor_id} step={int(step)}",
            trace_xyz=trace_arr,
            event_pins=pins,
            obstacle_points_xyz=(measured_pts if measured_pts.shape[0] > 0 else None),
        )
    except Exception:
        return fallback_local_map_path, revisit_cards, revisit_imgs

    sandtable_local = rendered.get("local_image") or rendered.get("image")
    if isinstance(sandtable_local, str) and Path(sandtable_local).is_file():
        return sandtable_local, revisit_cards, revisit_imgs
    return fallback_local_map_path, revisit_cards, revisit_imgs


def ingest_s2_signage_observations(
    runner: Any,
    decision: Any,
    *,
    step: int,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    rgb_path: str | Path | None,
    floor_id: str,
    ocr_events: list[dict[str, Any]],
) -> int:
    """将慢脑识别的招牌/指示牌文字去重写入 `AnchorIndex` 与 OCR 笔记列表。"""
    raw_texts: list[str] = []
    for txt in getattr(decision, "signage_texts", ()) or ():
        if isinstance(txt, str) and txt.strip():
            raw_texts.append(txt.strip()[:80])
    for ev in getattr(decision, "events_to_log", ()) or ():
        if isinstance(ev, Mapping) and str(ev.get("event_type") or "").strip().lower() == "signage":
            ev_sum = str(ev.get("summary") or "").strip()[:80]
            if ev_sum:
                raw_texts.append(ev_sum)
    if not raw_texts:
        return 0

    obs_objs = list(getattr(decision, "observed_objects", ()) or ())
    measured_pts, _ = load_recent_measured_points(getattr(runner, "run_dir", "."), window_s=2.0)
    static_grid = getattr(runner, "_latest_static_grid", None)
    existing_anchors = runner.anchor_index.query_anchors(floor_id=floor_id, top_k=50)
    seen_in_floor: list[tuple[str, float, float]] = [
        (
            str(hit.anchor.ocr_text or hit.anchor.label or "").strip().lower(),
            float(hit.anchor.world_center_xyz[0]),
            float(hit.anchor.world_center_xyz[1]),
        )
        for hit in existing_anchors
    ]
    added = 0
    kf_id = f"kf_p5_{int(step)}"

    for idx, text in enumerate(raw_texts, start=1):
        norm = text.lower()
        # 估计标识方位：若同轮 observed_objects 有匹配标签则复用其方位角
        bearing_deg: float | None = 0.0
        for obj in obs_objs:
            if not isinstance(obj, Mapping):
                continue
            lbl = str(obj.get("label") or "").lower()
            desc = str(obj.get("desc") or "").lower()
            if (lbl and (lbl in norm or norm in lbl)) or (desc and norm in desc):
                if _is_finite_num(obj.get("bearing_deg")):
                    bearing_deg = float(obj["bearing_deg"])
                    break
        anc_xyz = estimate_target_event_xyz(
            robot_xyz,
            yaw_rad,
            bearing_deg=bearing_deg,
            measured_points_xyz=measured_pts,
            static_grid=static_grid,
        ) or [float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])]

        # 若同楼层 6.0m 内已有相同归一化文本（含本轮已入库文本）则去重跳过
        if any(
            prev_txt == norm and math.hypot(px - anc_xyz[0], py - anc_xyz[1]) <= 6.0
            for prev_txt, px, py in seen_in_floor
        ):
            continue
        seen_in_floor.append((norm, float(anc_xyz[0]), float(anc_xyz[1])))

        if rgb_path and kf_id not in runner.memory.graph.keyframe_poses:
            runner.memory.graph.add_keyframe(
                kf_id,
                runner._pose_matrix(robot_xyz, yaw_rad),
                rgb_path=str(rgb_path),
            )
        rec = MemoryAnchorRecord(
            anchor_id=f"sign_s2_{int(step)}_{idx}",
            anchor_kind="signage",
            room_id=floor_id,
            floor_id=floor_id,
            label=text[:48],
            world_center_xyz=(float(anc_xyz[0]), float(anc_xyz[1]), float(anc_xyz[2])),
            world_extent_xyz=(0.4, 0.1, 0.3),
            best_keyframe_id=kf_id,
            best_crop_score=0.82,
            ocr_text=text,
        )
        runner.anchor_index.upsert_anchor(rec)
        runner._signage_ocr_notes.append(
            {
                "step": int(step),
                "floor": floor_id,
                "text": text,
                "confidence": 0.82,
                "source": "s2_vision",
                "event_xyz": anc_xyz,
            }
        )
        ocr_events.append(
            {
                "step": int(step),
                "floor": floor_id,
                "latency_ms": 0.0,
                "text": text,
                "confidence": 0.82,
                "source": "s2_vision",
            }
        )
        added += 1
    return added


def _copy_immutable_evidence_frame(
    rgb_path: str | Path | None,
    *,
    keyframe_buf: Any,
    frame_seq: int,
    sim_time_s: float,
) -> str | None:
    """将易被环形缓冲覆写的 `interactive_ring/slot_*.jpg` 原子拷贝至 `phase5_frames/`。"""
    if rgb_path is None:
        return None
    src = Path(rgb_path)
    is_ring_slot = "interactive_ring" in src.parts or (
        src.name.startswith("slot_") and src.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not is_ring_slot:
        return str(rgb_path)
    if not src.is_file():
        return None
    frames_dir = getattr(keyframe_buf, "frames_dir", None)
    if frames_dir is None:
        return str(rgb_path)
    dst_dir = Path(frames_dir)
    dst_name = f"s1_ev_s{int(frame_seq):04d}_{int(round(max(0.0, float(sim_time_s)) * 10.0)):05d}{src.suffix.lower() or '.jpg'}"
    dst = dst_dir / dst_name
    tmp = dst_dir / f".{dst_name}.tmp"
    try:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp)
        tmp.replace(dst)
        return str(dst)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def handle_s1_verdict_side_effects(
    *,
    verdict: FastSelectorVerdict,
    active_goto: bool,
    resume_subgoal_on_preempt: bool,
    pose_now: tuple[list[float], float] | None,
    sim_time_s: float,
    floor_id: str,
    rgb_path: str | Path | None,
    keyframe_buf: S1SubgoalKeyframeBuffer,
    ledger: Any,
    curation_lock: Any,
    curator: Any,
    dynamic_tracks_body: Sequence[Mapping[str, Any]],
    action_feasibility: Mapping[str, Mapping[str, Any]],
    measured_points_xyz: np.ndarray | None,
    static_grid: StaticFloorGrid | None,
    nearby_track_dist_m: float = 2.40,
    nearby_track_max_bearing_deg: float = 100.0,
) -> tuple[FastSelectorVerdict, str]:
    """统一执行 S1 内环仲裁、沿途关键帧采样与 4D 台账折叠/策展器提示。"""
    arb_verdict = verdict
    arb_tag = "passthrough"
    if resume_subgoal_on_preempt and active_goto:
        arb_verdict, arb_tag = arbitrate_s1_verdict_for_inner_loop(
            verdict,
            active_goto=active_goto,
            dynamic_tracks_body=dynamic_tracks_body,
            action_feasibility=action_feasibility,
            nearby_track_dist_m=nearby_track_dist_m,
            nearby_track_max_bearing_deg=nearby_track_max_bearing_deg,
        )
    if pose_now is not None:
        ev_xyz = estimate_target_event_xyz(
            pose_now[0],
            pose_now[1],
            dynamic_tracks_body=dynamic_tracks_body,
            measured_points_xyz=measured_points_xyz,
            static_grid=static_grid,
        )
        keyframe_buf.maybe_sample(
            rgb_path=rgb_path,
            verdict=arb_verdict,
            robot_xyz=pose_now[0],
            yaw_rad=pose_now[1],
            sim_time_s=sim_time_s,
            dynamic_tracks_body=dynamic_tracks_body,
            event_xyz=ev_xyz,
        )
        immutable_evidence_ref = _copy_immutable_evidence_frame(
            rgb_path,
            keyframe_buf=keyframe_buf,
            frame_seq=verdict.frame_seq,
            sim_time_s=sim_time_s,
        )
        record_s1_event_to_ledger_and_curator(
            ledger=ledger,
            curation_lock=curation_lock,
            curator=curator,
            verdict=arb_verdict,
            sim_time_s=sim_time_s,
            robot_xyz=pose_now[0],
            yaw_rad=pose_now[1],
            floor_id=floor_id,
            dynamic_tracks_body=dynamic_tracks_body,
            measured_points_xyz=measured_points_xyz,
            static_grid=static_grid,
            evidence_ref=immutable_evidence_ref,
        )
    return arb_verdict, arb_tag


def record_s1_signal_helper(
    runner: Any,
    verdict: FastSelectorVerdict,
    *,
    extract_pose_fn: Any,
    extract_sim_time_fn: Any,
    mailbox_mod: Any,
) -> bool:
    """记录 S1 非空状态信号；拆分 `SUBGOAL_DONE` 平滑交接与 `ANOMALY` 空间+冷却去重唤醒。"""
    sig = str(getattr(verdict, "signal", "NONE") or "NONE").strip().upper()
    if sig == "NONE":
        return False
    if sig == "ANOMALY" and is_navigation_chatter_anomaly(verdict):
        return False
    note = str(getattr(verdict, "signal_note", "") or "")
    cd_key = (sig, note[:16])
    now = time.monotonic()
    last_ts = runner._last_signal_wake_mono.get(cd_key)
    if last_ts is not None and (now - last_ts) < runner._s1_signal_cooldown_s:
        return False
    runner._last_signal_wake_mono[cd_key] = now
    runner._pending_s1_signals.append(
        {
            "signal": sig,
            "signal_note": note,
            "reason_code": str(verdict.reason_code or ""),
            "frame_seq": int(verdict.frame_seq),
            "capture_time_s": round(float(verdict.capture_time_s), 3),
            "act": verdict.direction_act or verdict.playbook_id,
        }
    )
    if len(runner._pending_s1_signals) > 12:
        del runner._pending_s1_signals[:-12]
    obs = mailbox_mod.read_observation(runner.mailbox)
    if sig in ("ANOMALY", "NEED_INSPECT") and runner.backend_curator is not None:
        hint_fn = getattr(runner.backend_curator, "notify_external_hint", None)
        if callable(hint_fn):
            hint_fn(f"{sig}:{note or verdict.reason_code or 's1_signal'}", extract_sim_time_fn(obs))
    if sig == "SUBGOAL_DONE":
        goal = getattr(runner, "_current_goal_xyz", None)
        has_urgent = bool(getattr(runner, "_urgent_s1_wakeup", False)) or bool(
            getattr(runner, "_urgent_backend_wakeup", False)
        )
        if goal is not None and not has_urgent:
            pose_pair = extract_pose_fn(obs, runner.pose_source)
            near_goal = (
                pose_pair is not None
                and math.hypot(pose_pair[0][0] - float(goal[0]), pose_pair[0][1] - float(goal[1])) <= 0.85
            )
            if near_goal:
                runner._s1_subgoal_done_wakeup = True
        return True
    if sig == "ANOMALY" and should_trigger_urgent_s1_wakeup(verdict):
        cfg = getattr(runner, "patrol_config", None)
        dedup_m = float(cfg.fast_brain.anomaly_wakeup_dedup_m) if cfg is not None else 3.0
        cooldown_s = float(cfg.fast_brain.anomaly_wakeup_cooldown_s) if cfg is not None else 15.0
        last_wake = float(getattr(runner, "_last_s1_wakeup_mono", 0.0) or 0.0)
        elapsed = (now - last_wake) if last_wake > 0.0 else float("inf")
        if elapsed < cooldown_s:
            return True
        pose_pair = extract_pose_fn(obs, runner.pose_source)
        cur_xyz = list(pose_pair[0]) if pose_pair is not None else None
        last_xyz = getattr(runner, "_last_anomaly_wakeup_xyz", None)
        if (
            cur_xyz is not None
            and isinstance(last_xyz, (list, tuple))
            and len(last_xyz) >= 2
            and dedup_m > 0.0
            and math.hypot(cur_xyz[0] - float(last_xyz[0]), cur_xyz[1] - float(last_xyz[1])) <= dedup_m
            and elapsed < max(cooldown_s * 3.0, 45.0)
        ):
            return True
        runner._urgent_s1_wakeup = True
        runner._last_s1_wakeup_mono = now
        if cur_xyz is not None:
            runner._last_anomaly_wakeup_xyz = cur_xyz
    return True


def handle_urgent_wakeup_helper(
    runner: Any,
    run_id: str,
    *,
    mailbox_mod: Any,
    abort_on_deadline: bool = True,
    only_deadline: bool = False,
) -> dict[str, Any] | None:
    """统一处理超时收尾、后端唤醒、险情 `ANOMALY` 抢占及 `SUBGOAL_DONE` 平滑交接。"""
    past_deadline = abort_on_deadline and bool(getattr(runner, "_past_patrol_deadline", lambda: False)())
    urgent_backend = (not only_deadline) and bool(getattr(runner, "_urgent_backend_wakeup", False))
    urgent_s1 = (not only_deadline) and bool(getattr(runner, "_urgent_s1_wakeup", False))
    subgoal_done = (not only_deadline) and bool(getattr(runner, "_s1_subgoal_done_wakeup", False))
    if not (past_deadline or urgent_backend or urgent_s1 or subgoal_done):
        return None
    runner._action_epoch += 1
    cancel_req = mailbox_mod.submit(
        runner.mailbox,
        action="cancel",
        ttl_s=2.0,
        pose_source=runner.pose_source,
        run_id=run_id,
        extra={"action_epoch": runner._action_epoch},
    )
    cancel_res = runner._wait_for_action(
        int(cancel_req["seq"]),
        run_id,
        timeout_s=1.0,
        pump_fast_selector=False,
        allow_preemption=False,
        abort_on_deadline=False,
    )
    cancel_confirmed = (
        isinstance(cancel_res, Mapping)
        and str(cancel_res.get("status")) == "completed"
        and cancel_res.get("success") is True
    )
    if not cancel_confirmed:
        return {
            "status": ("patrol_time_budget" if past_deadline else "cancel_unconfirmed"),
            "success": False,
            "preempted": True,
            "cancel_confirmed": False,
            "unconfirmed_motion_risk": True,
            "reason": ("patrol_deadline_cancel_unconfirmed" if past_deadline else "wakeup_cancel_unconfirmed"),
        }
    if past_deadline:
        return {
            "status": "patrol_time_budget",
            "success": False,
            "preempted": True,
            "reason": "patrol_deadline_reached",
        }
    if urgent_backend and not urgent_s1:
        return {
            "status": "backend_wakeup",
            "success": False,
            "preempted": True,
            "reason": "urgent_backend_wakeup",
        }
    if urgent_s1:
        return {
            "status": "s1_wakeup",
            "success": False,
            "preempted": True,
            "reason": "urgent_s1_wakeup",
        }
    runner._s1_subgoal_done_wakeup = False
    return {
        "status": "subgoal_done",
        "success": True,
        "preempted": False,
        "reason": "s1_subgoal_done",
    }


def maybe_resume_goto_after_preempt(
    *,
    runner: Any,
    preempt_res: Mapping[str, Any],
    seq: int,
    run_id: str,
    deadline: float,
    resume_count: int,
    resume_goal_xyz: Sequence[float],
    extract_pose_fn: Any,
    mailbox_mod: Any,
) -> tuple[bool, int, int, dict[str, Any] | None]:
    """判定抢占避让后是否留在内环续走原 `goto` 目标，返回 `(resumed, new_seq, new_resume_count, terminal_res)`。"""
    arb_tag = str(preempt_res.get("arb_tag") or "")
    runner._consecutive_boxed_holds = (
        runner._consecutive_boxed_holds + 1 if arb_tag == "stationary_boxed_in_hold" else 0
    )
    m_status = str(preempt_res.get("maneuver_status") or "")
    disp_val = preempt_res.get("displacement_m")
    disp_m = (
        float(disp_val)
        if isinstance(disp_val, (int, float)) and not isinstance(disp_val, bool) and math.isfinite(float(disp_val))
        else 0.0
    )
    prev_stalled = int(getattr(runner, "_consecutive_stalled_preempts", 0) or 0)
    if m_status in ("timeout", "failed") and disp_m < 0.08:
        runner._consecutive_stalled_preempts = prev_stalled + 1
    else:
        runner._consecutive_stalled_preempts = 0
    obs_now = mailbox_mod.read_observation(runner.mailbox)
    cur_pose = extract_pose_fn(obs_now, runner.pose_source)
    urgent_s1 = bool(getattr(runner, "_urgent_s1_wakeup", False)) or bool(
        getattr(runner, "_s1_subgoal_done_wakeup", False)
    )
    urgent_backend = bool(getattr(runner, "_urgent_backend_wakeup", False))
    past_deadline = bool(getattr(runner, "_past_patrol_deadline", lambda: False)())
    unconfirmed_risk = bool(preempt_res.get("unconfirmed_motion_risk", False))
    rem_s = deadline - time.monotonic()
    patrol_deadline_sim_s = getattr(runner, "patrol_deadline_sim_s", None)
    if isinstance(patrol_deadline_sim_s, (int, float)) and not isinstance(patrol_deadline_sim_s, bool):
        obs_sim_s = extract_observation_sim_time_s(obs_now)
        rem_sim_s = float(patrol_deadline_sim_s) - float(obs_sim_s) if obs_sim_s > 0.0 else rem_s
    else:
        rem_sim_s = rem_s
    # 截止时间、紧急唤醒或取消未确认必须先于任何近距离到达捷径判定。
    if past_deadline or urgent_s1 or urgent_backend or unconfirmed_risk:
        return False, seq, resume_count, None
    if cur_pose is not None and math.hypot(
        cur_pose[0][0] - float(resume_goal_xyz[0]),
        cur_pose[0][1] - float(resume_goal_xyz[1]),
    ) <= 0.48:
        return False, seq, resume_count, {
            "status": "completed",
            "success": True,
            "event": "waypoint_reached",
            "seq": seq,
        }
    handoff, _reason = should_handoff_preempt_to_s2(
        verdict=preempt_res.get("verdict"),
        preempt_res=preempt_res,
        urgent_s1_wakeup=urgent_s1,
        urgent_backend_wakeup=urgent_backend,
        resume_count=resume_count,
        max_resumes=runner.max_subgoal_preempt_resumes,
        consecutive_boxed_holds=runner._consecutive_boxed_holds,
        consecutive_stalled_preempts=int(getattr(runner, "_consecutive_stalled_preempts", 0) or 0),
    )
    eff_ttl = min(120.0, rem_s, rem_sim_s)
    if not handoff and rem_s >= 2.5 and rem_sim_s >= 4.0:
        next_resumes = resume_count + 1
        runner._inner_loop_resumes += 1
        runner._action_epoch += 1
        fp = runner.bridge.fast_probe
        if fp is not None:
            fp.reset_stuck_timer(time.monotonic_ns(), cur_pose[0] if cur_pose else None, cur_pose[1] if cur_pose else None)
        new_req = mailbox_mod.submit(
            runner.mailbox,
            action="goto",
            goal=[float(v) for v in resume_goal_xyz[:3]],
            ttl_s=max(3.0, eff_ttl),
            pose_source=runner.pose_source,
            run_id=run_id,
            extra={"action_epoch": runner._action_epoch},
        )
        return True, int(new_req["seq"]), next_resumes, None
    return False, seq, resume_count, None


def extract_sanitized_step_candidates_helper(
    runner: Any,
    active_chart_npz: str | Path | None,
    *,
    robot_xyz: Sequence[float],
    raw_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """当原生候选为空时，用近期实测 LiDAR 点清洗静态高度层中的行人残影后再重提候选。"""
    if len(raw_candidates) > 0:
        return raw_candidates
    if not active_chart_npz:
        return raw_candidates
    npz_path = Path(active_chart_npz)
    if not npz_path.is_file():
        return raw_candidates
    try:
        all_pts, all_stamps = load_measured_map_points_and_stamps(runner.run_dir)
        if all_pts.shape[0] <= 0:
            return raw_candidates
        with np.load(npz_path) as data:
            if not all(k in data.files for k in ("ix", "iy", "code")):
                return raw_candidates
            ix = np.asarray(data["ix"], dtype=np.int32)
            iy = np.asarray(data["iy"], dtype=np.int32)
            code = np.asarray(data["code"], dtype=np.int8)
        cfg = getattr(runner, "patrol_config", None)
        res = (
            float(cfg.simulation.operator_resolution_m)
            if cfg is not None and cfg.simulation.operator_resolution_m is not None
            else 0.12
        )
        pc = cfg.perception_and_curator if cfg is not None else None
        grid = StaticFloorGrid(ix=ix, iy=iy, code=code, resolution_m=res, level_z_m=float(robot_xyz[2]))
        clean = sanitize_static_grid_with_live_points(
            grid,
            all_pts,
            all_stamps,
            robot_xyz=robot_xyz,
            recent_window_s=(pc.scrub_recent_window_s if pc is not None else 1.8),
            max_scrub_radius_m=(pc.scrub_max_radius_m if pc is not None else 6.0),
            near_blind_radius_m=(pc.near_blind_radius_m if pc is not None else 1.65),
        )
        visited = getattr(runner, "_visited_xyz", None) or []
        trace_xy = (
            np.asarray([[float(p[0]), float(p[1])] for p in visited[-120:] if len(p) >= 2], dtype=np.float64)
            if visited
            else None
        )
        sanitized = extract_visual_candidates(
            clean.ix,
            clean.iy,
            clean.code,
            clean.resolution_m,
            robot_xyz=robot_xyz,
            level_z_m=clean.level_z_m,
            trace_xy=trace_xy if (trace_xy is not None and trace_xy.shape[0] > 0) else None,
        )
        return sanitized if sanitized else raw_candidates
    except (OSError, ValueError, KeyError):
        return raw_candidates


def record_step_log_entry(
    step_logs: list[dict[str, Any]],
    *,
    step: int,
    reached_floor2: bool,
    robot_xyz: Sequence[float],
    yaw_rad: float,
    travel_m: float,
    decision: Any,
    exec_info: Mapping[str, Any],
) -> None:
    """统一追加结构化慢脑步骤日志，保持主运行器文件精简。"""
    step_logs.append(
        {
            "step": step,
            "floor": "F2" if reached_floor2 else "F1",
            "robot_xyz": [round(float(v), 3) for v in robot_xyz],
            "yaw_deg": round(math.degrees(float(yaw_rad)), 1),
            "travel_m": round(float(travel_m), 2),
            "action": decision.action,
            "target_id": decision.target_id,
            "reason": decision.reason,
            "planner_latency_ms": round(float(decision.latency_ms), 1),
            "exec": dict(exec_info),
        }
    )


def append_s1_event_jsonl(run_dir: Path, payload: Mapping[str, Any]) -> None:
    """可选将重要 S1 折叠记录安全追加至 `run_dir/s1_folded_events.jsonl`。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "s1_folded_events.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")) + "\n")


__all__ = [
    "S1SubgoalKeyframeBuffer",
    "append_s1_event_jsonl",
    "arbitrate_s1_verdict_for_inner_loop",
    "build_sandtable_and_revisit_cards",
    "estimate_target_event_xyz",
    "extract_sanitized_step_candidates_helper",
    "handle_s1_verdict_side_effects",
    "handle_urgent_wakeup_helper",
    "has_emergency_hazard_keyword",
    "ingest_s2_signage_observations",
    "is_navigation_chatter_anomaly",
    "maybe_resume_goto_after_preempt",
    "record_s1_event_to_ledger_and_curator",
    "record_s1_signal_helper",
    "record_step_log_entry",
    "should_handoff_preempt_to_s2",
    "should_trigger_urgent_s1_wakeup",
]
