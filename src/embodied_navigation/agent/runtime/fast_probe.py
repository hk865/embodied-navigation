"""Layer 0 零训练 10–30 Hz 本地快速物理与视觉突变探针。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from embodied_navigation.agent.contracts.fast_harness import (
    DIRECTION_ANGLES_DEG,
    DynamicTrackTagRecord,
    FastProbeSignal,
)


def _finite_opt(value: Any) -> float | None:
    """将输入值安全转换为有限浮点数，非法或非有限值返回 ``None``。"""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _to_vec3(values: Sequence[Any] | None) -> tuple[float, float, float] | None:
    """将至少包含两维或三维的数值序列归一化为三维浮点元组。"""
    if values is None or len(values) < 2:
        return None
    x = _finite_opt(values[0])
    y = _finite_opt(values[1])
    z = _finite_opt(values[2]) if len(values) >= 3 else 0.0
    if x is None or y is None or z is None:
        return None
    return (x, y, z)


def _extract_track_fields(
    track: DynamicTrackTagRecord | Mapping[str, Any],
) -> tuple[int | None, tuple[float, float, float] | None, tuple[float, float, float], tuple[float, float, float], float | None, bool]:
    """统一解析 2A `DynamicTrackTagRecord` 与动态占据字典/对象中的关键运动字段。"""
    if isinstance(track, DynamicTrackTagRecord):
        return (
            track.track_id,
            track.center_xyz,
            track.velocity_xyz,
            track.extent_xyz,
            None,
            False,
        )
    if isinstance(track, Mapping):
        raw_tid = track.get("track_id")
        tid = int(raw_tid) if isinstance(raw_tid, int) and not isinstance(raw_tid, bool) else None
        center = _to_vec3(track.get("center_xyz") or track.get("position_xyz_m"))
        vel = _to_vec3(track.get("velocity_xyz") or track.get("velocity_mps")) or (0.0, 0.0, 0.0)
        ext = _to_vec3(track.get("extent_xyz")) or (0.4, 0.4, 1.0)
        min_d = _finite_opt(track.get("min_distance_m"))
        blocking = bool(track.get("blocking_corridor", False))
        return tid, center, vel, ext, min_d, blocking

    raw_tid = getattr(track, "track_id", None)
    tid: int | None = None
    if isinstance(raw_tid, int) and not isinstance(raw_tid, bool):
        tid = raw_tid
    elif isinstance(raw_tid, str) and raw_tid.strip().isdigit():
        tid = int(raw_tid.strip())
    center = _to_vec3(
        getattr(track, "center_xyz", None) or getattr(track, "position_xyz_m", None)
    )
    vel = (
        _to_vec3(getattr(track, "velocity_xyz", None) or getattr(track, "velocity_mps", None))
        or (0.0, 0.0, 0.0)
    )
    ext = _to_vec3(getattr(track, "extent_xyz", None)) or (0.4, 0.4, 1.0)
    min_d = _finite_opt(getattr(track, "min_distance_m", None))
    blocking = bool(getattr(track, "blocking_corridor", False))
    return tid, center, vel, ext, min_d, blocking


class LocalFastProbe:
    """Layer 0 同步高优先级快探针：计算 TTC、净空裕度、卡滞时长与位移时间增量。"""

    def __init__(
        self,
        *,
        preempt_clearance_m: float = 0.55,
        watch_clearance_m: float = 1.00,
        critical_stop_clearance_m: float = 0.25,
        preempt_ttc_s: float = 1.50,
        watch_ttc_s: float = 3.00,
        critical_stop_ttc_s: float = 0.50,
        stuck_watch_s: float = 1.50,
        stuck_escalate_s: float = 3.00,
        progress_epsilon_m: float = 0.05,
        visual_anomaly_threshold: float = 0.35,
        visual_escalate_threshold: float = 0.55,
        robot_radius_m: float = 0.30,
        min_closing_speed_mps: float = 0.05,
        same_floor_dz_m: float = 2.0,
    ) -> None:
        self.preempt_clearance_m = float(preempt_clearance_m)
        self.watch_clearance_m = float(watch_clearance_m)
        self.critical_stop_clearance_m = float(critical_stop_clearance_m)
        self.preempt_ttc_s = float(preempt_ttc_s)
        self.watch_ttc_s = float(watch_ttc_s)
        self.critical_stop_ttc_s = float(critical_stop_ttc_s)
        self.stuck_watch_s = float(stuck_watch_s)
        self.stuck_escalate_s = float(stuck_escalate_s)
        self.progress_epsilon_m = max(1e-4, float(progress_epsilon_m))
        self.visual_anomaly_threshold = float(visual_anomaly_threshold)
        self.visual_escalate_threshold = max(
            self.visual_anomaly_threshold, float(visual_escalate_threshold)
        )
        self.robot_radius_m = max(0.0, float(robot_radius_m))
        self.min_closing_speed_mps = max(1e-4, float(min_closing_speed_mps))
        self.same_floor_dz_m = max(0.1, float(same_floor_dz_m))

        self._last_l1_stamp_ns: int | None = None
        self._last_l1_xyz: tuple[float, float, float] | None = None
        self._stuck_anchor_ns: int | None = None
        self._stuck_anchor_xyz: tuple[float, float, float] | None = None
        self._stuck_anchor_yaw: float | None = None
        self._prev_robot_stamp_ns: int | None = None
        self._prev_robot_xyz: tuple[float, float, float] | None = None
        self._prev_visual_thumb: np.ndarray | None = None

        self._probe_count = 0
        self._first_stamp_ns: int | None = None
        self._last_stamp_ns: int | None = None
        self._level_counts: dict[str, int] = {
            "clear": 0,
            "watch": 0,
            "preempt": 0,
            "escalate": 0,
        }
        self._last_level = "clear"

    def mark_layer1_dispatched(
        self,
        *,
        stamp_ns: int,
        position_xyz: Sequence[float] | None = None,
    ) -> None:
        """记录最近一次向 Layer 1 派发请求时的时间戳与位姿参考锚点。"""
        self._last_l1_stamp_ns = int(stamp_ns)
        vec = _to_vec3(position_xyz)
        if vec is not None:
            self._last_l1_xyz = vec

    def reset_stuck_timer(
        self,
        stamp_ns: int | None = None,
        position_xyz: Sequence[float] | None = None,
        yaw_rad: float | None = None,
    ) -> None:
        """在新动作代次或外部重置时清空零进度卡滞计时器。"""
        self._stuck_anchor_ns = int(stamp_ns) if stamp_ns is not None else None
        self._stuck_anchor_xyz = _to_vec3(position_xyz)
        self._stuck_anchor_yaw = (
            float(yaw_rad)
            if (yaw_rad is not None and not isinstance(yaw_rad, bool) and math.isfinite(float(yaw_rad)))
            else None
        )

    def _compute_visual_delta(self, frame: Any) -> float | None:
        """对前视帧执行降采样灰度差分，输出归一化视觉突变分值。"""
        if frame is None:
            return None
        try:
            arr = np.asarray(frame, dtype=np.float32)
        except Exception:
            return None
        if arr.size == 0:
            return None
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        elif arr.ndim != 2:
            return None
        h, w = arr.shape
        sh = max(1, h // 24)
        sw = max(1, w // 32)
        thumb = arr[::sh, ::sw]
        if float(np.max(thumb)) > 1.5:
            thumb = thumb / 255.0
        prev = self._prev_visual_thumb
        self._prev_visual_thumb = thumb.copy()
        if prev is None or prev.shape != thumb.shape:
            return 0.0
        return float(np.mean(np.abs(thumb - prev)))

    def _resolve_robot_velocity(
        self,
        stamp_ns: int,
        robot_xyz: tuple[float, float, float] | None,
        explicit_vel: Sequence[float] | None,
    ) -> tuple[float, float, float]:
        parsed = _to_vec3(explicit_vel)
        if parsed is not None:
            return parsed
        if (
            robot_xyz is not None
            and self._prev_robot_xyz is not None
            and self._prev_robot_stamp_ns is not None
            and stamp_ns > self._prev_robot_stamp_ns
        ):
            dt = (stamp_ns - self._prev_robot_stamp_ns) * 1e-9
            if dt > 1e-4:
                return (
                    (robot_xyz[0] - self._prev_robot_xyz[0]) / dt,
                    (robot_xyz[1] - self._prev_robot_xyz[1]) / dt,
                    (robot_xyz[2] - self._prev_robot_xyz[2]) / dt,
                )
        return (0.0, 0.0, 0.0)

    def probe(
        self,
        *,
        stamp_ns: int,
        action_epoch: int = 0,
        state_epoch: int = 0,
        robot_xyz: Sequence[float] | None = None,
        robot_yaw_rad: float | None = None,
        robot_velocity_xyz: Sequence[float] | None = None,
        tracks: Sequence[DynamicTrackTagRecord | Mapping[str, Any] | Any] = (),
        min_clearance_m: float | None = None,
        sector8_clearance_m: Mapping[str, float | None] | None = None,
        action_feasibility: Mapping[str, Mapping[str, Any]] | None = None,
        path_blocked: bool = False,
        motion_active: bool = True,
        visual_frame: Any | None = None,
        visual_delta_score: float | None = None,
    ) -> FastProbeSignal:
        """执行一次本地快速探针评估并返回冻结 `FastProbeSignal` 契约。"""
        cur_ns = int(stamp_ns)
        r_xyz = _to_vec3(robot_xyz)
        r_vel = self._resolve_robot_velocity(cur_ns, r_xyz, robot_velocity_xyz)

        if self._last_l1_stamp_ns is None:
            self._last_l1_stamp_ns = cur_ns
        if self._last_l1_xyz is None and r_xyz is not None:
            self._last_l1_xyz = r_xyz

        delta_time_s = max(0.0, (cur_ns - self._last_l1_stamp_ns) * 1e-9)
        delta_translation_m = (
            math.dist(r_xyz, self._last_l1_xyz)
            if r_xyz is not None and self._last_l1_xyz is not None
            else 0.0
        )

        # 卡滞/零进度计时（兼顾原地转向航向进度）
        yaw_val = (
            float(robot_yaw_rad)
            if (
                robot_yaw_rad is not None
                and not isinstance(robot_yaw_rad, bool)
                and math.isfinite(float(robot_yaw_rad))
            )
            else None
        )
        yaw_progressed = False
        if yaw_val is not None and self._stuck_anchor_yaw is not None:
            yaw_diff = abs((yaw_val - self._stuck_anchor_yaw + math.pi) % (2.0 * math.pi) - math.pi)
            yaw_progressed = yaw_diff >= 0.08

        stuck_duration_s = 0.0
        if not motion_active or r_xyz is None:
            self._stuck_anchor_ns = cur_ns
            self._stuck_anchor_xyz = r_xyz
            self._stuck_anchor_yaw = yaw_val
        elif self._stuck_anchor_xyz is None or self._stuck_anchor_ns is None:
            self._stuck_anchor_ns = cur_ns
            self._stuck_anchor_xyz = r_xyz
            self._stuck_anchor_yaw = yaw_val
        elif math.dist(r_xyz, self._stuck_anchor_xyz) >= self.progress_epsilon_m or yaw_progressed:
            self._stuck_anchor_ns = cur_ns
            self._stuck_anchor_xyz = r_xyz
            self._stuck_anchor_yaw = yaw_val
        else:
            if self._stuck_anchor_yaw is None and yaw_val is not None:
                self._stuck_anchor_yaw = yaw_val
            stuck_duration_s = max(0.0, (cur_ns - self._stuck_anchor_ns) * 1e-9)

        # 动态 Track 与 8 方向径向净空/动作可行性扫描（eff_clearance 仅保留纯径向净空，不混入方向投影障碍距）
        eff_clearance = _finite_opt(min_clearance_m)
        best_escape_dir: str | None = None
        if action_feasibility is not None:
            best_safe_step = -1.0
            for sec_name in sorted(DIRECTION_ANGLES_DEG):
                entry = action_feasibility.get(sec_name)
                if not isinstance(entry, Mapping):
                    continue
                status = str(entry.get("status", "unknown"))
                safe_step = _finite_opt(entry.get("safe_step_m"))
                if status == "observed_free" and safe_step is not None and safe_step >= 0.45:
                    if safe_step > best_safe_step:
                        best_safe_step = safe_step
                        best_escape_dir = sec_name
        if sector8_clearance_m:
            best_open_val = -1.0
            for sec_name in sorted(sector8_clearance_m):
                val = _finite_opt(sector8_clearance_m[sec_name])
                if val is None:
                    continue
                if eff_clearance is None or val < eff_clearance:
                    eff_clearance = val
                if action_feasibility is None and val >= 0.80 and val > best_open_val:
                    best_open_val = val
                    best_escape_dir = str(sec_name).strip().upper()
        nearest_track_id: int | None = None
        nearest_ttc_s: float | None = None
        nearest_track_clearance: float | None = None

        for tr in tracks:
            tid, c_xyz, t_vel, ext_xyz, explicit_dist, blocking = _extract_track_fields(tr)
            if c_xyz is None:
                if explicit_dist is not None:
                    if eff_clearance is None or explicit_dist < eff_clearance:
                        eff_clearance = explicit_dist
                    if blocking and nearest_track_id is None:
                        nearest_track_id = tid
                continue
            if r_xyz is None:
                if explicit_dist is not None and (
                    eff_clearance is None or explicit_dist < eff_clearance
                ):
                    eff_clearance = explicit_dist
                continue
            if abs(c_xyz[2] - r_xyz[2]) > self.same_floor_dz_m:
                continue

            dx = c_xyz[0] - r_xyz[0]
            dy = c_xyz[1] - r_xyz[1]
            center_dist = math.hypot(dx, dy)
            track_radius = 0.5 * max(ext_xyz[0], ext_xyz[1])
            surface_clr = max(0.0, center_dist - self.robot_radius_m - track_radius)
            if explicit_dist is not None:
                surface_clr = min(surface_clr, max(0.0, explicit_dist))

            if eff_clearance is None or surface_clr < eff_clearance:
                eff_clearance = surface_clr
            if nearest_track_clearance is None or surface_clr < nearest_track_clearance:
                nearest_track_clearance = surface_clr

            ttc_val: float | None = None
            if surface_clr <= 0.0:
                ttc_val = 0.0
            elif center_dist > 1e-6:
                v_rel_x = t_vel[0] - r_vel[0]
                v_rel_y = t_vel[1] - r_vel[1]
                closing_speed = -(dx * v_rel_x + dy * v_rel_y) / center_dist
                if closing_speed >= self.min_closing_speed_mps:
                    ttc_val = surface_clr / closing_speed

            if ttc_val is not None and (nearest_ttc_s is None or ttc_val < nearest_ttc_s):
                nearest_ttc_s = ttc_val
                nearest_track_id = tid
            elif nearest_track_id is None and surface_clr <= self.watch_clearance_m:
                nearest_track_id = tid

        # 可选轻量视觉突变检测
        vis_score = _finite_opt(visual_delta_score)
        if vis_score is None and visual_frame is not None:
            vis_score = self._compute_visual_delta(visual_frame)

        flags: list[str] = []
        near_dyn = (
            (nearest_ttc_s is not None and nearest_ttc_s <= self.watch_ttc_s)
            or (
                nearest_track_clearance is not None
                and nearest_track_clearance <= self.watch_clearance_m
            )
        )
        low_clr = eff_clearance is not None and eff_clearance <= self.watch_clearance_m
        if near_dyn:
            flags.append("NEAR_DYN")
        if low_clr and (not near_dyn or (eff_clearance is not None and eff_clearance <= self.preempt_clearance_m)):
            flags.append("LOW_CLEARANCE")
        if stuck_duration_s >= self.stuck_watch_s:
            flags.append(f"STUCK_{stuck_duration_s:.1f}s")
        if vis_score is not None and vis_score >= self.visual_anomaly_threshold:
            flags.append("VISUAL_ANOMALY")
        if path_blocked:
            flags.append("PATH_BLOCKED")

        # 合成严格分级的告警级别与本地反射建议：安全抢占 > 升级慢脑 > 观察 > 正常
        preempt_ttc = nearest_ttc_s is not None and nearest_ttc_s <= self.preempt_ttc_s
        preempt_clr = eff_clearance is not None and eff_clearance <= self.preempt_clearance_m
        escalate_stuck = stuck_duration_s >= self.stuck_escalate_s
        escalate_vis = vis_score is not None and vis_score >= self.visual_escalate_threshold

        level = "clear"
        reflex: str | None = None
        if preempt_ttc or preempt_clr:
            level = "preempt"
            critical = (
                (eff_clearance is not None and eff_clearance <= self.critical_stop_clearance_m)
                or (nearest_ttc_s is not None and nearest_ttc_s <= self.critical_stop_ttc_s)
            )
            reflex = "STOP" if critical else "HOLD"
            if best_escape_dir is not None:
                flags.append(f"escape:{best_escape_dir}")
        elif path_blocked or escalate_stuck or escalate_vis:
            level = "escalate"
            reflex = "HOLD" if (path_blocked or escalate_stuck) else None
        elif flags:
            level = "watch"
            if near_dyn or low_clr:
                reflex = "SLOW"

        if r_xyz is not None:
            self._prev_robot_xyz = r_xyz
            self._prev_robot_stamp_ns = cur_ns

        self._probe_count += 1
        if self._first_stamp_ns is None:
            self._first_stamp_ns = cur_ns
        self._last_stamp_ns = cur_ns
        self._level_counts[level] += 1
        self._last_level = level

        return FastProbeSignal(
            stamp_ns=cur_ns,
            action_epoch=int(action_epoch),
            state_epoch=int(state_epoch),
            level=level,
            flags=tuple(flags),
            min_clearance_m=round(eff_clearance, 4) if eff_clearance is not None else None,
            nearest_track_id=nearest_track_id,
            nearest_ttc_s=round(nearest_ttc_s, 4) if nearest_ttc_s is not None else None,
            stuck_duration_s=round(stuck_duration_s, 4),
            delta_translation_m=round(delta_translation_m, 4),
            delta_time_s=round(delta_time_s, 4),
            recommended_reflex=reflex,
        )

    def metrics(self) -> dict[str, Any]:
        """返回本地快探针的调用次数、等效探针频率与各告警级别分布。"""
        probe_hz = 0.0
        if (
            self._probe_count >= 2
            and self._first_stamp_ns is not None
            and self._last_stamp_ns is not None
            and self._last_stamp_ns > self._first_stamp_ns
        ):
            span_s = (self._last_stamp_ns - self._first_stamp_ns) * 1e-9
            probe_hz = round((self._probe_count - 1) / span_s, 3)
        return {
            "probe_count": self._probe_count,
            "layer0_probe_hz": probe_hz,
            "last_level": self._last_level,
            "level_counts": dict(self._level_counts),
        }
