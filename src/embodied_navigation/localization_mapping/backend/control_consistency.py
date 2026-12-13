"""基于底盘控制向量的三源软静止门控（ZUPT）与 0.3 秒控制-估计失锁残差守卫。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class ControlConsistencyVerdict:
    """单帧控制-估计一致性诊断与软零速判决结果。"""

    stamp_s: float
    soft_zupt_active: bool
    expected_vel_mps: tuple[float, float, float]
    estimated_vel_mps: tuple[float, float, float]
    residual_mps: float
    divergence_duration_s: float
    degraded_vio: bool
    reason: str


class ControlConsistencyGuard:
    """结合底盘指令 u_t、IMU 静稳方差与估计器速度/位姿连续性的实时防漂守卫。"""

    def __init__(
        self,
        *,
        tau_s: float = 0.25,
        cmd_zero_eps: float = 1e-3,
        imu_gyro_calm_rps: float = 0.08,
        imu_acc_var_calm: float = 0.25,
        residual_thresh_mps: float = 1.2,
        divergence_window_s: float = 0.30,
        max_pose_norm_m: float = 200.0,
        max_step_jump_m: float = 10.0,
    ) -> None:
        self.tau_s = max(0.02, float(tau_s))
        self.cmd_zero_eps = float(cmd_zero_eps)
        self.imu_gyro_calm_rps = float(imu_gyro_calm_rps)
        self.imu_acc_var_calm = float(imu_acc_var_calm)
        self.residual_thresh_mps = float(residual_thresh_mps)
        self.divergence_window_s = max(0.05, float(divergence_window_s))
        self.max_pose_norm_m = float(max_pose_norm_m)
        self.max_step_jump_m = float(max_step_jump_m)

        self._last_stamp_s: float | None = None
        self._last_pos: tuple[float, float, float] | None = None
        self._expected_vel: list[float] = [0.0, 0.0, 0.0]
        self._div_start_s: float | None = None
        self._latched_reason: str = ""
        self._recover_start_s: float | None = None
        self._acc_window: list[float] = []

    def update(
        self,
        *,
        stamp_s: float,
        pos_xyz_m: Sequence[float],
        vel_xyz_mps: Sequence[float] | None = None,
        cmd_vel_mps: Sequence[float] | None = (0.0, 0.0, 0.0),
        imu_gyro_norm_rps: float | None = None,
        imu_acc_norm_mps2: float | None = None,
    ) -> ControlConsistencyVerdict:
        """推进一帧估计位姿/速度与底盘控制向量 u_t，返回软 ZUPT 许可及失锁状态。"""
        t = float(stamp_s)
        pos = (float(pos_xyz_m[0]), float(pos_xyz_m[1]), float(pos_xyz_m[2]))
        if not math.isfinite(t) or t < 0:
            raise ValueError("invalid sensor time")
        dt = 0.0 if self._last_stamp_s is None else t - self._last_stamp_s
        continuous = 0.0 < dt <= self.divergence_window_s + 1e-9
        if not continuous:
            self._last_pos = None
            self._div_start_s = self._recover_start_s = None
            self._acc_window.clear()
        cmd = tuple(map(float, cmd_vel_mps)) if cmd_vel_mps is not None else ()
        valid = len(cmd) == 3 and all(map(math.isfinite, cmd))
        if not valid:
            self._div_start_s = self._recover_start_s = None
        alpha = math.exp(-dt / self.tau_s) if continuous and valid else 0.0
        for i in range(2):
            self._expected_vel[i] = alpha * self._expected_vel[i] + (1.0 - alpha) * (cmd[i] if valid else 0.)

        if vel_xyz_mps is not None:
            est_vel = tuple(float(vel_xyz_mps[i]) for i in range(3))
        elif self._last_pos is not None:
            est_vel = tuple((x - y) / dt for x, y in zip(pos, self._last_pos))
        else:
            est_vel = (0., 0., 0.)

        # 旧录包只提供世界系速度，未知航向时比较水平速率并单独保留垂直残差。
        residual = math.hypot(math.hypot(*est_vel[:2]) - math.hypot(*self._expected_vel[:2]), est_vel[2])
        imu_calm = (imu_gyro_norm_rps is not None and imu_acc_norm_mps2 is not None
                    and abs(imu_gyro_norm_rps) <= self.imu_gyro_calm_rps
                    and abs(imu_acc_norm_mps2 - 9.81) <= 1.0)
        if imu_calm:
            self._acc_window.append(float(imu_acc_norm_mps2))
            self._acc_window = self._acc_window[-10:]
            mean = sum(self._acc_window) / len(self._acc_window)
            imu_calm = sum((a - mean)**2 for a in self._acc_window) <= self.imu_acc_var_calm * len(self._acc_window)
        else:
            self._acc_window.clear()

        reason = ""
        div_dur = 0.
        if not all(map(math.isfinite, pos)) or math.hypot(*pos) > self.max_pose_norm_m:
            reason = "pose_norm_runaway"
        elif self._last_pos is not None and math.dist(pos, self._last_pos) > self.max_step_jump_m:
            reason = "pose_step_jump"
        elif not math.isfinite(residual):
            reason = "invalid_velocity"
        elif valid and residual > self.residual_thresh_mps:
            if self._div_start_s is None:
                self._div_start_s = t
            div_dur = t - self._div_start_s
            if div_dur + 1e-9 >= self.divergence_window_s:
                reason = "control_velocity_divergence"
        else:
            self._div_start_s = None

        if reason:
            self._latched_reason = reason
            self._recover_start_s = None
            if reason != "control_velocity_divergence":
                self._div_start_s = None
        elif self._latched_reason and valid and residual < .8 * self.residual_thresh_mps:
            if self._recover_start_s is None:
                self._recover_start_s = t
            if t - self._recover_start_s + 1e-9 >= self.divergence_window_s:
                self._latched_reason = ""
                self._recover_start_s = None
        else:
            self._recover_start_s = None
        self._last_stamp_s = t
        self._last_pos = pos if all(map(math.isfinite, pos)) else None
        degraded = bool(self._latched_reason)
        soft_zupt_active = valid and math.hypot(*cmd) < self.cmd_zero_eps and imu_calm and self._div_start_s is None
        return ControlConsistencyVerdict(
            stamp_s=t,
            soft_zupt_active=soft_zupt_active and not degraded,
            expected_vel_mps=(self._expected_vel[0], self._expected_vel[1], self._expected_vel[2]),
            estimated_vel_mps=est_vel,
            residual_mps=residual,
            divergence_duration_s=div_dur,
            degraded_vio=degraded,
            reason=self._latched_reason or "ok",
        )
