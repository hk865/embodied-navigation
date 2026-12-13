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
        self._acc_window: list[float] = []

    def update(
        self,
        *,
        stamp_s: float,
        pos_xyz_m: Sequence[float],
        vel_xyz_mps: Sequence[float] | None = None,
        cmd_vel_mps: Sequence[float] = (0.0, 0.0, 0.0),
        imu_gyro_norm_rps: float | None = None,
        imu_acc_norm_mps2: float | None = None,
    ) -> ControlConsistencyVerdict:
        """推进一帧估计位姿/速度与底盘控制向量 u_t，返回软 ZUPT 许可及失锁状态。"""
        t = float(stamp_s)
        pos = (float(pos_xyz_m[0]), float(pos_xyz_m[1]), float(pos_xyz_m[2]))
        cmd_x = float(cmd_vel_mps[0]) if len(cmd_vel_mps) > 0 else 0.0
        cmd_y = float(cmd_vel_mps[1]) if len(cmd_vel_mps) > 1 else 0.0
        cmd_yaw = float(cmd_vel_mps[2]) if len(cmd_vel_mps) > 2 else 0.0
        cmd_norm = math.sqrt(cmd_x * cmd_x + cmd_y * cmd_y + cmd_yaw * cmd_yaw)

        dt = (t - self._last_stamp_s) if self._last_stamp_s is not None else 0.1
        if dt <= 0 or round(dt * 1e9) > 300_000_000:
            self._div_start_s = None
            self._last_pos = None
            self._expected_vel = [0.0, 0.0, 0.0]
            self._acc_window.clear()
        dt = max(1e-3, min(1.0, dt))

        # 使用一阶滞后滤波近似底盘执行器预期速度响应（不区分朝向假设，取幅值包络与世界系速度差）。
        alpha = math.exp(-dt / self.tau_s)
        self._expected_vel[0] = alpha * self._expected_vel[0] + (1.0 - alpha) * cmd_x
        self._expected_vel[1] = alpha * self._expected_vel[1] + (1.0 - alpha) * cmd_y
        self._expected_vel[2] = alpha * self._expected_vel[2] + (1.0 - alpha) * 0.0

        if vel_xyz_mps is not None:
            est_vel = (float(vel_xyz_mps[0]), float(vel_xyz_mps[1]), float(vel_xyz_mps[2]))
        elif self._last_pos is not None:
            est_vel = (
                (pos[0] - self._last_pos[0]) / dt,
                (pos[1] - self._last_pos[1]) / dt,
                (pos[2] - self._last_pos[2]) / dt,
            )
        else:
            est_vel = (0.0, 0.0, 0.0)

        # 判断 IMU 是否平稳：无外力冲击/打滑时才允许在 u_t=0 下启用软 ZUPT。
        imu_calm = (imu_gyro_norm_rps is not None and abs(imu_gyro_norm_rps) <= self.imu_gyro_calm_rps
                    and imu_acc_norm_mps2 is not None and abs(imu_acc_norm_mps2 - 9.81) <= 1.2)
        if imu_acc_norm_mps2 is not None and math.isfinite(imu_acc_norm_mps2):
            self._acc_window.append(float(imu_acc_norm_mps2))
            if len(self._acc_window) > 10:
                self._acc_window.pop(0)
            if len(self._acc_window) >= 3:
                mean_a = sum(self._acc_window) / len(self._acc_window)
                var_a = sum((a - mean_a) ** 2 for a in self._acc_window) / len(self._acc_window)
                imu_calm = imu_calm and (var_a <= self.imu_acc_var_calm)

        # 控制-估计一致性残差：对机体系线速度指令取总速率范数差，同时保留竖向 Z 异常惩罚。
        expected_speed = math.hypot(self._expected_vel[0], self._expected_vel[1])
        est_speed = math.sqrt(est_vel[0] ** 2 + est_vel[1] ** 2 + est_vel[2] ** 2)
        soft_zupt_active = cmd_norm == 0.0 and imu_calm and est_speed < .25 and expected_speed < .1
        if cmd_norm < self.cmd_zero_eps:
            residual = est_speed
        else:
            residual = max(0.0, est_speed - expected_speed - 0.35) + max(0.0, abs(est_vel[2]) - 0.8)

        pose_norm = math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)
        step_jump = math.dist(pos, self._last_pos) if self._last_pos is not None else 0.0

        degraded = False
        reason = "ok"
        div_dur = 0.0
        if not math.isfinite(pose_norm) or pose_norm > self.max_pose_norm_m:
            degraded = True
            reason = "pose_norm_runaway"
        elif not math.isfinite(step_jump) or step_jump > self.max_step_jump_m:
            degraded = True
            reason = "pose_step_jump"
        elif not math.isfinite(est_speed):
            degraded = True
            reason = "nonfinite_velocity"
        elif residual > self.residual_thresh_mps:
            if self._div_start_s is None:
                self._div_start_s = t
            div_dur = t - self._div_start_s
            if round(div_dur * 1e9) >= round(self.divergence_window_s * 1e9):
                degraded = True
                reason = "control_velocity_divergence"
        else:
            self._div_start_s = None

        if not degraded:
            self._latched_reason = ""
        if degraded and not self._latched_reason:
            self._latched_reason = reason
        if self._latched_reason and degraded:
            reason = self._latched_reason

        self._last_stamp_s = t
        self._last_pos = pos
        return ControlConsistencyVerdict(
            stamp_s=t,
            soft_zupt_active=soft_zupt_active and not degraded,
            expected_vel_mps=(self._expected_vel[0], self._expected_vel[1], self._expected_vel[2]),
            estimated_vel_mps=est_vel,
            residual_mps=residual,
            divergence_duration_s=div_dur,
            degraded_vio=degraded,
            reason=reason,
        )
