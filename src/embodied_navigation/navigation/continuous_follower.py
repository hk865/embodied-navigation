"""在测量位姿上按弧长跟踪样条，并在末端执行停车驻留。"""
import math

import numpy as np

from embodied_navigation.navigation.robogauge.route_tracker import clip, wrap


class ContinuousFollower:
    """导航层负责跟踪几何、速度约束及驻停计时；适配器提供曲线。"""

    # 保持历史默认跟踪参数；启用大范围平滑转向时由调用方显式覆写。
    yaw_rate_limit_rps = 0.15
    turn_stop_threshold_rad = 0.25
    yaw_gain = 0.8
    cross_track_bound_m = 0.6

    def invalidate_measurement(self):
        self.since = self.stall = None

    def _project(self, p):
        delta = np.diff(self.points, axis=0)
        fraction = np.clip(np.sum((p - self.points[:-1]) * delta, axis=1) /
            np.sum(delta * delta, axis=1), 0., 1.)
        projected = self.points[:-1] + fraction[:, None] * delta
        at = self.arc[:-1] + fraction * np.diff(self.arc)
        eligible = at >= max(0., self.progress - .05)
        distances = np.linalg.norm(projected - p, axis=1)
        distances[~eligible] = np.inf
        index = int(np.argmin(distances))
        if not math.isfinite(float(distances[index])):
            index = len(delta) - 1
        self.progress = max(self.progress, float(at[index]))
        target_s = min(float(self.arc[-1]), self.progress + self.lookahead_m)
        j = min(len(delta) - 1, max(0, int(np.searchsorted(self.arc, target_s, side="right")) - 1))
        u = (target_s - self.arc[j]) / (self.arc[j + 1] - self.arc[j])
        target = self.points[j] + u * delta[j]
        tangent = delta[index, :2] / np.linalg.norm(delta[index, :2])
        return projected[index], target, tangent

    def track(self, t, p, yaw, speed, omega, ready=True):
        zero = [0., 0., 0.]
        if self.failure or self.arrived:
            return zero
        if self.motion_end is not None and t >= self.motion_end:
            self.failure = "route_motion_budget"
            return zero
        if not ready or t < 7:
            return zero
        if self.failure:
            return zero
        p = np.asarray(p, dtype=float)
        final_xy = float(np.linalg.norm(p[:2] - self.goal[:2]))
        final_z = abs(float(p[2] - self.goal[2]))
        if final_xy <= self.capture_distance_m and final_z <= .18:
            self.phase = "brake"
            self.stall = None
            if speed < .04:
                if self.since is None:
                    self.since = t
                if t - self.since >= .5:
                    self.arrived = True
                    self.phase = "arrived"
                    self.events.append(dict(event="final_goal_stopped", time=t,
                        position=p.tolist(), distance=final_xy, z_error=final_z))
            else:
                self.since = None
            return zero
        self.since = None
        if self.points is None:
            self.phase = "planning"
            return zero
        projected, target, tangent = self._project(p)
        local_remaining = float(self.arc[-1] - self.progress)
        if local_remaining < .03:
            self.phase = "planning"
            self.stall = None
            return zero
        self.phase = "cruise"
        direction = target[:2] - p[:2]
        if np.linalg.norm(direction) < 1e-8:
            direction = tangent
        error = wrap(math.atan2(direction[1], direction[0]) - yaw)
        normal = np.array([-tangent[1], tangent[0]])
        cross = float((p[:2] - projected[:2]) @ normal)
        if abs(cross) > self.cross_track_bound_m:
            self.failure = "route_cross_track_bound"
            return zero
        if abs(error) < self.turn_stop_threshold_rad:
            base_forward = min(self.speed, max(.04, .5 * final_xy), max(.04, 2 * local_remaining))
            # 默认阈值保持历史零缩放公式；显式开启大角度平滑过弯时按 cos(error) 减速不停顿。
            if self.turn_stop_threshold_rad > .25:
                forward = base_forward * max(.25, math.cos(error))
            else:
                forward = base_forward
        else:
            forward = 0.
        world = -.5 * cross * normal
        command = [forward, clip(-math.sin(yaw) * world[0] + math.cos(yaw) * world[1], .05), clip(self.yaw_gain * error, self.yaw_rate_limit_rps)]
        if forward > 0:
            if self.stall is None:
                self.stall = (t, p.copy())
            elif t - self.stall[0] >= 8.:
                progress = float(np.linalg.norm(p - self.stall[1]))
                if progress < .02:
                    self.events.append(dict(event="observed_low_progress_stall", time=t,
                        measured_displacement_m=progress, stop_on_stall=self.stop_on_stall))
                    if self.stop_on_stall:
                        self.failure = "route_low_progress_stall"
                        return zero
                self.stall = (t, p.copy())
        else:
            self.stall = None
        return command
