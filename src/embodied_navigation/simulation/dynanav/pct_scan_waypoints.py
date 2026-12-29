"""Measured-pose PCT/SCAN mailbox execution, independent of ROS and Isaac.

Goals use the same goto/cancel/stop protocol and measurement checks as the native
adapter. PCT/SCAN planning runs in an owned sidecar. A goal is accepted before
planning: absence of a map/path is a planner wait, never a new goto prerequisite.
Only native SCAN output is followed, with continuous spatial progress and a
single physical stop at the final operator goal, not at spline sample points.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.navigation.robogauge.route_tracker import clip, wrap
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


def atomic_json(path, payload):
    atomic_write_json(path, payload, allow_nan=False)


class ContinuousScanFollower:
    """Follow sampled native SCAN curves without treating samples as goals.

    The body command retains the native bounded heading/cross-track feedback
    gains. Projection and lookahead select the continuous curve reference;
    there are no intermediate capture/brake/turn phases. Final arrival still
    requires measured XYZ proximity and a source-time stationary dwell.
    """

    def __init__(self, mailbox, identity, goal, *, speed, motion_end, stop_on_stall=True,
                 lookahead_m=.35, capture_distance_m=.30, route_yaw_rate_rps=.15,
                 route_lateral_mps=.05, smooth_turn_max_error_rad=.25, route_yaw_kp=.8):
        self.mailbox = Path(mailbox)
        self.identity = dict(identity)
        self.goal = np.asarray(goal, dtype=float)
        self.speed = float(speed)
        self.motion_end = None if motion_end is None else float(motion_end)
        self.stop_on_stall = stop_on_stall
        self.lookahead_m = float(lookahead_m)
        self.capture_distance_m = float(capture_distance_m)
        self.route_yaw_rate_rps = float(route_yaw_rate_rps)
        self.route_lateral_mps = float(route_lateral_mps)
        self.smooth_turn_max_error_rad = float(smooth_turn_max_error_rad)
        self.route_yaw_kp = float(route_yaw_kp)
        self.phase = "planning"
        self.failure = None
        self.arrived = False
        self.events = []
        self.points = self.arc = None
        self.sample_times = self.path_stamp_s = None
        self.progress = 0.
        self.revision = -1
        self.since = self.stall = None
        self._last_forward_t = None
        self._had_invalidation = False
        self._raw = None
        self.reference = None
        self._last_reason = None
        atomic_json(self.mailbox / "planner_request.json", dict(version=1, **self.identity,
            goal_xyz_m=self.goal.tolist()))

    def invalidate_measurement(self):
        # 仅重置到点驻留计时并标记测量中断，不清空卡滞锚点，避免单帧抖动掩盖顶障卡死。
        self.since = None
        self._had_invalidation = True

    def _read_path(self):
        try:
            raw = (self.mailbox / "planner_path.json").read_bytes()
            if raw == self._raw:
                return
            payload = json.loads(raw)
        except (OSError, ValueError, UnicodeError):
            return
        self._raw = raw
        # These fields associate a native planner result to the currently
        # active request. They are not scene, floor or waypoint admission gates.
        if payload.get("version") != 1 or any(payload.get(key) != value for key, value in self.identity.items()):
            return
        revision = payload.get("revision")
        if type(revision) is not int or revision <= self.revision:
            return
        if payload.get("status") == "hold":
            self.revision = revision
            self.points = self.arc = None
            self.sample_times = self.path_stamp_s = None
            self.reference = None
            self.phase = "planning"
            self.stall = None
            self._last_forward_t = None
            self.invalidate_measurement()
            self.events.append(dict(event="native_scan_hold", reason=payload.get("reason"), revision=revision))
            return
        if payload.get("status") == "failed":
            self.revision = revision
            self.failure = "planner_" + str(payload.get("reason", "failed"))
            self.events.append(dict(event="planner_failed", reason=self.failure, revision=revision))
            return
        if payload.get("status") != "tracking":
            return
        provenance = payload.get("provenance", {})
        if provenance.get("local_planner") != "native_SCAN":
            return
        # 拒绝零时间戳占位轨迹，避免过期或未初始化样条被当作有效路径跟随。
        traj_start = provenance.get("trajectory_start_time")
        if isinstance(traj_start, (list, tuple)) and len(traj_start) >= 2:
            if float(traj_start[0]) == 0.0 and float(traj_start[1]) == 0.0:
                return
        raw_times = payload.get("sample_times_s")
        sample_times = None
        if isinstance(raw_times, (list, tuple)) and raw_times:
            try:
                cand_times = np.asarray(raw_times, dtype=float)
                if cand_times.ndim == 1 and cand_times.size > 0 and np.isfinite(cand_times).all():
                    sample_times = cand_times
            except (TypeError, ValueError):
                sample_times = None
        raw_stamp = payload.get("source_stamp_s")
        path_stamp_s = (
            float(raw_stamp)
            if isinstance(raw_stamp, (int, float)) and not isinstance(raw_stamp, bool) and math.isfinite(float(raw_stamp))
            else None
        )
        try:
            points = np.asarray(payload["points_xyz_m"], dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
                return
            # A repeated spline sample carries no horizontal arc direction.
            lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
            points = points[np.r_[True, lengths > 1e-8]]
            if len(points) < 2:
                return
        except (KeyError, TypeError, ValueError):
            return
        self.points = points
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
        self.sample_times = sample_times
        self.path_stamp_s = path_stamp_s
        self.revision = revision
        self.progress = 0.
        record = dict(version=1, **self.identity, revision=revision,
            source_stamp_s=payload.get("source_stamp_s"), samples=len(points), provenance=provenance)
        line = (json.dumps(record) + "\n").encode("utf-8")
        journal = self.mailbox / "planner_provenance.jsonl"
        with journal.open("ab") as stream:
            offset = stream.tell()
            stream.write(line)
        # Keep the full native evidence once per consumed revision. Per-tick
        # receipts and the retained event history carry only this small reference.
        self.reference = dict(revision=revision, source_stamp_s=payload.get("source_stamp_s"),
            samples=len(points), provenance={key: provenance[key]
                for key in ("local_planner", "global_planner") if key in provenance},
            provenance_record=dict(file=journal.name, offset_bytes=offset, length_bytes=len(line),
                sha256=hashlib.sha256(line).hexdigest()))
        self.events.append(dict(event="native_scan_reference", **self.reference))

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

    def tick(self, t, p, yaw, speed, omega, ready=True):
        zero = [0., 0., 0.]
        if self.failure or self.arrived:
            return zero
        if self.motion_end is not None and t >= self.motion_end:
            self.failure = "route_motion_budget"
            return zero
        if not ready or t < 7:
            return zero
        self._read_path()
        if self.failure:
            return zero
        p = np.asarray(p, dtype=float)
        final_xy = float(np.linalg.norm(p[:2] - self.goal[:2]))
        final_z = abs(float(p[2] - self.goal[2]))
        if final_xy <= self.capture_distance_m and final_z <= .18:
            self.phase = "brake"
            self.stall = None
            self._last_forward_t = None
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
        # 样条时间窗超时超过 1.0s 时立即失效当前轨迹，防止继续沿陈旧路径滑行。
        if (
            self.path_stamp_s is not None
            and self.sample_times is not None
            and self.sample_times.size > 0
            and (float(t) - self.path_stamp_s) > (float(self.sample_times[-1]) + 1.0)
        ):
            self.points = self.arc = None
            self.sample_times = self.path_stamp_s = None
            self.reference = None
            self.phase = "planning"
            self.stall = None
            self._last_forward_t = None
            return zero
        projected, target, tangent = self._project(p)
        local_remaining = float(self.arc[-1] - self.progress)
        if local_remaining < .03:
            # SCAN horizon exhaustion is not final-goal arrival and must never
            # extrapolate a straight segment beyond collision-checked output.
            self.phase = "planning"
            self.stall = None
            self._last_forward_t = None
            return zero
        self.phase = "cruise"
        direction = target[:2] - p[:2]
        if np.linalg.norm(direction) < 1e-8:
            direction = tangent
        error = wrap(math.atan2(direction[1], direction[0]) - yaw)
        normal = np.array([-tangent[1], tangent[0]])
        cross = float((p[:2] - projected[:2]) @ normal)
        if abs(cross) > .6:
            self.failure = "route_cross_track_bound"
            return zero
        base_forward = min(self.speed, max(.04, .5 * final_xy), max(.04, 2 * local_remaining))
        if abs(error) < self.smooth_turn_max_error_rad:
            if self.smooth_turn_max_error_rad <= .25 + 1e-9:
                forward = base_forward
            else:
                # 航向误差在平滑转弯窗内按余弦衰减保持前向速度，消除原地停转阶跃。
                forward = base_forward * max(.15, math.cos(error))
        else:
            forward = 0.
        # 大偏航且明显横向偏离中心线时线性压降前向速度，降低扫掠车身擦墙风险。
        if abs(error) >= 0.25 and abs(cross) >= 0.15:
            forward *= max(0.0, 1.0 - (abs(cross) - 0.12) / 0.23)
        world = -.5 * cross * normal
        command = [
            forward,
            clip(-math.sin(yaw) * world[0] + math.cos(yaw) * world[1], self.route_lateral_mps),
            clip(self.route_yaw_kp * error, self.route_yaw_rate_rps),
        ]
        if forward > 0:
            if self._had_invalidation:
                if self._last_forward_t is not None and (t - self._last_forward_t) > 1.5:
                    self.stall = None
                self._had_invalidation = False
            self._last_forward_t = t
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
            self._last_forward_t = None
        return command


class PctScanWaypointTracker(NativeWaypointTracker):
    """Keep native goal receipts/freshness, replace only route production/following."""

    controller_name = "pct_global_scan_local"

    def __init__(self, experiment, **kwargs):
        if experiment.get("slam_pose_source") not in ("livo_post_vio", "backend_corrected", "simulation_truth"):
            raise ValueError("PCT/SCAN exploration uses post-VIO, backend-corrected, or explicit simulation_truth navigation poses")
        super().__init__(experiment, **kwargs)
        rc = experiment.get("route_control")
        route_yaw = float(self.parameters["command_bounds"]["route_yaw_rate_rps"])
        route_lat = float(self.parameters["command_bounds"]["lateral_mps"])
        smooth_err_rad = .25
        yaw_kp = .8
        lookahead_m = .35
        if isinstance(rc, dict):
            if rc.get("route_yaw_rate_rps") is not None:
                route_yaw = float(rc["route_yaw_rate_rps"])
                if not (0. < route_yaw <= .80):
                    raise ValueError("route_control.route_yaw_rate_rps 必须在 (0, 0.80] 范围内")
            if rc.get("route_lateral_mps") is not None:
                route_lat = float(rc["route_lateral_mps"])
                if not (0. < route_lat <= .25):
                    raise ValueError("route_control.route_lateral_mps 必须在 (0, 0.25] 范围内")
            if rc.get("smooth_turn_max_error_rad") is not None:
                smooth_err_rad = float(rc["smooth_turn_max_error_rad"])
                if not (.05 <= smooth_err_rad <= math.pi):
                    raise ValueError("route_control.smooth_turn_max_error_rad 必须在 [0.05, pi] 范围内")
            elif rc.get("smooth_turn_max_error_deg") is not None:
                smooth_err_deg = float(rc["smooth_turn_max_error_deg"])
                if not (5. <= smooth_err_deg <= 120.):
                    raise ValueError("route_control.smooth_turn_max_error_deg 必须在 [5, 120] 范围内")
                smooth_err_rad = math.radians(smooth_err_deg)
            if rc.get("route_yaw_kp") is not None:
                yaw_kp = float(rc["route_yaw_kp"])
                if not (.1 <= yaw_kp <= 3.0):
                    raise ValueError("route_control.route_yaw_kp 必须在 [0.1, 3.0] 范围内")
            if rc.get("lookahead_m") is not None:
                lookahead_m = float(rc["lookahead_m"])
                if not (.20 <= lookahead_m <= 1.50):
                    raise ValueError("route_control.lookahead_m 必须在 [0.20, 1.50] 范围内")
        self._route_control = dict(
            route_yaw_rate_rps=route_yaw,
            route_lateral_mps=route_lat,
            smooth_turn_max_error_rad=smooth_err_rad,
            route_yaw_kp=yaw_kp,
            lookahead_m=lookahead_m,
        )
        # 仅更新既有 command_bounds 键，保持 boundary 审计白名单兼容。
        self.parameters["command_bounds"]["route_yaw_rate_rps"] = route_yaw
        self.parameters["command_bounds"]["lateral_mps"] = route_lat
        self.parameters.update(controller=self.controller_name, global_planner="native_PCT_Astar",
            local_planner="native_SCAN", continuous_path_following=True,
            intermediate_sample_stops=False)

    def _create_tracker(self, candidate, position, evidence):
        identity = dict(run_id=self.run_id, seq=candidate["seq"], frame_id=evidence["frame_id"],
            child_frame_id=evidence["child_frame_id"], pose_source=self.pose_source)
        limit = self._speed_limit_by_seq.pop(candidate["seq"], None)
        eff_speed = min(float(self.speed), float(limit)) if limit is not None else self.speed
        return ContinuousScanFollower(self.mailbox, identity, candidate["goal_xyz_m"],
            speed=eff_speed, motion_end=self.motion_end,
            stop_on_stall=self._route_kwargs["stop_on_stall"],
            capture_distance_m=self._route_kwargs["capture_distance_m"],
            **self._route_control)

    def _finish(self, status, reason, evidence, command=None):
        # Native stop/collision output must also revoke a cached command on a
        # duplicate pose tick; duplicate poses still never advance progress/dwell.
        if self.tracker is not None and reason == "fresh_duplicate_odometry":
            self.tracker._read_path()
            if self.tracker.points is None or self.tracker.failure:
                command = [0., 0., 0.]
        if self.tracker is not None:
            evidence = dict(evidence, planner_reference=self.tracker.reference,
                local_path_progress_m=self.tracker.progress)
            if reason == "native_route":
                reason = "pct_scan_" + self.tracker.phase
        return super()._finish(status, reason, evidence, command)
