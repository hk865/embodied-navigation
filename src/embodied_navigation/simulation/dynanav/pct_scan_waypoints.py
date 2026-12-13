"""Measured-pose PCT/SCAN mailbox execution, independent of ROS and Isaac.

Goals use the same goto/cancel/stop protocol and measurement checks as the native
adapter. PCT/SCAN planning runs in an owned sidecar. A goal is accepted before
planning: absence of a map/path is a planner wait, never a new goto prerequisite.
Only native SCAN output is followed, with continuous spatial progress and a
single physical stop at the final operator goal, not at spline sample points.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.navigation.continuous_follower import ContinuousFollower
from embodied_navigation.planning.scan_handoff import compatible_slice_keys, map_token
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker
from embodied_navigation.simulation.dynanav.planner_map_bridge import (
    PlannerMapBridge, check_trajectory, planner_generation,
)


def atomic_json(path, payload):
    atomic_write_json(path, payload, allow_nan=False)


class ContinuousScanFollower(ContinuousFollower):
    """Follow sampled native SCAN curves without treating samples as goals.

    The body command retains the native bounded heading/cross-track feedback
    gains. Projection and lookahead select the continuous curve reference;
    there are no intermediate capture/brake/turn phases. Final arrival still
    requires measured XYZ proximity and a source-time stationary dwell.
    """

    def __init__(self, mailbox, identity, goal, *, speed, motion_end, stop_on_stall=True,
                 lookahead_m=.35, capture_distance_m=.30,
                 yaw_rate_limit_rps=.15, turn_stop_threshold_rad=.25,
                 yaw_gain=.8, cross_track_bound_m=.6, map_bridge=None):
        self.mailbox = Path(mailbox)
        self.identity = dict(identity)
        self.goal = np.asarray(goal, dtype=float)
        self.speed = float(speed)
        self.motion_end = None if motion_end is None else float(motion_end)
        self.stop_on_stall = stop_on_stall
        self.lookahead_m = float(lookahead_m)
        self.capture_distance_m = float(capture_distance_m)
        self.yaw_rate_limit_rps = float(yaw_rate_limit_rps)
        self.turn_stop_threshold_rad = float(turn_stop_threshold_rad)
        self.yaw_gain = float(yaw_gain)
        self.cross_track_bound_m = float(cross_track_bound_m)
        self.phase = "planning"
        self.failure = None
        self.arrived = False
        self.events = []
        self.points = self.arc = None
        self.progress = 0.
        self.revision = -1
        self.since = self.stall = None
        self._raw = None
        self.reference = None
        self._hot_bridge = map_bridge or PlannerMapBridge(mailbox)
        self.cursor = self._hot_bridge.cursor
        self.snapshot_key = None
        self._checked_payload = None
        self._live_generation = None
        self._require_block = False
        self._revoked = False
        self._clock_id = None
        self.body_support_offset_m = None
        atomic_json(self.mailbox / "planner_request.json", dict(version=1, **self.identity,
            goal_xyz_m=self.goal.tolist()))


    def _revoke(self):
        self.points = self.arc = self.reference = None
        self.phase = "planning"
        self.invalidate_measurement()
        self._revoked = True

    def _try_hot_adopt_slice(self, *, bridge=None, body_support_offset_m=None, now_ns=None, speed_mps=None):
        """同会话执行中按真实控制时刻复查剩余轨迹，跨越撤回世代的曲线永不恢复。"""
        if self.points is None or not isinstance(self.snapshot_key, dict) or now_ns is None:
            return False
        active = bridge or self._hot_bridge
        key, payload = self.cursor.read()
        if not compatible_slice_keys(self.snapshot_key, key):
            return False
        if self._clock_id is not None and payload.get("clock_id") != self._clock_id:
            return False
        if payload.get("frame_id") != self.identity.get("frame_id", payload.get("frame_id")):
            return False
        hot = self.snapshot_key != key
        generation = planner_generation(
            self.mailbox, key, previous=self._live_generation,
            require_live=hot or self._require_block, require_block=self._require_block,
        )
        if generation is None or (hot and generation == self._live_generation):
            return False
        if (self._require_block and not hot and self._live_generation != generation):
            return False
        try:
            snapshot = active.refresh()
            if (snapshot is None or not active.is_current(snapshot) or asdict(snapshot.key) != key
                    or self.cursor.read()[1] is not payload):
                return False
            if (now_ns < snapshot.key.as_of_ns
                    or snapshot.valid_until_ns is not None and now_ns > snapshot.valid_until_ns):
                return False
            if (payload is self._checked_payload and generation == self._live_generation
                    and not snapshot.dynamic_tracks and active.pose_health is None):
                return True
            support_off = self.body_support_offset_m if body_support_offset_m is None else body_support_offset_m
            speed = float(self.speed if speed_mps is None else speed_mps)
            if not math.isfinite(speed) or speed <= 0:
                return False
            # 不把已经走过的里程计作将来的预测时间，否则会漏掉轨迹前方的过街行人。
            i = min(len(self.arc) - 2, max(0, np.searchsorted(self.arc, self.progress, side="right") - 1))
            points = self.points[i:].copy()
            fraction = (self.progress - self.arc[i]) / (self.arc[i+1] - self.arc[i])
            points[0] += fraction * (points[1] - points[0])
            times = (self.arc[i:] - self.progress) / speed
            times[0] = 0.
            if check_trajectory(snapshot, points, times, now_ns, .32 if support_off is None else float(support_off),
                                speed, pose_health=active.pose_health):
                return False
            if (not active.is_current(snapshot) or self.cursor.read()[1] is not payload
                    or generation != planner_generation(self.mailbox, key, previous=generation,
                        require_live=hot or self._require_block, require_block=self._require_block)):
                return False
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
            return False
        self.snapshot_key = key
        self._clock_id = snapshot.clock_id
        self._checked_payload = payload
        self._live_generation = generation
        self._revoked = False
        return True

    def _read_path(self, now_ns=None):
        self._receive_path(now_ns)
        if self.points is None:
            return
        if self.snapshot_key is None:
            if not self.cursor.matches(None):
                self._revoke()
            return
        if now_ns is not None and not self._try_hot_adopt_slice(now_ns=now_ns):
            key = self.cursor.key()
            if (self._require_block and key != self.snapshot_key
                    and compatible_slice_keys(self.snapshot_key, key)
                    and planner_generation(self.mailbox, self.snapshot_key, require_block=True)
                    == self._live_generation):
                # JSON 已替换而规划器尚未提交新世代。暂存旧曲线但禁止发令，提交后须整条重验。
                self._revoked = True
                return
            self._revoke()

    def _receive_path(self, now_ns):
        try:
            raw = (self.mailbox / "planner_path.json").read_bytes()
            if raw == self._raw:
                return
            payload = json.loads(raw)
        except (OSError, ValueError, UnicodeError):
            if self.points is not None:
                self._revoke()
            return
        self._raw = raw
        if not isinstance(payload, dict):
            self._revoke()
            return
        # 只消费本轮原生进程对应的控制请求。
        if payload.get("version") != 1 or any(payload.get(key) != value for key, value in self.identity.items()):
            return
        revision = payload.get("revision")
        if type(revision) is not int or revision <= self.revision:
            return
        incoming = payload.get("snapshot_key")
        if not self.cursor.matches(incoming):
            if self.snapshot_key == incoming or payload.get("status") == "tracking":
                self._revoke()
            return
        if payload.get("status") == "hold":
            self.revision = revision
            self.points = self.arc = None
            self.reference = None
            self.phase = "planning"
            self.invalidate_measurement()
            self.events.append(dict(event="native_scan_hold", reason=payload.get("reason"), revision=revision))
            return
        if payload.get("status") == "failed":
            self.revision = revision
            self.failure = "planner_" + str(payload.get("reason", "failed"))
            self.events.append(dict(event="planner_failed", reason=self.failure, revision=revision))
            return
        if payload.get("status") != "tracking":
            if self.points is not None:
                self._revoke()
            return
        provenance = payload.get("provenance", {})
        if not isinstance(provenance, dict) or provenance.get("local_planner") != "native_SCAN":
            self._revoke()
            return
        if self.snapshot_key is not None and not compatible_slice_keys(self.snapshot_key, incoming):
            self._revoke()
            return
        generation = payload.get("live_generation")
        require_block = self._require_block or incoming is not None and (
            "consumed_map_token" in provenance or generation is not None
        )
        source = payload.get("source_stamp_s")
        if incoming is not None and source is not None:
            if (type(source) not in (float, int) or not 0 <= source < 2**63 / 1e9
                    or source < incoming["as_of_ns"] / 1e9):
                self._revoke()
                return
            if now_ns is not None and source > now_ns / 1e9 + .0025:
                self._raw = None
                self._revoke()
                return
        if require_block:
            consumed = provenance.get("consumed_snapshot_key", incoming)
            if (type(generation) is not int or generation <= 0
                    or not compatible_slice_keys(consumed, incoming)
                    or provenance.get("consumed_map_token") != map_token(consumed)):
                self._revoke()
                return
        try:
            points = np.asarray(payload["points_xyz_m"], dtype=float)
            if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
                self._revoke()
                return
            # 水平位置重复的样本不能确定跟踪方向。
            lengths = np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1)
            points = points[np.r_[True, lengths > 1e-8]]
            if len(points) < 2:
                self._revoke()
                return
        except (KeyError, TypeError, ValueError, OverflowError):
            self._revoke()
            return
        self.snapshot_key = incoming
        self._checked_payload = None
        self._live_generation = generation
        self._require_block = require_block
        self._revoked = False
        self.body_support_offset_m = payload.get("body_support_offset_m")
        self.points = points
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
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

    def tick(self, t, p, yaw, speed, omega, ready=True):
        self._read_path(round(t * 1e9))
        return self.track(t, p, yaw, speed, omega, ready and not self._revoked)


class PctScanWaypointTracker(NativeWaypointTracker):
    """Keep native goal receipts/freshness, replace only route production/following."""

    controller_name = "pct_global_scan_local"

    def __init__(self, experiment, **kwargs):
        if experiment.get("slam_pose_source") not in ("livo_post_vio", "backend_corrected", "simulation_truth"):
            raise ValueError("PCT/SCAN exploration uses post-VIO, backend-corrected, or explicit simulation_truth navigation poses")
        super().__init__(experiment, **kwargs)

        def _bounded(key, default, lo, hi, *, closed_lo=True):
            raw = experiment.get(key)
            if raw is None:
                return float(default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ValueError(f"{key} must be a finite number")
            val = float(raw)
            ok_lo = (val >= lo) if closed_lo else (val > lo)
            if not (ok_lo and val <= hi):
                raise ValueError(f"{key} out of allowed range ({lo}, {hi}]")
            return val

        # 可选平滑跟踪覆盖参数；缺省时严格保留既有默认行为。
        self._route_yaw_rate_rps = _bounded("route_yaw_rate_rps", .15, 0.0, .80, closed_lo=False)
        self._route_turn_stop_threshold_rad = _bounded("route_turn_stop_threshold_rad", .25, 0.0, 1.40, closed_lo=False)
        self._route_lookahead_m = _bounded("route_lookahead_m", .35, .20, 1.50, closed_lo=True)
        self._route_yaw_gain = _bounded("route_yaw_gain", .80, 0.0, 2.50, closed_lo=False)
        self._route_cross_track_bound_m = _bounded("route_cross_track_bound_m", .60, .40, 2.50, closed_lo=True)

        self.parameters["command_bounds"]["route_yaw_rate_rps"] = self._route_yaw_rate_rps
        self.parameters.update(controller=self.controller_name, global_planner="native_PCT_Astar",
            local_planner="native_SCAN", continuous_path_following=True,
            intermediate_sample_stops=False,
            route_tracking=dict(
                yaw_rate_limit_rps=self._route_yaw_rate_rps,
                turn_stop_threshold_rad=self._route_turn_stop_threshold_rad,
                lookahead_m=self._route_lookahead_m,
                yaw_gain=self._route_yaw_gain,
                cross_track_bound_m=self._route_cross_track_bound_m,
            ))

    def _create_tracker(self, candidate, position, evidence):
        identity = dict(run_id=self.run_id, seq=candidate["seq"], frame_id=evidence["frame_id"],
            child_frame_id=evidence["child_frame_id"], pose_source=self.pose_source)
        return ContinuousScanFollower(self.mailbox, identity, candidate["goal_xyz_m"],
            speed=self.speed, motion_end=self.motion_end,
            stop_on_stall=self._route_kwargs["stop_on_stall"],
            lookahead_m=self._route_lookahead_m,
            capture_distance_m=self._route_kwargs["capture_distance_m"],
            yaw_rate_limit_rps=self._route_yaw_rate_rps,
            turn_stop_threshold_rad=self._route_turn_stop_threshold_rad,
            yaw_gain=self._route_yaw_gain,
            cross_track_bound_m=self._route_cross_track_bound_m, map_bridge=self.map_bridge)

    def _command_sweep(self, snapshot, evidence, command):
        refusal = super()._command_sweep(snapshot, evidence, command)
        if self._action is not None and self._action["kind"] == "yaw":
            space = self._action["space"]
            generation = space.get("live_generation")
            if (type(generation) is not int or not self.map_bridge.is_current(snapshot)
                    or planner_generation(self.mailbox, space["snapshot_key"], require_block=True)
                    != generation):
                return "map_slice_revoked"
            return refusal
        follower = self.tracker
        if refusal or follower is None or follower.snapshot_key is None:
            return refusal
        if ((self.mailbox / "planner_path.json").read_bytes() != follower._raw
                or not self.map_bridge.is_current(snapshot)
                or follower.cursor.read()[1] is not follower._checked_payload
                or planner_generation(self.mailbox, follower.snapshot_key, previous=follower._live_generation,
                    require_live=follower._require_block, require_block=follower._require_block)
                    != follower._live_generation):
            follower._revoke()
            return "map_slice_revoked"
        return None

    def _finish(self, status, reason, evidence, command=None):
        # 重复里程计不得沿用已被撤回或被新曲线替换的速度。
        if self.tracker is not None and reason == "fresh_duplicate_odometry":
            revision = self.tracker.revision
            self.tracker._read_path(round(evidence["current_sim_s"] * 1e9))
            if self.tracker.points is None or self.tracker.failure or revision != self.tracker.revision:
                command = [0., 0., 0.]
        if self.tracker is not None:
            if self.tracker._revoked and reason in ("native_route", "fresh_duplicate_odometry"):
                status, reason, command = "hold", "map_slice_revoked", None
            evidence = dict(evidence, planner_reference=self.tracker.reference,
                local_path_progress_m=self.tracker.progress)
            if reason == "native_route":
                reason = "pct_scan_" + self.tracker.phase
        return super()._finish(status, reason, evidence, command)
