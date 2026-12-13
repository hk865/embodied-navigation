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
from embodied_navigation.navigation.continuous_follower import ContinuousFollower
from embodied_navigation.planning.scan_handoff import MapSliceCursor
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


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
                 yaw_gain=.8, cross_track_bound_m=.6):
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
        self.cursor = MapSliceCursor(mailbox)
        self.snapshot_key = None
        self.body_support_offset_m = None
        atomic_json(self.mailbox / "planner_request.json", dict(version=1, **self.identity,
            goal_xyz_m=self.goal.tolist()))


    def _read_path(self):
        if self.points is not None and not self.cursor.matches(self.snapshot_key):
            self.points = self.arc = self.reference = None
            self.phase = "planning"
            self.invalidate_measurement()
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
        if not self.cursor.matches(payload.get("snapshot_key")):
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
            return
        provenance = payload.get("provenance", {})
        if provenance.get("local_planner") != "native_SCAN":
            return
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
        self.snapshot_key = payload.get("snapshot_key")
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
        self._read_path()
        return self.track(t, p, yaw, speed, omega, ready)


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
            cross_track_bound_m=self._route_cross_track_bound_m)

    def _finish(self, status, reason, evidence, command=None):
        # Native stop/collision output must also revoke a cached command on a
        # duplicate pose tick; duplicate poses still never advance progress/dwell.
        if self.tracker is not None and reason == "fresh_duplicate_odometry":
            self.tracker._read_path()
            if self.tracker.points is None or self.tracker.failure:
                command = [0., 0., 0.]
        if self.tracker is not None:
            if not self.tracker.cursor.matches(self.tracker.snapshot_key):
                command = [0., 0., 0.]
                reason = "map_slice_revoked"
            evidence = dict(evidence, planner_reference=self.tracker.reference,
                local_path_progress_m=self.tracker.progress)
            if reason == "native_route":
                reason = "pct_scan_" + self.tracker.phase
        return super()._finish(status, reason, evidence, command)
