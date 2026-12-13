from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from embodied_navigation.common.state_contract import FORBIDDEN_POSE_SOURCES

from ._common import (
    DEFAULT_FLOOR_QUANTILE,
    DEFAULT_FREE_MODE,
    DEFAULT_MAP_FRAME,
    DEFAULT_MAX_HEIGHT_M,
    DEFAULT_MAX_PAIR_DT_S,
    DEFAULT_MAX_POSE_SIM_AGE_S,
    DEFAULT_MAX_POSE_WALL_AGE_S,
    DEFAULT_MAX_RANGE_M,
    DEFAULT_MAX_SENSOR_RANGE_M,
    DEFAULT_MIN_POINTS,
    DEFAULT_RESOLUTION_M,
    FLOOR_SEARCH_ABOVE_M,
    FLOOR_SEARCH_BELOW_M,
    FORBIDDEN_CLOUD_SOURCES,
    FREE_FLOOR_BELOW_M,
    MIN_OBSTACLE_CLEARANCE_M,
    REASON_CLOCK_INVALID,
    REASON_CLOUD_AGE_INVALID,
    REASON_CLOUD_AGE_UNEVALUATED,
    REASON_FLOOR_EVIDENCE_UNCONFIRMED,
    REASON_POSE_AGE_INVALID,
    REASON_SIM_CLOCK_REGRESSION,
    REASON_STALE_CLOUD_SIM_AGE,
    REASON_STALE_CLOUD_WALL_AGE,
    REASON_WALL_CLOCK_REGRESSION,
    check_source,
    finite_float,
    frame_name,
    free_mode_name,
    optional_finite_float,
    rounded,
    validate_map_cloud_source,
)
from .grid import LevelGrid, LevelTracker, points_to_map
from .poses import PosePairer, as_extrinsic, as_transform
from .snapshot_view import OccupancySnapshotView


class OccupancyAccumulator(OccupancySnapshotView):
    """Multi-frame, per-level operator map accumulated from measured frames.

    The accumulator owns a PosePairer, a LevelTracker, one sparse LevelGrid
    per level and a bounded sample of each level's observed z for the floor
    estimate. add_frame is the only grid mutator (add_pose feeds the pairing
    stream and merge combines grids); a frame is accepted only when it can be
    transformed (measured pose + valid extrinsic) and when its pose z resolves
    to one unambiguous level. Rejected frames never change the grids but are
    recorded as the current gate evidence, so a snapshot can explain why it is
    not actionable.

    snapshot(level) returns the map for one level. It is not the same thing
    as the accumulated map unless more than one frame was accepted; the
    snapshot_is_accumulated_map and accumulated_frames fields make that
    distinction explicit.
    """

    def __init__(
        self,
        *,
        extrinsic=None,
        resolution_m=DEFAULT_RESOLUTION_M,
        level_tracker=None,
        max_pair_dt_s=DEFAULT_MAX_PAIR_DT_S,
        min_points=DEFAULT_MIN_POINTS,
        max_range_m=DEFAULT_MAX_RANGE_M,
        max_sensor_range_m=DEFAULT_MAX_SENSOR_RANGE_M,
        floor_quantile=DEFAULT_FLOOR_QUANTILE,
        max_height_m=DEFAULT_MAX_HEIGHT_M,
        free_mode=DEFAULT_FREE_MODE,
        map_frame=DEFAULT_MAP_FRAME,
        z_sample_limit=20000,
    ):
        # An absent extrinsic is allowed here only so a caller can obtain a
        # refusal receipt instead of an exception. Every snapshot is then
        # non-actionable with reason extrinsic_missing/extrinsic_invalid.
        self.extrinsic = None if extrinsic is None else as_extrinsic(extrinsic)
        self.resolution_m = finite_float(resolution_m, "resolution_m")
        if not 0.02 <= self.resolution_m <= 0.5:
            raise ValueError("resolution_m must be within [0.02, 0.5]")
        if level_tracker is not None and not isinstance(level_tracker, LevelTracker):
            raise ValueError("level_tracker must be a LevelTracker")
        self.level_tracker = (
            level_tracker if isinstance(level_tracker, LevelTracker) else LevelTracker()
        )
        self.max_pair_dt_s = finite_float(max_pair_dt_s, "max_pair_dt_s")
        if self.max_pair_dt_s <= 0.0:
            raise ValueError("max_pair_dt_s must be positive")
        self.min_points = int(min_points)
        if self.min_points < 1:
            raise ValueError("min_points must be at least 1")
        self.max_range_m = finite_float(max_range_m, "max_range_m")
        if self.max_range_m <= 0.0:
            raise ValueError("max_range_m must be positive")
        self.max_sensor_range_m = finite_float(
            max_sensor_range_m, "max_sensor_range_m"
        )
        self.floor_quantile = finite_float(floor_quantile, "floor_quantile")
        if not 0.0 < self.floor_quantile <= 0.5:
            raise ValueError("floor_quantile must be within (0, 0.5]")
        self.max_height_m = finite_float(max_height_m, "max_height_m")
        if self.max_height_m <= MIN_OBSTACLE_CLEARANCE_M:
            raise ValueError("max_height_m must exceed the 0.15 m obstacle clearance")
        self.free_mode = free_mode_name(free_mode)
        if not isinstance(map_frame, str) or not map_frame.strip():
            raise ValueError("map_frame must be a non-empty string")
        self.map_frame = map_frame.strip()
        self._z_sample_limit = int(z_sample_limit)
        if self._z_sample_limit < 1:
            raise ValueError("z_sample_limit must be at least 1")

        self._pairer = PosePairer(max_pair_dt_s=self.max_pair_dt_s)
        self._grids = {}
        self._level_z = {}
        self._z_samples = {}
        self._accepted_frames = 0
        self._accepted_points = 0
        self._level_point_counts = {}
        self._last_declared_cloud_frame = None
        self._frames = []
        self._path_length_m = 0.0
        self._last_pose = None
        self._last_pose_stamp_s = None
        self._last_pairing = None
        self._last_level_match = None
        self._last_ages = (None, None)
        self._last_stamps = {"pose": None, "cloud": None, "paired_dt": None}
        self._last_point_count = 0
        self._last_level_point_count = 0
        self._last_pose_source = "lio_estimate"
        self._last_cloud_source = "depth"
        self._last_reasons = ()
        # Credible ground evidence, per level: the established floor and the
        # evidence of the most recent frame that resolved to that level. A
        # level with missing evidence is not actionable even if it has cells.
        self._level_floor_z = {}
        self._level_floor_evidence = {}
        # Learned from the first evidenced floor in this generation. This is
        # only a candidate-search window, never a stand/contact proof. It
        # prevents a lower landing seen down a stairwell from becoming the
        # first anchor of a newly entered height band.
        self._measured_floor_standoff_m = None
        # Freshness references, per clock and per stream: the last accepted
        # frame's cloud stamp/arrival and the pose stream's latest stamp and
        # arrival. The source sim clock and the arrival monotonic clock are
        # separate and are never substituted for each other.
        self._last_valid_cloud_sim_s = None
        self._last_valid_cloud_wall_s = None
        self._pose_stream_sim_s = None
        self._pose_stream_wall_s = None
        # True when the pose stream's latest arrival could not be evaluated
        # (no arrival recorded, or a present but non-finite one). It is kept
        # apart from "no sample yet" so a bogus arrival is never replaced by an
        # older fresh-looking age.
        self._pose_stream_wall_invalid = False
        # Per level: the last accepted observation of that level (cloud stamp,
        # arrival and ingestion sim age, plus the pose stamp/source that
        # produced it). Fresh data on another level must never refresh this
        # level's own age.
        self._level_observations = {}
        self._untrusted_reason = None
        self._untrusted_source = None
        # Per level: the outcome of the most recent frame that resolved to the
        # level (accepted or refused). A refused latest frame keeps the old
        # grid but makes the level non-actionable until a new frame lands.
        self._level_frame_status = {}
        # Previous caller-provided now per clock, so a rolled-back clock is
        # reported instead of silently refreshing an old snapshot.
        self._last_snapshot_sim_now_s = None
        self._last_snapshot_wall_now_s = None

    @classmethod
    def planner_snapshot(cls, view, *, start_xyz, departure_ns, pose_source, cloud_source,
                         body_support_offset_m, frontier_limit=32):
        """在给定的测量时钟与当前层上导出规划图，保留去畸变云的自由空间政策。"""
        pose_source = check_source(pose_source, FORBIDDEN_POSE_SOURCES, "pose_source")
        cloud_source = check_source(cloud_source, FORBIDDEN_CLOUD_SOURCES, "cloud_source")
        start = (start_xyz[0], start_xyz[1], start_xyz[2] - body_support_offset_m)
        floor_only = cloud_source == "lio_deskewed_map"
        grid, heights = LevelGrid.from_planner_slice(view, start[2], floor_only=floor_only)
        return cls.planner_level_receipt(view, grid, heights, start, departure_ns, pose_source,
                                         cloud_source, floor_only, frontier_limit)

    # -- read-only state -------------------------------------------------

    @property
    def accepted_frames(self):
        return self._accepted_frames

    @property
    def measured_path_length_m(self):
        return self._path_length_m

    @property
    def frames(self):
        """Return the accepted frame receipts (bounded history)."""
        return tuple(self._frames)

    @property
    def levels(self):
        """Return (level_index, level_z_m) pairs sorted by z."""
        return tuple(
            (index, self._level_z[index])
            for index in sorted(self._level_z, key=self._level_z.get)
        )

    def level_z_m(self, level_index):
        """Return the accumulated level z for one level index, or None."""
        return self._level_z.get(level_index)

    def grid_for(self, level_index):
        """Return the level grid (a live object) or None."""
        return self._grids.get(level_index)

    # -- pose stream -----------------------------------------------------

    def preview_pose_pair(self, stamp_s):
        """Return the PosePairer outcome for one cloud stamp without recording it.

        Uses the same pairer instance and the same strict max_pair_dt_s as add_frame,
        so the preview cannot disagree with the real pairing and cannot mutate the
        pairer's last outcome or any map state.
        """
        return self._pairer.preview(stamp_s)

    def add_pose(
        self, stamp_s, pose, *, pose_source=None, arrival_wall_s=None
    ):
        """Register one measured estimator pose for future cloud pairing.

        arrival_wall_s is the arrival monotonic time of that pose sample. It
        must be on time.monotonic() (the same clock snapshot() compares
        against when the caller passes no wall now). It is used only to
        re-evaluate the pose stream's wall age at snapshot time, so a stream
        that stops advancing becomes stale even when the source sim clock
        itself is frozen. A present but non-finite arrival is recorded as
        unevaluable rather than clipped to now. A later stamp becomes the pose
        stream reference; an older out-of-order sample never moves it
        backwards.
        """
        if pose_source is not None:
            check_source(pose_source, FORBIDDEN_POSE_SOURCES, "pose_source")
        stamp = finite_float(stamp_s, "pose stamp")
        if arrival_wall_s is None:
            arrival = time.monotonic()
            arrival_invalid = False
        else:
            arrival = optional_finite_float(arrival_wall_s, "arrival_wall_s")
            arrival_invalid = arrival is None
        self._pairer.add(stamp, pose)
        if self._pose_stream_sim_s is None or stamp >= self._pose_stream_sim_s:
            self._pose_stream_sim_s = stamp
            self._pose_stream_wall_s = arrival
            self._pose_stream_wall_invalid = arrival_invalid
        return None

    def _gate_state(
        self,
        *,
        ages,
        level_match,
        pairing,
        extrinsic_ok,
        point_count,
        level_available,
        minimum_points=None,
        cloud_ages=None,
    ):
        """Return (gates, reasons) for one frame evidence set.

        cloud_ages is optional (sim_age, wall_age) for the cloud stream. The
        receipt paths of add_frame/refusal do not pass it (a single ingestion
        is not a snapshot age); every snapshot passes it, including a snapshot
        with no caller now, so the cloud stream is always re-evaluated. Both
        cloud components must be evaluable: a missing component makes the age
        unevaluable (cloud_age_unevaluated) and a NaN/Inf component is never
        compared (cloud_age_invalid). Cloud staleness is folded into the
        existing pose_fresh gate so that actionable == all(gates.values())
        stays true, and it always adds its own explicit reason.
        """
        minimum = self.min_points if minimum_points is None else int(minimum_points)
        reasons = []

        def add_reason(reason):
            if reason not in reasons:
                reasons.append(reason)

        sim_age, wall_age = ages
        pose_fresh = True
        if sim_age is None or wall_age is None:
            pose_fresh = False
            add_reason("pose_age_unknown")
        elif not (
            isinstance(sim_age, (int, float, np.integer, np.floating))
            and isinstance(wall_age, (int, float, np.integer, np.floating))
        ):
            pose_fresh = False
            add_reason(REASON_POSE_AGE_INVALID)
        else:
            sim_age = float(sim_age)
            wall_age = float(wall_age)
            if not math.isfinite(sim_age) or not math.isfinite(wall_age):
                # NaN/Inf never pass a threshold comparison.
                pose_fresh = False
                add_reason(REASON_POSE_AGE_INVALID)
            else:
                if sim_age < -self.max_pair_dt_s:
                    pose_fresh = False
                    add_reason(REASON_SIM_CLOCK_REGRESSION)
                elif sim_age > DEFAULT_MAX_POSE_SIM_AGE_S:
                    pose_fresh = False
                    add_reason("stale_pose_sim_age")
                if wall_age < 0.0:
                    pose_fresh = False
                    add_reason(REASON_WALL_CLOCK_REGRESSION)
                elif wall_age > DEFAULT_MAX_POSE_WALL_AGE_S:
                    pose_fresh = False
                    add_reason("stale_pose_wall_age")
        if cloud_ages is not None:
            cloud_sim_age, cloud_wall_age = cloud_ages
            if cloud_sim_age is None or cloud_wall_age is None:
                pose_fresh = False
                add_reason(REASON_CLOUD_AGE_UNEVALUATED)
            elif not (
                isinstance(
                    cloud_sim_age, (int, float, np.integer, np.floating)
                )
                and isinstance(
                    cloud_wall_age, (int, float, np.integer, np.floating)
                )
            ):
                pose_fresh = False
                add_reason(REASON_CLOUD_AGE_INVALID)
            else:
                cloud_sim_age = float(cloud_sim_age)
                cloud_wall_age = float(cloud_wall_age)
                if not math.isfinite(cloud_sim_age) or not math.isfinite(
                    cloud_wall_age
                ):
                    pose_fresh = False
                    add_reason(REASON_CLOUD_AGE_INVALID)
                else:
                    if cloud_sim_age < -self.max_pair_dt_s:
                        pose_fresh = False
                        add_reason(REASON_SIM_CLOCK_REGRESSION)
                    elif cloud_sim_age > DEFAULT_MAX_POSE_SIM_AGE_S:
                        pose_fresh = False
                        add_reason(REASON_STALE_CLOUD_SIM_AGE)
                    if cloud_wall_age < 0.0:
                        pose_fresh = False
                        add_reason(REASON_WALL_CLOCK_REGRESSION)
                    elif cloud_wall_age > DEFAULT_MAX_POSE_WALL_AGE_S:
                        pose_fresh = False
                        add_reason(REASON_STALE_CLOUD_WALL_AGE)
        pairing_ok = bool(
            pairing is not None
            and pairing.ok
            and pairing.dt_s is not None
            and abs(float(pairing.dt_s)) <= self.max_pair_dt_s
        )
        if not pairing_ok:
            reasons.append("pairing_gap")
        if not extrinsic_ok:
            reasons.append("extrinsic_invalid")
        if level_match is not None and level_match.ambiguous:
            level_clear = False
            reasons.append("ambiguous_level")
        elif not level_available:
            level_clear = False
            if level_match is not None and level_match.reasons:
                reasons.extend(level_match.reasons)
            else:
                reasons.append("level_unresolved")
        else:
            level_clear = True
        points_ok = int(point_count) >= minimum
        if not points_ok:
            reasons.append("insufficient_points")
        gates = {
            "pose_fresh": pose_fresh,
            "pairing": pairing_ok,
            "extrinsic": bool(extrinsic_ok),
            "level": level_clear,
            "points": points_ok,
        }
        return gates, reasons

    def _update_current(
        self,
        *,
        pose,
        pose_stamp_s,
        cloud_stamp_s,
        pairing,
        level_match,
        ages,
        point_count,
        level_point_count,
        pose_source,
        cloud_source,
        reasons,
    ):
        if pose is not None:
            self._last_pose = np.array(pose, dtype=float, copy=True)
        self._last_pose_stamp_s = pose_stamp_s
        self._last_pairing = pairing
        self._last_level_match = level_match
        self._last_ages = ages
        self._last_stamps = {
            "pose": pose_stamp_s,
            "cloud": cloud_stamp_s,
            "paired_dt": pairing.dt_s if pairing is not None else None,
        }
        self._last_point_count = int(point_count)
        self._last_level_point_count = int(level_point_count)
        self._last_pose_source = pose_source
        self._last_cloud_source = cloud_source
        self._last_reasons = tuple(reasons)

    def _record_level_frame(
        self,
        level_index,
        *,
        accepted,
        reasons,
        cloud_stamp_s=None,
        arrival_wall_s=None,
        pose_stamp_s=None,
        pose_source=None,
        cloud_source=None,
    ):
        """Record the latest frame outcome that resolved to one level.

        A refused frame keeps the previously observed grid geometry, but this
        record is what a later snapshot uses to decide whether the level is
        *currently* actionable. It is per level on purpose: a refusal on one
        level must not make another level's fresh map look stale, and fresh
        data on another level must not revive a refused level.
        """
        if level_index is None:
            return
        self._level_frame_status[int(level_index)] = {
            "accepted": bool(accepted),
            "reasons": tuple(reason for reason in reasons if reason),
            "cloud_stamp_s": (
                None if cloud_stamp_s is None else float(cloud_stamp_s)
            ),
            "arrival_wall_s": (
                None if arrival_wall_s is None else float(arrival_wall_s)
            ),
            "pose_stamp_s": None if pose_stamp_s is None else float(pose_stamp_s),
            "pose_source": pose_source,
            "cloud_source": cloud_source,
        }

    def _refusal(
        self,
        reasons,
        *,
        pose=None,
        pose_stamp_s=None,
        cloud_stamp_s=None,
        pairing=None,
        level_match=None,
        ages=(None, None),
        point_count=0,
        level_point_count=0,
        pose_source=None,
        cloud_source=None,
        floor_evidence=None,
        level_index=None,
    ):
        reasons = list(reasons)
        self._update_current(
            pose=pose,
            pose_stamp_s=pose_stamp_s,
            cloud_stamp_s=cloud_stamp_s,
            pairing=pairing,
            level_match=level_match,
            ages=ages,
            point_count=point_count,
            level_point_count=level_point_count,
            pose_source=pose_source or self._last_pose_source,
            cloud_source=cloud_source or self._last_cloud_source,
            reasons=reasons,
        )
        # A frame that resolved to a level but was refused still records the
        # refusal for that level: the grid is kept, the level's *current*
        # actionability is not.
        self._record_level_frame(
            level_index,
            accepted=False,
            reasons=reasons,
            cloud_stamp_s=cloud_stamp_s,
            pose_stamp_s=pose_stamp_s,
            pose_source=pose_source,
            cloud_source=cloud_source,
        )
        gates, _ = self._gate_state(
            ages=ages,
            level_match=level_match,
            pairing=pairing,
            extrinsic_ok=self.extrinsic is not None,
            point_count=level_point_count,
            level_available=False,
        )
        return {
            "accepted": False,
            "reasons": reasons,
            "level_index": None,
            "refused_level_index": (
                None if level_index is None else int(level_index)
            ),
            "level_z_m": None,
            "stamps": dict(self._last_stamps),
            "point_count": 0,
            "level_point_count": 0,
            "gates": dict(gates),
            "floor_evidence": self._floor_evidence_receipt(floor_evidence),
            "note": "frame refused; grids unchanged",
        }

    # -- frame ingestion -------------------------------------------------

    def add_frame(
        self,
        points,
        *,
        frame,
        cloud_stamp_s=None,
        pose=None,
        pose_stamp_s=None,
        sim_age_s=None,
        wall_age_s=None,
        arrival_wall_s=None,
        pose_arrival_wall_s=None,
        pose_source="lio_estimate",
        cloud_source="depth",
        min_points=None,
        free_mode=None,
        pose_pairer=None,
        stand_proof_z_m=None,
        note=None,
    ):
        """Accumulate one measured point cloud into its unambiguous level.

        pose plus pose_stamp_s is the explicit measured pose; when omitted,
        the internal PosePairer (fed by add_pose) or a caller supplied
        pose_pairer provides it. A pairing gap wider than max_pair_dt_s does
        not prevent mapping an explicitly supplied measured pose, but it marks
        the resulting frontier non-actionable.

        Clock authority: arrival_wall_s and pose_arrival_wall_s are arrival
        times on time.monotonic(); that is the clock snapshot() compares
        against when the caller passes no now. They are recorded so a later
        snapshot() can re-evaluate wall ages against the current time instead
        of reusing the age measured at ingestion. When neither is given, the
        arrival is recorded from time.monotonic(); when wall_age_s is given
        without arrival_wall_s, the arrival is reconstructed as monotonic now
        minus that age so the recorded age is never understated. A present but
        non-finite age or arrival is recorded as unevaluable (never clipped to
        zero) and the corresponding gate fails closed.

        stand_proof_z_m is optional caller-measured evidence of the
        body-support height (e.g. from leg odometry or a contact sensor). It is
        only used as a floor evidence route; it is never a ground-truth or
        building floor constant.

        Trust boundary: this proof is trusted as caller-supplied measurement,
        exactly like the pose. This module cannot prove that the proof was
        measured rather than synthesised, so a caller that passes an arbitrary
        stand proof can turn a low surface into a floor. The interactive client
        and the tracker never pass it, and a navigation caller must not invent
        one: a real proof has to be traced to the current stand gate, contact
        state or a recorded calibration, never to ground truth or a static
        building height.

        The frame is only accumulated when it carries credible ground evidence
        for its level; without it the frame is refused and no cell changes.
        """
        declared_frame = frame_name(frame)
        self._last_declared_cloud_frame = declared_frame
        cloud_stamp = finite_float(cloud_stamp_s, "cloud_stamp_s")
        pose_source = check_source(pose_source, FORBIDDEN_POSE_SOURCES, "pose_source")
        cloud_source = check_source(
            validate_map_cloud_source(cloud_source), FORBIDDEN_CLOUD_SOURCES, "cloud_source"
        )
        mode = free_mode_name(free_mode) if free_mode is not None else self.free_mode
        minimum = self.min_points if min_points is None else int(min_points)
        if minimum < 1:
            raise ValueError("min_points must be at least 1")
        sim_age = optional_finite_float(sim_age_s, "sim_age_s")
        wall_age = optional_finite_float(wall_age_s, "wall_age_s")
        ages = (sim_age, wall_age)
        age_reasons = []
        if sim_age_s is not None and sim_age is None:
            age_reasons.append(REASON_POSE_AGE_INVALID)
        if wall_age_s is not None and wall_age is None:
            age_reasons.append(REASON_CLOUD_AGE_INVALID)
        if arrival_wall_s is not None:
            arrival_wall = optional_finite_float(
                arrival_wall_s, "arrival_wall_s"
            )
            if arrival_wall is None:
                age_reasons.append(REASON_CLOUD_AGE_INVALID)
        elif wall_age_s is None:
            arrival_wall = time.monotonic()
        elif wall_age is None:
            # A caller-supplied age that cannot be evaluated must not be
            # silently replaced by "arrived now": the cloud arrival stays
            # unevaluable and later snapshots fail closed.
            arrival_wall = None
            age_reasons.append(REASON_CLOUD_AGE_INVALID)
        else:
            arrival_wall = time.monotonic() - float(wall_age)
        pose_arrival_wall = (
            arrival_wall
            if pose_arrival_wall_s is None
            else optional_finite_float(pose_arrival_wall_s, "pose_arrival_wall_s")
        )
        explicit_transform = None
        explicit_stamp = None
        if pose is not None:
            explicit_transform = as_transform(pose, "pose")
            if pose_stamp_s is None:
                raise ValueError("pose_stamp_s is required when pose is provided")
            explicit_stamp = finite_float(pose_stamp_s, "pose_stamp_s")
            if pose_pairer is None:
                self._pairer.add(explicit_stamp, explicit_transform)
        pairer = pose_pairer if pose_pairer is not None else self._pairer
        pairing = pairer.pair(cloud_stamp)
        if pairing.ok:
            pose_used = pairing.pose
            pose_stamp_used = float(pairing.used_pose_stamp_s)
        elif explicit_transform is not None:
            pose_used = explicit_transform
            pose_stamp_used = explicit_stamp
        else:
            return self._refusal(
                ["pose_unavailable"],
                pose_stamp_s=explicit_stamp,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                ages=ages,
                pose_source=pose_source,
                cloud_source=cloud_source,
            )
        if self.extrinsic is None:
            return self._refusal(
                ["extrinsic_missing"],
                pose=pose_used,
                pose_stamp_s=pose_stamp_used,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                ages=ages,
                pose_source=pose_source,
                cloud_source=cloud_source,
            )
        normalized = points_to_map(
            points,
            declared_frame,
            pose=pose_used,
            extrinsic=self.extrinsic,
            max_range_m=self.max_range_m,
            max_sensor_range_m=self.max_sensor_range_m,
        )
        mapped = normalized.points_map
        point_count = int(mapped.shape[0])
        pose_z = float(pose_used[2, 3])
        z_values = mapped[:, 2]
        ground_search = (z_values > pose_z - FLOOR_SEARCH_BELOW_M) & (
            z_values < pose_z
        )
        unbounded_ground_points = mapped[ground_search]
        if self._measured_floor_standoff_m is not None:
            expected_floor = pose_z - self._measured_floor_standoff_m
            ground_search &= (
                np.abs(z_values - expected_floor) <= MIN_OBSTACLE_CLEARANCE_M
            )
        ground_points = mapped[ground_search]
        independent_floor = self._assess_floor_evidence(
            None, ground_points, pose_z, stand_proof_z_m=stand_proof_z_m
        )
        compatible_levels = None
        if independent_floor["ok"]:
            # An independently evidenced different support surface starts its
            # own chart; it cannot shift an old chart's classification bands.
            # In particular, a low-floor anchor established while climbing
            # must not permanently claim the later flat landing's pose band.
            compatible_levels = {
                level.index
                for level in self.level_tracker.levels
                if level.index not in self._level_floor_z
                or self._assess_floor_evidence(
                    level.index, ground_points, pose_z,
                    stand_proof_z_m=stand_proof_z_m,
                )["ok"]
            }
        level_match = self.level_tracker.observe(
            pose_z, compatible_levels=compatible_levels
        )
        if level_match.level_index is None or level_match.ambiguous:
            reasons = list(level_match.reasons) or ["level_unresolved"]
            return self._refusal(
                reasons,
                pose=pose_used,
                pose_stamp_s=pose_stamp_used,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                level_match=level_match,
                ages=ages,
                point_count=point_count,
                pose_source=pose_source,
                cloud_source=cloud_source,
            )
        level_index = int(level_match.level_index)
        level_z = float(level_match.level_z_m)
        self._level_z[level_index] = level_z
        if mapped.shape[0] == 0:
            return self._refusal(
                ["no_points"],
                pose=pose_used,
                pose_stamp_s=pose_stamp_used,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                level_match=level_match,
                ages=ages,
                pose_source=pose_source,
                cloud_source=cloud_source,
                level_index=level_index,
            )
        search = (z_values >= level_z - FLOOR_SEARCH_BELOW_M) & (
            z_values <= level_z + FLOOR_SEARCH_ABOVE_M
        )
        level_points = mapped[search]
        if level_points.shape[0] == 0:
            return self._refusal(
                ["floor_estimate_gap"],
                pose=pose_used,
                pose_stamp_s=pose_stamp_used,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                level_match=level_match,
                ages=ages,
                point_count=point_count,
                pose_source=pose_source,
                cloud_source=cloud_source,
                level_index=level_index,
            )
        # Credible ground evidence: only points strictly below this frame's
        # measured base origin, inside the existing floor search depth, may
        # support the floor. A surface at or above the base origin (desk,
        # shelf, mezzanine, the floor of the level above) is never this
        # level's ground, and a sparse low-percentile tail of a wall is not
        # ground either. Without evidence the frame is refused below; no cell
        # is classified and the level stays non-actionable.
        base_z = pose_z
        floor_evidence = self._assess_floor_evidence(
            level_index, ground_points, base_z, stand_proof_z_m=stand_proof_z_m
        )
        if ground_points.shape[0] == 0 and unbounded_ground_points.shape[0] > 0:
            # Preserve the explicit old-anchor mismatch diagnostic, but never
            # let a far lower surface bypass the measured-standoff search.
            floor_evidence = self._assess_floor_evidence(
                level_index, unbounded_ground_points, base_z,
                stand_proof_z_m=stand_proof_z_m,
            )
            floor_evidence["ok"] = False
            floor_evidence["reason"] = (
                floor_evidence["reason"] or REASON_FLOOR_EVIDENCE_UNCONFIRMED
            )
            floor_evidence["floor_z_m"] = None
            floor_evidence["evidence_route"] = None
        self._level_floor_evidence[level_index] = floor_evidence
        if not floor_evidence["ok"]:
            return self._refusal(
                [floor_evidence["reason"]],
                pose=pose_used,
                pose_stamp_s=pose_stamp_used,
                cloud_stamp_s=cloud_stamp,
                pairing=pairing,
                level_match=level_match,
                ages=ages,
                point_count=point_count,
                level_point_count=int(level_points.shape[0]),
                pose_source=pose_source,
                cloud_source=cloud_source,
                floor_evidence=floor_evidence,
                level_index=level_index,
            )
        established_floor = self._level_floor_z.get(level_index)
        floor_z = (
            float(established_floor)
            if established_floor is not None
            else float(floor_evidence["floor_z_m"])
        )
        self._level_floor_z.setdefault(level_index, floor_z)
        if self._measured_floor_standoff_m is None:
            self._measured_floor_standoff_m = base_z - floor_z
        height_above_floor = z_values - floor_z
        occupied_mask = (height_above_floor >= MIN_OBSTACLE_CLEARANCE_M) & (
            height_above_floor <= self.max_height_m
        )
        free_mask = (height_above_floor >= -FREE_FLOOR_BELOW_M) & (
            height_above_floor < MIN_OBSTACLE_CLEARANCE_M
        )
        grid = self._grids.get(level_index)
        if grid is None:
            grid = LevelGrid(self.resolution_m)
            self._grids[level_index] = grid
        occupied_added = grid.mark_occupied_points(mapped[occupied_mask][:, :2])
        free_added = 0
        if mode in ("floor", "both"):
            free_added = grid.mark_free_points(mapped[free_mask][:, :2])
        if mode in ("rays", "both"):
            targets = np.unique(
                np.floor(mapped[occupied_mask][:, :2] / self.resolution_m).astype(
                    np.int64
                ),
                axis=0,
            )
            if targets.shape[0]:
                # The cloud was measured at the sensor origin of this frame,
                # not at the base origin: compose the measured base pose with
                # the declared sensor->base extrinsic (T_map_base @
                # T_base_sensor). A point between the base origin and the
                # sensor origin must not be carved free.
                sensor_in_map = pose_used @ self.extrinsic.matrix
                grid.mark_free_rays(
                    (float(sensor_in_map[0, 3]), float(sensor_in_map[1, 3])),
                    [(int(ix), int(iy)) for ix, iy in targets],
                )
        samples = self._z_samples.get(level_index)
        if samples is None:
            samples = deque(maxlen=self._z_sample_limit)
            self._z_samples[level_index] = samples
        stride = max(1, int(ground_points.shape[0]) // 512)
        samples.extend(ground_points[::stride, 2].tolist())
        if self._last_pose is not None:
            step = float(np.linalg.norm(pose_used[:3, 3] - self._last_pose[:3, 3]))
            if math.isfinite(step):
                self._path_length_m += step
        self._last_pose = np.array(pose_used, dtype=float, copy=True)
        self._accepted_frames += 1
        self._accepted_points += int(level_points.shape[0])
        self._level_point_counts[level_index] = int(level_points.shape[0])
        # Freshness references for later snapshots: the accepted frame's cloud
        # stamp/arrival and the latest pose stream stamp/arrival. An older pose
        # used by a pairing never moves the pose stream reference backwards.
        self._last_valid_cloud_sim_s = cloud_stamp
        self._last_valid_cloud_wall_s = arrival_wall
        # Per-level observation: this level's own cloud stamp, arrival and
        # ingestion sim age. Another level's newer frame must never refresh
        # this record.
        self._level_observations[level_index] = {
            "cloud_stamp_s": float(cloud_stamp),
            "cloud_arrival_wall_s": (
                None if arrival_wall is None else float(arrival_wall)
            ),
            "cloud_sim_age_s": None if sim_age is None else float(sim_age),
            "pose_stamp_s": float(pose_stamp_used),
            "pose_arrival_wall_s": (
                None if pose_arrival_wall is None else float(pose_arrival_wall)
            ),
            "pose_source": pose_source,
            "cloud_source": cloud_source,
        }
        pose_wall_reference = pose_arrival_wall
        if explicit_transform is None:
            # The pose came from the registered pose stream (add_pose), which
            # recorded the authoritative arrival of that sample. A cloud
            # arriving later must not make the pose stream look younger, and a
            # bogus stream arrival must not be repaired by a fresh cloud.
            if self._pose_stream_wall_invalid:
                pose_wall_reference = None
            elif self._pose_stream_wall_s is not None:
                pose_wall_reference = self._pose_stream_wall_s
        if (
            self._pose_stream_sim_s is None
            or pose_stamp_used >= self._pose_stream_sim_s
        ):
            self._pose_stream_sim_s = float(pose_stamp_used)
            self._pose_stream_wall_s = pose_wall_reference
            self._pose_stream_wall_invalid = pose_wall_reference is None
        gates, gate_reasons = self._gate_state(
            ages=ages,
            level_match=level_match,
            pairing=pairing,
            extrinsic_ok=self.extrinsic is not None,
            point_count=int(level_points.shape[0]),
            level_available=True,
            minimum_points=minimum,
        )
        for reason in age_reasons:
            if reason not in gate_reasons:
                gate_reasons.append(reason)
        self._record_level_frame(
            level_index,
            accepted=True,
            reasons=gate_reasons,
            cloud_stamp_s=cloud_stamp,
            arrival_wall_s=arrival_wall,
            pose_stamp_s=pose_stamp_used,
            pose_source=pose_source,
            cloud_source=cloud_source,
        )
        self._update_current(
            pose=pose_used,
            pose_stamp_s=pose_stamp_used,
            cloud_stamp_s=cloud_stamp,
            pairing=pairing,
            level_match=level_match,
            ages=ages,
            point_count=point_count,
            level_point_count=int(level_points.shape[0]),
            pose_source=pose_source,
            cloud_source=cloud_source,
            reasons=gate_reasons,
        )
        receipt = {
            "accepted": True,
            "reasons": list(gate_reasons),
            "level_index": level_index,
            "level_z_m": rounded(level_z),
            "floor_offset_m": rounded(floor_z - level_z),
            "stamps": dict(self._last_stamps),
            "point_count": point_count,
            "level_point_count": int(level_points.shape[0]),
            "occupied_cells_added": int(occupied_added),
            "free_cells_added": int(free_added),
            "gates": dict(gates),
            "floor_evidence": self._floor_evidence_receipt(floor_evidence),
            # Read-only diagnostics for offline recomputation of what this
            # frame was paired with and which floor anchor classified it.
            "pose_stamp_s": rounded(pose_stamp_used),
            "paired_dt_s": rounded(None if pairing is None else pairing.dt_s),
            "pairing_interpolated": None
            if pairing is None
            else bool(pairing.interpolated),
            "pairing_bracket": None
            if pairing is None or pairing.bracket_stamps is None
            else [rounded(pairing.bracket_stamps[0]), rounded(pairing.bracket_stamps[1])],
            "classification_floor_z_m": rounded(floor_z),
            "level_floor_anchor_m": rounded(self._level_floor_z.get(level_index)),
            "note": note or "frame accumulated",
        }
        self._frames.append(
            {
                "cloud_stamp_s": rounded(cloud_stamp),
                "pose_stamp_s": rounded(pose_stamp_used),
                "paired_dt_s": rounded(pairing.dt_s),
                "pairing_ok": gates["pairing"],
                "level_index": level_index,
                "level_z_m": rounded(level_z),
                "point_count": point_count,
                "level_point_count": int(level_points.shape[0]),
            }
        )
        if len(self._frames) > 5000:
            del self._frames[:1000]
        return receipt

    # -- merge and snapshot ---------------------------------------------

    def merge(self, other):
        """Merge another accumulator's per-level grids into this one.

        Levels are matched by measured z within the level band. An unmatched
        other level is registered with this accumulator's LevelTracker (from
        its measured z) before its grid is merged, so a later frame on that
        floor resolves to the same level instead of creating a colliding
        index. A level that the tracker cannot resolve unambiguously is
        refused. The extrinsic of both accumulators must have the same
        calibration digest when both are present, because grids in different
        base frames cannot be mixed.
        """
        if not isinstance(other, OccupancyAccumulator):
            raise TypeError("merge expects an OccupancyAccumulator")
        if abs(other.resolution_m - self.resolution_m) > 1e-12:
            raise ValueError("cannot merge accumulators with different resolutions")
        # Fail closed before any write: two grids may only be merged when both
        # sides classify against the same floor anchor on the target level. A
        # different anchor means a different free/occupied band, and mixing the
        # grids would silently reclassify real obstacles as free space. The
        # tolerance below is float noise only, not the floor consistency window.
        merge_anchor_tolerance_m = 1e-9
        for other_level, other_z in other.levels:
            target = None
            for own_level, own_z in self.levels:
                if abs(own_z - other_z) <= self.level_tracker.band_width_m:
                    target = own_level
                    break
            if target is None:
                continue
            own_anchor = self._level_floor_z.get(target)
            other_anchor = other._level_floor_z.get(other_level)
            if own_anchor is not None and other_anchor is not None:
                if abs(float(own_anchor) - float(other_anchor)) > merge_anchor_tolerance_m:
                    raise ValueError(
                        "cannot merge level {}: classification floor anchors differ "
                        "({} vs {})".format(target, own_anchor, other_anchor)
                    )
            if other_level in other._grids and other_anchor is None:
                raise ValueError(
                    "cannot merge level {}: the other accumulator has cells but no "
                    "established floor anchor".format(target)
                )
            if target in self._grids and own_anchor is None:
                raise ValueError(
                    "cannot merge level {}: this accumulator has cells but no "
                    "established floor anchor".format(target)
                )
        if (
            self.extrinsic is not None
            and other.extrinsic is not None
            and self.extrinsic.sha256 != other.extrinsic.sha256
        ):
            raise ValueError(
                "cannot merge accumulators with different sensor->base extrinsics"
            )
        for other_level, other_z in other.levels:
            target = None
            for own_level, own_z in self.levels:
                if abs(own_z - other_z) <= self.level_tracker.band_width_m:
                    target = own_level
                    break
            if target is None:
                match = self.level_tracker.observe(float(other_z))
                if match.level_index is None or match.ambiguous:
                    raise ValueError(
                        "cannot merge level z={:.3f}: the level tracker cannot "
                        "resolve it unambiguously".format(float(other_z))
                    )
                target = int(match.level_index)
                self._level_z[target] = float(match.level_z_m)
            if other_level in other._grids:
                grid = self._grids.get(target)
                if grid is None:
                    grid = LevelGrid(self.resolution_m)
                    self._grids[target] = grid
                grid.merge(other._grids[other_level])
            if other_level in other._z_samples:
                samples = self._z_samples.get(target)
                if samples is None:
                    samples = deque(maxlen=self._z_sample_limit)
                    self._z_samples[target] = samples
                samples.extend(list(other._z_samples[other_level]))
            # Floor evidence travels with the level it was measured on; a level
            # that already has an established floor keeps it.
            if target not in self._level_floor_z:
                if other_level in other._level_floor_z:
                    self._level_floor_z[target] = float(
                        other._level_floor_z[other_level]
                    )
            if target not in self._level_floor_evidence:
                if other_level in other._level_floor_evidence:
                    self._level_floor_evidence[target] = dict(
                        other._level_floor_evidence[other_level]
                    )
            # The level's own freshness/observation record and latest frame
            # outcome travel with it, so a merged level keeps its real age
            # instead of inheriting this accumulator's newest frame.
            if (
                target not in self._level_observations
                and other_level in other._level_observations
            ):
                self._level_observations[target] = dict(
                    other._level_observations[other_level]
                )
            if (
                target not in self._level_frame_status
                and other_level in other._level_frame_status
            ):
                self._level_frame_status[target] = dict(
                    other._level_frame_status[other_level]
                )
            self._level_point_counts[target] = self._level_point_counts.get(
                target, 0
            ) + other._level_point_counts.get(other_level, 0)
        self._accepted_frames += other._accepted_frames
        self._accepted_points += other._accepted_points
        self._frames.extend(other._frames)
        self._path_length_m += other.measured_path_length_m
        # Freshness references: an accumulator with no frames of its own
        # adopts the other's stream references instead of reporting unknown.
        if self._last_valid_cloud_sim_s is None:
            self._last_valid_cloud_sim_s = other._last_valid_cloud_sim_s
            self._last_valid_cloud_wall_s = other._last_valid_cloud_wall_s
        if self._pose_stream_sim_s is None:
            self._pose_stream_sim_s = other._pose_stream_sim_s
            self._pose_stream_wall_s = other._pose_stream_wall_s
            self._pose_stream_wall_invalid = other._pose_stream_wall_invalid
        return self

    def level_summary(self):
        """Return per-level occupancy summaries."""
        summary = []
        for level_index, level_z in self.levels:
            grid = self._grids.get(level_index)
            if grid is None:
                occupied = free = 0
            else:
                occupied, free = grid.counts()
            summary.append(
                {
                    "level_index": level_index,
                    "level_z_m": rounded(level_z),
                    "occupied_cells": int(occupied),
                    "free_cells": int(free),
                }
            )
        return summary

    def mark_untrusted(self, reason, *, source=None):
        """Refuse every later snapshot of this accumulator generation.

        A cloud or odometry frame change means the accumulated geometry may mix
        coordinate frames, so the generation is no longer a navigation input. The
        geometry and the refusal evidence are kept; there is deliberately no
        auto-clear, because a later good frame must not mask the mixed history. A
        fresh generation is a new accumulator with its own provenance.
        """
        if self._untrusted_reason is None:
            self._untrusted_reason = str(reason)
            self._untrusted_source = None if source is None else str(source)
        return self._untrusted_reason
