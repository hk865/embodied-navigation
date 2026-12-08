from __future__ import annotations

import json
import math
import time

import numpy as np

from ._common import (
    DEFAULT_BASE_FRAME,
    DEFAULT_FLOOR_QUANTILE,
    DEFAULT_FREE_MODE,
    DEFAULT_MAP_FRAME,
    DEFAULT_MAX_HEIGHT_M,
    DEFAULT_MAX_RANGE_M,
    DEFAULT_MAX_SENSOR_RANGE_M,
    DEFAULT_MIN_POINTS,
    DEFAULT_NOTE,
    DEFAULT_RESOLUTION_M,
    DEFAULT_SENSOR_FRAME,
    FREE_FLOOR_BELOW_M,
    GROUND_FLOOR_CONSISTENCY_M,
    MIN_BODY_SUPPORT_STANDOFF_M,
    MIN_GROUND_SUPPORT_POINTS,
    MIN_GROUND_SUPPORT_SPAN_M,
    MIN_OBSTACLE_CLEARANCE_M,
    REASON_CLOCK_INVALID,
    REASON_CLOUD_AGE_INVALID,
    REASON_CLOUD_AGE_UNEVALUATED,
    REASON_CLOUD_AGE_UNKNOWN,
    REASON_FLOOR_EVIDENCE_INCONSISTENT,
    REASON_FLOOR_EVIDENCE_MISSING,
    REASON_FLOOR_EVIDENCE_UNCONFIRMED,
    REASON_FLOOR_EVIDENCE_UNKNOWN,
    REASON_LATEST_FRAME_REFUSED,
    REASON_POSE_AGE_INVALID,
    REASON_SIM_CLOCK_REGRESSION,
    REASON_STALE_CLOUD_SIM_AGE,
    REASON_STALE_CLOUD_WALL_AGE,
    REASON_UNTRUSTED_GENERATION,
    REASON_WALL_CLOCK_REGRESSION,
    SCHEMA_VERSION,
    STAND_PROOF_CONSISTENCY_M,
    UNKNOWN_ESTIMATE_DEFINITION,
    _finite_float,
    _frame_name,
    _optional_finite_float,
    _round,
)
from .poses import _as_extrinsic, _as_transform


class _OccupancySnapshotMixin:
    """Snapshot, floor-evidence and freshness evaluation methods."""

    # -- credible ground evidence ----------------------------------------

    def _assess_floor_evidence(
        self, level_index, ground_points, base_z, stand_proof_z_m=None
    ):
        """Return the floor-evidence receipt for one frame and level.

        The candidate is the low quantile of the points strictly below this
        frame's measured base origin and within the existing floor search
        depth. Being below the base and having support points is only a
        candidate: a kerb, step edge, pallet or low panel also satisfies that.
        The candidate becomes the floor only through one of three independent
        measured evidence routes:

        * established_floor - the candidate agrees with the floor already
          established for this level AND at least MIN_GROUND_SUPPORT_POINTS of
          the support band lie inside that floor's free band.
        * measured_stand_proof - the caller supplied a measured body-support
          height for this frame (e.g. from leg odometry or contact) and the
          candidate agrees with it. This is measured evidence, not a
          ground-truth or building floor constant.
        * measured_standoff_and_extent - used only for a level's first floor:
          the measured base stands at least MIN_BODY_SUPPORT_STANDOFF_M above
          the candidate and the supporting surface is observed across at least
          MIN_GROUND_SUPPORT_SPAN_M in both horizontal axes, so a narrow ledge
          or a low step is not mistaken for a floor.

        Otherwise the frame is refused with floor_evidence_unconfirmed and the
        caller must not classify any cell: an unproven floor may never make a
        cell free or occupied. Every input here is the measured pose z, an
        observed point z or a caller-measured stand proof; no ground truth and
        no building floor height is ever used.
        """
        proof = (
            None
            if stand_proof_z_m is None
            else _finite_float(stand_proof_z_m, "stand_proof_z_m")
        )
        points = np.asarray(ground_points, dtype=float)
        established = self._level_floor_z.get(level_index)
        evidence = {
            "ok": False,
            "reason": REASON_FLOOR_EVIDENCE_MISSING,
            "candidate_floor_z_m": None,
            "floor_z_m": None,
            "established_floor_z_m": established,
            "measured_base_z_m": float(base_z),
            "support_points": 0,
            "min_support_points": int(MIN_GROUND_SUPPORT_POINTS),
            "consistency_m": float(GROUND_FLOOR_CONSISTENCY_M),
            "points_below_base": int(points.shape[0]),
            "standoff_m": None,
            "min_standoff_m": float(MIN_BODY_SUPPORT_STANDOFF_M),
            "support_span_x_m": None,
            "support_span_y_m": None,
            "min_support_span_m": float(MIN_GROUND_SUPPORT_SPAN_M),
            "support_points_in_established_free_band": 0,
            "stand_proof_z_m": proof,
            "stand_proof_consistency_m": float(STAND_PROOF_CONSISTENCY_M),
            "evidence_route": None,
        }
        if points.shape[0] == 0:
            return evidence
        candidate = float(np.quantile(points[:, 2], self.floor_quantile))
        evidence["candidate_floor_z_m"] = candidate
        if not math.isfinite(candidate):
            evidence["reason"] = "floor_estimate_gap"
            return evidence
        support = points[
            (points[:, 2] >= candidate - FREE_FLOOR_BELOW_M)
            & (points[:, 2] < candidate + MIN_OBSTACLE_CLEARANCE_M)
        ]
        evidence["support_points"] = int(support.shape[0])
        evidence["standoff_m"] = float(base_z) - candidate
        if support.shape[0] > 0:
            evidence["support_span_x_m"] = float(np.ptp(support[:, 0]))
            evidence["support_span_y_m"] = float(np.ptp(support[:, 1]))
        if evidence["support_points"] < MIN_GROUND_SUPPORT_POINTS:
            # A sparse tail (a wall edge, a single beam) is not a supporting
            # surface at all.
            return evidence
        if established is not None:
            if abs(candidate - float(established)) > GROUND_FLOOR_CONSISTENCY_M:
                evidence["reason"] = REASON_FLOOR_EVIDENCE_INCONSISTENT
                return evidence
            free_low = float(established) - FREE_FLOOR_BELOW_M
            free_high = float(established) + MIN_OBSTACLE_CLEARANCE_M
            inside = support[
                (support[:, 2] >= free_low) & (support[:, 2] < free_high)
            ]
            evidence["support_points_in_established_free_band"] = int(
                inside.shape[0]
            )
            if inside.shape[0] < MIN_GROUND_SUPPORT_POINTS:
                # The candidate is near the established floor, but the
                # surface it was estimated from is not inside the free band
                # that floor already established. It may be a kerb or a
                # step edge sitting on top of that floor.
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            route = "established_floor"
        elif proof is not None:
            if abs(candidate - proof) > STAND_PROOF_CONSISTENCY_M:
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            route = "measured_stand_proof"
        else:
            if evidence["standoff_m"] < MIN_BODY_SUPPORT_STANDOFF_M - 1e-9:
                # "Below the base by one obstacle clearance" is not enough:
                # a 0.15 m kerb/pallet/step edge would qualify. Without an
                # established floor or a measured stand proof, require a
                # body-support standoff of two obstacle clearances.
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            span_x = evidence["support_span_x_m"] or 0.0
            span_y = evidence["support_span_y_m"] or 0.0
            if min(span_x, span_y) < MIN_GROUND_SUPPORT_SPAN_M:
                # A long narrow surface is a ledge/kerb edge, not an observed
                # floor patch the body can be standing on.
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            route = "measured_standoff_and_extent"
        evidence["ok"] = True
        evidence["reason"] = None
        # The classification reference is the credible anchor, not this frame's
        # low quantile: once a level floor is established, or a measured stand
        # proof exists, the candidate must never shift the free/occupied band.
        if route == "established_floor":
            evidence["floor_z_m"] = float(established)
        elif route == "measured_stand_proof":
            evidence["floor_z_m"] = float(proof)
        else:
            evidence["floor_z_m"] = candidate
        evidence["evidence_route"] = route
        return evidence

    @staticmethod
    def _floor_evidence_receipt(evidence):
        """Return the JSON-friendly floor evidence of one frame or snapshot."""
        if evidence is None:
            return {
                "ok": False,
                "reason": REASON_FLOOR_EVIDENCE_UNKNOWN,
                "candidate_floor_z_m": None,
                "floor_z_m": None,
                "established_floor_z_m": None,
                "measured_base_z_m": None,
                "support_points": 0,
                "min_support_points": int(MIN_GROUND_SUPPORT_POINTS),
                "consistency_m": float(GROUND_FLOOR_CONSISTENCY_M),
                "points_below_base": 0,
                "standoff_m": None,
                "min_standoff_m": float(MIN_BODY_SUPPORT_STANDOFF_M),
                "support_span_x_m": None,
                "support_span_y_m": None,
                "min_support_span_m": float(MIN_GROUND_SUPPORT_SPAN_M),
                "support_points_in_established_free_band": 0,
                "stand_proof_z_m": None,
                "stand_proof_consistency_m": float(STAND_PROOF_CONSISTENCY_M),
                "evidence_route": None,
            }
        return {
            "ok": bool(evidence.get("ok")),
            "reason": evidence.get("reason"),
            "candidate_floor_z_m": _round(evidence.get("candidate_floor_z_m")),
            "floor_z_m": _round(evidence.get("floor_z_m")),
            "established_floor_z_m": _round(evidence.get("established_floor_z_m")),
            "measured_base_z_m": _round(evidence.get("measured_base_z_m")),
            "support_points": int(evidence.get("support_points", 0)),
            "min_support_points": int(MIN_GROUND_SUPPORT_POINTS),
            "consistency_m": float(GROUND_FLOOR_CONSISTENCY_M),
            "points_below_base": int(evidence.get("points_below_base", 0)),
            "standoff_m": _round(evidence.get("standoff_m")),
            "min_standoff_m": float(MIN_BODY_SUPPORT_STANDOFF_M),
            "support_span_x_m": _round(evidence.get("support_span_x_m")),
            "support_span_y_m": _round(evidence.get("support_span_y_m")),
            "min_support_span_m": float(MIN_GROUND_SUPPORT_SPAN_M),
            "support_points_in_established_free_band": int(
                evidence.get("support_points_in_established_free_band", 0)
            ),
            "stand_proof_z_m": _round(evidence.get("stand_proof_z_m")),
            "stand_proof_consistency_m": float(STAND_PROOF_CONSISTENCY_M),
            "evidence_route": evidence.get("evidence_route"),
        }

    # -- snapshot freshness ----------------------------------------------

    def _resolve_snapshot_ages(
        self,
        *,
        sim_age_s,
        wall_age_s,
        now_sim_s,
        now_wall_s,
        target_level=None,
    ):
        """Re-evaluate and return both stream ages from the caller's clocks.

        Clock authority: every arrival is recorded on time.monotonic(). A
        caller-supplied now_wall_s must be that same monotonic clock, while
        now_sim_s is the source/estimator clock of the ingested stamps. The
        two clocks are separate and are never substituted for each other.

        Every call re-derives the ages; no cached now and no cached age is
        reused. The cloud stream reference is the target level's own last
        accepted observation (source stamp, arrival and ingestion sim age),
        falling back to the accumulator-wide cloud reference only when this
        level has none, so fresh data on another level cannot make this level
        look fresh. When the caller passes no now_wall_s the recorded arrival
        is compared with time.monotonic(). When it passes no now_sim_s the
        recorded ingestion sim age is reported, because this process has no
        authoritative source clock. A present but non-finite now is not
        clipped to a number: the affected age becomes None and the snapshot
        fails closed with clock_invalid.

        Returns ((pose_sim_age, pose_wall_age), (cloud_sim_age, cloud_wall_age),
        regressions, freshness_facts). The cloud tuple is always returned, so
        every snapshot - including one with no caller now - re-evaluates the
        cloud stream instead of skipping it.
        """
        now_sim_supplied = now_sim_s is not None
        now_wall_supplied = now_wall_s is not None
        now_sim = _optional_finite_float(now_sim_s, "now_sim_s")
        now_wall = _optional_finite_float(now_wall_s, "now_wall_s")
        regressions = []
        if now_sim_supplied and now_sim is None:
            regressions.append(REASON_CLOCK_INVALID)
        if (
            now_wall_supplied
            and now_wall is None
            and REASON_CLOCK_INVALID not in regressions
        ):
            regressions.append(REASON_CLOCK_INVALID)
        observation = (
            self._level_observations.get(target_level)
            if target_level is not None
            else None
        )
        level_sim_ref = (
            None if observation is None else observation.get("cloud_stamp_s")
        )
        level_wall_ref = (
            None if observation is None else observation.get("cloud_arrival_wall_s")
        )
        level_recorded_sim_age = (
            None if observation is None else observation.get("cloud_sim_age_s")
        )
        if level_sim_ref is None:
            level_sim_ref = self._last_valid_cloud_sim_s
        if level_wall_ref is None:
            level_wall_ref = self._last_valid_cloud_wall_s
        if now_sim_supplied:
            pose_sim_age = (
                None
                if (now_sim is None or self._pose_stream_sim_s is None)
                else now_sim - float(self._pose_stream_sim_s)
            )
        elif sim_age_s is not None:
            pose_sim_age = _optional_finite_float(sim_age_s, "sim_age_s")
            if pose_sim_age is None:
                regressions.append(REASON_POSE_AGE_INVALID)
        elif observation is not None:
            pose_sim_age = (
                None
                if level_recorded_sim_age is None
                else float(level_recorded_sim_age)
            )
        else:
            pose_sim_age = self._last_ages[0]
        if now_wall_supplied:
            pose_wall_age = (
                None
                if (now_wall is None or self._pose_stream_wall_s is None)
                else now_wall - float(self._pose_stream_wall_s)
            )
        elif wall_age_s is not None:
            pose_wall_age = _optional_finite_float(wall_age_s, "wall_age_s")
            if pose_wall_age is None:
                regressions.append(REASON_POSE_AGE_INVALID)
        elif self._pose_stream_wall_s is not None:
            pose_wall_age = time.monotonic() - float(self._pose_stream_wall_s)
        elif self._pose_stream_wall_invalid:
            pose_wall_age = None
            if REASON_POSE_AGE_INVALID not in regressions:
                regressions.append(REASON_POSE_AGE_INVALID)
        else:
            pose_wall_age = self._last_ages[1]
        # Cloud stream ages: always resolved, independent of the caller now.
        if now_sim_supplied:
            cloud_sim_age = (
                None
                if (now_sim is None or level_sim_ref is None)
                else now_sim - float(level_sim_ref)
            )
        elif level_recorded_sim_age is not None:
            cloud_sim_age = float(level_recorded_sim_age)
        else:
            cloud_sim_age = None
        if now_wall_supplied:
            cloud_wall_age = (
                None
                if (now_wall is None or level_wall_ref is None)
                else now_wall - float(level_wall_ref)
            )
        elif level_wall_ref is not None:
            cloud_wall_age = time.monotonic() - float(level_wall_ref)
        else:
            cloud_wall_age = None
        cloud_ages = (cloud_sim_age, cloud_wall_age)
        if now_sim is not None:
            if (
                self._last_snapshot_sim_now_s is not None
                and now_sim < self._last_snapshot_sim_now_s
            ):
                regressions.append(REASON_SIM_CLOCK_REGRESSION)
            else:
                self._last_snapshot_sim_now_s = now_sim
        if now_wall is not None:
            if (
                self._last_snapshot_wall_now_s is not None
                and now_wall < self._last_snapshot_wall_now_s
            ):
                regressions.append(REASON_WALL_CLOCK_REGRESSION)
            else:
                self._last_snapshot_wall_now_s = now_wall
        freshness = {
            "now_sim_s": _round(now_sim),
            "now_wall_s": _round(now_wall),
            "now_source": (
                "caller"
                if (now_sim_supplied or now_wall_supplied)
                else "recorded_arrival"
            ),
            "pose_reference_sim_s": _round(self._pose_stream_sim_s),
            "pose_reference_wall_s": _round(self._pose_stream_wall_s),
            "cloud_reference_sim_s": _round(level_sim_ref),
            "cloud_reference_wall_s": _round(level_wall_ref),
            "level_sim_age_s": _round(level_recorded_sim_age),
            "target_level": None if target_level is None else int(target_level),
            "level_pose_source": (
                None if observation is None else observation.get("pose_source")
            ),
            "level_cloud_source": (
                None if observation is None else observation.get("cloud_source")
            ),
            "pose_sim_age_s": _round(pose_sim_age),
            "pose_wall_age_s": _round(pose_wall_age),
            "cloud_sim_age_s": _round(cloud_sim_age),
            "cloud_wall_age_s": _round(cloud_wall_age),
            "regressions": list(regressions),
        }
        return (pose_sim_age, pose_wall_age), cloud_ages, regressions, freshness

    @staticmethod
    def _snapshot_freshness(freshness, gates, reasons, cloud_ages):
        """Combine the resolved ages with the gate verdict into JSON facts."""
        facts = dict(freshness) if freshness is not None else {}
        stale_reasons = [
            reason
            for reason in reasons
            if reason
            in (
                "pose_age_unknown",
                "stale_pose_sim_age",
                "stale_pose_wall_age",
                REASON_STALE_CLOUD_SIM_AGE,
                REASON_STALE_CLOUD_WALL_AGE,
                REASON_CLOUD_AGE_UNKNOWN,
                REASON_CLOUD_AGE_UNEVALUATED,
                REASON_CLOUD_AGE_INVALID,
                REASON_POSE_AGE_INVALID,
                REASON_CLOCK_INVALID,
                REASON_SIM_CLOCK_REGRESSION,
                REASON_WALL_CLOCK_REGRESSION,
            )
        ]
        cloud_evaluated = cloud_ages is not None and (
            cloud_ages[0] is not None or cloud_ages[1] is not None
        )
        cloud_complete = (
            cloud_ages is not None
            and cloud_ages[0] is not None
            and cloud_ages[1] is not None
            and math.isfinite(float(cloud_ages[0]))
            and math.isfinite(float(cloud_ages[1]))
        )
        # cloud_age_evaluated says the cloud stream was actually re-evaluated
        # (and at least one of its ages is available); cloud_age_complete says
        # both its source and arrival ages are available. Every snapshot now
        # evaluates the cloud stream, including one with no caller now.
        facts["cloud_age_evaluated"] = bool(cloud_evaluated)
        facts["cloud_age_complete"] = bool(cloud_complete)
        facts["pose_fresh"] = bool(gates.get("pose_fresh", False))
        facts["stale"] = not facts["pose_fresh"]
        facts["stale_reasons"] = stale_reasons
        return facts

    def _empty_snapshot(
        self,
        *,
        pose,
        ages,
        note,
        cloud_ages=None,
        regressions=(),
        freshness=None,
        target_level=None,
    ):
        level_match = self._last_level_match
        level_available = bool(
            level_match is not None
            and level_match.level_index is not None
            and not level_match.ambiguous
        )
        gates, reasons = self._gate_state(
            ages=ages,
            level_match=level_match,
            pairing=self._last_pairing,
            extrinsic_ok=self.extrinsic is not None,
            point_count=0,
            level_available=level_available,
            cloud_ages=cloud_ages,
        )
        for reason in regressions:
            if reason not in reasons:
                reasons.append(reason)
        if regressions:
            gates["pose_fresh"] = False
        if "no_map" not in reasons:
            reasons.insert(0, "no_map")
        for reason in self._last_reasons:
            if reason not in reasons:
                reasons.append(reason)
        evidence = None
        if target_level is not None:
            evidence = self._level_floor_evidence.get(target_level)
        elif level_match is not None and level_match.level_index is not None:
            evidence = self._level_floor_evidence.get(level_match.level_index)
        floor_evidence = self._floor_evidence_receipt(evidence)
        if not floor_evidence["ok"] and floor_evidence["reason"] not in reasons:
            reasons.append(floor_evidence["reason"])
        status_level = target_level
        if status_level is None and level_match is not None:
            status_level = level_match.level_index
        status = (
            None
            if status_level is None
            else self._level_frame_status.get(status_level)
        )
        latest_frame_accepted = None if status is None else bool(status["accepted"])
        latest_frame_reasons = [] if status is None else list(status["reasons"])
        if latest_frame_accepted is False:
            for reason in latest_frame_reasons:
                if reason not in reasons:
                    reasons.append(reason)
            if REASON_LATEST_FRAME_REFUSED not in reasons:
                reasons.append(REASON_LATEST_FRAME_REFUSED)
        freshness_facts = self._snapshot_freshness(
            freshness, gates, reasons, cloud_ages
        )
        freshness_facts["latest_frame_accepted"] = latest_frame_accepted
        freshness_facts["latest_frame_reasons"] = latest_frame_reasons
        extrinsic = self.extrinsic
        return {
            "schema_version": SCHEMA_VERSION,
            "frames": {
                "sensor": extrinsic.sensor_frame if extrinsic else DEFAULT_SENSOR_FRAME,
                "base": extrinsic.base_frame if extrinsic else DEFAULT_BASE_FRAME,
                "map": self.map_frame,
            },
            "sources": {
                "pose_source": self._last_pose_source,
                "cloud_source": self._last_cloud_source,
            },
            "stamps": dict(self._last_stamps),
            "level_z_m": None,
            "floor_offset_m": None,
            "floor_z_m": None,
            "floor_z_source": None,
            "observed_ground_quantile_m": None,
            "resolution_m": self.resolution_m,
            "occupied_cells": 0,
            "free_cells": 0,
            "unknown_estimate_area_m2": 0.0,
            "coverage_area_m2": 0.0,
            "frontier": {
                "cells": [],
                "cell_indices": [],
                "count": 0,
                "returned_cells": 0,
                "min_distance_m": None,
                "actionable": False,
                "reasons": reasons,
            },
            "measured_path_length_m": _round(self._path_length_m),
            "path_length_is_not_coverage": True,
            "snapshot_is_accumulated_map": bool(self._accepted_frames > 1),
            "ground_truth_used": False,
            "extrinsic_sha256": extrinsic.sha256 if extrinsic else None,
            "note": note or DEFAULT_NOTE,
            "point_count": 0,
            "level_point_count": 0,
            "accumulated_points": int(self._accepted_points),
            "accumulated_frames": int(self._accepted_frames),
            "level_index": None,
            "gates": gates,
            "floor_evidence": floor_evidence,
            "floor_evidence_ok": bool(floor_evidence["ok"]),
            "latest_frame_accepted": latest_frame_accepted,
            "latest_frame_reasons": latest_frame_reasons,
            "level_stale": True,
            "snapshot_freshness": freshness_facts,
            "pose_ages": {
                "sim_s": _round(ages[0]),
                "wall_s": _round(ages[1]),
            },
            "declared_cloud_frame": self._last_declared_cloud_frame,
            "pairing": (
                None if self._last_pairing is None else self._last_pairing.as_dict()
            ),
            "unknown_estimate_definition": UNKNOWN_ESTIMATE_DEFINITION,
            "levels": self.level_summary(),
            "snapshot_kind": "empty_refusal",
        }

    def snapshot(
        self,
        level=None,
        *,
        pose=None,
        sim_age_s=None,
        wall_age_s=None,
        frontier_limit=None,
        note=None,
        now_sim_s=None,
        now_wall_s=None,
    ):
        """Return the JSON snapshot of one level (or a no-map refusal).

        pose defaults to the most recent measured frame.

        Freshness is re-evaluated on every call. now_sim_s is the current
        source sim time and now_wall_s the current arrival monotonic time; they
        are separate clocks and each age is now minus the reference stamp of
        that clock, so no previous now and no previous age is reused. A caller
        that passes a later now therefore turns the snapshot stale even if it
        repeats nothing else. When no wall now is passed the wall age is still
        re-evaluated against the arrival monotonic time recorded at ingestion;
        when no sim now is passed the ingested sim age is reported because the
        process has no authoritative source clock. sim_age_s / wall_age_s are
        the legacy explicit ingestion ages and are used only when the
        corresponding now is not passed.

        Clock authority (also for the no-argument path): arrivals are recorded
        on time.monotonic(); a caller now_wall_s must be that same clock and
        now_sim_s is the source clock of the ingested stamps. Both streams are
        re-evaluated on every call. With no caller now the recorded cloud
        arrival is compared with time.monotonic() and the target level's own
        recorded ingestion sim age is reported. If a stream age cannot be
        evaluated (missing arrival, non-finite now) the snapshot is not
        actionable with an explicit reason.

        A level whose last frame had no credible ground evidence, whose latest
        frame was refused, or whose input streams are stale, is returned with
        actionable=False and the explicit reason in frontier.reasons; the
        frontier cells already observed are still listed so the operator can
        see the map and the refusal.
        """
        target_level = level
        if target_level is None and self._last_level_match is not None:
            target_level = self._last_level_match.level_index
        if target_level is None:
            for index in sorted(self._level_z, key=self._level_z.get):
                target_level = index
        ages, cloud_ages, regressions, freshness = self._resolve_snapshot_ages(
            sim_age_s=sim_age_s,
            wall_age_s=wall_age_s,
            now_sim_s=now_sim_s,
            now_wall_s=now_wall_s,
            target_level=target_level,
        )
        snapshot_pose = None
        if pose is not None:
            snapshot_pose = _as_transform(pose, "pose")
        elif self._last_pose is not None:
            snapshot_pose = np.array(self._last_pose, dtype=float, copy=True)
        grid = self._grids.get(target_level) if target_level is not None else None
        level_z = self._level_z.get(target_level) if target_level is not None else None
        if grid is None or level_z is None:
            return self._empty_snapshot(
                pose=snapshot_pose,
                ages=ages,
                note=note,
                cloud_ages=cloud_ages,
                regressions=regressions,
                freshness=freshness,
                target_level=target_level,
            )
        gates, reasons = self._gate_state(
            ages=ages,
            level_match=self._last_level_match,
            pairing=self._last_pairing,
            extrinsic_ok=self.extrinsic is not None,
            point_count=self._level_point_counts.get(target_level, 0),
            level_available=True,
            cloud_ages=cloud_ages,
        )
        for reason in regressions:
            if reason not in reasons:
                reasons.append(reason)
        if regressions:
            gates["pose_fresh"] = False
        # Only the target level's own evidence is relevant here; the reasons of
        # a frame that resolved to another level must not leak into this level's
        # snapshot (the empty snapshot still reports the last refusal reasons).
        floor_evidence = self._floor_evidence_receipt(
            self._level_floor_evidence.get(target_level)
        )
        floor_ok = bool(floor_evidence["ok"])
        if not floor_ok and floor_evidence["reason"] not in reasons:
            reasons.append(floor_evidence["reason"])
        # Map geometry and *current* actionability are separate: a refused
        # latest frame for this level keeps the old cells but must not leave
        # the level actionable on the strength of an earlier accepted frame.
        status = self._level_frame_status.get(target_level)
        latest_frame_accepted = None if status is None else bool(status["accepted"])
        latest_frame_reasons = [] if status is None else list(status["reasons"])
        if latest_frame_accepted is False:
            for reason in latest_frame_reasons:
                if reason not in reasons:
                    reasons.append(reason)
            if REASON_LATEST_FRAME_REFUSED not in reasons:
                reasons.append(REASON_LATEST_FRAME_REFUSED)
        freshness_facts = self._snapshot_freshness(
            freshness, gates, reasons, cloud_ages
        )
        freshness_facts["latest_frame_accepted"] = latest_frame_accepted
        freshness_facts["latest_frame_reasons"] = latest_frame_reasons
        if self._untrusted_reason is not None:
            reasons.append(REASON_UNTRUSTED_GENERATION)
        actionable = (
            all(gates.values())
            and floor_ok
            and latest_frame_accepted is not False
            and self._untrusted_reason is None
        )
        pose_xy = (
            (float(snapshot_pose[0, 3]), float(snapshot_pose[1, 3]))
            if snapshot_pose is not None
            else (0.0, 0.0)
        )
        frontier_cells = grid.frontier(pose_xy)
        limit = None if frontier_limit is None else max(0, int(frontier_limit))
        returned = frontier_cells if limit is None else frontier_cells[:limit]
        resolution = self.resolution_m
        distances = [
            math.hypot(
                (ix + 0.5) * resolution - pose_xy[0],
                (iy + 0.5) * resolution - pose_xy[1],
            )
            for ix, iy in returned
        ]
        occupied, free = grid.counts()
        sample = self._z_samples.get(target_level)
        observed_quantile = (
            float(np.quantile(np.asarray(sample, dtype=float), self.floor_quantile))
            if sample
            else None
        )
        established_floor = self._level_floor_z.get(target_level)
        if established_floor is not None:
            floor_z = float(established_floor)
            floor_z_source = "established_level_anchor"
        elif observed_quantile is not None:
            floor_z = observed_quantile
            floor_z_source = "observed_ground_quantile_no_anchor"
        else:
            floor_z = None
            floor_z_source = None
        floor_offset = None if floor_z is None else floor_z - float(level_z)
        extrinsic = self.extrinsic
        return {
            "schema_version": SCHEMA_VERSION,
            "frames": {
                "sensor": extrinsic.sensor_frame if extrinsic else DEFAULT_SENSOR_FRAME,
                "base": extrinsic.base_frame if extrinsic else DEFAULT_BASE_FRAME,
                "map": self.map_frame,
            },
            "sources": {
                "pose_source": self._last_pose_source,
                "cloud_source": self._last_cloud_source,
            },
            "stamps": dict(self._last_stamps),
            "level_z_m": _round(level_z),
            "floor_offset_m": _round(floor_offset),
            "floor_z_m": _round(floor_z),
            "floor_z_source": floor_z_source,
            "observed_ground_quantile_m": _round(observed_quantile),
            "resolution_m": resolution,
            "occupied_cells": int(occupied),
            "free_cells": int(free),
            "unknown_estimate_area_m2": _round(grid.unknown_estimate_area_m2()),
            "coverage_area_m2": _round((occupied + free) * resolution ** 2),
            "frontier": {
                "cells": [
                    [
                        _round((ix + 0.5) * resolution),
                        _round((iy + 0.5) * resolution),
                    ]
                    for ix, iy in returned
                ],
                "cell_indices": [[int(ix), int(iy)] for ix, iy in returned],
                "count": len(frontier_cells),
                "returned_cells": len(returned),
                "min_distance_m": _round(distances[0]) if distances else None,
                "actionable": bool(actionable),
                "reasons": list(reasons),
            },
            "measured_path_length_m": _round(self._path_length_m),
            "path_length_is_not_coverage": True,
            "snapshot_is_accumulated_map": bool(self._accepted_frames > 1),
            "ground_truth_used": False,
            "extrinsic_sha256": extrinsic.sha256 if extrinsic else None,
            "note": note or DEFAULT_NOTE,
            "declared_cloud_frame": self._last_declared_cloud_frame,
            "point_count": int(self._last_point_count),
            "level_point_count": int(
                self._level_point_counts.get(target_level, 0)
            ),
            "accumulated_points": int(self._accepted_points),
            "accumulated_frames": int(self._accepted_frames),
            "level_index": int(target_level),
            "gates": gates,
            "floor_evidence": floor_evidence,
            "floor_evidence_ok": floor_ok,
            "latest_frame_accepted": latest_frame_accepted,
            "latest_frame_reasons": latest_frame_reasons,
            "level_stale": bool(not actionable),
            "snapshot_freshness": freshness_facts,
            "pose_ages": {"sim_s": _round(ages[0]), "wall_s": _round(ages[1])},
            "pairing": (
                None if self._last_pairing is None else self._last_pairing.as_dict()
            ),
            "unknown_estimate_definition": UNKNOWN_ESTIMATE_DEFINITION,
            "levels": self.level_summary(),
            "snapshot_kind": "accumulated" if self._accepted_frames > 1 else "single_frame",
        }

    def to_json(self, level=None, **kwargs):
        """Return the JSON string of one snapshot (convenience for receipts)."""
        return json.dumps(self.snapshot(level, **kwargs), sort_keys=True)


def build_map_snapshot(
    points,
    *,
    frame,
    extrinsic,
    cloud_stamp_s,
    pose=None,
    pose_stamp_s=None,
    sim_age_s=None,
    wall_age_s=None,
    resolution_m=DEFAULT_RESOLUTION_M,
    level_tracker=None,
    min_points=DEFAULT_MIN_POINTS,
    max_range_m=DEFAULT_MAX_RANGE_M,
    max_sensor_range_m=DEFAULT_MAX_SENSOR_RANGE_M,
    floor_quantile=DEFAULT_FLOOR_QUANTILE,
    max_height_m=DEFAULT_MAX_HEIGHT_M,
    free_mode=DEFAULT_FREE_MODE,
    pose_source="lio_estimate",
    cloud_source="depth",
    pose_pairer=None,
    stand_proof_z_m=None,
    map_frame=DEFAULT_MAP_FRAME,
    frontier_limit=None,
    snapshot_is_accumulated_map=None,
    note=None,
):
    """Build one operator-side map snapshot from one measured point cloud.

    This is the one-shot path for the operator: validate the explicit
    sensor->base extrinsic, pair the cloud stamp with a measured pose, resolve
    the measured level, estimate that level's floor, accumulate occupied/free
    cells and return the frontier with its actionable gates. Missing or
    invalid extrinsic raises ValueError before any geometry is used; a failed
    freshness/pairing/level/point gate returns the snapshot with
    frontier.actionable=False and the gate reasons.

    snapshot_is_accumulated_map defaults to False because this call only sees
    one frame; a caller that accumulates itself may pass True explicitly.
    """
    from .accumulator import OccupancyAccumulator

    sensor_to_base = _as_extrinsic(extrinsic)
    accumulator = OccupancyAccumulator(
        extrinsic=sensor_to_base,
        resolution_m=resolution_m,
        level_tracker=level_tracker,
        min_points=min_points,
        max_range_m=max_range_m,
        max_sensor_range_m=max_sensor_range_m,
        floor_quantile=floor_quantile,
        max_height_m=max_height_m,
        free_mode=free_mode,
        map_frame=map_frame,
    )
    accumulator.add_frame(
        points,
        frame=frame,
        cloud_stamp_s=cloud_stamp_s,
        pose=pose,
        pose_stamp_s=pose_stamp_s,
        sim_age_s=sim_age_s,
        wall_age_s=wall_age_s,
        pose_source=pose_source,
        cloud_source=cloud_source,
        pose_pairer=pose_pairer,
        stand_proof_z_m=stand_proof_z_m,
        note=note,
    )
    snapshot = accumulator.snapshot(frontier_limit=frontier_limit, note=note)
    snapshot["declared_cloud_frame"] = _frame_name(frame)
    if snapshot_is_accumulated_map is not None:
        snapshot["snapshot_is_accumulated_map"] = bool(snapshot_is_accumulated_map)
    return snapshot
