from __future__ import annotations

from dataclasses import asdict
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
    finite_float,
    frame_name,
    optional_finite_float,
    rounded,
)
from embodied_navigation.planning.reachability import PlanningTarget, assess_targets

from .poses import as_extrinsic, as_transform


class OccupancySnapshotView:
    """按层生成占据快照，并重算地面证据和数据新鲜度。"""

    @staticmethod
    def planner_level_receipt(view, grid, heights, start, departure_ns, pose_source, cloud_source,
                              floor_only, frontier_limit):
        """展示已观测自由区，各前沿站位的里程与净空由同一支撑图报价。"""
        cells = grid.frontier(start[:2])
        selected = cells if frontier_limit is None else cells[:max(0, int(frontier_limit))]
        targets = []
        for ix, iy in selected:
            xy = (ix, iy)
            stance = (*grid.center_of(ix, iy), heights[xy]) if xy in heights else None
            targets.append(PlanningTarget(f"frontier_{ix}_{iy}", "Frontier",
                                          candidates_xyz=(stance,) if stance else ()))
        quotes = assess_targets(view, start, targets, view.profile, departure_ns) if targets else ()
        occupied, free = grid.counts()
        return {
            "map_frame": view.frame_id, "clock_id": view.clock_id, "snapshot_key": asdict(view.key),
            "stamps": {"map_as_of_ns": view.key.as_of_ns, "pose_ns": departure_ns},
            "sources": {"pose_source": pose_source, "cloud_source": cloud_source},
            "free_space_policy": "floor_endpoints" if floor_only else "measured_voxels_and_support",
            "resolution_m": grid.resolution_m, "grid_origin_xy": grid.origin_xy,
            "occupied_cells": occupied, "free_cells": free, "observed_support_cells": len(heights),
            "ground_truth_used": False,
            "frontier": {"cells": [grid.center_of(*cell) for cell in selected],
                         "cell_indices": selected, "count": len(cells), "returned_cells": len(selected),
                         "actionable": any(q.status == "reachable" for q in quotes),
                         "assessments": [asdict(q) for q in quotes]},
        }

    # 地面证据判定。

    def _assess_floor_evidence(
        self, level_index, ground_points, base_z, stand_proof_z_m=None
    ):
        """依据支撑面样本、已有地面和站立高度，判定本帧的地面证据。"""
        proof = (
            None
            if stand_proof_z_m is None
            else finite_float(stand_proof_z_m, "stand_proof_z_m")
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
            # 少量离散回波不能证明存在支撑面。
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
                # 候选高度接近旧地面，但支撑带超出旧自由区，可能来自台阶边缘。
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
                # 缺少已有地面或站立高度证明时，基座到候选面的距离至少为两倍障碍净空。
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            span_x = evidence["support_span_x_m"] or 0.0
            span_y = evidence["support_span_y_m"] or 0.0
            if min(span_x, span_y) < MIN_GROUND_SUPPORT_SPAN_M:
                # 狭长边缘不足以证明机体站在已观测的地面上。
                evidence["reason"] = REASON_FLOOR_EVIDENCE_UNCONFIRMED
                return evidence
            route = "measured_standoff_and_extent"
        evidence["ok"] = True
        evidence["reason"] = None
        # 以可信锚点为分类基准，单帧低分位数不能移动已确定的自由带。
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
        """将地面判断转换为可序列化的证据回执。"""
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
            "candidate_floor_z_m": rounded(evidence.get("candidate_floor_z_m")),
            "floor_z_m": rounded(evidence.get("floor_z_m")),
            "established_floor_z_m": rounded(evidence.get("established_floor_z_m")),
            "measured_base_z_m": rounded(evidence.get("measured_base_z_m")),
            "support_points": int(evidence.get("support_points", 0)),
            "min_support_points": int(MIN_GROUND_SUPPORT_POINTS),
            "consistency_m": float(GROUND_FLOOR_CONSISTENCY_M),
            "points_below_base": int(evidence.get("points_below_base", 0)),
            "standoff_m": rounded(evidence.get("standoff_m")),
            "min_standoff_m": float(MIN_BODY_SUPPORT_STANDOFF_M),
            "support_span_x_m": rounded(evidence.get("support_span_x_m")),
            "support_span_y_m": rounded(evidence.get("support_span_y_m")),
            "min_support_span_m": float(MIN_GROUND_SUPPORT_SPAN_M),
            "support_points_in_established_free_band": int(
                evidence.get("support_points_in_established_free_band", 0)
            ),
            "stand_proof_z_m": rounded(evidence.get("stand_proof_z_m")),
            "stand_proof_consistency_m": float(STAND_PROOF_CONSISTENCY_M),
            "evidence_route": evidence.get("evidence_route"),
        }

    # 按流重算新鲜度。

    def _resolve_snapshot_ages(
        self,
        *,
        sim_age_s,
        wall_age_s,
        now_sim_s,
        now_wall_s,
        target_level=None,
    ):
        """按调用方给出的时钟独立重算位姿流、点云流的源时间及到达年龄。"""
        now_sim_supplied = now_sim_s is not None
        now_wall_supplied = now_wall_s is not None
        now_sim = optional_finite_float(now_sim_s, "now_sim_s")
        now_wall = optional_finite_float(now_wall_s, "now_wall_s")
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
            pose_sim_age = optional_finite_float(sim_age_s, "sim_age_s")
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
            pose_wall_age = optional_finite_float(wall_age_s, "wall_age_s")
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
        # 独立计算点云流年龄。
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
            "now_sim_s": rounded(now_sim),
            "now_wall_s": rounded(now_wall),
            "now_source": (
                "caller"
                if (now_sim_supplied or now_wall_supplied)
                else "recorded_arrival"
            ),
            "pose_reference_sim_s": rounded(self._pose_stream_sim_s),
            "pose_reference_wall_s": rounded(self._pose_stream_wall_s),
            "cloud_reference_sim_s": rounded(level_sim_ref),
            "cloud_reference_wall_s": rounded(level_wall_ref),
            "level_sim_age_s": rounded(level_recorded_sim_age),
            "target_level": None if target_level is None else int(target_level),
            "level_pose_source": (
                None if observation is None else observation.get("pose_source")
            ),
            "level_cloud_source": (
                None if observation is None else observation.get("cloud_source")
            ),
            "pose_sim_age_s": rounded(pose_sim_age),
            "pose_wall_age_s": rounded(pose_wall_age),
            "cloud_sim_age_s": rounded(cloud_sim_age),
            "cloud_wall_age_s": rounded(cloud_wall_age),
            "regressions": list(regressions),
        }
        return (pose_sim_age, pose_wall_age), cloud_ages, regressions, freshness

    @staticmethod
    def _snapshot_freshness(freshness, gates, reasons, cloud_ages):
        """将数据年龄、准入结果与理由写入回执。"""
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
        # 分别记录至少一种年龄可用和两种年龄都可用。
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
            "measured_path_length_m": rounded(self._path_length_m),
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
                "sim_s": rounded(ages[0]),
                "wall_s": rounded(ages[1]),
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
        """生成单层占据与前沿快照，记录拒绝原因和当前可执行性。"""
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
            snapshot_pose = as_transform(pose, "pose")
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
        # 仅使用本层证据，其他层的拒绝理由不能影响当前快照。
        floor_evidence = self._floor_evidence_receipt(
            self._level_floor_evidence.get(target_level)
        )
        floor_ok = bool(floor_evidence["ok"])
        if not floor_ok and floor_evidence["reason"] not in reasons:
            reasons.append(floor_evidence["reason"])
        # 保留已有几何，但新近拒绝的帧会使本层前沿暂不可执行。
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
            "level_z_m": rounded(level_z),
            "floor_offset_m": rounded(floor_offset),
            "floor_z_m": rounded(floor_z),
            "floor_z_source": floor_z_source,
            "observed_ground_quantile_m": rounded(observed_quantile),
            "resolution_m": resolution,
            "occupied_cells": int(occupied),
            "free_cells": int(free),
            "unknown_estimate_area_m2": rounded(grid.unknown_estimate_area_m2()),
            "coverage_area_m2": rounded((occupied + free) * resolution ** 2),
            "frontier": {
                "cells": [
                    [
                        rounded((ix + 0.5) * resolution),
                        rounded((iy + 0.5) * resolution),
                    ]
                    for ix, iy in returned
                ],
                "cell_indices": [[int(ix), int(iy)] for ix, iy in returned],
                "count": len(frontier_cells),
                "returned_cells": len(returned),
                "min_distance_m": rounded(distances[0]) if distances else None,
                "actionable": bool(actionable),
                "reasons": list(reasons),
            },
            "measured_path_length_m": rounded(self._path_length_m),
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
            "pose_ages": {"sim_s": rounded(ages[0]), "wall_s": rounded(ages[1])},
            "pairing": (
                None if self._last_pairing is None else self._last_pairing.as_dict()
            ),
            "unknown_estimate_definition": UNKNOWN_ESTIMATE_DEFINITION,
            "levels": self.level_summary(),
            "snapshot_kind": "accumulated" if self._accepted_frames > 1 else "single_frame",
        }

    def to_json(self, level=None, **kwargs):
        """以 JSON 返回快照。"""
        return json.dumps(self.snapshot(level, **kwargs), sort_keys=True)
