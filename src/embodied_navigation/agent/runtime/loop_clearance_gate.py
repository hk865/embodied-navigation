"""Body-frame loop-closure clearance gate and 4D pre-STOP geometric validator (L7 runtime).

Pure CPU module (NumPy / stdlib / ``common.geometry`` only; zero lower-layer domain
imports so ``agent/runtime/`` stays strictly task- and environment-agnostic).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.geometry import wrap_angle

LOOP_CLEARANCE_GATE_SCHEMA = "embodied_navigation.loop_clearance_gate.v1"


def pose_from_xyz_yaw(xyz: Sequence[float], yaw_rad: float = 0.0) -> np.ndarray:
    """Build a 4x4 SE(3) matrix from 3D position and planar yaw (rad)."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = float(xyz[0])
    T[1, 3] = float(xyz[1])
    T[2, 3] = float(xyz[2])
    return T


def _validate_se3_matrix(mat: Any, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 4x4 SE(3) matrix")
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
        raise ValueError(f"{name} bottom row must be [0, 0, 0, 1]")
    R = arr[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or float(np.linalg.det(R)) <= 0.0:
        raise ValueError(f"{name} rotation block must belong to SO(3)")
    return arr.copy()


def _invert_se3(T: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    R_T = T[:3, :3].T
    inv[:3, :3] = R_T
    inv[:3, 3] = -(R_T @ T[:3, 3])
    return inv


def _extract_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass(frozen=True)
class LoopClearanceDecision:
    """Risk-gate verdict for loop-closure body-frame goal stability and corridor clearance."""

    decision: str  # "continue" | "preempt" | "cancel"
    safe: bool
    recoverable: bool
    reason: str
    relative_translation_delta_m: float
    relative_yaw_delta_rad: float
    global_pose_shift_m: float
    post_loop_clearance_m: float | None = None
    body_goal_prev_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    body_goal_curr_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    selected_candidate_id: str | None = None
    selected_goal_xyz_m: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": LOOP_CLEARANCE_GATE_SCHEMA,
            "decision": self.decision,
            "safe": self.safe,
            "recoverable": self.recoverable,
            "reason": self.reason,
            "relative_translation_delta_m": round(self.relative_translation_delta_m, 4),
            "relative_yaw_delta_rad": round(self.relative_yaw_delta_rad, 4),
            "global_pose_shift_m": round(self.global_pose_shift_m, 4),
            "post_loop_clearance_m": (
                round(self.post_loop_clearance_m, 4)
                if self.post_loop_clearance_m is not None
                else None
            ),
            "body_goal_prev_xyz": [round(v, 4) for v in self.body_goal_prev_xyz],
            "body_goal_curr_xyz": [round(v, 4) for v in self.body_goal_curr_xyz],
            "selected_candidate_id": self.selected_candidate_id,
            "selected_goal_xyz_m": (
                [round(v, 4) for v in self.selected_goal_xyz_m]
                if self.selected_goal_xyz_m is not None
                else None
            ),
        }


class LoopClearanceGate:
    """Body-frame relative target transform & corridor clearance gate across loop closures.

    Computes:
        Y^{(k-1)} = (T_{w<-b}^{(k-1)})^{-1} T_{w<-g}^{(k-1)}
        Y^{(k)}   = (T_{w<-b}^{(k)})^{-1}   T_{w<-g}^{(k)}
    so pure global map shifts (e.g. 0.28 m loop shift) that preserve body-frame
    goal geometry and corridor clearance seamlessly emit ``continue`` without
    false waypoint cancellations, while unsafe body-frame jumps or clearance drops
    emit ``preempt`` (when a safe alternate exists) or recoverable ``cancel``.
    """

    def __init__(
        self,
        *,
        max_relative_translation_m: float = 0.25,
        max_relative_yaw_rad: float = math.radians(15.0),
        min_corridor_clearance_m: float = 0.45,
        min_alternate_goal_separation_m: float = 0.35,
    ) -> None:
        if max_relative_translation_m <= 0.0 or max_relative_yaw_rad <= 0.0 or min_corridor_clearance_m <= 0.0:
            raise ValueError("gate thresholds must be positive")
        self.max_relative_translation_m = float(max_relative_translation_m)
        self.max_relative_yaw_rad = float(max_relative_yaw_rad)
        self.min_corridor_clearance_m = float(min_corridor_clearance_m)
        self.min_alternate_goal_separation_m = float(min_alternate_goal_separation_m)

    def _pick_safe_alternate(
        self,
        *,
        alternate_candidates: Sequence[Mapping[str, Any]],
        candidate_clearances_m: Mapping[str, float] | None,
        active_goal_xyz_m: Sequence[float] | None,
        T_w_b_curr: np.ndarray,
        local_obstacles_body: Sequence[Sequence[float]] = (),
    ) -> tuple[str, tuple[float, float, float]] | None:
        T_b_w = _invert_se3(T_w_b_curr)
        for cand in alternate_candidates:
            if not isinstance(cand, Mapping) or cand.get("blacklisted"):
                continue
            cid_raw = cand.get("id")
            if not isinstance(cid_raw, str) or not cid_raw.strip():
                continue
            cid = cid_raw.strip()

            raw_goal = cand.get("goal_xyz_m")
            if isinstance(raw_goal, (list, tuple)) and len(raw_goal) == 3:
                goal = (float(raw_goal[0]), float(raw_goal[1]), float(raw_goal[2]))
            else:
                raw_xy = cand.get("xy")
                if not isinstance(raw_xy, (list, tuple)) or len(raw_xy) < 2:
                    continue
                z = float(cand.get("z", T_w_b_curr[2, 3]))
                goal = (float(raw_xy[0]), float(raw_xy[1]), z)

            if not all(math.isfinite(v) for v in goal):
                continue
            if active_goal_xyz_m is not None:
                if math.hypot(goal[0] - float(active_goal_xyz_m[0]), goal[1] - float(active_goal_xyz_m[1])) < self.min_alternate_goal_separation_m:
                    continue

            clr = None
            if candidate_clearances_m is not None and cid in candidate_clearances_m:
                clr = float(candidate_clearances_m[cid])
            elif cand.get("clearance_m") is not None:
                clr = float(cand["clearance_m"])
            if clr is not None and clr < self.min_corridor_clearance_m:
                continue

            if local_obstacles_body:
                g_body = (T_b_w[:3, :3] @ np.asarray(goal, dtype=np.float64)) + T_b_w[:3, 3]
                gx, gy = float(g_body[0]), float(g_body[1])
                seg_len2 = gx * gx + gy * gy
                blocked = False
                for obs in local_obstacles_body:
                    ox, oy = float(obs[0]), float(obs[1])
                    obs_r = float(obs[3]) if len(obs) >= 4 else 0.0
                    t = 0.0 if seg_len2 <= 1e-12 else max(0.0, min(1.0, (ox * gx + oy * gy) / seg_len2))
                    dist = math.hypot(ox - t * gx, oy - t * gy) - obs_r
                    if dist < self.min_corridor_clearance_m:
                        blocked = True
                        break
                if blocked:
                    continue

            return cid, goal
        return None

    def evaluate(
        self,
        *,
        T_w_b_prev: np.ndarray,
        T_w_g_prev: np.ndarray,
        T_w_b_curr: np.ndarray,
        T_w_g_curr: np.ndarray,
        post_loop_clearance_m: float | None = None,
        alternate_candidates: Sequence[Mapping[str, Any]] = (),
        candidate_clearances_m: Mapping[str, float] | None = None,
        active_goal_xyz_m: Sequence[float] | None = None,
        local_obstacles_body: Sequence[Sequence[float]] = (),
    ) -> LoopClearanceDecision:
        """Evaluate body-frame goal transform stability and post-loop corridor clearance."""
        try:
            Twb0 = _validate_se3_matrix(T_w_b_prev, "T_w_b_prev")
            Twg0 = _validate_se3_matrix(T_w_g_prev, "T_w_g_prev")
            Twb1 = _validate_se3_matrix(T_w_b_curr, "T_w_b_curr")
            Twg1 = _validate_se3_matrix(T_w_g_curr, "T_w_g_curr")
        except ValueError as exc:
            return LoopClearanceDecision(
                decision="cancel",
                safe=False,
                recoverable=True,
                reason=f"invalid_se3_pose:{exc}",
                relative_translation_delta_m=float("inf"),
                relative_yaw_delta_rad=math.pi,
                global_pose_shift_m=0.0,
                post_loop_clearance_m=post_loop_clearance_m,
            )

        Y_prev = _invert_se3(Twb0) @ Twg0
        Y_curr = _invert_se3(Twb1) @ Twg1

        rel_trans_delta_m = float(np.linalg.norm(Y_curr[:3, 3] - Y_prev[:3, 3]))
        delta_Y = _invert_se3(Y_prev) @ Y_curr
        rel_yaw_delta_rad = abs(wrap_angle(math.atan2(float(delta_Y[1, 0]), float(delta_Y[0, 0]))))
        global_shift_m = float(np.linalg.norm(Twb1[:3, 3] - Twb0[:3, 3]))

        clr_val = float(post_loop_clearance_m) if post_loop_clearance_m is not None else None
        if clr_val is not None and not math.isfinite(clr_val):
            clr_val = 0.0

        trans_ok = rel_trans_delta_m <= self.max_relative_translation_m
        yaw_ok = rel_yaw_delta_rad <= self.max_relative_yaw_rad
        clr_ok = clr_val is None or clr_val >= self.min_corridor_clearance_m

        if trans_ok and yaw_ok and clr_ok:
            return LoopClearanceDecision(
                decision="continue",
                safe=True,
                recoverable=True,
                reason="body_relative_goal_safe",
                relative_translation_delta_m=rel_trans_delta_m,
                relative_yaw_delta_rad=rel_yaw_delta_rad,
                global_pose_shift_m=global_shift_m,
                post_loop_clearance_m=clr_val,
                body_goal_prev_xyz=(float(Y_prev[0, 3]), float(Y_prev[1, 3]), float(Y_prev[2, 3])),
                body_goal_curr_xyz=(float(Y_curr[0, 3]), float(Y_curr[1, 3]), float(Y_curr[2, 3])),
            )

        reasons: list[str] = []
        if not clr_ok:
            reasons.append(f"clearance_below_threshold:{clr_val:.2f}m<{self.min_corridor_clearance_m:.2f}m")
        if not trans_ok:
            reasons.append(f"relative_trans_jump:{rel_trans_delta_m:.2f}m>{self.max_relative_translation_m:.2f}m")
        if not yaw_ok:
            reasons.append(f"relative_yaw_jump:{rel_yaw_delta_rad:.3f}rad>{self.max_relative_yaw_rad:.3f}rad")
        reason_str = "|".join(reasons)

        alt = self._pick_safe_alternate(
            alternate_candidates=alternate_candidates,
            candidate_clearances_m=candidate_clearances_m,
            active_goal_xyz_m=active_goal_xyz_m,
            T_w_b_curr=Twb1,
            local_obstacles_body=local_obstacles_body,
        )
        if alt is not None:
            alt_id, alt_goal = alt
            return LoopClearanceDecision(
                decision="preempt",
                safe=False,
                recoverable=True,
                reason=reason_str,
                relative_translation_delta_m=rel_trans_delta_m,
                relative_yaw_delta_rad=rel_yaw_delta_rad,
                global_pose_shift_m=global_shift_m,
                post_loop_clearance_m=clr_val,
                body_goal_prev_xyz=(float(Y_prev[0, 3]), float(Y_prev[1, 3]), float(Y_prev[2, 3])),
                body_goal_curr_xyz=(float(Y_curr[0, 3]), float(Y_curr[1, 3]), float(Y_curr[2, 3])),
                selected_candidate_id=alt_id,
                selected_goal_xyz_m=alt_goal,
            )

        return LoopClearanceDecision(
            decision="cancel",
            safe=False,
            recoverable=True,
            reason=reason_str,
            relative_translation_delta_m=rel_trans_delta_m,
            relative_yaw_delta_rad=rel_yaw_delta_rad,
            global_pose_shift_m=global_shift_m,
            post_loop_clearance_m=clr_val,
            body_goal_prev_xyz=(float(Y_prev[0, 3]), float(Y_prev[1, 3]), float(Y_prev[2, 3])),
            body_goal_curr_xyz=(float(Y_curr[0, 3]), float(Y_curr[1, 3]), float(Y_curr[2, 3])),
        )


@dataclass(frozen=True)
class FourDStopValidationResult:
    """Result of pre-STOP 4D memory & body-frame geometric verification."""

    allowed: bool
    reason: str
    instance_id: str | None = None
    pose_revision: int = 0
    existence_evidence: str = "unknown"
    body_distance_m: float | None = None
    in_fov: bool | None = None
    swapped_to_instance_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "instance_id": self.instance_id,
            "pose_revision": self.pose_revision,
            "existence_evidence": self.existence_evidence,
            "body_distance_m": (
                round(self.body_distance_m, 4) if self.body_distance_m is not None else None
            ),
            "in_fov": self.in_fov,
            "swapped_to_instance_id": self.swapped_to_instance_id,
            "metadata": dict(self.metadata),
        }


def validate_stop_with_4d_memory(
    *,
    instances: Sequence[Any],
    T_world_body: np.ndarray,
    expected_pose_revision: int | None = None,
    target_instance_id: str | None = None,
    target_label: str = "",
    claimed_goal_xyz_m: Sequence[float] | None = None,
    max_stop_distance_m: float = 1.8,
    max_vertical_offset_m: float = 1.5,
    horizontal_fov_rad: float = math.radians(140.0),
    require_forward_fov: bool = True,
    explicit_occluded: bool = False,
) -> FourDStopValidationResult:
    """Verify a target STOP claim against 4D causal instances under a single ``pose_revision``.

    Enforces four hard invariants before permitting ``STOP``:
    1. Target instance must NOT be ``observed_empty_at_old_pose`` (reject empty air stops).
    2. Target instance must NOT be unresolved ``pending_ambiguity``.
    3. If ``identity_swapped`` occurred, target must still point to the true disambiguated
       instance (reject stopping on a stale provisional instance ID).
    4. In body frame ``T_world_body^{-1}``, target must satisfy relative distance and
       visibility/FOV constraints under the exact ``expected_pose_revision``.
    """
    try:
        Twb = _validate_se3_matrix(T_world_body, "T_world_body")
    except ValueError as exc:
        return FourDStopValidationResult(
            allowed=False,
            reason=f"invalid_robot_pose:{exc}",
            pose_revision=int(expected_pose_revision or 0),
        )
    Tbw = _invert_se3(Twb)

    norm_target_id = (
        target_instance_id[5:]
        if isinstance(target_instance_id, str) and target_instance_id.startswith("inst:")
        else target_instance_id
    )
    norm_label = target_label.strip().lower()

    if not norm_target_id and not norm_label and claimed_goal_xyz_m is None:
        return FourDStopValidationResult(
            allowed=False,
            reason="missing_stop_target_spec",
            pose_revision=int(expected_pose_revision or 0),
        )

    def _validate_single_instance(matched_obj: Any) -> FourDStopValidationResult:
        inst_id = str(_extract_attr(matched_obj, "instance_id", ""))
        inst_rev = int(_extract_attr(matched_obj, "pose_revision", 0))
        inst_label = str(_extract_attr(matched_obj, "label", "")).strip().lower()
        existence = str(_extract_attr(matched_obj, "last_existence_evidence", "unknown"))
        wxyz = _extract_attr(matched_obj, "world_center_xyz", None)

        if expected_pose_revision is not None and inst_rev != int(expected_pose_revision):
            return FourDStopValidationResult(
                allowed=False,
                reason="pose_revision_mismatch",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if norm_label and inst_label and inst_label != norm_label:
            return FourDStopValidationResult(
                allowed=False,
                reason="target_label_mismatch",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
                metadata={"expected_label": norm_label, "actual_label": inst_label},
            )

        if existence == "observed_empty_at_old_pose":
            return FourDStopValidationResult(
                allowed=False,
                reason="observed_empty_at_old_pose",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if existence == "pending_ambiguity":
            return FourDStopValidationResult(
                allowed=False,
                reason="pending_ambiguity_unresolved",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if existence == "not_visible":
            return FourDStopValidationResult(
                allowed=False,
                reason="target_not_visible",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if existence not in ("present_measured", "identity_swapped"):
            return FourDStopValidationResult(
                allowed=False,
                reason=f"invalid_existence_evidence:{existence}",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if wxyz is None:
            return FourDStopValidationResult(
                allowed=False,
                reason="missing_instance_world_center",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
            )

        if claimed_goal_xyz_m is not None:
            claimed_dist = float(
                math.dist(
                    (float(wxyz[0]), float(wxyz[1]), float(wxyz[2])),
                    (
                        float(claimed_goal_xyz_m[0]),
                        float(claimed_goal_xyz_m[1]),
                        float(claimed_goal_xyz_m[2]),
                    ),
                )
            )
            if claimed_dist > float(max_stop_distance_m):
                return FourDStopValidationResult(
                    allowed=False,
                    reason="claimed_goal_instance_mismatch",
                    instance_id=inst_id,
                    pose_revision=inst_rev,
                    existence_evidence=existence,
                    metadata={"claimed_goal_distance_m": round(claimed_dist, 4)},
                )

        p_body = (Tbw[:3, :3] @ np.asarray(wxyz, dtype=np.float64).reshape(3)) + Tbw[:3, 3]
        body_dist_m = float(np.linalg.norm(p_body))
        bearing_rad = abs(math.atan2(float(p_body[1]), float(p_body[0])))
        in_fov = (
            float(p_body[0]) > 0.0
            and bearing_rad <= 0.5 * float(horizontal_fov_rad)
            and abs(float(p_body[2])) <= float(max_vertical_offset_m)
        )

        if explicit_occluded:
            return FourDStopValidationResult(
                allowed=False,
                reason="target_occluded",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
                body_distance_m=body_dist_m,
                in_fov=False,
            )

        if abs(float(p_body[2])) > float(max_vertical_offset_m):
            return FourDStopValidationResult(
                allowed=False,
                reason="target_vertical_offset_exceeded",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
                body_distance_m=body_dist_m,
                in_fov=in_fov,
            )

        if body_dist_m > float(max_stop_distance_m):
            return FourDStopValidationResult(
                allowed=False,
                reason="target_out_of_stop_range",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
                body_distance_m=body_dist_m,
                in_fov=in_fov,
            )

        if require_forward_fov and not in_fov:
            return FourDStopValidationResult(
                allowed=False,
                reason="target_outside_body_fov",
                instance_id=inst_id,
                pose_revision=inst_rev,
                existence_evidence=existence,
                body_distance_m=body_dist_m,
                in_fov=False,
            )

        return FourDStopValidationResult(
            allowed=True,
            reason="verified_4d_stop",
            instance_id=inst_id,
            pose_revision=inst_rev,
            existence_evidence=existence,
            body_distance_m=body_dist_m,
            in_fov=in_fov,
            swapped_to_instance_id=(
                inst_id if existence == "identity_swapped" else None
            ),
            metadata={
                "body_xyz": [round(float(v), 4) for v in p_body],
                "bearing_rad": round(bearing_rad, 4),
            },
        )

    # Check if another instance absorbed identity_swapped FROM our target_instance_id.
    if norm_target_id:
        for cand in instances:
            swapped_from = _extract_attr(cand, "swapped_with_instance_id", None)
            cand_ev = str(_extract_attr(cand, "last_existence_evidence", ""))
            cand_id = str(_extract_attr(cand, "instance_id", ""))
            if cand_ev == "identity_swapped" and swapped_from == norm_target_id and cand_id != norm_target_id:
                cand_rev = int(_extract_attr(cand, "pose_revision", 0))
                if expected_pose_revision is not None and cand_rev != int(expected_pose_revision):
                    return FourDStopValidationResult(
                        allowed=False,
                        reason="pose_revision_mismatch",
                        instance_id=norm_target_id,
                        pose_revision=cand_rev,
                        existence_evidence=cand_ev,
                    )
                return FourDStopValidationResult(
                    allowed=False,
                    reason="identity_swapped_target_mismatch",
                    instance_id=norm_target_id,
                    pose_revision=cand_rev,
                    existence_evidence="identity_swapped",
                    swapped_to_instance_id=cand_id,
                    metadata={"expected_true_instance_id": cand_id},
                )

        for cand in instances:
            if str(_extract_attr(cand, "instance_id", "")) == norm_target_id:
                return _validate_single_instance(cand)
        return FourDStopValidationResult(
            allowed=False,
            reason="target_instance_not_found",
            instance_id=norm_target_id,
            pose_revision=int(expected_pose_revision or 0),
        )

    # Unspecified target_instance_id: evaluate all label-matched candidates sorted by reference distance.
    candidates: list[tuple[float, Any]] = []
    for cand in instances:
        clbl = str(_extract_attr(cand, "label", "")).strip().lower()
        if norm_label and clbl != norm_label:
            continue
        wxyz = _extract_attr(cand, "world_center_xyz", None)
        if wxyz is None:
            continue
        if claimed_goal_xyz_m is not None:
            d_ref = float(
                math.dist(
                    (float(wxyz[0]), float(wxyz[1]), float(wxyz[2])),
                    (float(claimed_goal_xyz_m[0]), float(claimed_goal_xyz_m[1]), float(claimed_goal_xyz_m[2])),
                )
            )
        else:
            p_b = (Tbw[:3, :3] @ np.asarray(wxyz, dtype=np.float64)) + Tbw[:3, 3]
            d_ref = float(np.linalg.norm(p_b))
        candidates.append((d_ref, cand))

    if not candidates:
        return FourDStopValidationResult(
            allowed=False,
            reason="target_instance_not_found",
            instance_id=None,
            pose_revision=int(expected_pose_revision or 0),
        )

    candidates.sort(key=lambda item: item[0])
    failures: list[FourDStopValidationResult] = []
    for _, cand in candidates:
        res = _validate_single_instance(cand)
        if res.allowed:
            return res
        failures.append(res)
    return failures[0]
