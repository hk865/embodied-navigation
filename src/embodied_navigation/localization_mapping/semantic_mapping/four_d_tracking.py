"""4D object segmentation, cross-frame tracking, occlusion completion, and causal state evolution.

Pure CPU implementation (NumPy / SciPy / stdlib) anchored on ``CausalMemoryLedger``
``observation_id`` provenance and single ``pose_revision`` read authority:

1. Bridges short-term ``track_id`` (Mainline 3 IMM tracker) with long-term
   ``instance_id`` via immutable ``observation_id`` and dual timestamps
   (``observation_time_ns`` vs ``system_learned_ns``) for zero future leakage.
2. Stores three orthogonal instance state axes:
   - ``movable_class``: ``static_structure | movable_furniture | articulated_part | dynamic_agent | unknown``
   - ``current_motion_evidence``: ``stationary | moving | occluded_predicted | unknown``
   - ``last_existence_evidence``: ``present_measured | not_visible | observed_empty_at_old_pose | identity_swapped | pending_ambiguity``
   Stopped ``dynamic_agent`` instances never merge into ``static_structure``.
3. Aligns cross-epoch observations under a single ``pose_revision``, strips common
   static background translation residuals (``delta_t_bg``), and uses 3D Ray-AABB
   (Slab) visibility on measured free-space rays to distinguish ``not_visible``
   from ``observed_empty_at_old_pose`` without false deletions.
4. Supports crossing-occlusion ``pending_ambiguity -> identity_swapped`` tracking,
   Kabsch SE(3) rigid modeling, held-out-validated ``articulated_revolute`` /
   ``articulated_prismatic`` promotion, and strictly gated optional person skeletons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.pose_graph import (
    hat,
    invert,
    project_so3,
    se3_exp,
    se3_log,
)

from .causal_memory import CausalMemoryLedger, ImmutableObservation, InstanceObservationLink
from .core import validate_rigid_pose

FOUR_D_SCHEMA = "embodied_navigation.four_d_object_tracking.v1"

VALID_MOVABLE_CLASSES = frozenset(
    {
        "static_structure",
        "movable_furniture",
        "articulated_part",
        "dynamic_agent",
        "unknown",
    }
)
VALID_MOTION_EVIDENCE = frozenset(
    {"stationary", "moving", "occluded_predicted", "unknown"}
)
VALID_EXISTENCE_EVIDENCE = frozenset(
    {
        "present_measured",
        "not_visible",
        "observed_empty_at_old_pose",
        "identity_swapped",
        "pending_ambiguity",
    }
)
VALID_KINEMATIC_MODEL_KINDS = frozenset(
    {
        "static",
        "rigid_6dof",
        "articulated_revolute",
        "articulated_prismatic",
        "person_occupancy",
        "person_skeleton",
    }
)


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _finite_vec3(values: Sequence[float] | np.ndarray, name: str) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _positive_vec3(values: Sequence[float] | np.ndarray, name: str) -> tuple[float, float, float]:
    vec = _finite_vec3(values, name)
    if min(vec) <= 0.0:
        raise ValueError(f"{name} components must be positive")
    return vec


def _normalize_vec3(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        raise ValueError(f"{name} must have positive norm")
    return arr / n


def _l2_normalize_optional(vec: Sequence[float] | None) -> tuple[float, ...] | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("appearance_vector must be a non-empty finite 1D vector")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("appearance_vector must have positive L2 norm")
    return tuple(float(v) for v in (arr / norm))


def _cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    if a is None or b is None:
        return None
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size == 0 or va.shape != vb.shape:
        return None
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return None
    return float(np.clip(np.dot(va, vb) / denom, -1.0, 1.0))


def _make_pose_from_center(center_xyz: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = np.asarray(_finite_vec3(center_xyz, "center_xyz"), dtype=np.float64)
    return T


def _aabb_corners_local(extent_xyz: Sequence[float]) -> np.ndarray:
    hx, hy, hz = 0.5 * np.asarray(_positive_vec3(extent_xyz, "extent_xyz"), dtype=np.float64)
    return np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Configuration & Public Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FourDTrackingConfig:
    """Configuration for 4D segmentation, association, ray-clearing, and kinematic promotion."""

    association_gate_m: float = 1.35
    crossing_distance_m: float = 1.15
    ambiguity_margin: float = 0.14
    disambiguation_margin: float = 0.20
    min_disambiguation_cosine: float = 0.50
    appearance_weight: float = 0.45
    extent_weight: float = 0.15
    spatial_weight: float = 0.40
    static_move_threshold_m: float = 0.22
    moving_speed_threshold_mps: float = 0.12
    max_occlusion_gap_s: float = 2.5
    empty_confidence_decay: float = 0.20
    # 3D Ray-AABB (Slab) parameters
    ray_start_skip_m: float = 0.15
    ray_surface_tolerance_m: float = 0.08
    core_box_scale: float = 0.70
    min_core_half_m: float = 0.06
    min_clearing_rays: int = 3
    min_hitting_rays: int = 1
    # Rigid & articulated fitting + held-out validation gates
    min_articulation_samples: int = 5
    min_revolute_excursion_rad: float = math.radians(15.0)
    min_prismatic_excursion_m: float = 0.12
    max_prismatic_rot_rad: float = math.radians(8.0)
    max_articulation_train_rmse_m: float = 0.08
    max_articulation_heldout_rmse_m: float = 0.10
    min_heldout_improvement_ratio: float = 0.20
    min_heldout_abs_improvement_m: float = 0.015
    # Optional segmented pedestrian skeleton (strictly disabled by default)
    enable_articulated_person_skeleton: bool = False
    min_person_skeleton_points: int = 24
    min_person_height_m: float = 1.25
    min_person_band_points: int = 5

    def __post_init__(self) -> None:
        if self.association_gate_m <= 0.0 or self.crossing_distance_m <= 0.0:
            raise ValueError("association_gate_m and crossing_distance_m must be positive")
        if self.min_clearing_rays < 1 or self.min_hitting_rays < 1:
            raise ValueError("min_clearing_rays and min_hitting_rays must be >= 1")
        if not 0.1 <= self.core_box_scale <= 1.0:
            raise ValueError("core_box_scale must lie in [0.1, 1.0]")
        if self.min_articulation_samples < 5:
            raise ValueError("min_articulation_samples must be >= 5")


@dataclass(frozen=True)
class StaticAnchorObservation:
    """Measured static background landmark used to strip common submap/loop translation."""

    anchor_id: str
    observation_id: str
    submap_id: str
    local_xyz: tuple[float, float, float]
    observation_time_ns: int
    system_learned_ns: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "anchor_id", _require_nonempty_str(self.anchor_id, "anchor_id"))
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        object.__setattr__(self, "local_xyz", _finite_vec3(self.local_xyz, "local_xyz"))
        ts = _require_nonneg_int(self.observation_time_ns, "observation_time_ns")
        lns = ts if self.system_learned_ns is None else _require_nonneg_int(self.system_learned_ns, "system_learned_ns")
        if lns < ts:
            raise ValueError("system_learned_ns must be >= observation_time_ns")
        object.__setattr__(self, "observation_time_ns", ts)
        object.__setattr__(self, "system_learned_ns", lns)


@dataclass(frozen=True)
class BackgroundShiftEstimate:
    """Common static background translation residual estimated under one pose_revision."""

    translation_xyz: tuple[float, float, float]
    residual_rms_m: float
    num_anchors: int
    pose_revision: int
    is_valid: bool


@dataclass(frozen=True)
class FourDObservationInput:
    """Single 4D object observation bridging track_id / IMM state / segmentation."""

    observation_id: str
    observation_time_ns: int
    submap_id: str
    label: str
    local_center_xyz: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    system_learned_ns: int | None = None
    movable_class: str = "unknown"
    track_id: str | None = None
    confidence: float = 0.85
    T_submap_obj: np.ndarray | None = None
    points_local: np.ndarray | None = None
    appearance_key: str | None = None
    appearance_vector: tuple[float, ...] | None = None
    velocity_xyz_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    frame_id: str = "map"
    pose_revision: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        ts = _require_nonneg_int(self.observation_time_ns, "observation_time_ns")
        lns = ts if self.system_learned_ns is None else _require_nonneg_int(self.system_learned_ns, "system_learned_ns")
        if lns < ts:
            raise ValueError("system_learned_ns must be >= observation_time_ns")
        object.__setattr__(self, "observation_time_ns", ts)
        object.__setattr__(self, "system_learned_ns", lns)
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        object.__setattr__(self, "label", _require_nonempty_str(self.label, "label"))
        object.__setattr__(self, "local_center_xyz", _finite_vec3(self.local_center_xyz, "local_center_xyz"))
        object.__setattr__(self, "extent_xyz", _positive_vec3(self.extent_xyz, "extent_xyz"))
        object.__setattr__(self, "velocity_xyz_mps", _finite_vec3(self.velocity_xyz_mps, "velocity_xyz_mps"))
        object.__setattr__(self, "frame_id", _require_nonempty_str(self.frame_id, "frame_id"))

        mc = _require_nonempty_str(self.movable_class, "movable_class")
        if mc not in VALID_MOVABLE_CLASSES:
            raise ValueError(f"movable_class must be one of {sorted(VALID_MOVABLE_CLASSES)}")
        object.__setattr__(self, "movable_class", mc)

        if self.track_id is not None:
            object.__setattr__(self, "track_id", _require_nonempty_str(self.track_id, "track_id"))
        conf = float(self.confidence)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError("confidence must lie in [0, 1]")
        object.__setattr__(self, "confidence", conf)

        if self.T_submap_obj is not None:
            object.__setattr__(self, "T_submap_obj", validate_rigid_pose(self.T_submap_obj))
        else:
            object.__setattr__(self, "T_submap_obj", _make_pose_from_center(self.local_center_xyz))

        if self.points_local is not None:
            pts = np.asarray(self.points_local, dtype=np.float64).reshape(-1, 3)
            if not np.all(np.isfinite(pts)):
                raise ValueError("points_local must contain finite coordinates")
            object.__setattr__(self, "points_local", pts)

        object.__setattr__(self, "appearance_vector", _l2_normalize_optional(self.appearance_vector))
        if self.pose_revision is not None:
            object.__setattr__(self, "pose_revision", _require_nonneg_int(self.pose_revision, "pose_revision"))


@dataclass(frozen=True)
class RayClearingEvidence:
    """Result of 3D Ray-AABB (Slab) visibility & free-space clearing test."""

    instance_id: str
    observation_id: str
    observation_time_ns: int
    system_learned_ns: int
    pose_revision: int
    total_rays_cast: int
    hitting_rays: int
    clearing_rays: int
    occluded_before_box_rays: int
    in_fov: bool
    within_range: bool
    outcome: str


@dataclass(frozen=True)
class RigidBodyModel:
    """Rigid SE(3) pose + constant twist model fitted via Kabsch/SVD."""

    ref_time_ns: int
    T_world_ref: np.ndarray
    linear_velocity_mps: tuple[float, float, float]
    angular_velocity_rad_s: tuple[float, float, float]
    fit_rms_m: float
    model_kind: str = "rigid_6dof"

    def predict_pose(self, target_time_ns: int) -> np.ndarray:
        dt_s = float(int(target_time_ns) - self.ref_time_ns) * 1e-9
        omega = np.asarray(self.angular_velocity_rad_s, dtype=np.float64)
        vel = np.asarray(self.linear_velocity_mps, dtype=np.float64)
        dR = Rotation.from_rotvec(omega * dt_s).as_matrix()
        T_pred = np.eye(4, dtype=np.float64)
        T_pred[:3, :3] = dR @ self.T_world_ref[:3, :3]
        T_pred[:3, 3] = self.T_world_ref[:3, 3] + vel * dt_s
        return T_pred

    def predict_center(self, target_time_ns: int) -> np.ndarray:
        return self.predict_pose(target_time_ns)[:3, 3]


@dataclass(frozen=True)
class ArticulatedJointModel:
    """Revolute or prismatic articulated kinematic model with held-out validation metrics."""

    model_kind: str
    ref_time_ns: int
    T_world_ref: np.ndarray
    axis_origin_world: tuple[float, float, float]
    axis_dir_world: tuple[float, float, float]
    q0: float
    q_rate: float
    excursion: float
    train_rmse_m: float
    heldout_rmse_m: float
    static_heldout_rmse_m: float
    rigid_heldout_rmse_m: float
    promoted: bool
    rejection_reason: str = ""

    def predict_pose(self, target_time_ns: int) -> np.ndarray:
        dt_s = float(int(target_time_ns) - self.ref_time_ns) * 1e-9
        q = self.q0 + self.q_rate * dt_s
        axis = np.asarray(self.axis_dir_world, dtype=np.float64)
        origin = np.asarray(self.axis_origin_world, dtype=np.float64)
        if self.model_kind == "articulated_revolute":
            dR = Rotation.from_rotvec(axis * q).as_matrix()
            T_rel = np.eye(4, dtype=np.float64)
            T_rel[:3, :3] = dR
            T_rel[:3, 3] = (np.eye(3) - dR) @ origin
            return T_rel @ self.T_world_ref
        if self.model_kind == "articulated_prismatic":
            T_pred = self.T_world_ref.copy()
            T_pred[:3, 3] = self.T_world_ref[:3, 3] + axis * q
            return T_pred
        raise ValueError(f"unsupported articulated model_kind: {self.model_kind!r}")

    def predict_center(self, target_time_ns: int) -> np.ndarray:
        return self.predict_pose(target_time_ns)[:3, 3]


@dataclass(frozen=True)
class PersonSegmentedSkeleton:
    """Optional segmented pedestrian skeleton built only with full torso + lower-limb coverage."""

    observation_id: str
    observation_time_ns: int
    height_m: float
    segments: dict[str, dict[str, Any]]
    joint_centers_world: dict[str, tuple[float, float, float]]


@dataclass(frozen=True)
class FourDStateEntry:
    """Immutable causal history entry for a 4D tracked object instance."""

    entry_id: str
    instance_id: str
    observation_id: str
    observation_time_ns: int
    system_learned_ns: int
    pose_revision: int
    submap_id: str
    track_id: str | None
    label: str
    movable_class: str
    current_motion_evidence: str
    last_existence_evidence: str
    local_center_xyz: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    T_submap_obj: np.ndarray
    velocity_xyz_mps: tuple[float, float, float]
    confidence: float
    appearance_key: str | None = None
    swapped_with_instance_id: str | None = None
    ambiguity_candidate_ids: tuple[str, ...] = ()
    background_shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    event_kind: str = "observation"
    points_local: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "instance_id": self.instance_id,
            "observation_id": self.observation_id,
            "observation_time_ns": self.observation_time_ns,
            "system_learned_ns": self.system_learned_ns,
            "pose_revision": self.pose_revision,
            "submap_id": self.submap_id,
            "track_id": self.track_id,
            "label": self.label,
            "movable_class": self.movable_class,
            "current_motion_evidence": self.current_motion_evidence,
            "last_existence_evidence": self.last_existence_evidence,
            "local_center_xyz": [round(v, 6) for v in self.local_center_xyz],
            "extent_xyz": [round(v, 6) for v in self.extent_xyz],
            "velocity_xyz_mps": [round(v, 6) for v in self.velocity_xyz_mps],
            "confidence": round(self.confidence, 6),
            "appearance_key": self.appearance_key,
            "swapped_with_instance_id": self.swapped_with_instance_id,
            "ambiguity_candidate_ids": list(self.ambiguity_candidate_ids),
            "background_shift_xyz": [round(v, 6) for v in self.background_shift_xyz],
            "event_kind": self.event_kind,
        }


@dataclass(frozen=True)
class FourDInstanceSnapshot:
    """Causal query view of one 4D object instance under a single ``(as_of_ns, pose_revision)``."""

    instance_id: str
    label: str
    movable_class: str
    current_motion_evidence: str
    last_existence_evidence: str
    world_center_xyz: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    velocity_xyz_mps: tuple[float, float, float]
    confidence: float
    pose_revision: int
    last_observation_time_ns: int
    last_measured_time_ns: int
    last_system_learned_ns: int
    observation_ids: tuple[str, ...]
    track_ids: tuple[str, ...]
    appearance_keys: tuple[str, ...]
    swapped_with_instance_id: str | None
    ambiguity_candidate_ids: tuple[str, ...]
    kinematic_model_kind: str
    rigid_model: RigidBodyModel | None
    articulated_model: ArticulatedJointModel | None
    skeleton: PersonSegmentedSkeleton | None
    world_rotation: np.ndarray
    measured_background_shift_xyz: tuple[float, float, float]
    predicted_world_center_xyz: tuple[float, float, float]
    predicted_bbox_min_xyz: tuple[float, float, float]
    predicted_bbox_max_xyz: tuple[float, float, float]
    history: tuple[FourDStateEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "label": self.label,
            "movable_class": self.movable_class,
            "current_motion_evidence": self.current_motion_evidence,
            "last_existence_evidence": self.last_existence_evidence,
            "world_center_xyz": [round(v, 6) for v in self.world_center_xyz],
            "extent_xyz": [round(v, 6) for v in self.extent_xyz],
            "velocity_xyz_mps": [round(v, 6) for v in self.velocity_xyz_mps],
            "confidence": round(self.confidence, 6),
            "pose_revision": self.pose_revision,
            "last_observation_time_ns": self.last_observation_time_ns,
            "last_measured_time_ns": self.last_measured_time_ns,
            "last_system_learned_ns": self.last_system_learned_ns,
            "observation_ids": list(self.observation_ids),
            "track_ids": list(self.track_ids),
            "appearance_keys": list(self.appearance_keys),
            "swapped_with_instance_id": self.swapped_with_instance_id,
            "ambiguity_candidate_ids": list(self.ambiguity_candidate_ids),
            "kinematic_model_kind": self.kinematic_model_kind,
            "has_skeleton": self.skeleton is not None,
            "predicted_world_center_xyz": [round(v, 6) for v in self.predicted_world_center_xyz],
            "predicted_bbox_min_xyz": [round(v, 6) for v in self.predicted_bbox_min_xyz],
            "predicted_bbox_max_xyz": [round(v, 6) for v in self.predicted_bbox_max_xyz],
        }


# ---------------------------------------------------------------------------
# Pure Geometry: Static Background Shift, Slab Ray-AABB, Kabsch, Articulation
# ---------------------------------------------------------------------------


def estimate_background_shift(
    prev_world_points: np.ndarray,
    curr_world_points: np.ndarray,
    *,
    pose_revision: int = 0,
    outlier_mad_scale: float = 3.0,
) -> BackgroundShiftEstimate:
    """Estimate common static background translation ``delta_t_bg = median(curr - prev)``."""
    p0 = np.asarray(prev_world_points, dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(curr_world_points, dtype=np.float64).reshape(-1, 3)
    if p0.shape != p1.shape or len(p0) == 0:
        return BackgroundShiftEstimate(
            translation_xyz=(0.0, 0.0, 0.0),
            residual_rms_m=0.0,
            num_anchors=0,
            pose_revision=int(pose_revision),
            is_valid=False,
        )
    diffs = p1 - p0
    med = np.median(diffs, axis=0)
    err_norms = np.linalg.norm(diffs - med[None, :], axis=1)
    mad = float(np.median(err_norms))
    if mad > 1e-6 and len(diffs) >= 4:
        inliers = err_norms <= max(0.05, outlier_mad_scale * mad)
        if np.any(inliers):
            shift = np.median(diffs[inliers], axis=0)
            rms = float(np.sqrt(np.mean(np.sum((diffs[inliers] - shift[None, :]) ** 2, axis=1))))
            return BackgroundShiftEstimate(
                translation_xyz=(float(shift[0]), float(shift[1]), float(shift[2])),
                residual_rms_m=rms,
                num_anchors=int(np.count_nonzero(inliers)),
                pose_revision=int(pose_revision),
                is_valid=True,
            )
    rms = float(np.sqrt(np.mean(np.sum((diffs - med[None, :]) ** 2, axis=1))))
    return BackgroundShiftEstimate(
        translation_xyz=(float(med[0]), float(med[1]), float(med[2])),
        residual_rms_m=rms,
        num_anchors=int(len(diffs)),
        pose_revision=int(pose_revision),
        is_valid=True,
    )


def ray_aabb_slab_intersect(
    origins: np.ndarray,
    directions: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 3D Ray-AABB intersection via Kay-Kajiya Slab algorithm.

    Returns ``(hit_mask, t_enter, t_exit)`` with ``t_enter >= 0.0`` for forward hits.
    """
    orig = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    bmin = np.asarray(box_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(box_max, dtype=np.float64).reshape(3)
    n = len(orig)
    if n == 0:
        empty_b = np.zeros((0,), dtype=bool)
        empty_f = np.zeros((0,), dtype=np.float64)
        return empty_b, empty_f, empty_f

    t_min = np.zeros((n,), dtype=np.float64)
    t_max = np.full((n,), np.inf, dtype=np.float64)
    valid = np.ones((n,), dtype=bool)

    for axis in range(3):
        d = dirs[:, axis]
        o = orig[:, axis]
        parallel = np.abs(d) <= 1e-12
        outside_slab = parallel & ((o < bmin[axis]) | (o > bmax[axis]))
        valid &= ~outside_slab

        non_p = ~parallel
        if np.any(non_p):
            inv_d = np.zeros((n,), dtype=np.float64)
            inv_d[non_p] = 1.0 / d[non_p]
            t1 = (bmin[axis] - o) * inv_d
            t2 = (bmax[axis] - o) * inv_d
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            t_min[non_p] = np.maximum(t_min[non_p], t_lo[non_p])
            t_max[non_p] = np.minimum(t_max[non_p], t_hi[non_p])

    hit_mask = valid & (t_max >= np.maximum(0.0, t_min)) & (t_max > 0.0)
    t_enter = np.where(hit_mask, np.maximum(0.0, t_min), np.nan)
    t_exit = np.where(hit_mask, t_max, np.nan)
    return hit_mask, t_enter, t_exit


def evaluate_free_ray_visibility(
    *,
    instance_id: str,
    observation_id: str,
    observation_time_ns: int,
    system_learned_ns: int,
    pose_revision: int,
    box_center_world: Sequence[float],
    box_extent_xyz: Sequence[float],
    ray_origins_world: np.ndarray,
    ray_hits_world: np.ndarray,
    box_rotation_world: np.ndarray | None = None,
    config: FourDTrackingConfig | None = None,
    frustum: Mapping[str, Any] | None = None,
) -> RayClearingEvidence:
    """Determine ``present_measured | not_visible | observed_empty_at_old_pose`` via oriented Slab."""
    cfg = config or FourDTrackingConfig()
    center = np.asarray(_finite_vec3(box_center_world, "box_center_world"), dtype=np.float64)
    extent = np.asarray(_positive_vec3(box_extent_xyz, "box_extent_xyz"), dtype=np.float64)
    if box_rotation_world is not None:
        R_wo = project_so3(np.asarray(box_rotation_world, dtype=np.float64).reshape(3, 3))
    else:
        R_wo = np.eye(3, dtype=np.float64)

    full_half = 0.5 * extent
    core_half = np.maximum(cfg.min_core_half_m, full_half * cfg.core_box_scale)
    core_half = np.minimum(core_half, full_half)
    full_min, full_max = -full_half, full_half
    core_min, core_max = -core_half, core_half

    in_fov = True
    within_range = True
    if frustum is not None:
        cam_pos = np.asarray(frustum["origin_world"], dtype=np.float64).reshape(3)
        cam_fwd = _normalize_vec3(frustum["forward_world"], "frustum.forward_world")
        hfov_rad = math.radians(float(frustum.get("hfov_deg", 90.0)))
        max_range = float(frustum.get("max_range_m", 15.0))
        delta = center - cam_pos
        dist = float(np.linalg.norm(delta))
        within_range = dist <= max_range
        if dist > 1e-6:
            cos_ang = float(np.clip(np.dot(delta / dist, cam_fwd), -1.0, 1.0))
            in_fov = math.acos(cos_ang) <= 0.5 * hfov_rad + 0.05

    orig = np.asarray(ray_origins_world, dtype=np.float64).reshape(-1, 3)
    hits = np.asarray(ray_hits_world, dtype=np.float64).reshape(-1, 3)
    if len(orig) == 1 and len(hits) > 1:
        orig = np.repeat(orig, len(hits), axis=0)
    if orig.shape != hits.shape or len(hits) == 0 or not in_fov or not within_range:
        return RayClearingEvidence(
            instance_id=instance_id,
            observation_id=observation_id,
            observation_time_ns=observation_time_ns,
            system_learned_ns=system_learned_ns,
            pose_revision=pose_revision,
            total_rays_cast=int(len(hits)),
            hitting_rays=0,
            clearing_rays=0,
            occluded_before_box_rays=0,
            in_fov=in_fov,
            within_range=within_range,
            outcome="not_visible",
        )

    vecs = hits - orig
    ranges = np.linalg.norm(vecs, axis=1)
    valid_r = np.isfinite(ranges) & (ranges > cfg.ray_start_skip_m)
    if not np.any(valid_r):
        return RayClearingEvidence(
            instance_id=instance_id,
            observation_id=observation_id,
            observation_time_ns=observation_time_ns,
            system_learned_ns=system_learned_ns,
            pose_revision=pose_revision,
            total_rays_cast=int(len(hits)),
            hitting_rays=0,
            clearing_rays=0,
            occluded_before_box_rays=0,
            in_fov=in_fov,
            within_range=within_range,
            outcome="not_visible",
        )

    orig_v = orig[valid_r]
    hits_v = hits[valid_r]
    ranges_v = ranges[valid_r]
    # Transform rays into object-centered local frame so rotated OBBs align with axes
    orig_local = (orig_v - center[None, :]) @ R_wo
    hits_local = (hits_v - center[None, :]) @ R_wo
    dirs_local = (hits_local - orig_local) / ranges_v[:, None]

    hit_full, t_en_full, t_ex_full = ray_aabb_slab_intersect(orig_local, dirs_local, full_min, full_max)
    hit_core, t_en_core, t_ex_core = ray_aabb_slab_intersect(orig_local, dirs_local, core_min, core_max)

    tol = cfg.ray_surface_tolerance_m
    hitting_rays = 0
    clearing_rays = 0
    occluded_rays = 0

    for i in range(len(orig_v)):
        r = float(ranges_v[i])
        if hit_full[i]:
            te_f = float(t_en_full[i])
            tx_f = float(t_ex_full[i])
            if te_f - tol <= r <= tx_f + tol:
                hitting_rays += 1
                continue
        if hit_core[i]:
            te_c = float(t_en_core[i])
            tx_c = float(t_ex_core[i])
            if tx_c <= cfg.ray_start_skip_m:
                continue
            if r < te_c - tol:
                occluded_rays += 1
            elif (r - tol) >= tx_c:
                clearing_rays += 1

    if hitting_rays >= cfg.min_hitting_rays:
        outcome = "present_measured"
    elif clearing_rays >= cfg.min_clearing_rays and hitting_rays == 0:
        outcome = "observed_empty_at_old_pose"
    else:
        outcome = "not_visible"

    return RayClearingEvidence(
        instance_id=instance_id,
        observation_id=observation_id,
        observation_time_ns=observation_time_ns,
        system_learned_ns=system_learned_ns,
        pose_revision=pose_revision,
        total_rays_cast=int(len(orig_v)),
        hitting_rays=hitting_rays,
        clearing_rays=clearing_rays,
        occluded_before_box_rays=occluded_rays,
        in_fov=in_fov,
        within_range=within_range,
        outcome=outcome,
    )


def fit_rigid_se3_kabsch(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit exact 3D rigid ``T_dst_src in SE(3)`` via Kabsch SVD; returns ``(T, rms_m)``."""
    src = np.asarray(src_points, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_points, dtype=np.float64).reshape(-1, 3)
    if src.shape != dst.shape or len(src) < 3:
        raise ValueError("Kabsch SE(3) requires >= 3 corresponding 3D points")
    mu_s = np.mean(src, axis=0)
    mu_d = np.mean(dst, axis=0)
    H = (src - mu_s).T @ (dst - mu_d)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if float(np.linalg.det(R)) < 0.0:
        Vt_fix = Vt.copy()
        Vt_fix[-1, :] *= -1.0
        R = Vt_fix.T @ U.T
    R = project_so3(R)
    t = mu_d - R @ mu_s
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    pred = src @ R.T + t[None, :]
    rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return T, rms


def _pose_points_rmse(
    poses_pred: Sequence[np.ndarray],
    poses_gt: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
) -> float:
    sq_errs: list[np.ndarray] = []
    for T_p, T_g in zip(poses_pred, poses_gt):
        pts_p = sample_points_local @ T_p[:3, :3].T + T_p[:3, 3]
        pts_g = sample_points_local @ T_g[:3, :3].T + T_g[:3, 3]
        sq_errs.append(np.sum((pts_p - pts_g) ** 2, axis=1))
    if not sq_errs:
        return 0.0
    return float(np.sqrt(np.mean(np.concatenate(sq_errs))))


def fit_rigid_body_model(
    timestamps_ns: Sequence[int],
    poses_world: Sequence[np.ndarray],
    *,
    sample_points_local: np.ndarray | None = None,
) -> RigidBodyModel:
    """Estimate constant-twist SE(3) rigid velocity model from timestamped poses."""
    if len(timestamps_ns) != len(poses_world) or len(timestamps_ns) == 0:
        raise ValueError("timestamps_ns and poses_world must have equal non-zero length")
    pts = sample_points_local if sample_points_local is not None else _aabb_corners_local((0.6, 0.6, 0.8))
    if len(timestamps_ns) == 1:
        T0 = validate_rigid_pose(poses_world[0])
        return RigidBodyModel(
            ref_time_ns=int(timestamps_ns[0]),
            T_world_ref=T0,
            linear_velocity_mps=(0.0, 0.0, 0.0),
            angular_velocity_rad_s=(0.0, 0.0, 0.0),
            fit_rms_m=0.0,
        )

    order = sorted(range(len(timestamps_ns)), key=lambda i: int(timestamps_ns[i]))
    ts = [int(timestamps_ns[i]) for i in order]
    Ps = [validate_rigid_pose(poses_world[i]) for i in order]
    t_ref = ts[-1]
    dt_arr = np.asarray([(t - t_ref) * 1e-9 for t in ts], dtype=np.float64)
    centers = np.vstack([P[:3, 3] for P in Ps])

    A = np.column_stack([np.ones(len(dt_arr)), dt_arr])
    coef, _, _, _ = np.linalg.lstsq(A, centers, rcond=None)
    p_ref = coef[0]
    v_lin = coef[1]

    omega_accum = np.zeros(3, dtype=np.float64)
    dt_total = 0.0
    for k in range(len(Ps) - 1):
        dt_k = (ts[k + 1] - ts[k]) * 1e-9
        if dt_k <= 1e-6:
            continue
        dR = Ps[k + 1][:3, :3] @ Ps[k][:3, :3].T
        rotvec = Rotation.from_matrix(dR).as_rotvec()
        omega_accum += rotvec
        dt_total += dt_k
    omega = omega_accum / dt_total if dt_total > 1e-6 else np.zeros(3, dtype=np.float64)

    T_ref = Ps[-1].copy()
    T_ref[:3, 3] = p_ref
    model = RigidBodyModel(
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        linear_velocity_mps=(float(v_lin[0]), float(v_lin[1]), float(v_lin[2])),
        angular_velocity_rad_s=(float(omega[0]), float(omega[1]), float(omega[2])),
        fit_rms_m=0.0,
    )
    preds = [model.predict_pose(t) for t in ts]
    rms = _pose_points_rmse(preds, Ps, pts)
    return RigidBodyModel(
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        linear_velocity_mps=model.linear_velocity_mps,
        angular_velocity_rad_s=model.angular_velocity_rad_s,
        fit_rms_m=rms,
    )


def _fit_revolute_candidate(
    train_t: Sequence[int],
    train_poses: Sequence[np.ndarray],
    held_t: Sequence[int],
    held_poses: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
    static_rmse: float,
    rigid_rmse: float,
    cfg: FourDTrackingConfig,
) -> ArticulatedJointModel | None:
    T0 = train_poses[0]
    T0_inv = invert(T0)
    rels = [T @ T0_inv for T in train_poses]
    rotvecs = np.vstack([Rotation.from_matrix(Tr[:3, :3]).as_rotvec() for Tr in rels])
    rot_mags = np.linalg.norm(rotvecs, axis=1)
    if float(np.max(rot_mags)) < 0.05:
        return None

    sig_vecs = rotvecs[rot_mags > 0.03]
    _, _, Vt = np.linalg.svd(sig_vecs, full_matrices=False)
    axis = Vt[0] / max(1e-12, float(np.linalg.norm(Vt[0])))
    if float(np.sum(sig_vecs @ axis)) < 0.0:
        axis = -axis

    # Extract signed rotation angles around axis using Rodrigues trace identities
    ax_hat = hat(axis)
    proj_perp = np.eye(3, dtype=np.float64) - np.outer(axis, axis)
    angles_raw = np.zeros(len(rels), dtype=np.float64)
    for k, Tr in enumerate(rels):
        Rk = Tr[:3, :3]
        sin_th = 0.5 * float(np.trace(ax_hat.T @ Rk))
        cos_th = 0.5 * float(np.trace(proj_perp @ Rk))
        angles_raw[k] = math.atan2(sin_th, cos_th)
    angles = np.unwrap(angles_raw)
    excursion = float(np.max(angles) - np.min(angles))

    # Solve hinge origin from (I - R_k) p_axis = t_k with axial gauge at T0 center
    A_rows = []
    b_rows = []
    for Tr in rels[1:]:
        A_rows.append(np.eye(3, dtype=np.float64) - Tr[:3, :3])
        b_rows.append(Tr[:3, 3])
    A_rows.append(axis[None, :])
    b_rows.append(np.array([float(axis @ T0[:3, 3])], dtype=np.float64))
    p_axis, _, _, _ = np.linalg.lstsq(np.vstack(A_rows), np.concatenate(b_rows), rcond=None)

    t_ref = int(train_t[0])
    dt_train = np.asarray([(t - t_ref) * 1e-9 for t in train_t], dtype=np.float64)
    A_t = np.column_stack([np.ones(len(dt_train)), dt_train])
    q_coef, _, _, _ = np.linalg.lstsq(A_t, angles, rcond=None)
    q0, q_rate = float(q_coef[0]), float(q_coef[1])

    cand = ArticulatedJointModel(
        model_kind="articulated_revolute",
        ref_time_ns=t_ref,
        T_world_ref=T0,
        axis_origin_world=(float(p_axis[0]), float(p_axis[1]), float(p_axis[2])),
        axis_dir_world=(float(axis[0]), float(axis[1]), float(axis[2])),
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=0.0,
        heldout_rmse_m=0.0,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=False,
    )
    train_rmse = _pose_points_rmse([cand.predict_pose(t) for t in train_t], train_poses, sample_points_local)
    held_rmse = _pose_points_rmse([cand.predict_pose(t) for t in held_t], held_poses, sample_points_local)

    best_base = min(static_rmse, rigid_rmse)
    reason = ""
    promoted = True
    if excursion < cfg.min_revolute_excursion_rad:
        promoted = False
        reason = f"insufficient_angular_excursion:{excursion:.4f}<{cfg.min_revolute_excursion_rad:.4f}"
    elif train_rmse > cfg.max_articulation_train_rmse_m:
        promoted = False
        reason = f"high_train_rmse:{train_rmse:.4f}"
    elif held_rmse > cfg.max_articulation_heldout_rmse_m:
        promoted = False
        reason = f"high_heldout_rmse:{held_rmse:.4f}"
    elif held_rmse > (1.0 - cfg.min_heldout_improvement_ratio) * best_base or (
        best_base - held_rmse
    ) < cfg.min_heldout_abs_improvement_m:
        promoted = False
        reason = f"did_not_beat_baselines:art={held_rmse:.4f},base={best_base:.4f}"

    return ArticulatedJointModel(
        model_kind="articulated_revolute",
        ref_time_ns=t_ref,
        T_world_ref=T0,
        axis_origin_world=cand.axis_origin_world,
        axis_dir_world=cand.axis_dir_world,
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=train_rmse,
        heldout_rmse_m=held_rmse,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=promoted,
        rejection_reason=reason,
    )


def _fit_prismatic_candidate(
    train_t: Sequence[int],
    train_poses: Sequence[np.ndarray],
    held_t: Sequence[int],
    held_poses: Sequence[np.ndarray],
    sample_points_local: np.ndarray,
    static_rmse: float,
    rigid_rmse: float,
    cfg: FourDTrackingConfig,
) -> ArticulatedJointModel | None:
    T0 = train_poses[0]
    centers = np.vstack([T[:3, 3] for T in train_poses])
    mean_center = np.mean(centers, axis=0)
    centered = centers - mean_center[None, :]
    disp_mags = np.linalg.norm(centered, axis=1)
    if float(np.max(disp_mags)) < 0.03:
        return None

    _, _, Vt = np.linalg.svd(centered, full_matrices=False)
    axis = Vt[0] / max(1e-12, float(np.linalg.norm(Vt[0])))
    if float(np.dot(centers[-1] - centers[0], axis)) < 0.0:
        axis = -axis

    rot_excursion = max(
        float(np.linalg.norm(Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec()))
        for T in train_poses
    )

    # Denoise reference frame across all training poses instead of anchoring on noisy frame 0
    R_mean = project_so3(np.sum([T[:3, :3] for T in train_poses], axis=0))
    proj_along = centered @ axis
    perp_anchors = centers - np.outer(proj_along, axis)
    anchor_pos = np.mean(perp_anchors, axis=0)
    perp_rms = float(np.sqrt(np.mean(np.sum((perp_anchors - anchor_pos[None, :]) ** 2, axis=1))))
    T_ref = np.eye(4, dtype=np.float64)
    T_ref[:3, :3] = R_mean
    T_ref[:3, 3] = anchor_pos

    disp = (centers - anchor_pos[None, :]) @ axis
    excursion = float(np.max(disp) - np.min(disp))

    t_ref = int(train_t[0])
    dt_train = np.asarray([(t - t_ref) * 1e-9 for t in train_t], dtype=np.float64)
    A_t = np.column_stack([np.ones(len(dt_train)), dt_train])
    q_coef, _, _, _ = np.linalg.lstsq(A_t, disp, rcond=None)
    q0, q_rate = float(q_coef[0]), float(q_coef[1])

    cand = ArticulatedJointModel(
        model_kind="articulated_prismatic",
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        axis_origin_world=(float(anchor_pos[0]), float(anchor_pos[1]), float(anchor_pos[2])),
        axis_dir_world=(float(axis[0]), float(axis[1]), float(axis[2])),
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=0.0,
        heldout_rmse_m=0.0,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=False,
    )
    train_rmse = _pose_points_rmse([cand.predict_pose(t) for t in train_t], train_poses, sample_points_local)
    held_rmse = _pose_points_rmse([cand.predict_pose(t) for t in held_t], held_poses, sample_points_local)

    reason = ""
    promoted = True
    # Prismatic promotion requires linear excursion >= threshold, negligible rotation
    # & off-axis drift, significant gain over static, and matching/beating rigid_6dof
    # (1-DoF parsimony dominates 6-DoF rigid twist on a 1D rail).
    if excursion < cfg.min_prismatic_excursion_m:
        promoted = False
        reason = f"insufficient_linear_excursion:{excursion:.4f}<{cfg.min_prismatic_excursion_m:.4f}"
    elif rot_excursion > cfg.max_prismatic_rot_rad:
        promoted = False
        reason = f"excessive_rotation_for_prismatic:{rot_excursion:.4f}>{cfg.max_prismatic_rot_rad:.4f}"
    elif perp_rms > 0.03:
        promoted = False
        reason = f"off_axis_drift_for_prismatic:{perp_rms:.4f}>0.03"
    elif train_rmse > cfg.max_articulation_train_rmse_m:
        promoted = False
        reason = f"high_train_rmse:{train_rmse:.4f}"
    elif held_rmse > cfg.max_articulation_heldout_rmse_m:
        promoted = False
        reason = f"high_heldout_rmse:{held_rmse:.4f}"
    elif held_rmse > (1.0 - cfg.min_heldout_improvement_ratio) * static_rmse or (
        static_rmse - held_rmse
    ) < cfg.min_heldout_abs_improvement_m:
        promoted = False
        reason = f"did_not_beat_static:art={held_rmse:.4f},static={static_rmse:.4f}"
    elif held_rmse > rigid_rmse + 1e-3:
        promoted = False
        reason = f"worse_than_rigid:art={held_rmse:.4f},rigid={rigid_rmse:.4f}"

    return ArticulatedJointModel(
        model_kind="articulated_prismatic",
        ref_time_ns=t_ref,
        T_world_ref=T_ref,
        axis_origin_world=cand.axis_origin_world,
        axis_dir_world=cand.axis_dir_world,
        q0=q0,
        q_rate=q_rate,
        excursion=excursion,
        train_rmse_m=train_rmse,
        heldout_rmse_m=held_rmse,
        static_heldout_rmse_m=static_rmse,
        rigid_heldout_rmse_m=rigid_rmse,
        promoted=promoted,
        rejection_reason=reason,
    )


def fit_articulated_model_with_heldout_gate(
    timestamps_ns: Sequence[int],
    poses_world: Sequence[np.ndarray],
    *,
    extent_xyz: Sequence[float] = (0.9, 0.12, 2.0),
    config: FourDTrackingConfig | None = None,
) -> ArticulatedJointModel | None:
    """Fit revolute/prismatic joint models and promote ONLY if held-out gate passes."""
    cfg = config or FourDTrackingConfig()
    if len(timestamps_ns) != len(poses_world) or len(timestamps_ns) < cfg.min_articulation_samples:
        return None

    order = sorted(range(len(timestamps_ns)), key=lambda i: int(timestamps_ns[i]))
    ts = [int(timestamps_ns[i]) for i in order]
    Ps = [validate_rigid_pose(poses_world[i]) for i in order]

    n_held = max(2, len(ts) // 3)
    n_held = min(n_held, len(ts) - 3)
    n_train = len(ts) - n_held
    train_t, held_t = ts[:n_train], ts[n_train:]
    train_p, held_p = Ps[:n_train], Ps[n_train:]

    sample_pts = _aabb_corners_local(extent_xyz)
    static_rmse = _pose_points_rmse([train_p[-1]] * len(held_p), held_p, sample_pts)
    rigid_train = fit_rigid_body_model(train_t, train_p, sample_points_local=sample_pts)
    rigid_rmse = _pose_points_rmse(
        [rigid_train.predict_pose(t) for t in held_t],
        held_p,
        sample_pts,
    )

    rev = _fit_revolute_candidate(
        train_t, train_p, held_t, held_p, sample_pts, static_rmse, rigid_rmse, cfg
    )
    pri = _fit_prismatic_candidate(
        train_t, train_p, held_t, held_p, sample_pts, static_rmse, rigid_rmse, cfg
    )

    promoted_cands = [c for c in (rev, pri) if c is not None and c.promoted]
    if promoted_cands:
        promoted_cands.sort(key=lambda c: c.heldout_rmse_m)
        return promoted_cands[0]

    # Return best rejected candidate if one was fitted so callers can inspect rejection_reason
    cands = [c for c in (rev, pri) if c is not None]
    if not cands:
        return None
    cands.sort(key=lambda c: c.heldout_rmse_m)
    return cands[0]


def fit_person_segmented_skeleton(
    points_world: np.ndarray,
    *,
    observation_id: str,
    observation_time_ns: int,
    config: FourDTrackingConfig | None = None,
) -> PersonSegmentedSkeleton | None:
    """Build segmented pedestrian skeleton ONLY when full torso and lower-limb points exist."""
    cfg = config or FourDTrackingConfig()
    if not cfg.enable_articulated_person_skeleton:
        return None
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) < cfg.min_person_skeleton_points or not np.all(np.isfinite(pts)):
        return None

    z_min = float(np.min(pts[:, 2]))
    z_max = float(np.max(pts[:, 2]))
    height = z_max - z_min
    if height < cfg.min_person_height_m:
        return None

    u_z = (pts[:, 2] - z_min) / height
    head_mask = u_z >= 0.78
    torso_mask = (u_z >= 0.42) & (u_z < 0.78)
    legs_mask = u_z <= 0.38
    if (
        int(np.count_nonzero(head_mask)) < 2
        or int(np.count_nonzero(torso_mask)) < cfg.min_person_band_points
        or int(np.count_nonzero(legs_mask)) < cfg.min_person_band_points
    ):
        return None

    # Determine lateral body axis from torso/overall XY PCA
    torso_pts = pts[torso_mask]
    torso_center = np.mean(torso_pts, axis=0)
    xy_rel = pts[:, :2] - torso_center[:2]
    cov = np.cov(xy_rel.T) if len(pts) >= 4 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    lateral_xy = eigvecs[:, int(np.argmax(eigvals))]
    lateral_coord = xy_rel @ lateral_xy

    def _seg_summary(mask: np.ndarray) -> dict[str, Any]:
        sub = pts[mask]
        c = np.mean(sub, axis=0)
        ext = np.maximum(0.08, np.max(sub, axis=0) - np.min(sub, axis=0))
        return {
            "center_world_xyz": [round(float(v), 5) for v in c],
            "extent_xyz": [round(float(v), 5) for v in ext],
            "point_count": int(len(sub)),
        }

    arms_band = (u_z >= 0.45) & (u_z <= 0.76)
    arm_thresh = max(0.14, 0.35 * float(np.std(lateral_coord[torso_mask])))
    left_arm_mask = arms_band & (lateral_coord > arm_thresh)
    right_arm_mask = arms_band & (lateral_coord < -arm_thresh)
    core_torso_mask = torso_mask & (~left_arm_mask) & (~right_arm_mask)
    if int(np.count_nonzero(core_torso_mask)) < 2:
        core_torso_mask = torso_mask

    left_leg_mask = legs_mask & (lateral_coord >= 0.0)
    right_leg_mask = legs_mask & (lateral_coord < 0.0)
    if int(np.count_nonzero(left_leg_mask)) == 0 or int(np.count_nonzero(right_leg_mask)) == 0:
        return None

    segments: dict[str, dict[str, Any]] = {
        "head": _seg_summary(head_mask),
        "torso": _seg_summary(core_torso_mask),
        "left_leg": _seg_summary(left_leg_mask),
        "right_leg": _seg_summary(right_leg_mask),
    }
    if int(np.count_nonzero(left_arm_mask)) > 0:
        segments["left_arm"] = _seg_summary(left_arm_mask)
    if int(np.count_nonzero(right_arm_mask)) > 0:
        segments["right_arm"] = _seg_summary(right_arm_mask)

    pelvis = np.mean(pts[(u_z >= 0.38) & (u_z <= 0.48)], axis=0) if np.any((u_z >= 0.38) & (u_z <= 0.48)) else torso_center - [0.0, 0.0, 0.15 * height]
    neck = np.mean(pts[(u_z >= 0.74) & (u_z <= 0.82)], axis=0) if np.any((u_z >= 0.74) & (u_z <= 0.82)) else torso_center + [0.0, 0.0, 0.20 * height]
    joints = {
        "neck": tuple(round(float(v), 5) for v in neck),
        "pelvis": tuple(round(float(v), 5) for v in pelvis),
        "left_hip": tuple(round(float(v), 5) for v in np.mean(pts[left_leg_mask], axis=0)),
        "right_hip": tuple(round(float(v), 5) for v in np.mean(pts[right_leg_mask], axis=0)),
    }
    return PersonSegmentedSkeleton(
        observation_id=observation_id,
        observation_time_ns=observation_time_ns,
        height_m=float(height),
        segments=segments,
        joint_centers_world=joints,
    )


# ---------------------------------------------------------------------------
# 4D Object Tracker (Bridging CausalMemoryLedger & DynamicOccupancyRecord)
# ---------------------------------------------------------------------------


class FourDObjectTracker:
    """Causal 4D object tracker bridging ``track_id`` <-> ``instance_id`` via ``observation_id``."""

    def __init__(
        self,
        *,
        ledger: CausalMemoryLedger | None = None,
        config: FourDTrackingConfig | None = None,
    ) -> None:
        self.ledger = ledger if ledger is not None else CausalMemoryLedger()
        self.config = config or FourDTrackingConfig()
        self._entries: list[FourDStateEntry] = []
        self._instance_order: list[str] = []
        self._static_anchors: dict[str, StaticAnchorObservation] = {}
        self._appearances: dict[str, tuple[float, ...]] = {}
        self._next_instance_idx = 1
        self._next_entry_idx = 1
        self._track_to_instance: dict[str, str] = {}
        self._obs_to_instance: dict[str, str] = {}
        self._obs_to_instances: dict[str, list[str]] = {}
        self._deferred_observations: list[tuple[FourDObservationInput, int | None]] = []
        self._latest_pose_revision = 0

    def _record_obs_instance(self, obs_id: str, iid: str) -> None:
        self._obs_to_instance[obs_id] = iid
        bucket = self._obs_to_instances.setdefault(obs_id, [])
        if iid not in bucket:
            bucket.append(iid)

    def _new_instance_id(self) -> str:
        iid = f"inst_{self._next_instance_idx:04d}"
        self._next_instance_idx += 1
        self._instance_order.append(iid)
        return iid

    def _new_entry_id(self, prefix: str = "4d") -> str:
        eid = f"{prefix}_{self._next_entry_idx:06d}"
        self._next_entry_idx += 1
        return eid

    def _resolve_active_pose_revision(
        self,
        *,
        pose_revision: int | None,
        as_of_ns: int | None,
    ) -> int:
        if pose_revision is not None:
            return _require_nonneg_int(pose_revision, "pose_revision")
        max_rev = 0
        for sm_id in self.ledger._submap_revisions.keys():
            rev = self.ledger.resolve_submap_pose(sm_id, pose_revision=None, as_of_ns=as_of_ns)
            if rev is not None and rev.pose_revision > max_rev:
                max_rev = rev.pose_revision
        return max(max_rev, 0)

    def _ensure_observation_registered(
        self,
        obs_id: str,
        timestamp_ns: int,
        frame_id: str,
        submap_id: str,
    ) -> None:
        if obs_id in self.ledger._observations:
            return
        self.ledger.record_observation(
            ImmutableObservation(
                observation_id=obs_id,
                timestamp_ns=timestamp_ns,
                frame_id=frame_id,
                submap_id=submap_id,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )

    def register_static_anchor(
        self,
        anchor: StaticAnchorObservation,
        *,
        frame_id: str = "map",
    ) -> None:
        """Register or update a static background landmark anchor for shift stripping."""
        self._ensure_observation_registered(
            anchor.observation_id, anchor.observation_time_ns, frame_id, anchor.submap_id
        )
        if anchor.anchor_id not in self._static_anchors:
            self._static_anchors[anchor.anchor_id] = anchor

    def estimate_background_shift(
        self,
        curr_anchors: Sequence[StaticAnchorObservation],
        *,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
    ) -> BackgroundShiftEstimate:
        """Estimate static background translation residual under one ``pose_revision``."""
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=as_of_ns)
        prev_pts: list[np.ndarray] = []
        curr_pts: list[np.ndarray] = []
        for ca in curr_anchors:
            if as_of_ns is not None and ca.system_learned_ns is not None and ca.system_learned_ns > as_of_ns:
                continue
            self._ensure_observation_registered(
                ca.observation_id, ca.observation_time_ns, "map", ca.submap_id
            )
            pa = self._static_anchors.get(ca.anchor_id)
            if pa is None:
                continue
            if as_of_ns is not None and (
                pa.observation_time_ns > as_of_ns
                or (pa.system_learned_ns is not None and pa.system_learned_ns > as_of_ns)
            ):
                continue
            T_prev, _ = self.ledger.resolve_observation_world_pose(
                pa.observation_id, pose_revision=rev, as_of_ns=as_of_ns
            )
            T_curr, _ = self.ledger.resolve_observation_world_pose(
                ca.observation_id, pose_revision=rev, as_of_ns=as_of_ns
            )
            prev_pts.append((T_prev[:3, :3] @ np.asarray(pa.local_xyz)) + T_prev[:3, 3])
            curr_pts.append((T_curr[:3, :3] @ np.asarray(ca.local_xyz)) + T_curr[:3, 3])

        if not prev_pts:
            return BackgroundShiftEstimate(
                translation_xyz=(0.0, 0.0, 0.0),
                residual_rms_m=0.0,
                num_anchors=0,
                pose_revision=rev,
                is_valid=False,
            )
        return estimate_background_shift(
            np.vstack(prev_pts),
            np.vstack(curr_pts),
            pose_revision=rev,
        )

    def _causal_entries_by_instance(
        self,
        *,
        as_of_ns: int | None,
    ) -> dict[str, list[FourDStateEntry]]:
        grouped: dict[str, list[FourDStateEntry]] = {}
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        for ent in self._entries:
            if cutoff is not None and (ent.observation_time_ns > cutoff or ent.system_learned_ns > cutoff):
                continue
            grouped.setdefault(ent.instance_id, []).append(ent)
        for entries in grouped.values():
            entries.sort(key=lambda e: (e.observation_time_ns, e.system_learned_ns, e.entry_id))
        return grouped

    def _entry_world_pose(
        self,
        ent: FourDStateEntry,
        *,
        pose_revision: int,
        as_of_ns: int | None,
    ) -> np.ndarray:
        T_wo, _ = self.ledger.resolve_observation_world_pose(
            ent.observation_id, pose_revision=pose_revision, as_of_ns=as_of_ns
        )
        return T_wo @ ent.T_submap_obj

    def _build_snapshot(
        self,
        instance_id: str,
        entries: list[FourDStateEntry],
        *,
        pose_revision: int,
        as_of_ns: int | None,
        eval_time_ns: int | None = None,
    ) -> FourDInstanceSnapshot:
        latest = entries[-1]
        obs_entries = [e for e in entries if e.event_kind in ("observation", "identity_swapped")]
        if not obs_entries:
            obs_entries = entries

        obs_ids = tuple(dict.fromkeys(e.observation_id for e in entries))
        track_ids = tuple(dict.fromkeys(e.track_id for e in entries if e.track_id is not None))
        app_keys = tuple(dict.fromkeys(e.appearance_key for e in entries if e.appearance_key is not None))

        # Never downgrade a dynamic_agent to static_structure even when stationary
        movable_class = latest.movable_class
        if any(e.movable_class == "dynamic_agent" for e in entries):
            movable_class = "dynamic_agent"

        pose_entries = [e for e in entries if e.event_kind in ("observation", "identity_swapped")]
        if not pose_entries:
            pose_entries = [latest]
        pose_ts = [e.observation_time_ns for e in pose_entries]
        pose_ws = [self._entry_world_pose(e, pose_revision=pose_revision, as_of_ns=as_of_ns) for e in pose_entries]

        rigid_model = fit_rigid_body_model(
            pose_ts,
            pose_ws,
            sample_points_local=_aabb_corners_local(latest.extent_xyz),
        )
        articulated_model: ArticulatedJointModel | None = None
        if movable_class in ("articulated_part", "movable_furniture", "unknown") and len(pose_ts) >= self.config.min_articulation_samples:
            articulated_model = fit_articulated_model_with_heldout_gate(
                pose_ts,
                pose_ws,
                extent_xyz=latest.extent_xyz,
                config=self.config,
            )

        T_latest_world = pose_ws[-1]
        world_center = T_latest_world[:3, 3]
        world_rot = T_latest_world[:3, :3].copy()
        last_measured_ns = pose_entries[-1].observation_time_ns
        measured_bg = (
            pose_entries[-1].background_shift_xyz
            if pose_entries[-1].pose_revision == pose_revision
            else (0.0, 0.0, 0.0)
        )

        # Skeleton only when enabled and full torso+legs measured coverage exists
        skeleton: PersonSegmentedSkeleton | None = None
        if movable_class == "dynamic_agent" and pose_entries[-1].points_local is not None:
            pts_w = pose_entries[-1].points_local @ T_latest_world[:3, :3].T + T_latest_world[:3, 3]
            skeleton = fit_person_segmented_skeleton(
                pts_w,
                observation_id=pose_entries[-1].observation_id,
                observation_time_ns=pose_entries[-1].observation_time_ns,
                config=self.config,
            )

        target_t = eval_time_ns if eval_time_ns is not None else latest.observation_time_ns
        if articulated_model is not None and articulated_model.promoted:
            kin_kind = articulated_model.model_kind
            T_pred = articulated_model.predict_pose(target_t)
            pred_center = T_pred[:3, 3]
            pred_rot = T_pred[:3, :3]
        elif skeleton is not None:
            kin_kind = "person_skeleton"
            dt_s = max(0.0, float(target_t - last_measured_ns) * 1e-9)
            pred_center = world_center + np.asarray(latest.velocity_xyz_mps, dtype=np.float64) * dt_s
            pred_rot = world_rot
        elif movable_class == "dynamic_agent":
            kin_kind = "person_occupancy"
            dt_s = max(0.0, float(target_t - last_measured_ns) * 1e-9)
            pred_center = world_center + np.asarray(latest.velocity_xyz_mps, dtype=np.float64) * dt_s
            pred_rot = world_rot
        elif latest.current_motion_evidence in ("moving", "occluded_predicted") and len(pose_ts) >= 2:
            kin_kind = "rigid_6dof"
            T_pred = rigid_model.predict_pose(target_t)
            pred_center = T_pred[:3, 3]
            pred_rot = T_pred[:3, :3]
        else:
            kin_kind = "static"
            pred_center = world_center
            pred_rot = world_rot

        world_corners = _aabb_corners_local(latest.extent_xyz) @ pred_rot.T + pred_center[None, :]
        bbox_min = np.min(world_corners, axis=0)
        bbox_max = np.max(world_corners, axis=0)

        return FourDInstanceSnapshot(
            instance_id=instance_id,
            label=latest.label,
            movable_class=movable_class,
            current_motion_evidence=latest.current_motion_evidence,
            last_existence_evidence=latest.last_existence_evidence,
            world_center_xyz=(float(world_center[0]), float(world_center[1]), float(world_center[2])),
            extent_xyz=latest.extent_xyz,
            velocity_xyz_mps=latest.velocity_xyz_mps,
            confidence=latest.confidence,
            pose_revision=pose_revision,
            last_observation_time_ns=latest.observation_time_ns,
            last_measured_time_ns=last_measured_ns,
            last_system_learned_ns=latest.system_learned_ns,
            observation_ids=obs_ids,
            track_ids=track_ids,
            appearance_keys=app_keys,
            swapped_with_instance_id=latest.swapped_with_instance_id,
            ambiguity_candidate_ids=latest.ambiguity_candidate_ids,
            kinematic_model_kind=kin_kind,
            rigid_model=rigid_model,
            articulated_model=articulated_model,
            skeleton=skeleton,
            world_rotation=world_rot,
            measured_background_shift_xyz=measured_bg,
            predicted_world_center_xyz=(float(pred_center[0]), float(pred_center[1]), float(pred_center[2])),
            predicted_bbox_min_xyz=(float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
            predicted_bbox_max_xyz=(float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])),
            history=tuple(entries),
        )

    def _pair_affinity(
        self,
        snap: FourDInstanceSnapshot,
        obs: FourDObservationInput,
        obs_world_center: np.ndarray,
        bg_shift: np.ndarray,
        obs_time_ns: int,
    ) -> tuple[float, float]:
        """Return ``(cost, affinity_in_0_1)`` between an active instance and an observation."""
        if snap.label.lower() != obs.label.lower():
            return 1e9, 0.0

        # Predict instance center forward from last actual measurement time
        dt_s = max(0.0, float(obs_time_ns - snap.last_measured_time_ns) * 1e-9)
        if snap.articulated_model is not None and snap.articulated_model.promoted:
            pred_c = snap.articulated_model.predict_center(obs_time_ns)
        elif snap.movable_class == "dynamic_agent" or snap.current_motion_evidence in ("moving", "occluded_predicted"):
            pred_c = np.asarray(snap.world_center_xyz, dtype=np.float64) + np.asarray(snap.velocity_xyz_mps, dtype=np.float64) * dt_s
        else:
            pred_c = np.asarray(snap.world_center_xyz, dtype=np.float64)

        # Strip incremental static background shift between snap's frame and current frame
        prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
        delta_bg = bg_shift - prev_bg
        aligned_dist = float(np.linalg.norm((obs_world_center - delta_bg) - pred_c))
        if aligned_dist > self.config.association_gate_m:
            return 1e9, 0.0

        spatial_sim = math.exp(-(aligned_dist**2) / (2.0 * (0.45 * self.config.association_gate_m) ** 2))
        ext_a = np.asarray(snap.extent_xyz, dtype=np.float64)
        ext_b = np.asarray(obs.extent_xyz, dtype=np.float64)
        ext_ratio = float(np.min(np.minimum(ext_a, ext_b) / np.maximum(ext_a, ext_b)))

        app_a = None
        if snap.appearance_keys:
            app_a = self._appearances.get(snap.appearance_keys[-1])
        cos_sim = _cosine_similarity(app_a, obs.appearance_vector)
        if cos_sim is not None:
            app_sim = 0.5 * (cos_sim + 1.0)
            affinity = (
                self.config.spatial_weight * spatial_sim
                + self.config.appearance_weight * app_sim
                + self.config.extent_weight * ext_ratio
            )
        else:
            w_sum = self.config.spatial_weight + self.config.extent_weight
            affinity = (self.config.spatial_weight * spatial_sim + self.config.extent_weight * ext_ratio) / max(1e-6, w_sum)

        # Strong boost if track_id already bridges continuously and spatial gate holds
        if obs.track_id is not None and obs.track_id in snap.track_ids:
            affinity = min(1.0, affinity + 0.12)
        return 1.0 - affinity, float(np.clip(affinity, 0.0, 1.0))

    def _flush_deferred_observations(self, up_to_ns: int | None) -> None:
        if not self._deferred_observations:
            return
        ready: list[tuple[FourDObservationInput, int | None]] = []
        remaining: list[tuple[FourDObservationInput, int | None]] = []
        for obs, rev_hint in self._deferred_observations:
            if up_to_ns is None or obs.system_learned_ns <= up_to_ns:
                ready.append((obs, rev_hint))
            else:
                remaining.append((obs, rev_hint))
        if not ready:
            return
        self._deferred_observations = remaining
        ready.sort(key=lambda item: (item[0].system_learned_ns, item[0].observation_time_ns, item[0].observation_id))
        grouped_batches: list[tuple[int, int, int | None, list[FourDObservationInput]]] = []
        for obs, rev_hint in ready:
            if (
                grouped_batches
                and grouped_batches[-1][0] == obs.system_learned_ns
                and grouped_batches[-1][1] == obs.observation_time_ns
                and grouped_batches[-1][2] == rev_hint
            ):
                grouped_batches[-1][3].append(obs)
            else:
                grouped_batches.append((obs.system_learned_ns, obs.observation_time_ns, rev_hint, [obs]))
        for sys_t, _obs_t, rev_hint, batch in grouped_batches:
            self._step_observations_impl(
                batch,
                pose_revision=rev_hint,
                t_step=sys_t,
                mark_unmatched=False,
            )

    def step_observations(
        self,
        observations: Sequence[FourDObservationInput],
        *,
        static_anchors: Sequence[StaticAnchorObservation] = (),
        free_ray_origins_w: np.ndarray | None = None,
        free_ray_hits_w: np.ndarray | None = None,
        frustum: Mapping[str, Any] | None = None,
        pose_revision: int | None = None,
        step_time_ns: int | None = None,
    ) -> dict[str, Any]:
        """Ingest one synchronized batch of observations + optional static anchors & measured rays."""
        if step_time_ns is None:
            if observations:
                t_step = max(o.observation_time_ns for o in observations)
            elif static_anchors:
                t_step = max(a.observation_time_ns for a in static_anchors)
            else:
                raise ValueError("step_time_ns required when observations and static_anchors are empty")
        else:
            t_step = _require_nonneg_int(step_time_ns, "step_time_ns")

        for obs in observations:
            if obs.observation_time_ns > t_step:
                raise ValueError(
                    f"observation {obs.observation_id!r} timestamp {obs.observation_time_ns} > step_time_ns {t_step}"
                )

        self._flush_deferred_observations(t_step)

        learnable_now: list[FourDObservationInput] = []
        deferred_count = 0
        for obs in observations:
            if obs.system_learned_ns > t_step:
                self._deferred_observations.append((obs, pose_revision))
                deferred_count += 1
            else:
                learnable_now.append(obs)

        res = self._step_observations_impl(
            learnable_now,
            static_anchors=static_anchors,
            free_ray_origins_w=free_ray_origins_w,
            free_ray_hits_w=free_ray_hits_w,
            frustum=frustum,
            pose_revision=pose_revision,
            t_step=t_step,
        )
        res["deferred_observations"] = deferred_count
        return res

    def _step_observations_impl(
        self,
        observations: Sequence[FourDObservationInput],
        *,
        static_anchors: Sequence[StaticAnchorObservation] = (),
        free_ray_origins_w: np.ndarray | None = None,
        free_ray_hits_w: np.ndarray | None = None,
        frustum: Mapping[str, Any] | None = None,
        pose_revision: int | None = None,
        t_step: int,
        mark_unmatched: bool = True,
    ) -> dict[str, Any]:
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=t_step)
        self._latest_pose_revision = max(self._latest_pose_revision, rev)

        # Register observations & appearances on the causal ledger
        obs_world_poses: list[np.ndarray] = []
        obs_app_keys: list[str | None] = []
        for obs in observations:
            self._ensure_observation_registered(obs.observation_id, obs.observation_time_ns, obs.frame_id, obs.submap_id)
            app_key = obs.appearance_key
            if obs.appearance_vector is not None:
                app_key, _ = self.ledger.attach_appearance_embedding(
                    obs.observation_id,
                    obs.frame_id,
                    "siglip-4d",
                    obs.appearance_vector,
                    produced_ns=obs.system_learned_ns,
                    crop_id=obs.track_id or f"{obs.label}_{len(obs_app_keys)}",
                    source_label=obs.label,
                )
                self._appearances[app_key] = obs.appearance_vector
            elif app_key is not None:
                vec = self.ledger.get_appearance_vector(app_key)
                if vec is not None:
                    self._appearances[app_key] = vec
            obs_app_keys.append(app_key)
            T_wo, _ = self.ledger.resolve_observation_world_pose(
                obs.observation_id, pose_revision=rev, as_of_ns=t_step
            )
            obs_world_poses.append(T_wo @ obs.T_submap_obj)

        bg_est = self.estimate_background_shift(static_anchors, pose_revision=rev, as_of_ns=t_step)
        bg_shift = np.asarray(bg_est.translation_xyz, dtype=np.float64)
        for sa in static_anchors:
            self.register_static_anchor(sa)

        # Current causal snapshots before applying this batch
        grouped = self._causal_entries_by_instance(as_of_ns=t_step)
        active_snaps: list[FourDInstanceSnapshot] = [
            self._build_snapshot(iid, grouped[iid], pose_revision=rev, as_of_ns=t_step, eval_time_ns=t_step)
            for iid in self._instance_order
            if iid in grouped
        ]

        n_inst = len(active_snaps)
        n_obs = len(observations)
        cost_mat = np.full((n_inst, n_obs), 1e9, dtype=np.float64)
        aff_mat = np.zeros((n_inst, n_obs), dtype=np.float64)
        for i, snap in enumerate(active_snaps):
            for j, obs in enumerate(observations):
                c, aff = self._pair_affinity(snap, obs, obs_world_poses[j][:3, 3], bg_shift, obs.observation_time_ns)
                cost_mat[i, j] = c
                aff_mat[i, j] = aff

        matched_inst: set[int] = set()
        matched_obs: set[int] = set()
        ambiguous_inst_indices: set[int] = set()
        assignments: list[tuple[int, int]] = []

        if n_inst > 0 and n_obs > 0:
            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for i, j in zip(row_ind, col_ind):
                if cost_mat[i, j] >= 1e8:
                    continue
                ii_int, jj_int = int(i), int(j)
                assignments.append((ii_int, jj_int))
                matched_inst.add(ii_int)
                matched_obs.add(jj_int)

                row_affs = sorted([aff_mat[ii_int, jj] for jj in range(n_obs) if cost_mat[ii_int, jj] < 1e8], reverse=True)
                col_affs = sorted([aff_mat[ii, jj_int] for ii in range(n_inst) if cost_mat[ii, jj_int] < 1e8], reverse=True)
                row_margin = (row_affs[0] - row_affs[1]) if len(row_affs) >= 2 else 1.0
                col_margin = (col_affs[0] - col_affs[1]) if len(col_affs) >= 2 else 1.0

                if min(row_margin, col_margin) < self.config.ambiguity_margin:
                    ambiguous_inst_indices.add(ii_int)
                for other_idx, other_snap in enumerate(active_snaps):
                    if other_idx == ii_int or other_snap.label.lower() != active_snaps[ii_int].label.lower():
                        continue
                    dist_inst = float(
                        np.linalg.norm(
                            np.asarray(other_snap.predicted_world_center_xyz)
                            - np.asarray(active_snaps[ii_int].predicted_world_center_xyz)
                        )
                    )
                    if dist_inst <= self.config.crossing_distance_m and min(row_margin, col_margin) < self.config.disambiguation_margin:
                        ambiguous_inst_indices.add(ii_int)
                        ambiguous_inst_indices.add(other_idx)

            for i, j in assignments:
                snap = active_snaps[i]
                obs = observations[j]
                iid = snap.instance_id

                # Determine movable_class (dynamic_agent NEVER downgrades!)
                mc = snap.movable_class
                if mc == "dynamic_agent" or obs.movable_class == "dynamic_agent":
                    mc = "dynamic_agent"
                elif mc == "unknown" and obs.movable_class != "unknown":
                    mc = obs.movable_class

                # Background-stripped incremental displacement check (delta_bg = bg_curr - bg_prev)
                prev_c = np.asarray(snap.world_center_xyz, dtype=np.float64)
                curr_c = obs_world_poses[j][:3, 3]
                prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
                delta_bg = bg_shift - prev_bg
                rel_disp = float(np.linalg.norm((curr_c - prev_c) - delta_bg))
                speed = float(np.linalg.norm(obs.velocity_xyz_mps))
                dt_s = float(obs.observation_time_ns - snap.last_measured_time_ns) * 1e-9
                est_speed = rel_disp / dt_s if dt_s > 1e-3 else speed

                if mc == "dynamic_agent":
                    motion_ev = "moving" if max(speed, est_speed) >= self.config.moving_speed_threshold_mps else "stationary"
                elif rel_disp >= self.config.static_move_threshold_m or speed >= self.config.moving_speed_threshold_mps:
                    motion_ev = "moving"
                    if mc == "static_structure":
                        mc = "movable_furniture"
                else:
                    motion_ev = "stationary"

                exist_ev = "pending_ambiguity" if int(i) in ambiguous_inst_indices else "present_measured"
                cand_ids = (
                    tuple(
                        active_snaps[ii].instance_id
                        for ii in sorted(ambiguous_inst_indices)
                        if active_snaps[ii].label.lower() == snap.label.lower()
                    )
                    if exist_ev == "pending_ambiguity"
                    else ()
                )

                ent = FourDStateEntry(
                    entry_id=self._new_entry_id(),
                    instance_id=iid,
                    observation_id=obs.observation_id,
                    observation_time_ns=obs.observation_time_ns,
                    system_learned_ns=obs.system_learned_ns,
                    pose_revision=rev,
                    submap_id=obs.submap_id,
                    track_id=obs.track_id,
                    label=obs.label,
                    movable_class=mc,
                    current_motion_evidence=motion_ev,
                    last_existence_evidence=exist_ev,
                    local_center_xyz=obs.local_center_xyz,
                    extent_xyz=obs.extent_xyz,
                    T_submap_obj=obs.T_submap_obj,
                    velocity_xyz_mps=obs.velocity_xyz_mps,
                    confidence=obs.confidence,
                    appearance_key=obs_app_keys[j],
                    ambiguity_candidate_ids=cand_ids,
                    background_shift_xyz=bg_est.translation_xyz,
                    event_kind="observation",
                    points_local=obs.points_local,
                )
                self._entries.append(ent)
                self._record_obs_instance(obs.observation_id, iid)
                if obs.track_id is not None:
                    self._track_to_instance[obs.track_id] = iid
                self._sync_ledger_instance_link(ent, obs, status="observed")

        # Mark secondary crossing instances as pending_ambiguity if not matched directly
        for ii in sorted(ambiguous_inst_indices):
            if ii in matched_inst:
                continue
            snap = active_snaps[ii]
            cand_ids = tuple(
                active_snaps[k].instance_id
                for k in sorted(ambiguous_inst_indices)
                if active_snaps[k].label.lower() == snap.label.lower()
            )
            last_ent = snap.history[-1]
            self._entries.append(
                FourDStateEntry(
                    entry_id=self._new_entry_id("amb"),
                    instance_id=snap.instance_id,
                    observation_id=last_ent.observation_id,
                    observation_time_ns=t_step,
                    system_learned_ns=t_step,
                    pose_revision=rev,
                    submap_id=last_ent.submap_id,
                    track_id=last_ent.track_id,
                    label=snap.label,
                    movable_class=snap.movable_class,
                    current_motion_evidence="occluded_predicted"
                    if snap.movable_class == "dynamic_agent"
                    else last_ent.current_motion_evidence,
                    last_existence_evidence="pending_ambiguity",
                    local_center_xyz=last_ent.local_center_xyz,
                    extent_xyz=last_ent.extent_xyz,
                    T_submap_obj=last_ent.T_submap_obj,
                    velocity_xyz_mps=last_ent.velocity_xyz_mps,
                    confidence=snap.confidence,
                    appearance_key=last_ent.appearance_key,
                    ambiguity_candidate_ids=cand_ids,
                    background_shift_xyz=bg_est.translation_xyz,
                    event_kind="ambiguity_entered",
                )
            )

        # Unmatched active instances: run oriented 3D Slab free-ray test if rays supplied; else keep not_visible
        ray_evidences: list[RayClearingEvidence] = []
        if mark_unmatched:
            for i, snap in enumerate(active_snaps):
                if i in matched_inst or i in ambiguous_inst_indices:
                    continue
                if snap.last_existence_evidence == "observed_empty_at_old_pose":
                    continue
                last_ent = snap.history[-1]
                prev_bg = np.asarray(snap.measured_background_shift_xyz, dtype=np.float64)
                delta_bg = bg_shift - prev_bg
                aligned_center = np.asarray(snap.world_center_xyz, dtype=np.float64) + delta_bg
                if free_ray_origins_w is not None and free_ray_hits_w is not None:
                    ray_ev = evaluate_free_ray_visibility(
                        instance_id=snap.instance_id,
                        observation_id=f"raycheck:{t_step}:{snap.instance_id}",
                        observation_time_ns=t_step,
                        system_learned_ns=t_step,
                        pose_revision=rev,
                        box_center_world=aligned_center,
                        box_extent_xyz=snap.extent_xyz,
                        ray_origins_world=free_ray_origins_w,
                        ray_hits_world=free_ray_hits_w,
                        box_rotation_world=snap.world_rotation,
                        config=self.config,
                        frustum=frustum,
                    )
                    ray_evidences.append(ray_ev)
                    outcome = ray_ev.outcome
                else:
                    outcome = "not_visible"

                if outcome == "observed_empty_at_old_pose":
                    new_conf = max(0.02, snap.confidence * self.config.empty_confidence_decay)
                    self._entries.append(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("empty"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence="unknown",
                            last_existence_evidence="observed_empty_at_old_pose",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=(0.0, 0.0, 0.0),
                            confidence=new_conf,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="empty_ray_check",
                        )
                    )
                    self._sync_ledger_status_update(last_ent, obs_time_ns=t_step, status="observed_empty_at_old_pose", conf=new_conf)
                elif outcome == "present_measured":
                    self._entries.append(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("rayhit"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence=last_ent.current_motion_evidence,
                            last_existence_evidence="present_measured",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=last_ent.velocity_xyz_mps,
                            confidence=snap.confidence,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="ray_hit_confirm",
                        )
                    )
                elif outcome == "not_visible":
                    dt_gap_s = float(t_step - snap.last_measured_time_ns) * 1e-9
                    is_moving_occluded = (
                        snap.movable_class == "dynamic_agent" or snap.current_motion_evidence in ("moving", "occluded_predicted")
                    ) and dt_gap_s <= self.config.max_occlusion_gap_s
                    motion_ev = (
                        "occluded_predicted"
                        if is_moving_occluded
                        else (
                            "unknown"
                            if dt_gap_s > self.config.max_occlusion_gap_s
                            and (snap.movable_class == "dynamic_agent" or last_ent.current_motion_evidence == "occluded_predicted")
                            else last_ent.current_motion_evidence
                        )
                    )
                    self._entries.append(
                        FourDStateEntry(
                            entry_id=self._new_entry_id("occ"),
                            instance_id=snap.instance_id,
                            observation_id=last_ent.observation_id,
                            observation_time_ns=t_step,
                            system_learned_ns=t_step,
                            pose_revision=rev,
                            submap_id=last_ent.submap_id,
                            track_id=last_ent.track_id,
                            label=snap.label,
                            movable_class=snap.movable_class,
                            current_motion_evidence=motion_ev,
                            last_existence_evidence="not_visible",
                            local_center_xyz=last_ent.local_center_xyz,
                            extent_xyz=last_ent.extent_xyz,
                            T_submap_obj=last_ent.T_submap_obj,
                            velocity_xyz_mps=last_ent.velocity_xyz_mps,
                            confidence=snap.confidence,
                            appearance_key=last_ent.appearance_key,
                            background_shift_xyz=bg_est.translation_xyz,
                            event_kind="occluded_predicted",
                        )
                    )

        # Spawn new instances for unmatched observations
        for j, obs in enumerate(observations):
            if j in matched_obs:
                continue
            iid = self._new_instance_id()
            speed = float(np.linalg.norm(obs.velocity_xyz_mps))
            motion_ev = (
                "moving"
                if speed >= self.config.moving_speed_threshold_mps
                else ("stationary" if obs.movable_class != "unknown" else "unknown")
            )
            ent = FourDStateEntry(
                entry_id=self._new_entry_id(),
                instance_id=iid,
                observation_id=obs.observation_id,
                observation_time_ns=obs.observation_time_ns,
                system_learned_ns=obs.system_learned_ns,
                pose_revision=rev,
                submap_id=obs.submap_id,
                track_id=obs.track_id,
                label=obs.label,
                movable_class=obs.movable_class,
                current_motion_evidence=motion_ev,
                last_existence_evidence="present_measured",
                local_center_xyz=obs.local_center_xyz,
                extent_xyz=obs.extent_xyz,
                T_submap_obj=obs.T_submap_obj,
                velocity_xyz_mps=obs.velocity_xyz_mps,
                confidence=obs.confidence,
                appearance_key=obs_app_keys[j],
                background_shift_xyz=bg_est.translation_xyz,
                event_kind="observation",
                points_local=obs.points_local,
            )
            self._entries.append(ent)
            self._record_obs_instance(obs.observation_id, iid)
            if obs.track_id is not None:
                self._track_to_instance[obs.track_id] = iid
            self._sync_ledger_instance_link(ent, obs, status="observed")

        return {
            "step_time_ns": t_step,
            "pose_revision": rev,
            "background_shift": {
                "translation_xyz": list(bg_est.translation_xyz),
                "residual_rms_m": bg_est.residual_rms_m,
                "num_anchors": bg_est.num_anchors,
                "is_valid": bg_est.is_valid,
            },
            "ray_evidences": [
                {
                    "instance_id": r.instance_id,
                    "outcome": r.outcome,
                    "clearing_rays": r.clearing_rays,
                    "hitting_rays": r.hitting_rays,
                    "occluded_before_box_rays": r.occluded_before_box_rays,
                }
                for r in ray_evidences
            ],
        }

    def _sync_ledger_instance_link(
        self,
        ent: FourDStateEntry,
        obs: FourDObservationInput,
        *,
        status: str,
    ) -> None:
        self.ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id=f"lk:{ent.entry_id}",
                instance_id=ent.instance_id,
                observation_id=obs.observation_id,
                frame_id=obs.frame_id,
                timestamp_ns=obs.observation_time_ns,
                learned_ns=obs.system_learned_ns,
                local_center_xyz=obs.local_center_xyz,
                local_extent_xyz=obs.extent_xyz,
                label=obs.label,
                confidence=obs.confidence,
                feature_model_ver="siglip-4d",
                appearance_key=ent.appearance_key,
                existence_status=status,
                instance_version=1,
            )
        )

    def _sync_ledger_status_update(
        self,
        last_ent: FourDStateEntry,
        *,
        obs_time_ns: int,
        status: str,
        conf: float,
    ) -> None:
        obs_rec = self.ledger._observations[last_ent.observation_id]
        self.ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id=f"lk_upd:{self._new_entry_id('lk')}",
                instance_id=last_ent.instance_id,
                observation_id=last_ent.observation_id,
                frame_id=obs_rec.frame_id,
                timestamp_ns=obs_rec.timestamp_ns,
                learned_ns=max(obs_rec.timestamp_ns, obs_time_ns),
                local_center_xyz=last_ent.local_center_xyz,
                local_extent_xyz=last_ent.extent_xyz,
                label=last_ent.label,
                confidence=conf,
                feature_model_ver="siglip-4d",
                appearance_key=last_ent.appearance_key,
                existence_status=status,
                instance_version=2,
            )
        )

    def submit_delayed_disambiguation(
        self,
        *,
        provisional_instance_id: str,
        true_instance_id: str,
        observation_id: str,
        observation_time_ns: int,
        system_learned_ns: int,
        submap_id: str | None = None,
        local_center_xyz: tuple[float, float, float] | None = None,
        extent_xyz: tuple[float, float, float] | None = None,
        appearance_vector: Sequence[float] | None = None,
        pose_revision: int | None = None,
        confidence: float = 0.95,
    ) -> list[FourDStateEntry]:
        """Resolve a crossing ``pending_ambiguity`` state via delayed visual/geometric evidence.

        Appends new causal entries stamped at ``system_learned_ns`` (never mutating prior
        history), preserving strict zero-future-leakage for queries with ``as_of_ns < system_learned_ns``.
        """
        obs_t = _require_nonneg_int(observation_time_ns, "observation_time_ns")
        sys_t = _require_nonneg_int(system_learned_ns, "system_learned_ns")
        if sys_t < obs_t:
            raise ValueError("system_learned_ns must be >= observation_time_ns")
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=sys_t)

        prov_entries = [
            e
            for e in self._entries
            if e.instance_id == provisional_instance_id
            and e.event_kind != "identity_swapped"
            and e.observation_time_ns <= obs_t
            and e.system_learned_ns <= sys_t
        ]
        true_entries = [
            e
            for e in self._entries
            if e.instance_id == true_instance_id
            and e.event_kind != "identity_swapped"
            and e.observation_time_ns <= obs_t
            and e.system_learned_ns <= sys_t
        ]
        if not prov_entries or not true_entries:
            raise ValueError("both provisional_instance_id and true_instance_id must exist")
        prov_entries.sort(key=lambda e: (e.observation_time_ns, e.system_learned_ns, e.entry_id))
        true_entries.sort(key=lambda e: (e.observation_time_ns, e.system_learned_ns, e.entry_id))
        prov_last = prov_entries[-1]
        true_last = true_entries[-1]

        def _latest_app(entries_seq: Sequence[FourDStateEntry]) -> tuple[float, ...] | None:
            for e in reversed(entries_seq):
                if e.appearance_key and e.appearance_key in self._appearances:
                    return self._appearances[e.appearance_key]
            return None

        swapped = provisional_instance_id != true_instance_id
        norm_app = _l2_normalize_optional(appearance_vector)
        if norm_app is not None:
            true_app = _latest_app(true_entries)
            prov_app = _latest_app(prov_entries)
            if true_app is not None:
                sim_true = _cosine_similarity(true_app, norm_app)
                if sim_true is not None and sim_true < self.config.min_disambiguation_cosine:
                    raise ValueError(
                        f"appearance mismatch for true_instance_id={true_instance_id!r}: cosine={sim_true:.3f} < {self.config.min_disambiguation_cosine:.3f}"
                    )
                if swapped and prov_app is not None and sim_true is not None:
                    sim_prov = _cosine_similarity(prov_app, norm_app)
                    if sim_prov is not None and sim_true <= sim_prov:
                        raise ValueError(
                            f"appearance favors provisional_instance_id={provisional_instance_id!r} ({sim_prov:.3f} >= {sim_true:.3f}); swap rejected"
                        )

        sm_id = submap_id or prov_last.submap_id
        self._ensure_observation_registered(observation_id, obs_t, "map", sm_id)
        app_key = true_last.appearance_key
        if norm_app is not None:
            app_key, _ = self.ledger.attach_appearance_embedding(
                observation_id,
                "map",
                "siglip-4d",
                norm_app,
                produced_ns=sys_t,
                crop_id=true_instance_id,
                source_label=true_last.label,
            )
            self._appearances[app_key] = tuple(self.ledger.get_appearance_vector(app_key) or ())

        exist_ev = "identity_swapped" if swapped else "present_measured"
        center = local_center_xyz if local_center_xyz is not None else prov_last.local_center_xyz
        ext = extent_xyz if extent_xyz is not None else true_last.extent_xyz

        created: list[FourDStateEntry] = []
        ent_true = FourDStateEntry(
            entry_id=self._new_entry_id("swap" if swapped else "disamb"),
            instance_id=true_instance_id,
            observation_id=observation_id,
            observation_time_ns=obs_t,
            system_learned_ns=sys_t,
            pose_revision=rev,
            submap_id=sm_id,
            track_id=prov_last.track_id,
            label=true_last.label,
            movable_class=true_last.movable_class,
            current_motion_evidence=prov_last.current_motion_evidence,
            last_existence_evidence=exist_ev,
            local_center_xyz=center,
            extent_xyz=ext,
            T_submap_obj=_make_pose_from_center(center),
            velocity_xyz_mps=prov_last.velocity_xyz_mps,
            confidence=float(confidence),
            appearance_key=app_key,
            swapped_with_instance_id=provisional_instance_id if swapped else None,
            event_kind="identity_swapped" if swapped else "observation",
        )
        self._entries.append(ent_true)
        created.append(ent_true)
        self._record_obs_instance(observation_id, true_instance_id)
        if prov_last.track_id is not None:
            self._track_to_instance[prov_last.track_id] = true_instance_id

        if swapped:
            self._sync_ledger_status_update(
                ent_true,
                obs_time_ns=sys_t,
                status="identity_swapped",
                conf=float(confidence),
            )
        return created

    def ingest_dynamic_occupancy_records(
        self,
        records: Sequence[Any],
        *,
        observation_id: str,
        submap_id: str,
        T_world_submap: np.ndarray | None = None,
        appearance_vectors: Mapping[str, Sequence[float]] | None = None,
        system_learned_ns: int | None = None,
        pose_revision: int | None = None,
        state_time_s: float | None = None,
        default_extent_xyz: tuple[float, float, float] = (0.65, 0.65, 1.70),
    ) -> dict[str, Any]:
        """Bridge Mainline 3 ``DynamicOccupancyRecord`` items into 4D causal instances."""
        T_ws = np.eye(4, dtype=np.float64) if T_world_submap is None else validate_rigid_pose(T_world_submap)
        T_sw = invert(T_ws)
        obs_list: list[FourDObservationInput] = []
        app_map = appearance_vectors or {}
        max_ts = 0 if state_time_s is None else max(0, int(round(float(state_time_s) * 1e9)))
        for rec in records:
            ts_ns = max(0, int(round(float(rec.state_time_s) * 1e9)))
            max_ts = max(max_ts, ts_ns)
            pos_w = np.asarray(rec.position_xyz_m, dtype=np.float64)
            pos_sub = (T_sw[:3, :3] @ pos_w) + T_sw[:3, 3]
            obs_list.append(
                FourDObservationInput(
                    observation_id=f"{observation_id}:{rec.track_id}",
                    observation_time_ns=ts_ns,
                    system_learned_ns=system_learned_ns if system_learned_ns is not None else ts_ns,
                    submap_id=submap_id,
                    label="person",
                    local_center_xyz=(float(pos_sub[0]), float(pos_sub[1]), float(pos_sub[2])),
                    extent_xyz=default_extent_xyz,
                    movable_class="dynamic_agent",
                    track_id=str(rec.track_id),
                    confidence=float(rec.confidence),
                    appearance_vector=app_map.get(str(rec.track_id)),
                    velocity_xyz_mps=tuple(float(v) for v in rec.velocity_xyz_mps),
                    frame_id=str(rec.frame_id),
                    pose_revision=pose_revision,
                )
            )
        return self.step_observations(
            obs_list,
            pose_revision=pose_revision,
            step_time_ns=max_ts if (obs_list or state_time_s is not None) else (system_learned_ns or 0),
        )

    def resolve_instance_id_for_track(self, track_id: str) -> str | None:
        return self._track_to_instance.get(track_id)

    def resolve_instance_id_for_observation(self, observation_id: str) -> str | None:
        return self._obs_to_instance.get(observation_id)

    def resolve_instances_for_observation(self, observation_id: str) -> tuple[str, ...]:
        return tuple(self._obs_to_instances.get(observation_id, ()))

    def query_state(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        movable_class: str | None = None,
        include_stale: bool = True,
        eval_time_ns: int | None = None,
    ) -> dict[str, Any]:
        """Strictly causal query under single ``pose_revision`` with zero future leakage."""
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        self._flush_deferred_observations(cutoff)
        rev = self._resolve_active_pose_revision(pose_revision=pose_revision, as_of_ns=cutoff)
        grouped = self._causal_entries_by_instance(as_of_ns=cutoff)

        instances: list[FourDInstanceSnapshot] = []
        for iid in self._instance_order:
            entries = grouped.get(iid)
            if not entries:
                continue
            snap = self._build_snapshot(
                iid,
                entries,
                pose_revision=rev,
                as_of_ns=cutoff,
                eval_time_ns=eval_time_ns if eval_time_ns is not None else cutoff,
            )
            if movable_class is not None and snap.movable_class != movable_class:
                continue
            if not include_stale and snap.last_existence_evidence == "observed_empty_at_old_pose":
                continue
            instances.append(snap)

        return {
            "schema": FOUR_D_SCHEMA,
            "as_of_ns": cutoff,
            "pose_revision": rev,
            "instances": instances,
        }

    def query_instance(
        self,
        instance_id: str,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        eval_time_ns: int | None = None,
    ) -> FourDInstanceSnapshot | None:
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision, eval_time_ns=eval_time_ns)
        for snap in res["instances"]:
            if snap.instance_id == instance_id:
                return snap
        return None

    def query_static_structure(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> list[FourDInstanceSnapshot]:
        """Return static-structure instances; strictly excludes all ``dynamic_agent`` objects."""
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision)
        return [
            snap
            for snap in res["instances"]
            if snap.movable_class == "static_structure"
        ]

    def to_scene_deltas(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> list[dict[str, Any]]:
        """Emit ADR-0005 ``SceneDelta`` events for downstream Mainline 1 arbiter / Mainline 2 memory."""
        res = self.query_state(as_of_ns=as_of_ns, pose_revision=pose_revision)
        deltas: list[dict[str, Any]] = []
        for snap in res["instances"]:
            ev = snap.last_existence_evidence
            if ev == "observed_empty_at_old_pose":
                delta_kind = "target_stale"
            elif ev == "identity_swapped":
                delta_kind = "identity_swapped"
            elif ev == "pending_ambiguity":
                delta_kind = "pending_ambiguity"
            elif ev == "present_measured":
                delta_kind = "target_candidate"
            else:
                delta_kind = "not_visible"
            deltas.append(
                {
                    "delta_kind": delta_kind,
                    "instance_id": snap.instance_id,
                    "label": snap.label,
                    "movable_class": snap.movable_class,
                    "current_motion_evidence": snap.current_motion_evidence,
                    "last_existence_evidence": snap.last_existence_evidence,
                    "observation_ids": list(snap.observation_ids),
                    "pose_revision": snap.pose_revision,
                    "world_center_xyz": list(snap.world_center_xyz),
                    "confidence": snap.confidence,
                    "swapped_with_instance_id": snap.swapped_with_instance_id,
                    "observation_time_ns": snap.last_observation_time_ns,
                    "system_learned_ns": snap.last_system_learned_ns,
                }
            )
        return deltas
