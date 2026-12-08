"""Schema constants, validation/geometry helpers, and public dataclasses for 4D tracking."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ..core import validate_rigid_pose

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

