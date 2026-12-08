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

from .kinematics import (
    estimate_background_shift,
    evaluate_free_ray_visibility,
    fit_articulated_model_with_heldout_gate,
    fit_person_segmented_skeleton,
    fit_rigid_body_model,
    fit_rigid_se3_kabsch,
    ray_aabb_slab_intersect,
)
from .tracker import FourDObjectTracker
from .types import (
    FOUR_D_SCHEMA,
    VALID_EXISTENCE_EVIDENCE,
    VALID_KINEMATIC_MODEL_KINDS,
    VALID_MOTION_EVIDENCE,
    VALID_MOVABLE_CLASSES,
    ArticulatedJointModel,
    BackgroundShiftEstimate,
    FourDInstanceSnapshot,
    FourDObservationInput,
    FourDStateEntry,
    FourDTrackingConfig,
    PersonSegmentedSkeleton,
    RayClearingEvidence,
    RigidBodyModel,
    StaticAnchorObservation,
)

__all__ = [
    "FOUR_D_SCHEMA",
    "VALID_EXISTENCE_EVIDENCE",
    "VALID_KINEMATIC_MODEL_KINDS",
    "VALID_MOTION_EVIDENCE",
    "VALID_MOVABLE_CLASSES",
    "ArticulatedJointModel",
    "BackgroundShiftEstimate",
    "FourDInstanceSnapshot",
    "FourDObservationInput",
    "FourDObjectTracker",
    "FourDStateEntry",
    "FourDTrackingConfig",
    "PersonSegmentedSkeleton",
    "RayClearingEvidence",
    "RigidBodyModel",
    "StaticAnchorObservation",
    "estimate_background_shift",
    "evaluate_free_ray_visibility",
    "fit_articulated_model_with_heldout_gate",
    "fit_person_segmented_skeleton",
    "fit_rigid_body_model",
    "fit_rigid_se3_kabsch",
    "ray_aabb_slab_intersect",
]
