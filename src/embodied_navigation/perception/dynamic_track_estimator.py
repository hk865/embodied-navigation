"""30 Hz IMM dynamic track estimator and rejectable tangential photometric updater.

Strictly zero deep learning dependencies (pure NumPy/SciPy/stdlib). Implements:
- ``DynamicOccupancyRecord`` and ``LocalizationHealth`` contracts aligned with
  Mainline 1 (``feat/agent-streaming-monitor``);
- ``DynamicTrackIMMTracker`` (Constant-Velocity CV + Stationary ST 6D IMM filter)
  with robust torso-core fitting and limb-inclusive physical collision envelopes;
- ``TangentialPhotometricUpdater`` with camera-LiDAR extrinsic parallax handling,
  camera-view static z-buffer occlusion culling, ROI inward erosion, orthonormal
  tangential-only Gauss-Newton alignment, and 4-gate clean rejection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import aabb_obb_disjoint

VALID_OCCUPANCY_SOURCES = ("lidar_measured", "vision_updated", "predicted")
VALID_OCCUPANCY_STATES = ("occupied", "unknown", "clear", "free")
VALID_HEALTH_STATUSES = (
    "healthy",
    "prior_localization",
    "needs_active_loop",
    "degraded_vio",
    "degraded_lidar",
    "zupt_stationary",
    "loop_revision_jump",
    "unknown",
)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number")
    return out


def _finite_vec3(values: Sequence[Any] | np.ndarray, name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3")
    return (
        _finite_float(values[0], f"{name}[0]"),
        _finite_float(values[1], f"{name}[1]"),
        _finite_float(values[2], f"{name}[2]"),
    )


def _logsumexp(values: np.ndarray) -> float:
    m = float(np.max(values))
    return m + math.log(float(np.sum(np.exp(values - m))))


@dataclass(frozen=True)
class DynamicOccupancyRecord:
    """Mainline 3 -> SCAN / Mainline 1 dynamic track occupancy contract."""

    track_id: str
    frame_id: str = "map"
    state_time_s: float = 0.0
    last_measured_time_s: float = 0.0
    position_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_xyz_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    covariance: tuple[float, ...] = ()
    valid_until_s: float | None = None
    source: str = "lidar_measured"
    occupancy: str = "unknown"
    min_distance_m: float | None = None
    blocking_corridor: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise ValueError("track_id must be a non-empty string")
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("frame_id must be a non-empty string")
        if self.source not in VALID_OCCUPANCY_SOURCES:
            raise ValueError(f"unsupported occupancy source: {self.source!r}")
        if self.occupancy not in VALID_OCCUPANCY_STATES:
            raise ValueError(f"unsupported occupancy state: {self.occupancy!r}")
        object.__setattr__(self, "state_time_s", _finite_float(self.state_time_s, "state_time_s"))
        object.__setattr__(
            self,
            "last_measured_time_s",
            _finite_float(self.last_measured_time_s, "last_measured_time_s"),
        )
        object.__setattr__(self, "position_xyz_m", _finite_vec3(self.position_xyz_m, "position_xyz_m"))
        object.__setattr__(self, "velocity_xyz_mps", _finite_vec3(self.velocity_xyz_mps, "velocity_xyz_mps"))
        cov = tuple(_finite_float(v, "covariance") for v in self.covariance)
        object.__setattr__(self, "covariance", cov)
        if self.valid_until_s is not None:
            object.__setattr__(self, "valid_until_s", _finite_float(self.valid_until_s, "valid_until_s"))
        if self.min_distance_m is not None:
            d = _finite_float(self.min_distance_m, "min_distance_m")
            if d < 0.0:
                raise ValueError("min_distance_m must be non-negative")
            object.__setattr__(self, "min_distance_m", d)
        object.__setattr__(self, "blocking_corridor", bool(self.blocking_corridor))
        conf = _finite_float(self.confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", conf)

    def is_fresh(self, now_s: float, *, max_future_skew_s: float = 0.05) -> bool:
        now = float(now_s)
        if not math.isfinite(now):
            return False
        if self.state_time_s > now + max_future_skew_s:
            return False
        if self.last_measured_time_s > now + max_future_skew_s:
            return False
        return self.valid_until_s is None or now <= self.valid_until_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_id": self.frame_id,
            "state_time_s": self.state_time_s,
            "last_measured_time_s": self.last_measured_time_s,
            "position_xyz_m": list(self.position_xyz_m),
            "velocity_xyz_mps": list(self.velocity_xyz_mps),
            "covariance": list(self.covariance),
            "valid_until_s": self.valid_until_s,
            "source": self.source,
            "occupancy": self.occupancy,
            "min_distance_m": self.min_distance_m,
            "blocking_corridor": self.blocking_corridor,
            "confidence": self.confidence,
        }

    def to_arbiter_dict(self) -> dict[str, Any]:
        """Serialize with ``'clear'`` mapped to ``'free'`` for Mainline 1 arbiter compatibility."""
        out = self.to_dict()
        if out["occupancy"] == "clear":
            out["occupancy"] = "free"
        return out


def localization_health_from_backend_status(
    backend_status: dict[str, Any] | None,
    *,
    max_travel_since_loop_m: float = 20.0,
    max_loop_age_s: float = 180.0,
) -> dict[str, Any]:
    """Build a Mainline 1 compatible ``LocalizationHealth`` dictionary from backend stats."""
    if not isinstance(backend_status, dict) or not backend_status:
        return {
            "status": "unknown",
            "degradation_type": "none",
            "needs_active_loop": False,
            "recommended_action": "none",
            "travel_since_last_loop_m": None,
            "last_loop_age_s": None,
            "pose_revision": 0,
            "loop_jump_m": 0.0,
            "evidence_reason": "",
        }
    stats = backend_status.get("stats")
    s = stats if isinstance(stats, dict) else backend_status

    raw_rev = s.get("pose_revision", backend_status.get("pose_revision", 0))
    pose_rev = int(raw_rev) if isinstance(raw_rev, int) and not isinstance(raw_rev, bool) and raw_rev >= 0 else 0

    raw_jump = s.get("loop_jump_m", backend_status.get("loop_jump_m", 0.0))
    try:
        loop_jump = max(0.0, float(raw_jump)) if raw_jump is not None and not isinstance(raw_jump, bool) else 0.0
    except (TypeError, ValueError):
        loop_jump = 0.0
    if not math.isfinite(loop_jump):
        loop_jump = 0.0

    degradation = str(s.get("degradation_type") or backend_status.get("degradation_type") or "none").strip()
    explicit_status = s.get("status") or backend_status.get("status")

    raw_travel = s.get("travel_since_last_loop_m", backend_status.get("travel_since_last_loop_m"))
    raw_age = s.get("last_loop_age_s", backend_status.get("last_loop_age_s"))
    travel_m = (
        float(raw_travel)
        if isinstance(raw_travel, (int, float)) and not isinstance(raw_travel, bool) and math.isfinite(float(raw_travel))
        else None
    )
    age_s = (
        float(raw_age)
        if isinstance(raw_age, (int, float)) and not isinstance(raw_age, bool) and math.isfinite(float(raw_age))
        else None
    )

    if isinstance(explicit_status, str) and explicit_status in VALID_HEALTH_STATUSES:
        status = explicit_status
        needs_loop = bool(s.get("needs_active_loop", status == "needs_active_loop"))
    elif degradation in ("degraded_vio", "vio_diverged"):
        status = "degraded_vio"
        needs_loop = False
    elif degradation in ("degraded_lidar", "lidar_degraded"):
        status = "degraded_lidar"
        needs_loop = False
    elif loop_jump > 0.0 and bool(s.get("loop_revised", backend_status.get("loop_revised", False))):
        status = "loop_revision_jump"
        needs_loop = False
    elif (travel_m is not None and travel_m > max_travel_since_loop_m) or (
        age_s is not None and age_s > max_loop_age_s
    ):
        status = "needs_active_loop"
        needs_loop = True
    elif bool(s.get("zupt_active", False)):
        status = "zupt_stationary"
        needs_loop = False
    elif s.get("mode") == "prior_localization":
        status = "prior_localization"
        needs_loop = False
    elif travel_m is not None or age_s is not None:
        status = "healthy"
        needs_loop = False
    else:
        status = "unknown"
        needs_loop = False

    rec = str(
        s.get("recommended_action")
        or backend_status.get("recommended_action")
        or (
            "active_relocalize_spin"
            if needs_loop
            else "replan" if status in ("degraded_vio", "degraded_lidar", "loop_revision_jump") else "none"
        )
    )
    return {
        "status": status,
        "degradation_type": degradation,
        "needs_active_loop": needs_loop,
        "recommended_action": rec,
        "travel_since_last_loop_m": travel_m,
        "last_loop_age_s": age_s,
        "pose_revision": pose_rev,
        "loop_jump_m": loop_jump,
        "evidence_reason": str(s.get("reason") or backend_status.get("reason") or ""),
    }


@dataclass(frozen=True)
class IMMTrackerConfig:
    """Configuration for the 6D Constant-Velocity + Stationary IMM tracker."""

    cluster_radius_m: float = 0.45
    min_cluster_points: int = 4
    association_gate_m: float = 1.2
    occupancy_margin_m: float = 0.25
    corridor_half_width_m: float = 0.75
    corridor_block_distance_m: float = 3.5
    torso_core_quantile: float = 0.65
    torso_mad_scale: float = 1.5
    lidar_pos_sigma_m: float = 0.05
    cv_accel_noise_density: float = 2.0
    st_pos_noise_density: float = 0.01
    st_vel_decay_tau_s: float = 0.04
    st_vel_noise_density: float = 0.05
    transition_matrix: tuple[tuple[float, float], tuple[float, float]] = ((0.92, 0.08), (0.10, 0.90))
    transition_ref_dt_s: float = 0.1
    initial_pos_sigma_m: float = 0.15
    initial_vel_sigma_mps: float = 2.0
    min_converged_measurements: int = 2
    velocity_converged_std_mps: float = 1.1
    track_valid_horizon_s: float = 0.45
    track_timeout_s: float = 0.80
    frame_id: str = "map"

    def __post_init__(self) -> None:
        for name in (
            "cluster_radius_m",
            "association_gate_m",
            "occupancy_margin_m",
            "corridor_half_width_m",
            "corridor_block_distance_m",
            "torso_mad_scale",
            "lidar_pos_sigma_m",
            "cv_accel_noise_density",
            "st_pos_noise_density",
            "st_vel_decay_tau_s",
            "st_vel_noise_density",
            "initial_pos_sigma_m",
            "initial_vel_sigma_mps",
            "velocity_converged_std_mps",
            "track_valid_horizon_s",
            "track_timeout_s",
            "transition_ref_dt_s",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.1 <= self.torso_core_quantile <= 1.0:
            raise ValueError("torso_core_quantile must lie in [0.1, 1.0]")
        if self.min_cluster_points < 1 or self.min_converged_measurements < 1:
            raise ValueError("min_cluster_points and min_converged_measurements must be >= 1")
        P_tr = np.asarray(self.transition_matrix, dtype=np.float64)
        if P_tr.shape != (2, 2) or np.any(P_tr <= 0.0) or not np.allclose(P_tr.sum(axis=1), [1.0, 1.0], atol=1e-6):
            raise ValueError("transition_matrix must be a positive 2x2 row-stochastic matrix")
        if float(np.trace(P_tr)) <= 1.0:
            raise ValueError("transition_matrix must have trace > 1.0 for continuous-time semigroup scaling")


@dataclass
class TrackVisualPatch:
    """LiDAR-anchored unoccluded torso patch in world frame."""

    ref_time_s: float
    ref_centroid_world: np.ndarray
    points_world: np.ndarray  # (P, 3)
    intensities: np.ndarray  # (P,)
    total_roi_pixels: int


@dataclass
class DynamicCluster:
    """Cluster of dynamic LiDAR points split into torso core and limb envelope."""

    points_world: np.ndarray
    core_points_world: np.ndarray
    torso_centroid: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray


def fit_torso_and_limb_envelope(
    cluster_points: np.ndarray,
    *,
    occupancy_margin_m: float = 0.25,
    core_quantile: float = 0.65,
    mad_scale: float = 1.5,
) -> DynamicCluster:
    """Lock kinematic fit onto robust torso core while bounding full limbs for safety."""
    pts = np.asarray(cluster_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("cluster_points must be non-empty with shape (K, 3)")

    bbox_min = np.min(pts, axis=0) - occupancy_margin_m
    bbox_max = np.max(pts, axis=0) + occupancy_margin_m

    if len(pts) < 6:
        centroid = np.median(pts, axis=0)
        return DynamicCluster(
            points_world=pts,
            core_points_world=pts,
            torso_centroid=centroid,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
        )

    med = np.median(pts, axis=0)
    radial_xy = np.linalg.norm(pts[:, :2] - med[:2], axis=1)
    dist_3d = np.linalg.norm(pts - med, axis=1)
    mad_3d = float(np.median(np.abs(dist_3d - float(np.median(dist_3d)))))
    r_cut = float(np.quantile(radial_xy, core_quantile))
    d_cut = float(np.median(dist_3d)) + mad_scale * max(mad_3d, 0.05)

    # Also suppress extreme lower-leg outliers when cluster spans vertical human height.
    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    z_ok = np.ones(len(pts), dtype=bool)
    if z_span > 0.8:
        z_low = float(np.quantile(pts[:, 2], 0.20))
        z_high = float(np.quantile(pts[:, 2], 0.92))
        z_ok = (pts[:, 2] >= z_low) & (pts[:, 2] <= z_high)

    core_mask = (radial_xy <= max(r_cut, 0.12)) & (dist_3d <= d_cut) & z_ok
    if int(np.count_nonzero(core_mask)) < 3:
        # Fallback to closest points around coordinate-wise median.
        order = np.argsort(dist_3d, kind="stable")[: max(3, len(pts) // 2)]
        core_mask = np.zeros(len(pts), dtype=bool)
        core_mask[order] = True

    core_pts = pts[core_mask]
    torso_centroid = np.mean(core_pts, axis=0)
    return DynamicCluster(
        points_world=pts,
        core_points_world=core_pts,
        torso_centroid=torso_centroid,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
    )


def cluster_dynamic_points(
    points_world: np.ndarray,
    *,
    cluster_radius_m: float = 0.45,
    min_cluster_points: int = 4,
    occupancy_margin_m: float = 0.25,
    core_quantile: float = 0.65,
    mad_scale: float = 1.5,
) -> list[DynamicCluster]:
    """Cluster 3D dynamic points via Euclidean connected components."""
    pts = np.asarray(points_world, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points_world must have shape (N, 3)")
    if len(pts) < min_cluster_points:
        return []

    tree = cKDTree(pts)
    adj = tree.query_ball_tree(tree, r=cluster_radius_m)
    visited = np.zeros(len(pts), dtype=bool)
    clusters: list[DynamicCluster] = []
    for idx in range(len(pts)):
        if visited[idx]:
            continue
        queue = [idx]
        visited[idx] = True
        comp: list[int] = []
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        if len(comp) >= min_cluster_points:
            clusters.append(
                fit_torso_and_limb_envelope(
                    pts[comp],
                    occupancy_margin_m=occupancy_margin_m,
                    core_quantile=core_quantile,
                    mad_scale=mad_scale,
                )
            )
    return clusters


class IMMTrackState:
    """Single 6D (position + velocity) 2-model (CV + Stationary) IMM track."""

    def __init__(
        self,
        track_id: str,
        initial_pos: np.ndarray,
        stamp_s: float,
        config: IMMTrackerConfig,
        *,
        cluster: DynamicCluster | None = None,
    ) -> None:
        self.track_id = track_id
        self.config = config
        self.mode_probs = np.array([0.5, 0.5], dtype=np.float64)

        x0 = np.zeros(6, dtype=np.float64)
        x0[:3] = np.asarray(initial_pos, dtype=np.float64)
        self.mode_means = np.stack([x0.copy(), x0.copy()], axis=0)

        p_var = config.initial_pos_sigma_m**2
        v_var = config.initial_vel_sigma_mps**2
        P0 = np.diag([p_var, p_var, p_var, v_var, v_var, v_var])
        P_st = np.diag([p_var, p_var, p_var, 0.25 * v_var, 0.25 * v_var, 0.25 * v_var])
        self.mode_covs = np.stack([P0, P_st], axis=0)

        self.state_time_s = float(stamp_s)
        self.last_measured_time_s = float(stamp_s)
        self.last_lidar_time_s = float(stamp_s)
        self.source = "lidar_measured"
        self.measurement_count = 1
        self.lidar_measurement_count = 1
        self.vision_update_count = 0
        self.vision_reject_count = 0
        self.ref_visual_patch: TrackVisualPatch | None = None

        if cluster is not None:
            self.bbox_min = cluster.bbox_min.copy()
            self.bbox_max = cluster.bbox_max.copy()
            self.core_points_world = cluster.core_points_world.copy()
        else:
            m = config.occupancy_margin_m
            self.bbox_min = x0[:3] - m
            self.bbox_max = x0[:3] + m
            self.core_points_world = x0[:3][None, :].copy()

    def mean_6d(self) -> np.ndarray:
        return self.mode_probs[0] * self.mode_means[0] + self.mode_probs[1] * self.mode_means[1]

    def cov_6d(self) -> np.ndarray:
        mu = self.mode_probs
        mean = self.mean_6d()
        out = np.zeros((6, 6), dtype=np.float64)
        for j in range(2):
            diff = self.mode_means[j] - mean
            out += mu[j] * (self.mode_covs[j] + np.outer(diff, diff))
        return 0.5 * (out + out.T)

    @property
    def position_world(self) -> np.ndarray:
        return self.mean_6d()[:3]

    @property
    def velocity_world(self) -> np.ndarray:
        return self.mean_6d()[3:]

    @property
    def is_converged(self) -> bool:
        if self.measurement_count < self.config.min_converged_measurements:
            return False
        vel_cov = self.cov_6d()[3:, 3:]
        rms_vel_std = math.sqrt(max(0.0, float(np.trace(vel_cov)) / 3.0))
        return rms_vel_std <= self.config.velocity_converged_std_mps

    def _model_matrices(self, dt: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        c = self.config
        I3 = np.eye(3, dtype=np.float64)
        Z3 = np.zeros((3, 3), dtype=np.float64)

        # Model 0: Constant Velocity (CV)
        F_cv = np.block([[I3, dt * I3], [Z3, I3]])
        qa = c.cv_accel_noise_density
        Q_cv = qa * np.block(
            [[(dt**3 / 3.0) * I3, (dt**2 / 2.0) * I3], [(dt**2 / 2.0) * I3, dt * I3]]
        )

        # Model 1: Stationary (ST) with rapid velocity damping
        alpha = math.exp(-dt / c.st_vel_decay_tau_s)
        F_st = np.block([[I3, Z3], [Z3, alpha * I3]])
        Q_st = np.block(
            [
                [(c.st_pos_noise_density**2 * max(dt, 1e-4)) * I3, Z3],
                [Z3, (c.st_vel_noise_density**2 * max(dt, 1e-4)) * I3],
            ]
        )
        return [F_cv, F_st], [0.5 * (Q_cv + Q_cv.T), 0.5 * (Q_st + Q_st.T)]

    def _scaled_transition_matrix(self, dt: float) -> np.ndarray:
        """Continuous-time semigroup scaling Pi(dt) = Pi^(dt / ref_dt) for 2x2 Markov chain."""
        Pi_ref = np.asarray(self.config.transition_matrix, dtype=np.float64)
        alpha = float(Pi_ref[0, 1])
        beta = float(Pi_ref[1, 0])
        denom = alpha + beta
        lam2 = max(1e-12, 1.0 - denom)
        power = dt / self.config.transition_ref_dt_s
        lam2_p = lam2**power
        steady = np.array([[beta, alpha], [beta, alpha]], dtype=np.float64) / denom
        decay = np.array([[alpha, -alpha], [-beta, beta]], dtype=np.float64) / denom
        Pi = steady + lam2_p * decay
        Pi = np.clip(Pi, 1e-12, 1.0)
        Pi /= Pi.sum(axis=1, keepdims=True)
        return Pi

    def predict(self, target_time_s: float) -> np.ndarray:
        """Advance IMM state to ``target_time_s`` via mixing + model prediction."""
        t = _finite_float(target_time_s, "target_time_s")
        dt = t - self.state_time_s
        if dt < -1e-9:
            raise ValueError(f"backward prediction requested: {t} < {self.state_time_s}")
        if dt <= 1e-9:
            return self.mean_6d()

        old_pos = self.position_world.copy()
        Pi = self._scaled_transition_matrix(dt)
        mu = self.mode_probs
        c_bar = np.maximum(Pi.T @ mu, 1e-12)  # predicted mode probabilities

        # IMM interaction / mixing
        mixed_means = np.zeros((2, 6), dtype=np.float64)
        mixed_covs = np.zeros((2, 6, 6), dtype=np.float64)
        for j in range(2):
            w_ij = (Pi[:, j] * mu) / c_bar[j]
            mixed_means[j] = w_ij[0] * self.mode_means[0] + w_ij[1] * self.mode_means[1]
            for i in range(2):
                diff = self.mode_means[i] - mixed_means[j]
                mixed_covs[j] += w_ij[i] * (self.mode_covs[i] + np.outer(diff, diff))

        F_list, Q_list = self._model_matrices(dt)
        pred_means = np.zeros((2, 6), dtype=np.float64)
        pred_covs = np.zeros((2, 6, 6), dtype=np.float64)
        for j in range(2):
            pred_means[j] = F_list[j] @ mixed_means[j]
            P_pred = F_list[j] @ mixed_covs[j] @ F_list[j].T + Q_list[j]
            pred_covs[j] = 0.5 * (P_pred + P_pred.T)

        self.mode_probs = c_bar / float(np.sum(c_bar))
        self.mode_means = pred_means
        self.mode_covs = pred_covs
        self.state_time_s = t
        self.source = "predicted"

        delta_p = self.position_world - old_pos
        self.bbox_min += delta_p
        self.bbox_max += delta_p
        self.core_points_world += delta_p
        return self.mean_6d()

    def update_linear(
        self,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        meas_time_s: float,
        *,
        source: str,
        cluster: DynamicCluster | None = None,
    ) -> np.ndarray:
        """Apply linear measurement (z = Hx + v, cov=R) at ``meas_time_s`` to IMM."""
        if source not in ("lidar_measured", "vision_updated"):
            raise ValueError(f"measurement source must be lidar_measured or vision_updated, got {source!r}")
        t_meas = _finite_float(meas_time_s, "meas_time_s")
        if t_meas < self.state_time_s - 1e-9:
            raise ValueError(
                f"late out-of-order observation rejected: {t_meas:.6f}s < {self.state_time_s:.6f}s"
            )
        if t_meas > self.state_time_s + 1e-9:
            self.predict(t_meas)
        t_final = max(self.state_time_s, t_meas)

        z_arr = np.asarray(z, dtype=np.float64)
        H_arr = np.asarray(H, dtype=np.float64)
        R_arr = 0.5 * (np.asarray(R, dtype=np.float64) + np.asarray(R, dtype=np.float64).T)
        m = len(z_arr)
        I6 = np.eye(6, dtype=np.float64)

        old_pos = self.position_world.copy()
        log_weights = np.zeros(2, dtype=np.float64)
        upd_means = np.zeros((2, 6), dtype=np.float64)
        upd_covs = np.zeros((2, 6, 6), dtype=np.float64)

        for j in range(2):
            x_j = self.mode_means[j]
            P_j = self.mode_covs[j]
            y_j = z_arr - H_arr @ x_j
            S_j = H_arr @ P_j @ H_arr.T + R_arr
            S_j = 0.5 * (S_j + S_j.T) + 1e-12 * np.eye(m)
            sign, logdet = np.linalg.slogdet(S_j)
            if sign <= 0.0:
                logdet = 0.0
            S_inv_y = np.linalg.solve(S_j, y_j)
            mahal = float(y_j @ S_inv_y)
            log_lik = -0.5 * (m * math.log(2.0 * math.pi) + logdet + mahal)
            log_weights[j] = math.log(max(1e-12, float(self.mode_probs[j]))) + log_lik

            K_j = np.linalg.solve(S_j, H_arr @ P_j).T
            upd_means[j] = x_j + K_j @ y_j
            IKH = I6 - K_j @ H_arr
            P_upd = IKH @ P_j @ IKH.T + K_j @ R_arr @ K_j.T
            upd_covs[j] = 0.5 * (P_upd + P_upd.T)

        lse = _logsumexp(log_weights)
        new_mu = np.exp(log_weights - lse)
        new_mu = np.clip(new_mu, 1e-6, 1.0)
        new_mu /= float(np.sum(new_mu))

        self.mode_probs = new_mu
        self.mode_means = upd_means
        self.mode_covs = upd_covs
        self.state_time_s = t_final
        self.last_measured_time_s = max(self.last_measured_time_s, t_final)
        self.source = source
        self.measurement_count += 1
        if source == "lidar_measured":
            self.lidar_measurement_count += 1
            self.last_lidar_time_s = max(self.last_lidar_time_s, t_final)
        else:
            self.vision_update_count += 1

        if cluster is not None:
            self.bbox_min = cluster.bbox_min.copy()
            self.bbox_max = cluster.bbox_max.copy()
            self.core_points_world = cluster.core_points_world.copy()
        else:
            delta_p = self.position_world - old_pos
            self.bbox_min += delta_p
            self.bbox_max += delta_p
            self.core_points_world += delta_p
        return self.mean_6d()

    def min_distance_to_point(self, point_xyz: np.ndarray) -> float:
        """Distance from ``point_xyz`` to limb-inclusive inflated AABB."""
        p = np.asarray(point_xyz, dtype=np.float64)
        clamped = np.clip(p, self.bbox_min, self.bbox_max)
        return float(np.linalg.norm(p - clamped))

    def to_occupancy_record(
        self,
        *,
        robot_pose_world: np.ndarray | None = None,
    ) -> DynamicOccupancyRecord:
        mean = self.mean_6d()
        cov = self.cov_6d()
        pos = mean[:3]
        vel = mean[3:]

        min_dist: float | None = None
        blocking = False
        if robot_pose_world is not None:
            T_wb = np.asarray(robot_pose_world, dtype=np.float64)
            robot_pos = T_wb[:3, 3]
            R_wb = T_wb[:3, :3]
            min_dist = self.min_distance_to_point(robot_pos)
            # Check in robot body frame if limb-inclusive inflated box intersects forward corridor.
            box_center_world = 0.5 * (self.bbox_min + self.bbox_max)
            box_half = 0.5 * (self.bbox_max - self.bbox_min)
            R_bw = R_wb.T
            c_body = R_bw @ (box_center_world - robot_pos)
            z_span_body = float(np.sum(np.abs(R_bw[2, :]) * box_half))
            lo_corridor = np.array(
                [-0.3, -self.config.corridor_half_width_m, min(-2.0, float(c_body[2]) - z_span_body - 1.0)],
                dtype=np.float64,
            )
            hi_corridor = np.array(
                [self.config.corridor_block_distance_m, self.config.corridor_half_width_m, max(3.0, float(c_body[2]) + z_span_body + 1.0)],
                dtype=np.float64,
            )
            obb_body = {"c": c_body, "h": box_half, "r": R_bw}
            blocking = not aabb_obb_disjoint(lo_corridor, hi_corridor, obb_body, eps=1e-9)

        occupancy = "occupied" if self.is_converged else "unknown"
        age_s = max(0.0, self.state_time_s - self.last_measured_time_s)
        conf = max(0.1, min(1.0, math.exp(-age_s / max(1e-3, self.config.track_valid_horizon_s))))
        if not self.is_converged:
            conf = min(conf, 0.5)

        return DynamicOccupancyRecord(
            track_id=self.track_id,
            frame_id=self.config.frame_id,
            state_time_s=self.state_time_s,
            last_measured_time_s=self.last_measured_time_s,
            position_xyz_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            velocity_xyz_mps=(float(vel[0]), float(vel[1]), float(vel[2])),
            covariance=tuple(float(v) for v in cov.ravel()),
            valid_until_s=self.last_measured_time_s + self.config.track_valid_horizon_s,
            source=self.source,
            occupancy=occupancy,
            min_distance_m=min_dist,
            blocking_corridor=blocking,
            confidence=conf,
        )


class DynamicTrackIMMTracker:
    """Multi-target 30 Hz IMM tracker with 10 Hz LiDAR clustering & association."""

    def __init__(self, config: IMMTrackerConfig | None = None) -> None:
        self.config = config or IMMTrackerConfig()
        self.tracks: dict[str, IMMTrackState] = {}
        self._next_id: int = 1
        self.last_lidar_matched_ids: set[str] = set()

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self.last_lidar_matched_ids.clear()

    def prune_expired(self, now_s: float) -> list[str]:
        expired = [
            tid
            for tid, tr in self.tracks.items()
            if (now_s - tr.last_measured_time_s) > self.config.track_timeout_s
        ]
        for tid in expired:
            del self.tracks[tid]
        return expired

    def update_from_lidar(
        self,
        dynamic_points_world: np.ndarray,
        stamp_s: float,
        *,
        robot_pose_world: np.ndarray | None = None,
    ) -> list[DynamicOccupancyRecord]:
        """Cluster 10 Hz dynamic points, associate to tracks, and update IMM states."""
        t = _finite_float(stamp_s, "stamp_s")
        self.prune_expired(t)
        self.last_lidar_matched_ids = set()
        if any(t < tr.state_time_s - 1e-9 for tr in self.tracks.values()):
            # Ignore late out-of-order LiDAR frame without rolling back newer track clocks.
            return [
                self.tracks[tid].to_occupancy_record(robot_pose_world=robot_pose_world)
                for tid in sorted(self.tracks.keys())
            ]
        for tr in self.tracks.values():
            if t > tr.state_time_s:
                tr.predict(t)

        c = self.config
        clusters = cluster_dynamic_points(
            dynamic_points_world,
            cluster_radius_m=c.cluster_radius_m,
            min_cluster_points=c.min_cluster_points,
            occupancy_margin_m=c.occupancy_margin_m,
            core_quantile=c.torso_core_quantile,
            mad_scale=c.torso_mad_scale,
        )

        track_ids = list(self.tracks.keys())
        matched_tracks: set[int] = set()
        matched_clusters: set[int] = set()

        if track_ids and clusters:
            cost = np.full((len(track_ids), len(clusters)), 1e9, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                pred_pos = self.tracks[tid].position_world
                for ci, cl in enumerate(clusters):
                    d = float(np.linalg.norm(cl.torso_centroid - pred_pos))
                    if d <= c.association_gate_m:
                        cost[ti, ci] = d
            row_ind, col_ind = linear_sum_assignment(cost)
            H_lidar = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)])
            R_lidar = (c.lidar_pos_sigma_m**2) * np.eye(3, dtype=np.float64)
            for ti, ci in zip(row_ind, col_ind):
                if cost[ti, ci] <= c.association_gate_m:
                    matched_tracks.add(int(ti))
                    matched_clusters.add(int(ci))
                    tid = track_ids[ti]
                    tr = self.tracks[tid]
                    tr.update_linear(
                        clusters[ci].torso_centroid,
                        H_lidar,
                        R_lidar,
                        t,
                        source="lidar_measured",
                        cluster=clusters[ci],
                    )
                    self.last_lidar_matched_ids.add(tid)

        for ci, cl in enumerate(clusters):
            if ci in matched_clusters:
                continue
            tid = f"dyn_{self._next_id:04d}"
            self._next_id += 1
            self.tracks[tid] = IMMTrackState(
                tid,
                cl.torso_centroid,
                t,
                c,
                cluster=cl,
            )
            self.last_lidar_matched_ids.add(tid)

        return [
            self.tracks[tid].to_occupancy_record(robot_pose_world=robot_pose_world)
            for tid in sorted(self.tracks.keys())
        ]

    def predict_all(
        self,
        target_time_s: float,
        *,
        robot_pose_world: np.ndarray | None = None,
    ) -> list[DynamicOccupancyRecord]:
        """Advance all active tracks to ``target_time_s`` at 30 Hz via IMM prediction."""
        t = _finite_float(target_time_s, "target_time_s")
        self.prune_expired(t)
        records: list[DynamicOccupancyRecord] = []
        for tid in sorted(self.tracks.keys()):
            tr = self.tracks[tid]
            if t > tr.state_time_s:
                tr.predict(t)
            records.append(tr.to_occupancy_record(robot_pose_world=robot_pose_world))
        return records


@dataclass(frozen=True)
class TangentialBasis:
    """Orthonormal basis (e_u, e_v) strictly orthogonal to line-of-sight d."""

    d_cam: np.ndarray
    e_u_cam: np.ndarray
    e_v_cam: np.ndarray
    d_world: np.ndarray
    e_u_world: np.ndarray
    e_v_world: np.ndarray


def compute_tangential_basis(p_cam: np.ndarray, R_cam_world: np.ndarray) -> TangentialBasis:
    """Construct orthonormal tangent plane (e_u, e_v) orthogonal to d = p_cam / ||p_cam||."""
    p = np.asarray(p_cam, dtype=np.float64)
    norm_p = float(np.linalg.norm(p))
    if norm_p <= 1e-6 or not np.isfinite(norm_p):
        raise ValueError("p_cam must be finite and non-zero")
    d = p / norm_p

    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e_u = ref - float(np.dot(ref, d)) * d
    e_u /= float(np.linalg.norm(e_u))
    e_v = np.cross(d, e_u)
    e_v /= float(np.linalg.norm(e_v))

    R_wc = np.asarray(R_cam_world, dtype=np.float64).T
    return TangentialBasis(
        d_cam=d,
        e_u_cam=e_u,
        e_v_cam=e_v,
        d_world=R_wc @ d,
        e_u_world=R_wc @ e_u,
        e_v_world=R_wc @ e_v,
    )


@dataclass(frozen=True)
class TangentialPhotometricConfig:
    """Configuration for 20-30 Hz object-centric tangential photometric alignment."""

    roi_erosion_px: int = 4
    roi_erosion_ratio: float = 0.18
    patch_stride_px: int = 2
    min_depth_m: float = 0.35
    max_depth_m: float = 25.0
    occlusion_margin_m: float = 0.20
    occlusion_grid_px: int = 7
    min_valid_pixels: int = 16
    min_valid_pixel_ratio: float = 0.35
    min_gradient_energy: float = 25.0
    max_hessian_cond: float = 50.0
    min_hessian_eigenvalue: float = 1e-2
    max_photometric_rmse: float = 28.0
    small_residual_floor: float = 12.0
    max_residual_ratio: float = 0.85
    max_chi2_gate: float = 9.21
    intensity_sigma: float = 4.0
    min_tangential_sigma_m: float = 0.02
    max_step_m: float = 0.40
    max_iters: int = 10
    convergence_tol_m: float = 1e-4
    zero_mean_patch: bool = True

    def __post_init__(self) -> None:
        if self.roi_erosion_px < 0 or self.patch_stride_px < 1 or self.occlusion_grid_px < 1:
            raise ValueError("pixel stride/erosion parameters out of range")
        if self.min_valid_pixels < 4 or not 0.0 < self.min_valid_pixel_ratio <= 1.0:
            raise ValueError("min_valid_pixels/ratio invalid")
        for name in (
            "min_depth_m",
            "max_depth_m",
            "occlusion_margin_m",
            "min_gradient_energy",
            "max_hessian_cond",
            "min_hessian_eigenvalue",
            "max_photometric_rmse",
            "small_residual_floor",
            "max_residual_ratio",
            "max_chi2_gate",
            "intensity_sigma",
            "min_tangential_sigma_m",
            "max_step_m",
            "convergence_tol_m",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class PhotometricUpdateResult:
    """Outcome of one object-centric tangential photometric update attempt."""

    accepted: bool
    reject_reason: str
    delta_tan_m: np.ndarray
    tangential_basis: TangentialBasis | None
    H_tan: np.ndarray
    R_tan: np.ndarray
    I_world_3x3: np.ndarray
    valid_pixel_ratio: float
    n_valid_pixels: int
    gradient_energy: float
    hessian_cond: float
    rmse_before: float
    rmse_after: float
    chi2_innovation: float


def _build_static_zbuffer(
    static_points_world: np.ndarray | None,
    R_cam_world: np.ndarray,
    t_cam_world: np.ndarray,
    K: np.ndarray,
    img_shape: tuple[int, int],
    *,
    min_depth_m: float,
    occlusion_grid_px: int,
) -> np.ndarray:
    """Project static background points into camera viewpoint and dilate z-buffer."""
    h, w = img_shape
    zbuf = np.full((h, w), np.inf, dtype=np.float64)
    if static_points_world is None or len(static_points_world) == 0:
        return zbuf

    pts = np.asarray(static_points_world, dtype=np.float64)
    p_cam = pts @ R_cam_world.T + t_cam_world
    front = p_cam[:, 2] > min_depth_m
    if not np.any(front):
        return zbuf

    p_cam = p_cam[front]
    uv_h = p_cam @ K.T
    u = np.rint(uv_h[:, 0] / uv_h[:, 2]).astype(np.int64)
    v = np.rint(uv_h[:, 1] / uv_h[:, 2]).astype(np.int64)
    in_bounds = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not np.any(in_bounds):
        return zbuf

    u = u[in_bounds]
    v = v[in_bounds]
    z = p_cam[in_bounds, 2]
    np.minimum.at(zbuf, (v, u), z)

    rad = occlusion_grid_px // 2
    if rad > 0:
        dilated = zbuf.copy()
        for dv in range(-rad, rad + 1):
            for du in range(-rad, rad + 1):
                if dv == 0 and du == 0:
                    continue
                v_src_lo = max(0, -dv)
                v_src_hi = h - max(0, dv)
                v_dst_lo = max(0, dv)
                v_dst_hi = h - max(0, -dv)
                u_src_lo = max(0, -du)
                u_src_hi = w - max(0, du)
                u_dst_lo = max(0, du)
                u_dst_hi = w - max(0, -du)
                dilated[v_dst_lo:v_dst_hi, u_dst_lo:u_dst_hi] = np.minimum(
                    dilated[v_dst_lo:v_dst_hi, u_dst_lo:u_dst_hi],
                    zbuf[v_src_lo:v_src_hi, u_src_lo:u_src_hi],
                )
        zbuf = dilated
    return zbuf


def _bilinear_sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample ``img`` at floating coordinates ``(u, v)``."""
    h, w = img.shape
    valid = (u >= 0.0) & (u <= float(w - 1) - 1e-6) & (v >= 0.0) & (v <= float(h - 1) - 1e-6)
    vals = np.zeros(len(u), dtype=np.float64)
    if not np.any(valid):
        return vals, valid
    uv = u[valid]
    vv = v[valid]
    u0 = np.floor(uv).astype(np.int64)
    v0 = np.floor(vv).astype(np.int64)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = uv - u0
    dv = vv - v0
    vals[valid] = (
        (1.0 - du) * (1.0 - dv) * img[v0, u0]
        + du * (1.0 - dv) * img[v0, u1]
        + (1.0 - du) * dv * img[v1, u0]
        + du * dv * img[v1, u1]
    )
    return vals, valid


def _normalize_gray(gray: np.ndarray) -> np.ndarray:
    arr = np.asarray(gray, dtype=np.float64)
    if arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("gray image must be finite 2D array")
    if arr.size > 0 and float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0 + 1e-6:
        return arr * 255.0
    return arr


class TangentialPhotometricUpdater:
    """Object-centric 2D tangential-only photometric tracker with clean rejection."""

    def __init__(self, config: TangentialPhotometricConfig | None = None) -> None:
        self.config = config or TangentialPhotometricConfig()

    def build_reference_patch(
        self,
        track: IMMTrackState,
        gray_ref: np.ndarray,
        K: np.ndarray,
        T_cam_world_ref: np.ndarray,
        *,
        ref_time_s: float,
        static_points_world: np.ndarray | None = None,
    ) -> TrackVisualPatch | None:
        """Cull camera-view occlusions, erode ROI inward, and anchor torso patch in 3D."""
        c = self.config
        img = _normalize_gray(gray_ref)
        h, w = img.shape
        K_arr = np.asarray(K, dtype=np.float64)
        T_cw = np.asarray(T_cam_world_ref, dtype=np.float64)
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

        zbuf = _build_static_zbuffer(
            static_points_world,
            R_cw,
            t_cw,
            K_arr,
            (h, w),
            min_depth_m=c.min_depth_m,
            occlusion_grid_px=c.occlusion_grid_px,
        )

        # 1) Project torso core points into camera frame and apply occlusion culling FIRST.
        pts_core = track.core_points_world
        if len(pts_core) == 0:
            return None
        p_cam = pts_core @ R_cw.T + t_cw
        in_front = (p_cam[:, 2] > c.min_depth_m) & (p_cam[:, 2] < c.max_depth_m)
        if not np.any(in_front):
            return None

        p_cam = p_cam[in_front]
        uv_h = p_cam @ K_arr.T
        u_pts = uv_h[:, 0] / uv_h[:, 2]
        v_pts = uv_h[:, 1] / uv_h[:, 2]
        in_img = (u_pts >= 0.0) & (u_pts < float(w)) & (v_pts >= 0.0) & (v_pts < float(h))
        if not np.any(in_img):
            return None

        u_pts = u_pts[in_img]
        v_pts = v_pts[in_img]
        z_pts = p_cam[in_img, 2]
        ui = np.clip(np.rint(u_pts).astype(np.int64), 0, w - 1)
        vi = np.clip(np.rint(v_pts).astype(np.int64), 0, h - 1)
        unoccluded = z_pts <= zbuf[vi, ui] + c.occlusion_margin_m
        if not np.any(unoccluded):
            return None

        u_vis = u_pts[unoccluded]
        v_vis = v_pts[unoccluded]
        z_vis = z_pts[unoccluded]
        z_torso = float(np.median(z_vis))

        # 2) Erode ROI inward AFTER occlusion culling to eliminate 0.311 m parallax edge bleeding.
        u_min, u_max = float(np.min(u_vis)), float(np.max(u_vis))
        v_min, v_max = float(np.min(v_vis)), float(np.max(v_vis))
        span_u = u_max - u_min
        span_v = v_max - v_min
        pad_u = min(0.35 * span_u, max(float(c.roi_erosion_px), 0.5 * c.roi_erosion_ratio * span_u))
        pad_v = min(0.35 * span_v, max(float(c.roi_erosion_px), 0.5 * c.roi_erosion_ratio * span_v))

        # Ensure non-degenerate interior even for compact/distant targets.
        u_lo = max(1.0, min(u_min + pad_u, 0.5 * (u_min + u_max) - 2.0))
        u_hi = min(float(w - 2), max(u_max - pad_u, 0.5 * (u_min + u_max) + 2.0))
        v_lo = max(1.0, min(v_min + pad_v, 0.5 * (v_min + v_max) - 2.0))
        v_hi = min(float(h - 2), max(v_max - pad_v, 0.5 * (v_min + v_max) + 2.0))
        if u_hi <= u_lo or v_hi <= v_lo:
            return None

        stride = float(c.patch_stride_px)
        ug = np.arange(u_lo, u_hi + 1e-6, stride, dtype=np.float64)
        vg = np.arange(v_lo, v_hi + 1e-6, stride, dtype=np.float64)
        if len(ug) * len(vg) < c.min_valid_pixels and stride > 1.0:
            ug = np.arange(u_lo, u_hi + 1e-6, 1.0, dtype=np.float64)
            vg = np.arange(v_lo, v_hi + 1e-6, 1.0, dtype=np.float64)
        uu, vv = np.meshgrid(ug, vg)
        u_flat = uu.ravel()
        v_flat = vv.ravel()
        total_roi = len(u_flat)
        if total_roi < c.min_valid_pixels:
            return None

        # Filter interior ROI pixels against camera static z-buffer as well.
        ugi = np.clip(np.rint(u_flat).astype(np.int64), 0, w - 1)
        vgi = np.clip(np.rint(v_flat).astype(np.int64), 0, h - 1)
        roi_unocc = z_torso <= zbuf[vgi, ugi] + c.occlusion_margin_m
        if int(np.count_nonzero(roi_unocc)) < c.min_valid_pixels:
            return None

        u_ok = u_flat[roi_unocc]
        v_ok = v_flat[roi_unocc]
        intensities, valid_samp = _bilinear_sample(img, u_ok, v_ok)
        u_ok = u_ok[valid_samp]
        v_ok = v_ok[valid_samp]
        intensities = intensities[valid_samp]
        if len(intensities) < c.min_valid_pixels:
            return None

        # Unproject eroded interior pixels at torso depth into world frame.
        fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
        cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
        x_cam = (u_ok - cx) / fx * z_torso
        y_cam = (v_ok - cy) / fy * z_torso
        pts_cam = np.column_stack([x_cam, y_cam, np.full_like(x_cam, z_torso)])
        R_wc = R_cw.T
        t_wc = -R_wc @ t_cw
        pts_world = pts_cam @ R_wc.T + t_wc

        patch = TrackVisualPatch(
            ref_time_s=float(ref_time_s),
            ref_centroid_world=track.position_world.copy(),
            points_world=pts_world,
            intensities=intensities,
            total_roi_pixels=total_roi,
        )
        track.ref_visual_patch = patch
        return patch

    def _reject(
        self,
        reason: str,
        *,
        basis: TangentialBasis | None = None,
        valid_ratio: float = 0.0,
        n_valid: int = 0,
        grad_energy: float = 0.0,
        cond: float = float("inf"),
        rmse_before: float = float("inf"),
        rmse_after: float = float("inf"),
        chi2: float = float("inf"),
    ) -> PhotometricUpdateResult:
        return PhotometricUpdateResult(
            accepted=False,
            reject_reason=reason,
            delta_tan_m=np.zeros(2, dtype=np.float64),
            tangential_basis=basis,
            H_tan=np.zeros((2, 2), dtype=np.float64),
            R_tan=np.eye(2, dtype=np.float64),
            I_world_3x3=np.zeros((3, 3), dtype=np.float64),
            valid_pixel_ratio=valid_ratio,
            n_valid_pixels=n_valid,
            gradient_energy=grad_energy,
            hessian_cond=cond,
            rmse_before=rmse_before,
            rmse_after=rmse_after,
            chi2_innovation=chi2,
        )

    def evaluate_and_update(
        self,
        track: IMMTrackState,
        gray_cur: np.ndarray,
        K: np.ndarray,
        T_cam_world_cur: np.ndarray,
        *,
        cur_time_s: float,
        static_points_world: np.ndarray | None = None,
    ) -> PhotometricUpdateResult:
        """Run rejectable 2D tangential Gauss-Newton update on ``track`` at ``cur_time_s``."""
        c = self.config
        if cur_time_s < track.state_time_s - 1e-9:
            track.vision_reject_count += 1
            return self._reject("stale_or_late_observation")
        if cur_time_s > track.state_time_s:
            track.predict(cur_time_s)

        patch = track.ref_visual_patch
        if patch is None or len(patch.points_world) < c.min_valid_pixels:
            track.vision_reject_count += 1
            return self._reject("no_reference_patch")

        img = _normalize_gray(gray_cur)
        h, w = img.shape
        K_arr = np.asarray(K, dtype=np.float64)
        fx, fy = float(K_arr[0, 0]), float(K_arr[1, 1])
        cx, cy = float(K_arr[0, 2]), float(K_arr[1, 2])
        T_cw = np.asarray(T_cam_world_cur, dtype=np.float64)
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

        p_pred_world = track.position_world.copy()
        p_pred_cam = R_cw @ p_pred_world + t_cw
        if p_pred_cam[2] <= c.min_depth_m or p_pred_cam[2] >= c.max_depth_m:
            track.vision_reject_count += 1
            return self._reject("target_out_of_depth_range")

        basis = compute_tangential_basis(p_pred_cam, R_cw)
        zbuf_cur = _build_static_zbuffer(
            static_points_world,
            R_cw,
            t_cw,
            K_arr,
            (h, w),
            min_depth_m=c.min_depth_m,
            occlusion_grid_px=c.occlusion_grid_px,
        )

        # Precompute image spatial gradients (central differences).
        grad_y, grad_x = np.gradient(img)
        P_pred_world = patch.points_world + (p_pred_world - patch.ref_centroid_world)
        P_pred_cam = P_pred_world @ R_cw.T + t_cw

        E_uv_cam = np.column_stack([basis.e_u_cam, basis.e_v_cam])  # (3, 2)
        delta = np.zeros(2, dtype=np.float64)

        rmse_before = float("inf")
        rmse_after = float("inf")
        grad_energy = 0.0
        cond_num = float("inf")
        valid_ratio = 0.0
        n_valid = 0
        H_tan = np.zeros((2, 2), dtype=np.float64)

        for it in range(c.max_iters):
            P_cur_cam = P_pred_cam + delta[0] * basis.e_u_cam + delta[1] * basis.e_v_cam
            Z = P_cur_cam[:, 2]
            in_front = (Z > c.min_depth_m) & (Z < c.max_depth_m)
            u = np.where(in_front, fx * (P_cur_cam[:, 0] / np.maximum(Z, 1e-6)) + cx, -1.0)
            v = np.where(in_front, fy * (P_cur_cam[:, 1] / np.maximum(Z, 1e-6)) + cy, -1.0)
            in_bounds = in_front & (u >= 1.0) & (u <= float(w - 2)) & (v >= 1.0) & (v <= float(h - 2))

            ui = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
            vi = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
            unocc = in_bounds & (Z <= zbuf_cur[vi, ui] + c.occlusion_margin_m)

            n_valid = int(np.count_nonzero(unocc))
            valid_ratio = float(n_valid / max(1, patch.total_roi_pixels))
            if n_valid < c.min_valid_pixels or valid_ratio < c.min_valid_pixel_ratio:
                track.vision_reject_count += 1
                return self._reject(
                    "occluded_or_insufficient_pixels",
                    basis=basis,
                    valid_ratio=valid_ratio,
                    n_valid=n_valid,
                    rmse_before=rmse_before,
                )

            u_v = u[unocc]
            v_v = v[unocc]
            I_cur, s_ok = _bilinear_sample(img, u_v, v_v)
            Ix_v, _ = _bilinear_sample(grad_x, u_v, v_v)
            Iy_v, _ = _bilinear_sample(grad_y, u_v, v_v)
            if not np.all(s_ok):
                I_cur = I_cur[s_ok]
                Ix_v = Ix_v[s_ok]
                Iy_v = Iy_v[s_ok]
                I_ref_v = patch.intensities[unocc][s_ok]
                P_v = P_cur_cam[unocc][s_ok]
            else:
                I_ref_v = patch.intensities[unocc]
                P_v = P_cur_cam[unocc]

            if len(I_cur) < c.min_valid_pixels:
                track.vision_reject_count += 1
                return self._reject(
                    "occluded_or_insufficient_pixels",
                    basis=basis,
                    valid_ratio=valid_ratio,
                    n_valid=len(I_cur),
                )

            if c.zero_mean_patch:
                r = (I_cur - float(np.mean(I_cur))) - (I_ref_v - float(np.mean(I_ref_v)))
            else:
                r = I_cur - I_ref_v

            cur_rmse = math.sqrt(float(np.mean(r * r)))
            if it == 0:
                rmse_before = cur_rmse
                grad_energy = float(np.mean(Ix_v * Ix_v + Iy_v * Iy_v))
                if grad_energy < c.min_gradient_energy:
                    track.vision_reject_count += 1
                    return self._reject(
                        "weak_texture",
                        basis=basis,
                        valid_ratio=valid_ratio,
                        n_valid=len(I_cur),
                        grad_energy=grad_energy,
                        rmse_before=rmse_before,
                    )

            # Projection Jacobian J_pi (K, 2, 3) times tangential basis E_uv_cam (3, 2) -> (K, 2, 2)
            Zv = P_v[:, 2]
            inv_z = 1.0 / Zv
            inv_z2 = inv_z * inv_z
            J_pi = np.zeros((len(P_v), 2, 3), dtype=np.float64)
            J_pi[:, 0, 0] = fx * inv_z
            J_pi[:, 0, 2] = -fx * P_v[:, 0] * inv_z2
            J_pi[:, 1, 1] = fy * inv_z
            J_pi[:, 1, 2] = -fy * P_v[:, 1] * inv_z2

            J_tan = J_pi @ E_uv_cam  # (K, 2, 2)
            # g_k = [Ix, Iy] @ J_tan_k -> (K, 2); center Jacobian when residual is zero-meaned.
            g = Ix_v[:, None] * J_tan[:, 0, :] + Iy_v[:, None] * J_tan[:, 1, :]
            if c.zero_mean_patch:
                g = g - np.mean(g, axis=0, keepdims=True)
            H_tan = g.T @ g
            H_tan = 0.5 * (H_tan + H_tan.T)

            eigvals = np.linalg.eigvalsh(H_tan)
            lam_min = float(eigvals[0])
            lam_max = float(eigvals[1])
            cond_num = lam_max / max(lam_min, 1e-12)
            if lam_min < c.min_hessian_eigenvalue or cond_num > c.max_hessian_cond:
                track.vision_reject_count += 1
                return self._reject(
                    "ill_conditioned_hessian",
                    basis=basis,
                    valid_ratio=valid_ratio,
                    n_valid=len(I_cur),
                    grad_energy=grad_energy,
                    cond=cond_num,
                    rmse_before=rmse_before,
                )

            b = -(g.T @ r)
            step = np.linalg.solve(H_tan, b)
            step_norm = float(np.linalg.norm(step))
            if step_norm > c.max_step_m:
                step = step * (c.max_step_m / step_norm)
            delta = delta + step
            if step_norm < c.convergence_tol_m:
                break

        # Evaluate final residual & Hessian at converged delta.
        P_cur_cam = P_pred_cam + delta[0] * basis.e_u_cam + delta[1] * basis.e_v_cam
        Z = P_cur_cam[:, 2]
        in_front = (Z > c.min_depth_m) & (Z < c.max_depth_m)
        u = np.where(in_front, fx * (P_cur_cam[:, 0] / np.maximum(Z, 1e-6)) + cx, -1.0)
        v = np.where(in_front, fy * (P_cur_cam[:, 1] / np.maximum(Z, 1e-6)) + cy, -1.0)
        in_bounds = in_front & (u >= 1.0) & (u <= float(w - 2)) & (v >= 1.0) & (v <= float(h - 2))
        ui = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
        vi = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
        unocc = in_bounds & (Z <= zbuf_cur[vi, ui] + c.occlusion_margin_m)
        n_valid = int(np.count_nonzero(unocc))
        valid_ratio = float(n_valid / max(1, patch.total_roi_pixels))
        if n_valid < c.min_valid_pixels or valid_ratio < c.min_valid_pixel_ratio:
            track.vision_reject_count += 1
            return self._reject(
                "occluded_or_insufficient_pixels",
                basis=basis,
                valid_ratio=valid_ratio,
                n_valid=n_valid,
                grad_energy=grad_energy,
                cond=cond_num,
                rmse_before=rmse_before,
            )
        I_cur, s_ok = _bilinear_sample(img, u[unocc], v[unocc])
        Ix_f, _ = _bilinear_sample(grad_x, u[unocc], v[unocc])
        Iy_f, _ = _bilinear_sample(grad_y, u[unocc], v[unocc])
        I_ref_v = patch.intensities[unocc]
        P_f = P_cur_cam[unocc]
        if not np.all(s_ok):
            I_cur = I_cur[s_ok]
            Ix_f = Ix_f[s_ok]
            Iy_f = Iy_f[s_ok]
            I_ref_v = I_ref_v[s_ok]
            P_f = P_f[s_ok]
        if len(I_cur) < c.min_valid_pixels:
            track.vision_reject_count += 1
            return self._reject(
                "occluded_or_insufficient_pixels",
                basis=basis,
                valid_ratio=valid_ratio,
                n_valid=len(I_cur),
                grad_energy=grad_energy,
                cond=cond_num,
                rmse_before=rmse_before,
            )

        # Recompute exact Hessian at converged P_cur_cam on the final valid pixel mask.
        Zv_f = P_f[:, 2]
        inv_zf = 1.0 / Zv_f
        inv_zf2 = inv_zf * inv_zf
        J_pi_f = np.zeros((len(P_f), 2, 3), dtype=np.float64)
        J_pi_f[:, 0, 0] = fx * inv_zf
        J_pi_f[:, 0, 2] = -fx * P_f[:, 0] * inv_zf2
        J_pi_f[:, 1, 1] = fy * inv_zf
        J_pi_f[:, 1, 2] = -fy * P_f[:, 1] * inv_zf2
        J_tan_f = J_pi_f @ E_uv_cam
        g_f = Ix_f[:, None] * J_tan_f[:, 0, :] + Iy_f[:, None] * J_tan_f[:, 1, :]
        if c.zero_mean_patch:
            g_f = g_f - np.mean(g_f, axis=0, keepdims=True)
        H_tan = 0.5 * (g_f.T @ g_f + (g_f.T @ g_f).T)
        eigvals_f = np.linalg.eigvalsh(H_tan)
        lam_min_f = float(eigvals_f[0])
        lam_max_f = float(eigvals_f[1])
        cond_num = lam_max_f / max(lam_min_f, 1e-12)
        if lam_min_f < c.min_hessian_eigenvalue or cond_num > c.max_hessian_cond:
            track.vision_reject_count += 1
            return self._reject(
                "ill_conditioned_hessian",
                basis=basis,
                valid_ratio=valid_ratio,
                n_valid=len(I_cur),
                grad_energy=grad_energy,
                cond=cond_num,
                rmse_before=rmse_before,
            )

        r_final = (I_cur - float(np.mean(I_cur))) - (I_ref_v - float(np.mean(I_ref_v))) if c.zero_mean_patch else (I_cur - I_ref_v)
        rmse_after = math.sqrt(float(np.mean(r_final * r_final)))

        # Gate 4a: Photometric residual reduction / absolute cap.
        residual_ok = rmse_after <= c.max_photometric_rmse and (
            (rmse_before <= c.small_residual_floor and rmse_after <= max(rmse_before + 1.5, c.small_residual_floor))
            or (rmse_before > c.small_residual_floor and rmse_after <= c.max_residual_ratio * rmse_before)
        )
        if not residual_ok:
            track.vision_reject_count += 1
            return self._reject(
                "residual_not_reduced",
                basis=basis,
                valid_ratio=valid_ratio,
                n_valid=len(I_cur),
                grad_energy=grad_energy,
                cond=cond_num,
                rmse_before=rmse_before,
                rmse_after=rmse_after,
            )

        # Tangential covariance and exact zero-radial 3x3 world information matrix.
        R_tan = (c.intensity_sigma**2) * np.linalg.inv(H_tan) + (c.min_tangential_sigma_m**2) * np.eye(2)
        R_tan = 0.5 * (R_tan + R_tan.T)
        T_tan = np.vstack([basis.e_u_world, basis.e_v_world])  # (2, 3)
        I_world_3x3 = T_tan.T @ np.linalg.solve(R_tan, T_tan)

        # Gate 4b: Mahalanobis innovation chi2 gate against IMM predicted covariance.
        H_imm = np.hstack([T_tan, np.zeros((2, 3), dtype=np.float64)])
        P_pred = track.cov_6d()
        S_inn = H_imm @ P_pred @ H_imm.T + R_tan
        S_inn = 0.5 * (S_inn + S_inn.T)
        chi2 = float(delta.T @ np.linalg.solve(S_inn, delta))
        if chi2 > c.max_chi2_gate:
            track.vision_reject_count += 1
            return self._reject(
                "mahalanobis_chi2_gate",
                basis=basis,
                valid_ratio=valid_ratio,
                n_valid=len(I_cur),
                grad_energy=grad_energy,
                cond=cond_num,
                rmse_before=rmse_before,
                rmse_after=rmse_after,
                chi2=chi2,
            )

        # All 4 gates passed: apply tangential-only IMM update!
        z_tan = T_tan @ p_pred_world + delta
        track.update_linear(
            z_tan,
            H_imm,
            R_tan,
            cur_time_s,
            source="vision_updated",
        )
        return PhotometricUpdateResult(
            accepted=True,
            reject_reason="ok",
            delta_tan_m=delta,
            tangential_basis=basis,
            H_tan=H_tan,
            R_tan=R_tan,
            I_world_3x3=I_world_3x3,
            valid_pixel_ratio=valid_ratio,
            n_valid_pixels=len(I_cur),
            gradient_energy=grad_energy,
            hessian_cond=cond_num,
            rmse_before=rmse_before,
            rmse_after=rmse_after,
            chi2_innovation=chi2,
        )
