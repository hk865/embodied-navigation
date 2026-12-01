"""Single immutable causal memory ledger, SE(3)-invariant episodic chain, and 16-bit depth I/O.

Pure CPU implementation (NumPy + Pillow + stdlib) shared by both Habitat RGB-D
and DynaNav/Isaac SLAM stacks. Enforces the four cross-layer invariants:

1. Single ``pose_revision`` read authority per query (no mixed pre/post-loop poses).
2. Late async vision results bind strictly to source ``observation_id`` and ``frame_id``.
3. Negative existence (``observed_empty_at_old_pose``) requires ``in_fov`` AND
   ``not occluded`` AND ``within_range`` simultaneously; otherwise ``not_visible``.
4. Causal prefix queries (``as_of_ns``) strictly exclude any observation, pose
   revision, reasoning prior, or vision update with ``timestamp_ns > as_of_ns`` or
   ``learned_ns > as_of_ns`` (zero future evidence leakage).

Appearance feature vectors are indexed strictly by ``observation_id`` (or
``observation_id::crop_id``) and never concatenate absolute world coordinates,
ensuring zero appearance recomputation across global loop closures.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from functools import wraps
import json
import math
import os
from pathlib import Path
import tempfile
from threading import RLock
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.geometry import wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json

from .core import validate_rigid_pose

CAUSAL_LEDGER_SCHEMA = "embodied_navigation.causal_memory_ledger.v2"
_LEGACY_LEDGER_SCHEMA = "embodied_navigation.causal_memory_ledger.v1"
VALID_PRIOR_KINDS = frozenset(
    {"room_hypothesis", "failure_blacklist", "semantic_intuition", "target_clue"}
)
VALID_EXISTENCE_STATUSES = frozenset(
    {"observed", "not_visible", "observed_empty_at_old_pose", "identity_swapped"}
)


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _finite_vec3(values: Sequence[float], name: str) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _l2_normalize(vector: Sequence[float], name: str = "vector") -> tuple[float, ...]:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a non-empty finite 1D vector")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError(f"{name} must have positive L2 norm")
    if abs(norm - 1.0) <= 1e-12:
        return tuple(float(v) for v in arr)
    return tuple(float(v) for v in (arr / norm))


# ---------------------------------------------------------------------------
# 16-bit lossless compressed depth PNG helpers (shared across Habitat & D-path)
# ---------------------------------------------------------------------------


def save_depth_16bit_png(
    path: str | Path,
    depth_m: np.ndarray,
    *,
    scale_m_per_unit: float = 0.001,
    compress_level: int = 6,
) -> dict[str, Any]:
    """Encode metric depth (meters) into a lossless 16-bit compressed PNG.

    Zero encodes invalid/missing and out-of-range depth. Values within the
    representable range are rounded to the nearest unit. With default
    ``scale_m_per_unit = 0.001`` (1 mm), representable range is ``0.001..65.535 m``.
    """
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    scale = float(scale_m_per_unit)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("scale_m_per_unit must be finite and positive")

    arr = np.asarray(depth_m, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("depth_m must be a non-empty 2D or (H, W, 1) array")

    positive = np.isfinite(arr) & (arr > 0.0)
    underflow = positive & (arr < scale)
    overflow = positive & (arr > 65535 * scale)
    valid = positive & ~underflow & ~overflow
    u16 = np.zeros(arr.shape, dtype=np.uint16)
    u16[valid] = np.rint(arr[valid] / scale).astype(np.uint16)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".png.tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        info = PngInfo()
        info.add_text("scale_m_per_unit", repr(scale))
        Image.fromarray(u16).save(
            tmp_path, format="PNG", pnginfo=info, compress_level=max(0, min(9, int(compress_level)))
        )
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    valid_vals = u16[valid].astype(np.float64) * scale
    return {
        "path": str(out_path),
        "encoding": "uint16_mm" if math.isclose(scale, 0.001, rel_tol=0.0, abs_tol=1e-12) else "uint16_scaled",
        "scale_m_per_unit": scale,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "valid_pixels": int(valid_vals.size),
        "underflow_pixels": int(underflow.sum()),
        "overflow_pixels": int(overflow.sum()),
        "representable_range_m": [scale, 65535 * scale],
        "min_depth_m": (float(valid_vals.min()) if valid_vals.size else None),
        "max_depth_m": (float(valid_vals.max()) if valid_vals.size else None),
    }


def load_depth_16bit_png(
    path: str | Path,
    *,
    scale_m_per_unit: float | None = None,
    invalid_value: float = 0.0,
) -> np.ndarray:
    """Decode metric depth using the frozen scale, or a supplied legacy scale.

    Untagged legacy images use millimetres when no explicit scale is supplied.
    """
    from PIL import Image

    with Path(path).open("rb") as stream:
        # Pillow may expose 16-bit grayscale PNGs as 32-bit mode I. Inspect IHDR
        # on the same stream that is decoded, before any dtype conversion.
        header = stream.read(26)
        if (header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                or header[24:26] != b"\x10\x00"):
            raise ValueError("depth input must be a 16-bit grayscale PNG")
        stream.seek(0)
        with Image.open(stream) as image:
            raw = np.asarray(image)
            tag = image.info.get("scale_m_per_unit")
    stored_scale = None if tag is None else float(tag)
    if scale_m_per_unit is None:
        scale = 0.001 if stored_scale is None else stored_scale
    else:
        scale = float(scale_m_per_unit)
        if stored_scale is not None and scale != stored_scale:
            raise ValueError("depth scale differs from the PNG calibration")
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("depth scale must be finite and positive")
    depth = raw.astype(np.float32) * np.float32(scale)
    if invalid_value != 0.0:
        depth = np.where(raw > 0, depth, np.float32(invalid_value))
    return depth


def backproject_depth_16bit_to_points(
    depth_m: np.ndarray,
    T_world_body: np.ndarray | None = None,
    *,
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
    K: np.ndarray | None = None,
    T_body_cam_optical: np.ndarray | None = None,
    convention: str | None = None,
    min_range_m: float = 0.20,
    max_range_m: float = 8.0,
    stride: int = 4,
) -> np.ndarray:
    """Backproject metric depth into 3D points (body/local or world frame).

    Supports both ``robotics_zup`` (Habitat Z-up convention matching
    ``DepthOccupancyGrid`` and ``extract_rgbd_surface_voxels``) and
    ``pinhole_optical`` (standard OpenCV/ROS optical frame + ``T_body_cam_optical``).
    """
    arr = np.asarray(depth_m, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    h, w = arr.shape
    if convention is None:
        convention = "pinhole_optical" if T_body_cam_optical is not None else "robotics_zup"
    if K is not None:
        K_mat = np.asarray(K, dtype=np.float64)
        if (K_mat.shape != (3, 3) or not np.isfinite(K_mat).all()
                or min(K_mat[0, 0], K_mat[1, 1]) <= 0
                or K_mat[1, 0] != 0 or not np.array_equal(K_mat[2], [0, 0, 1])):
            raise ValueError("K must be a finite pinhole camera intrinsic matrix")
        fx, fy, cx, cy = K_mat[0, 0], K_mat[1, 1], K_mat[0, 2], K_mat[1, 2]
        skew = K_mat[0, 1]
    else:
        if not 0 < hfov_deg < 180:
            raise ValueError("camera horizontal FOV must be between 0 and 180 degrees")
        fx = (0.5 * w) / math.tan(math.radians(hfov_deg) * 0.5)
        fy, cx, cy, skew = fx, 0.5 * w, 0.5 * h, 0.

    st = max(1, int(stride))
    sub = arr[::st, ::st]
    vs, us = np.mgrid[0:h:st, 0:w:st]
    valid = np.isfinite(sub) & (sub >= min_range_m) & (sub <= max_range_m)
    d = sub[valid]
    optical_y = (vs[valid] - cy) / fy
    optical_x = (us[valid] - cx - skew * optical_y) / fx

    if convention == "robotics_zup":
        if T_body_cam_optical is not None:
            raise ValueError("an optical extrinsic requires the pinhole_optical convention")
        pts_body = np.column_stack([d, -optical_x * d, camera_height_m - optical_y * d])
    elif convention == "pinhole_optical":
        if T_body_cam_optical is None:
            raise ValueError(
                "pinhole_optical convention requires explicit T_body_cam_optical "
                "(pass np.eye(4) if T_world_body is already the camera optical pose)"
            )
        pts_opt = np.column_stack([optical_x * d, optical_y * d, d])
        T_bc = validate_rigid_pose(T_body_cam_optical)
        pts_body = pts_opt @ T_bc[:3, :3].T + T_bc[:3, 3]
    else:
        raise ValueError(f"unsupported depth backprojection convention: {convention!r}")

    if T_world_body is None:
        return pts_body
    T_wb = validate_rigid_pose(T_world_body)
    return pts_body @ T_wb[:3, :3].T + T_wb[:3, 3]


# ---------------------------------------------------------------------------
# Immutable Causal Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImmutableObservation:
    """Single immutable observation primitive shared across Habitat & D-path SLAM."""

    observation_id: str
    timestamp_ns: int
    frame_id: str
    submap_id: str
    rgb_ref: str | None = None
    depth_16bit_png_ref: str | None = None
    lidar_ref: str | None = None
    depth_scale_m_per_unit: float = 0.001
    extrinsic_ver: str = "v1"
    feature_model_ver: str = "siglip-base"
    lighting_anchor: str = "default"
    T_submap_obs: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64))
    action_epoch: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "timestamp_ns", _require_nonneg_int(self.timestamp_ns, "timestamp_ns"))
        object.__setattr__(self, "frame_id", _require_nonempty_str(self.frame_id, "frame_id"))
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        object.__setattr__(self, "extrinsic_ver", _require_nonempty_str(self.extrinsic_ver, "extrinsic_ver"))
        object.__setattr__(self, "feature_model_ver", _require_nonempty_str(self.feature_model_ver, "feature_model_ver"))
        object.__setattr__(self, "lighting_anchor", _require_nonempty_str(self.lighting_anchor, "lighting_anchor"))
        object.__setattr__(self, "action_epoch", _require_nonneg_int(self.action_epoch, "action_epoch"))
        scale = float(self.depth_scale_m_per_unit)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("depth_scale_m_per_unit must be finite and positive")
        object.__setattr__(self, "depth_scale_m_per_unit", scale)
        object.__setattr__(self, "T_submap_obs", validate_rigid_pose(self.T_submap_obs))
        meta_copy = copy.deepcopy(dict(self.metadata))
        json.dumps(meta_copy, allow_nan=False)
        object.__setattr__(self, "metadata", meta_copy)

    def matches_payload(self, other: "ImmutableObservation") -> bool:
        return (
            self.observation_id == other.observation_id
            and self.timestamp_ns == other.timestamp_ns
            and self.frame_id == other.frame_id
            and self.submap_id == other.submap_id
            and self.rgb_ref == other.rgb_ref
            and self.depth_16bit_png_ref == other.depth_16bit_png_ref
            and self.lidar_ref == other.lidar_ref
            and math.isclose(self.depth_scale_m_per_unit, other.depth_scale_m_per_unit, rel_tol=0.0, abs_tol=1e-12)
            and self.extrinsic_ver == other.extrinsic_ver
            and self.feature_model_ver == other.feature_model_ver
            and self.lighting_anchor == other.lighting_anchor
            and np.allclose(self.T_submap_obs, other.T_submap_obs, rtol=0.0, atol=1e-9)
            and self.action_epoch == other.action_epoch
            and self.metadata == other.metadata
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "timestamp_ns": self.timestamp_ns,
            "frame_id": self.frame_id,
            "submap_id": self.submap_id,
            "rgb_ref": self.rgb_ref,
            "depth_16bit_png_ref": self.depth_16bit_png_ref,
            "lidar_ref": self.lidar_ref,
            "depth_scale_m_per_unit": self.depth_scale_m_per_unit,
            "extrinsic_ver": self.extrinsic_ver,
            "feature_model_ver": self.feature_model_ver,
            "lighting_anchor": self.lighting_anchor,
            "T_submap_obs": self.T_submap_obs.tolist(),
            "action_epoch": self.action_epoch,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImmutableObservation":
        return cls(
            observation_id=str(data["observation_id"]),
            timestamp_ns=int(data["timestamp_ns"]),
            frame_id=str(data["frame_id"]),
            submap_id=str(data["submap_id"]),
            rgb_ref=data.get("rgb_ref"),
            depth_16bit_png_ref=data.get("depth_16bit_png_ref"),
            lidar_ref=data.get("lidar_ref"),
            depth_scale_m_per_unit=float(data.get("depth_scale_m_per_unit", 0.001)),
            extrinsic_ver=str(data.get("extrinsic_ver", "v1")),
            feature_model_ver=str(data.get("feature_model_ver", "siglip-base")),
            lighting_anchor=str(data.get("lighting_anchor", "default")),
            T_submap_obs=np.asarray(data.get("T_submap_obs", np.eye(4)), dtype=np.float64),
            action_epoch=int(data.get("action_epoch", 0)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class SubmapPoseRevision:
    """Versioned submap pose ``T_world_submap`` indexed by ``(submap_id, pose_revision)``."""

    submap_id: str
    pose_revision: int
    T_world_submap: np.ndarray
    published_ns: int
    source: str = "odom"

    def __post_init__(self) -> None:
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        object.__setattr__(self, "pose_revision", _require_nonneg_int(self.pose_revision, "pose_revision"))
        object.__setattr__(self, "published_ns", _require_nonneg_int(self.published_ns, "published_ns"))
        object.__setattr__(self, "source", _require_nonempty_str(self.source, "source"))
        object.__setattr__(self, "T_world_submap", validate_rigid_pose(self.T_world_submap))

    def matches_payload(self, other: "SubmapPoseRevision") -> bool:
        return (
            self.submap_id == other.submap_id
            and self.pose_revision == other.pose_revision
            and self.published_ns == other.published_ns
            and self.source == other.source
            and np.allclose(self.T_world_submap, other.T_world_submap, rtol=0.0, atol=1e-9)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "submap_id": self.submap_id,
            "pose_revision": self.pose_revision,
            "T_world_submap": self.T_world_submap.tolist(),
            "published_ns": self.published_ns,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SubmapPoseRevision":
        return cls(
            submap_id=str(data["submap_id"]),
            pose_revision=int(data["pose_revision"]),
            T_world_submap=np.asarray(data["T_world_submap"], dtype=np.float64),
            published_ns=int(data["published_ns"]),
            source=str(data.get("source", "odom")),
        )


@dataclass(frozen=True)
class EpisodicTrajectoryEdge:
    """SE(3) rigid-invariant odometry process step between consecutive observations."""

    edge_id: str
    from_observation_id: str
    to_observation_id: str
    visit_order: int
    timestamp_ns: int
    dt_ns: int
    delta_x_m: float
    delta_y_m: float
    delta_z_m: float
    delta_yaw_rad: float
    delta_T: np.ndarray
    submap_id: str
    segment_id: str = "default"

    def __post_init__(self) -> None:
        object.__setattr__(self, "edge_id", _require_nonempty_str(self.edge_id, "edge_id"))
        object.__setattr__(self, "from_observation_id", _require_nonempty_str(self.from_observation_id, "from_observation_id"))
        object.__setattr__(self, "to_observation_id", _require_nonempty_str(self.to_observation_id, "to_observation_id"))
        object.__setattr__(self, "visit_order", _require_nonneg_int(self.visit_order, "visit_order"))
        object.__setattr__(self, "timestamp_ns", _require_nonneg_int(self.timestamp_ns, "timestamp_ns"))
        object.__setattr__(self, "dt_ns", _require_nonneg_int(self.dt_ns, "dt_ns"))
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        delta = validate_rigid_pose(self.delta_T)
        object.__setattr__(self, "delta_T", delta)
        for name, value in zip(("delta_x_m", "delta_y_m", "delta_z_m"), delta[:3, 3]):
            object.__setattr__(self, name, float(value))
        object.__setattr__(self, "delta_yaw_rad", float(wrap_angle(math.atan2(delta[1, 0], delta[0, 0]))))
        object.__setattr__(self, "segment_id", _require_nonempty_str(self.segment_id, "segment_id"))

    @classmethod
    def from_poses(
        cls,
        *,
        from_observation_id: str,
        to_observation_id: str,
        visit_order: int,
        from_timestamp_ns: int,
        to_timestamp_ns: int,
        T_world_from: np.ndarray,
        T_world_to: np.ndarray,
        submap_id: str,
        edge_id: str | None = None,
        segment_id: str = "default",
    ) -> "EpisodicTrajectoryEdge":
        T_a = validate_rigid_pose(T_world_from)
        T_b = validate_rigid_pose(T_world_to)
        # Strictly SE(3)-invariant relative increment: inv(T_a) @ T_b
        R_a_T = T_a[:3, :3].T
        inv_a = np.eye(4, dtype=np.float64)
        inv_a[:3, :3] = R_a_T
        inv_a[:3, 3] = -(R_a_T @ T_a[:3, 3])
        delta_T = inv_a @ T_b
        dyaw = float(wrap_angle(math.atan2(float(delta_T[1, 0]), float(delta_T[0, 0]))))
        dt_ns = int(to_timestamp_ns) - int(from_timestamp_ns)
        eid = edge_id or f"edge:{from_observation_id}->{to_observation_id}"
        return cls(
            edge_id=eid,
            segment_id=segment_id,
            from_observation_id=from_observation_id,
            to_observation_id=to_observation_id,
            visit_order=visit_order,
            timestamp_ns=int(to_timestamp_ns),
            dt_ns=dt_ns,
            delta_x_m=float(delta_T[0, 3]),
            delta_y_m=float(delta_T[1, 3]),
            delta_z_m=float(delta_T[2, 3]),
            delta_yaw_rad=dyaw,
            delta_T=delta_T,
            submap_id=submap_id,
        )

    def matches_payload(self, other: "EpisodicTrajectoryEdge") -> bool:
        return (
            self.edge_id == other.edge_id
            and self.segment_id == other.segment_id
            and self.from_observation_id == other.from_observation_id
            and self.to_observation_id == other.to_observation_id
            and self.visit_order == other.visit_order
            and self.timestamp_ns == other.timestamp_ns
            and self.dt_ns == other.dt_ns
            and self.submap_id == other.submap_id
            and np.allclose(self.delta_T, other.delta_T, rtol=0.0, atol=1e-9)
        )

    def to_dict(self, *, derived: bool = True) -> dict[str, Any]:
        row = {
            "edge_id": self.edge_id,
            "segment_id": self.segment_id,
            "from_observation_id": self.from_observation_id,
            "to_observation_id": self.to_observation_id,
            "visit_order": self.visit_order,
            "timestamp_ns": self.timestamp_ns,
            "dt_ns": self.dt_ns,
            "delta_T": self.delta_T.tolist(),
            "submap_id": self.submap_id,
        }

        if derived:
            row.update(
                delta_x_m=self.delta_x_m, delta_y_m=self.delta_y_m,
                delta_z_m=self.delta_z_m, delta_yaw_rad=self.delta_yaw_rad,
            )
        return row

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodicTrajectoryEdge":
        return cls(
            edge_id=str(data["edge_id"]),
            segment_id=str(data.get("segment_id", "default")),
            from_observation_id=str(data["from_observation_id"]),
            to_observation_id=str(data["to_observation_id"]),
            visit_order=int(data["visit_order"]),
            timestamp_ns=int(data["timestamp_ns"]),
            dt_ns=int(data["dt_ns"]),
            delta_x_m=0.0,
            delta_y_m=0.0,
            delta_z_m=0.0,
            delta_yaw_rad=0.0,
            delta_T=np.asarray(data["delta_T"], dtype=np.float64),
            submap_id=str(data["submap_id"]),
        )


@dataclass(frozen=True)
class ReasoningPrior:
    """Versioned exploration reasoning prior / semantic intuition anchored to an observation."""

    prior_id: str
    timestamp_ns: int
    learned_ns: int
    observation_id: str
    submap_id: str
    prior_kind: str
    label: str
    score: float
    rationale: str = ""
    map_revision: int = 0
    action_epoch: int = 0
    stale: bool = False
    pose_revision: int | None = None
    _legacy_rounded: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "prior_id", _require_nonempty_str(self.prior_id, "prior_id"))
        ts = _require_nonneg_int(self.timestamp_ns, "timestamp_ns")
        lns = _require_nonneg_int(self.learned_ns, "learned_ns")
        if lns < ts:
            raise ValueError("learned_ns must be >= timestamp_ns")
        object.__setattr__(self, "timestamp_ns", ts)
        object.__setattr__(self, "learned_ns", lns)
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "submap_id", _require_nonempty_str(self.submap_id, "submap_id"))
        kind = _require_nonempty_str(self.prior_kind, "prior_kind")
        if kind not in VALID_PRIOR_KINDS:
            raise ValueError(f"prior_kind must be one of {sorted(VALID_PRIOR_KINDS)}")
        object.__setattr__(self, "prior_kind", kind)
        object.__setattr__(self, "label", _require_nonempty_str(self.label, "label"))
        sc = float(self.score)
        if not math.isfinite(sc):
            raise ValueError("score must be finite")
        object.__setattr__(self, "score", sc)
        if self.pose_revision is not None:
            _require_nonneg_int(self.pose_revision, "pose_revision")
        object.__setattr__(self, "map_revision", _require_nonneg_int(self.map_revision, "map_revision"))
        object.__setattr__(self, "action_epoch", _require_nonneg_int(self.action_epoch, "action_epoch"))

    def matches_payload(self, other: "ReasoningPrior") -> bool:
        score = round(other.score, 6) if self._legacy_rounded else other.score
        return (
            self.prior_id == other.prior_id
            and self.timestamp_ns == other.timestamp_ns
            and self.learned_ns == other.learned_ns
            and self.observation_id == other.observation_id
            and self.submap_id == other.submap_id
            and self.prior_kind == other.prior_kind
            and self.label == other.label
            and math.isclose(self.score, score, rel_tol=0.0, abs_tol=1e-9)
            and self.rationale == other.rationale
            and self.pose_revision == other.pose_revision
            and self.map_revision == other.map_revision
            and self.action_epoch == other.action_epoch
            and self.stale == other.stale
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "float_precision": "decimal_6" if self._legacy_rounded else "full",
            "prior_id": self.prior_id,
            "timestamp_ns": self.timestamp_ns,
            "learned_ns": self.learned_ns,
            "observation_id": self.observation_id,
            "submap_id": self.submap_id,
            "prior_kind": self.prior_kind,
            "label": self.label,
            "score": self.score,
            "rationale": self.rationale,
            "map_revision": self.map_revision,
            "pose_revision": self.pose_revision,
            "action_epoch": self.action_epoch,
            "stale": self.stale,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReasoningPrior":
        return cls(
            _legacy_rounded=data.get("float_precision", "decimal_6") == "decimal_6",
            prior_id=str(data["prior_id"]),
            timestamp_ns=int(data["timestamp_ns"]),
            learned_ns=int(data["learned_ns"]),
            observation_id=str(data["observation_id"]),
            submap_id=str(data["submap_id"]),
            prior_kind=str(data["prior_kind"]),
            label=str(data["label"]),
            score=float(data["score"]),
            rationale=str(data.get("rationale", "")),
            map_revision=int(data.get("map_revision", 0)),
            pose_revision=data.get("pose_revision"),
            action_epoch=int(data.get("action_epoch", 0)),
            stale=bool(data.get("stale", False)),
        )


@dataclass(frozen=True)
class AppearanceRecord:
    """Pure visual embedding indexed strictly by ``observation_id`` (zero world XYZ)."""

    appearance_key: str
    observation_id: str
    frame_id: str
    feature_model_ver: str
    vector: tuple[float, ...]
    produced_ns: int
    crop_id: str = ""
    source_label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "appearance_key", _require_nonempty_str(self.appearance_key, "appearance_key"))
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "frame_id", _require_nonempty_str(self.frame_id, "frame_id"))
        object.__setattr__(self, "feature_model_ver", _require_nonempty_str(self.feature_model_ver, "feature_model_ver"))
        object.__setattr__(self, "produced_ns", _require_nonneg_int(self.produced_ns, "produced_ns"))
        object.__setattr__(self, "vector", _l2_normalize(self.vector, "vector"))

    def matches_payload(self, other: "AppearanceRecord") -> bool:
        return (
            self.appearance_key == other.appearance_key
            and self.observation_id == other.observation_id
            and self.frame_id == other.frame_id
            and self.feature_model_ver == other.feature_model_ver
            and self.produced_ns == other.produced_ns
            and self.crop_id == other.crop_id
            and self.source_label == other.source_label
            and len(self.vector) == len(other.vector)
            and np.allclose(self.vector, other.vector, rtol=0.0, atol=1e-7)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "appearance_key": self.appearance_key,
            "observation_id": self.observation_id,
            "frame_id": self.frame_id,
            "feature_model_ver": self.feature_model_ver,
            "vector": [float(v) for v in self.vector],
            "produced_ns": self.produced_ns,
            "crop_id": self.crop_id,
            "source_label": self.source_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AppearanceRecord":
        return cls(
            appearance_key=str(data["appearance_key"]),
            observation_id=str(data["observation_id"]),
            frame_id=str(data["frame_id"]),
            feature_model_ver=str(data["feature_model_ver"]),
            vector=tuple(float(v) for v in data["vector"]),
            produced_ns=int(data["produced_ns"]),
            crop_id=str(data.get("crop_id", "")),
            source_label=str(data.get("source_label", "")),
        )


@dataclass(frozen=True)
class InstanceObservationLink:
    """Provenance-bound link from a semantic instance to an immutable observation."""

    link_id: str
    instance_id: str
    observation_id: str
    frame_id: str
    timestamp_ns: int
    learned_ns: int
    local_center_xyz: tuple[float, float, float]
    local_extent_xyz: tuple[float, float, float]
    label: str
    confidence: float
    feature_model_ver: str
    appearance_key: str | None = None
    action_epoch: int = 0
    existence_status: str = "observed"
    instance_version: int = 1
    in_fov: bool | None = None
    occluded: bool | None = None
    within_range: bool | None = None
    _legacy_rounded: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "link_id", _require_nonempty_str(self.link_id, "link_id"))
        object.__setattr__(self, "instance_id", _require_nonempty_str(self.instance_id, "instance_id"))
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "frame_id", _require_nonempty_str(self.frame_id, "frame_id"))
        ts = _require_nonneg_int(self.timestamp_ns, "timestamp_ns")
        lns = _require_nonneg_int(self.learned_ns, "learned_ns")
        if lns < ts:
            raise ValueError("learned_ns must be >= timestamp_ns")
        object.__setattr__(self, "timestamp_ns", ts)
        object.__setattr__(self, "learned_ns", lns)
        object.__setattr__(self, "local_center_xyz", _finite_vec3(self.local_center_xyz, "local_center_xyz"))
        object.__setattr__(self, "local_extent_xyz", _finite_vec3(self.local_extent_xyz, "local_extent_xyz"))
        object.__setattr__(self, "label", _require_nonempty_str(self.label, "label"))
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError("confidence must be finite in [0, 1]")
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "feature_model_ver", _require_nonempty_str(self.feature_model_ver, "feature_model_ver"))
        object.__setattr__(self, "action_epoch", _require_nonneg_int(self.action_epoch, "action_epoch"))
        status = _require_nonempty_str(self.existence_status, "existence_status")
        if status not in VALID_EXISTENCE_STATUSES:
            raise ValueError(f"existence_status must be one of {sorted(VALID_EXISTENCE_STATUSES)}")
        for name in ("in_fov", "occluded", "within_range"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be boolean when visibility evidence is supplied")
        object.__setattr__(self, "existence_status", status)
        object.__setattr__(self, "instance_version", _require_nonneg_int(self.instance_version, "instance_version"))

    def matches_payload(self, other: "InstanceObservationLink") -> bool:
        center = other.local_center_xyz
        extent = other.local_extent_xyz
        confidence = other.confidence
        if self._legacy_rounded:
            center = tuple(round(v, 6) for v in center)
            extent = tuple(round(v, 6) for v in extent)
            confidence = round(confidence, 6)
        return (
            self.link_id == other.link_id
            and self.instance_id == other.instance_id
            and self.observation_id == other.observation_id
            and self.frame_id == other.frame_id
            and self.timestamp_ns == other.timestamp_ns
            and self.learned_ns == other.learned_ns
            and np.allclose(self.local_center_xyz, center, rtol=0.0, atol=1e-9)
            and np.allclose(self.local_extent_xyz, extent, rtol=0.0, atol=1e-9)
            and self.label == other.label
            and math.isclose(self.confidence, confidence, rel_tol=0.0, abs_tol=1e-9)
            and self.feature_model_ver == other.feature_model_ver
            and self.appearance_key == other.appearance_key
            and self.action_epoch == other.action_epoch
            and self.existence_status == other.existence_status
            and self.instance_version == other.instance_version
            and self.in_fov == other.in_fov
            and self.occluded == other.occluded
            and self.within_range == other.within_range
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "float_precision": "decimal_6" if self._legacy_rounded else "full",
            "link_id": self.link_id,
            "instance_id": self.instance_id,
            "observation_id": self.observation_id,
            "frame_id": self.frame_id,
            "timestamp_ns": self.timestamp_ns,
            "learned_ns": self.learned_ns,
            "local_center_xyz": list(self.local_center_xyz),
            "local_extent_xyz": list(self.local_extent_xyz),
            "label": self.label,
            "confidence": self.confidence,
            "feature_model_ver": self.feature_model_ver,
            "appearance_key": self.appearance_key,
            "action_epoch": self.action_epoch,
            "existence_status": self.existence_status,
            "instance_version": self.instance_version,
            "in_fov": self.in_fov,
            "occluded": self.occluded,
            "within_range": self.within_range,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstanceObservationLink":
        return cls(
            _legacy_rounded=data.get("float_precision", "decimal_6") == "decimal_6",
            link_id=str(data["link_id"]),
            instance_id=str(data["instance_id"]),
            observation_id=str(data["observation_id"]),
            frame_id=str(data["frame_id"]),
            timestamp_ns=int(data["timestamp_ns"]),
            learned_ns=int(data["learned_ns"]),
            local_center_xyz=tuple(float(v) for v in data["local_center_xyz"]),
            local_extent_xyz=tuple(float(v) for v in data["local_extent_xyz"]),
            label=str(data["label"]),
            confidence=float(data["confidence"]),
            feature_model_ver=str(data["feature_model_ver"]),
            appearance_key=data.get("appearance_key"),
            action_epoch=int(data.get("action_epoch", 0)),
            existence_status=str(data.get("existence_status", "observed")),
            instance_version=int(data.get("instance_version", 1)),
            in_fov=data.get("in_fov"),
            occluded=data.get("occluded"),
            within_range=data.get("within_range"),
        )


# ---------------------------------------------------------------------------
# Causal Memory Ledger
# ---------------------------------------------------------------------------


def _serialized(method):
    """Keep an ingestion event or a prefix read on one ledger state."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


class CausalMemoryLedger:
    """Authoritative causal memory ledger with versioned submaps & zero future leakage."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._observations: dict[str, ImmutableObservation] = {}
        self._submap_revisions: dict[str, list[SubmapPoseRevision]] = {}
        self._trajectory_chain: dict[str, EpisodicTrajectoryEdge] = {}
        self._segment_tails: dict[str, EpisodicTrajectoryEdge] = {}
        self._step_by_source: dict[tuple[str, str], EpisodicTrajectoryEdge] = {}
        self._priors: dict[str, ReasoningPrior] = {}
        self._appearance_index: dict[str, AppearanceRecord] = {}
        self._instance_links: dict[str, InstanceObservationLink] = {}

    # -- Write / Ingestion APIs (idempotent on identical replays) --

    @_serialized
    def record_observation(self, obs: ImmutableObservation) -> bool:
        """Register an immutable observation; return False if identical duplicate."""
        existing = self._observations.get(obs.observation_id)
        if existing is not None:
            if existing.matches_payload(obs):
                return False
            raise ValueError(
                f"conflicting payload for immutable observation_id {obs.observation_id!r}"
            )
        self._observations[obs.observation_id] = replace(obs)
        return True

    @_serialized
    def get_observation(self, observation_id: str) -> ImmutableObservation | None:
        """Return a detached source record for consumers that bind derived evidence."""
        obs = self._observations.get(observation_id)
        return replace(obs) if obs is not None else None

    @_serialized
    def publish_submap_pose(
        self,
        submap_id: str,
        pose_revision: int,
        T_world_submap: np.ndarray,
        *,
        published_ns: int,
        source: str = "slam_loop",
    ) -> bool:
        """Publish a monotonic ``(submap_id, pose_revision)`` transform."""
        rev = SubmapPoseRevision(
            submap_id=submap_id,
            pose_revision=pose_revision,
            T_world_submap=T_world_submap,
            published_ns=published_ns,
            source=source,
        )
        history = self._submap_revisions.setdefault(rev.submap_id, [])
        for prior in history:
            if prior.pose_revision == rev.pose_revision:
                if prior.matches_payload(rev):
                    return False
                raise ValueError(
                    f"conflicting pose at revision {rev.pose_revision} for submap {rev.submap_id!r}"
                )
        if history and rev.pose_revision < history[-1].pose_revision:
            raise ValueError(
                f"non-monotonic pose_revision {rev.pose_revision} < {history[-1].pose_revision} for {rev.submap_id!r}"
            )
        if history and rev.published_ns < history[-1].published_ns:
            raise ValueError("pose publication time cannot precede the previous revision")
        history.append(rev)
        return True

    @_serialized
    def append_trajectory_step(self, edge: EpisodicTrajectoryEdge) -> bool:
        """Append an SE(3)-invariant odometry process edge; idempotent on duplicates."""
        if edge.from_observation_id not in self._observations:
            raise ValueError(f"unknown from_observation_id: {edge.from_observation_id!r}")
        if edge.to_observation_id not in self._observations:
            raise ValueError(f"unknown to_observation_id: {edge.to_observation_id!r}")
        existing = self._trajectory_chain.get(edge.edge_id)
        if existing is not None:
            if existing.matches_payload(edge):
                return False
            raise ValueError(f"conflicting payload for trajectory edge {edge.edge_id!r}")
        source = self._observations[edge.from_observation_id]
        target = self._observations[edge.to_observation_id]
        if (source.timestamp_ns > target.timestamp_ns or edge.timestamp_ns != target.timestamp_ns
                or edge.dt_ns != target.timestamp_ns - source.timestamp_ns
                or edge.submap_id != target.submap_id):
            raise ValueError("trajectory edge must match its endpoints and cannot reverse capture time")
        source_key = (edge.segment_id, edge.from_observation_id)
        prior = self._step_by_source.get(source_key)
        if prior is not None:
            # An alternative edge name for the same measured increment is a replay.
            if prior.matches_payload(replace(edge, edge_id=prior.edge_id, visit_order=prior.visit_order)):
                return False
            raise ValueError("trajectory segment cannot fork")
        # visit_order disambiguates distinct captures with equal timestamps.
        # Reject cycles explicitly because time no longer excludes same-tick loops.
        if edge.from_observation_id == edge.to_observation_id or (
            edge.segment_id, edge.to_observation_id
        ) in self._step_by_source:
            raise ValueError("trajectory segment cannot revisit an observation")
        tail = self._segment_tails.get(edge.segment_id)
        if tail and (tail.to_observation_id != edge.from_observation_id or edge.visit_order != tail.visit_order + 1):
            raise ValueError("trajectory edge must extend the segment tail in visit order")
        sealed = replace(edge)
        self._trajectory_chain[edge.edge_id] = sealed
        self._segment_tails[edge.segment_id] = sealed
        self._step_by_source[source_key] = sealed
        return True

    @_serialized
    def record_trajectory_step_from_poses(
        self,
        *,
        from_observation_id: str,
        to_observation_id: str,
        T_world_from: np.ndarray,
        T_world_to: np.ndarray,
        visit_order: int | None = None,
        submap_id: str | None = None,
        edge_id: str | None = None,
        segment_id: str = "default",
    ) -> tuple[EpisodicTrajectoryEdge, bool]:
        """Compute SE(3)-invariant ``delta_T`` between two observations and append."""
        obs_from = self._observations.get(from_observation_id)
        obs_to = self._observations.get(to_observation_id)
        if obs_from is None or obs_to is None:
            raise ValueError("both from_observation_id and to_observation_id must exist")
        resolved_edge_id = edge_id or f"edge:{from_observation_id}->{to_observation_id}"
        if visit_order is None:
            existing_edge = self._trajectory_chain.get(resolved_edge_id)
            tail = self._segment_tails.get(segment_id)
            order = existing_edge.visit_order if existing_edge is not None else (tail.visit_order + 1 if tail else 0)
        else:
            order = visit_order
        edge = EpisodicTrajectoryEdge.from_poses(
            from_observation_id=from_observation_id,
            to_observation_id=to_observation_id,
            visit_order=order,
            from_timestamp_ns=obs_from.timestamp_ns,
            to_timestamp_ns=obs_to.timestamp_ns,
            T_world_from=T_world_from,
            T_world_to=T_world_to,
            submap_id=submap_id or obs_to.submap_id,
            edge_id=resolved_edge_id,
            segment_id=segment_id,
        )
        added = self.append_trajectory_step(edge)
        return edge, added

    @_serialized
    def record_reasoning_prior(self, prior: ReasoningPrior) -> bool:
        """Record an exploration reasoning prior anchored to an existing observation."""
        if prior.observation_id not in self._observations:
            raise ValueError(f"unknown observation_id for prior: {prior.observation_id!r}")
        obs = self._observations[prior.observation_id]
        if prior.submap_id != obs.submap_id or prior.timestamp_ns < obs.timestamp_ns:
            raise ValueError("prior source submap and time must match its observation")
        existing = self._priors.get(prior.prior_id)
        if prior.pose_revision is None and prior.map_revision == 0 and not prior._legacy_rounded:
            if existing is not None:
                prior = replace(prior, pose_revision=existing.pose_revision)
            else:
                dependency = self.resolve_submap_pose(prior.submap_id, as_of_ns=prior.learned_ns)
                if dependency is not None:
                    prior = replace(prior, pose_revision=dependency.pose_revision)
        if prior.pose_revision is not None:
            dependency = self.resolve_submap_pose(
                prior.submap_id, pose_revision=prior.pose_revision, as_of_ns=prior.learned_ns
            )
            if dependency is None or dependency.pose_revision != prior.pose_revision:
                raise ValueError("prior pose dependency was unavailable at learned_ns")
        if existing is not None:
            if existing.matches_payload(prior):
                return False
            raise ValueError(f"conflicting payload for prior {prior.prior_id!r}")
        self._priors[prior.prior_id] = prior
        return True

    @_serialized
    def attach_appearance_embedding(
        self,
        observation_id: str,
        frame_id: str,
        feature_model_ver: str,
        vector: Sequence[float],
        *,
        produced_ns: int,
        crop_id: str = "",
        source_label: str = "",
    ) -> tuple[str, bool]:
        """Bind an appearance vector strictly to ``observation_id`` and source ``frame_id``.

        Appearance vectors never include world coordinates and are never modified
        when ``pose_revision`` upgrades.
        """
        obs = self._observations.get(observation_id)
        if obs is None:
            raise ValueError(f"unknown observation_id for appearance: {observation_id!r}")
        if obs.frame_id != frame_id:
            raise ValueError(
                f"frame_id mismatch for {observation_id!r}: expected {obs.frame_id!r}, got {frame_id!r}"
            )
        if int(produced_ns) < obs.timestamp_ns:
            raise ValueError("produced_ns cannot precede observation timestamp_ns")
        clean_crop = str(crop_id or "").strip()
        key = f"{observation_id}::{clean_crop}" if clean_crop else observation_id
        rec = AppearanceRecord(
            appearance_key=key,
            observation_id=observation_id,
            frame_id=frame_id,
            feature_model_ver=feature_model_ver,
            vector=tuple(float(v) for v in vector),
            produced_ns=int(produced_ns),
            crop_id=clean_crop,
            source_label=str(source_label or "").strip(),
        )
        existing = self._appearance_index.get(key)
        if existing is not None:
            if existing.matches_payload(rec):
                return key, False
            raise ValueError(f"conflicting appearance embedding for key {key!r}")
        self._appearance_index[key] = rec
        return key, True

    @_serialized
    def attach_instance_observation(self, link: InstanceObservationLink) -> bool:
        """Bind an async/late detection strictly to its source ``observation_id`` & ``frame_id``."""
        obs = self._observations.get(link.observation_id)
        if obs is None:
            raise ValueError(f"unknown observation_id for instance link: {link.observation_id!r}")
        if obs.frame_id != link.frame_id:
            raise ValueError(
                f"frame_id mismatch for {link.observation_id!r}: expected {obs.frame_id!r}, got {link.frame_id!r}"
            )
        if obs.timestamp_ns != link.timestamp_ns:
            raise ValueError(
                f"timestamp_ns mismatch for {link.observation_id!r}: expected {obs.timestamp_ns}, got {link.timestamp_ns}"
            )
        if link.appearance_key is not None:
            app = self._appearance_index.get(link.appearance_key)
            if app is None or app.observation_id != link.observation_id:
                raise ValueError(
                    f"appearance_key {link.appearance_key!r} does not belong to observation {link.observation_id!r}"
                )
            if app.feature_model_ver != link.feature_model_ver:
                raise ValueError("linked appearance has a different feature model version")
            if app.produced_ns > link.learned_ns:
                raise ValueError("linked appearance was unavailable at learned_ns")
        if link.existence_status == "observed_empty_at_old_pose":
            status = self.evaluate_negative_existence(
                in_fov=bool(obs.depth_16bit_png_ref) and link.in_fov is True,
                occluded=link.occluded is not False,
                within_range=link.within_range is True,
            )
            link = replace(link, existence_status=status)
        existing = self._instance_links.get(link.link_id)
        if existing is not None:
            if existing.matches_payload(link):
                return False
            raise ValueError(f"conflicting instance link for {link.link_id!r}")
        self._instance_links[link.link_id] = link
        return True

    # -- Cross-layer physical invariants & causal prefix queries --

    @staticmethod
    def evaluate_negative_existence(
        *,
        in_fov: bool,
        occluded: bool,
        within_range: bool,
    ) -> str:
        """Enforce ADR-0005 negative-evidence rule: all 3 conditions required for empty."""
        if bool(in_fov) and (not bool(occluded)) and bool(within_range):
            return "observed_empty_at_old_pose"
        return "not_visible"

    @_serialized
    def resolve_submap_pose(
        self,
        submap_id: str,
        *,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
    ) -> SubmapPoseRevision | None:
        """Resolve one consistent submap pose under a single revision/time cap."""
        history = self._submap_revisions.get(submap_id)
        if not history:
            return None
        candidates = history
        if as_of_ns is not None:
            cutoff = _require_nonneg_int(as_of_ns, "as_of_ns")
            candidates = [r for r in candidates if r.published_ns <= cutoff]
        if pose_revision is not None:
            cap = _require_nonneg_int(pose_revision, "pose_revision")
            candidates = [r for r in candidates if r.pose_revision <= cap]
        if not candidates:
            return None
        return replace(candidates[-1])

    @_serialized
    def resolve_observation_world_pose(
        self,
        observation_id: str,
        *,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
    ) -> tuple[np.ndarray | None, int | None]:
        """Compute ``T_world_obs = T_world_submap(rev) @ T_submap_obs`` under one revision."""
        obs = self._observations.get(observation_id)
        if obs is None:
            raise ValueError(f"unknown observation_id: {observation_id!r}")
        if as_of_ns is not None and obs.timestamp_ns > int(as_of_ns):
            raise ValueError(f"observation {observation_id!r} is in the future relative to as_of_ns={as_of_ns}")
        sub_rev = self.resolve_submap_pose(
            obs.submap_id, pose_revision=pose_revision, as_of_ns=as_of_ns
        )
        if sub_rev is None:
            return None, None
        return (sub_rev.T_world_submap @ obs.T_submap_obs), sub_rev.pose_revision

    def get_appearance_vector(
        self, appearance_key: str, *, as_of_ns: int | None = None, feature_model_ver: str | None = None
    ) -> tuple[float, ...] | None:
        rec = self._appearance_index.get(appearance_key)
        if rec is None or (feature_model_ver is not None and feature_model_ver != rec.feature_model_ver):
            return None
        if as_of_ns is not None and rec.produced_ns > _require_nonneg_int(as_of_ns, "as_of_ns"):
            return None
        return rec.vector

    @_serialized
    def query_prefix(
        self,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        label: str | None = None,
        submap_id: str | None = None,
        action_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Strictly causal prefix query with zero future evidence leakage."""
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        if pose_revision is not None:
            _require_nonneg_int(pose_revision, "pose_revision")
        if action_epoch is not None:
            _require_nonneg_int(action_epoch, "action_epoch")

        obs_list = [
            obs
            for obs in self._observations.values()
            if (cutoff is None or obs.timestamp_ns <= cutoff)
            and (submap_id is None or obs.submap_id == submap_id)
            and (action_epoch is None or obs.action_epoch == action_epoch)
        ]
        obs_list.sort(key=lambda o: (o.timestamp_ns, o.observation_id))
        visible_obs_ids = {o.observation_id for o in obs_list}

        edges = [
            e
            for e in self._trajectory_chain.values()
            if (cutoff is None or e.timestamp_ns <= cutoff)
            and e.from_observation_id in visible_obs_ids
            and e.to_observation_id in visible_obs_ids
        ]
        edges.sort(key=lambda e: (e.visit_order, e.timestamp_ns, e.edge_id))

        selected_poses = {
            sm_id: self.resolve_submap_pose(sm_id, pose_revision=pose_revision, as_of_ns=cutoff)
            for sm_id in self._submap_revisions if submap_id is None or sm_id == submap_id
        }
        priors = [
            p
            for p in self._priors.values()
            if (cutoff is None or (p.timestamp_ns <= cutoff and p.learned_ns <= cutoff))
            and ((p.pose_revision is None and pose_revision is None and (cutoff is None or p.map_revision == 0))
                 or (selected_poses.get(p.submap_id) is not None
                     and selected_poses[p.submap_id].pose_revision == p.pose_revision))
            and p.observation_id in visible_obs_ids
            and (action_epoch is None or p.action_epoch == action_epoch)
        ]
        priors.sort(key=lambda p: (p.timestamp_ns, p.learned_ns, p.prior_id))

        appearances = {
            k: rec
            for k, rec in self._appearance_index.items()
            if rec.observation_id in visible_obs_ids
            and (cutoff is None or rec.produced_ns <= cutoff)
        }

        links = [
            lk
            for lk in self._instance_links.values()
            if lk.observation_id in visible_obs_ids
            and (cutoff is None or (lk.timestamp_ns <= cutoff and lk.learned_ns <= cutoff))
            and (action_epoch is None or lk.action_epoch == action_epoch)
        ]
        links.sort(key=lambda lk: (lk.timestamp_ns, lk.learned_ns, lk.instance_version, lk.link_id))

        # Group instance links into pose-synchronized instance summaries
        grouped: dict[str, list[InstanceObservationLink]] = {}
        for lk in links:
            grouped.setdefault(lk.instance_id, []).append(lk)

        label_filter = str(label).strip().lower() if label else None
        instances: list[dict[str, Any]] = []
        for inst_id in sorted(grouped.keys()):
            inst_links = grouped[inst_id]
            latest_link = inst_links[-1]
            if label_filter and label_filter not in latest_link.label.lower():
                continue

            # A closed existence interval contributes historical evidence only.
            start = len(inst_links) - 1
            closed = {"identity_swapped", "observed_empty_at_old_pose"}
            while start > 0:
                previous = inst_links[start - 1]
                if previous.instance_version != latest_link.instance_version or previous.existence_status in closed:
                    break
                start -= 1
            current = inst_links[start:]
            reproj_centers: list[np.ndarray] = []
            revs_used: dict[str, int] = {}
            interval_start = 0
            last_center = None
            last_radius = None
            for idx, lk in enumerate(current):
                if lk.existence_status != "observed" or latest_link.existence_status in closed:
                    continue
                obs = self._observations[lk.observation_id]
                revision = selected_poses.get(obs.submap_id)
                if revision is None:
                    continue
                T_wo = revision.T_world_submap @ obs.T_submap_obs
                center = T_wo[:3, :3] @ np.asarray(lk.local_center_xyz) + T_wo[:3, 3]
                # Disjoint enclosing spheres prove that these observations cannot
                # describe a stationary object, even when its tracker reused the version.
                radius = 0.5 * np.linalg.norm(lk.local_extent_xyz)
                if last_center is not None and np.linalg.norm(center - last_center) > last_radius + radius:
                    interval_start = idx
                    reproj_centers.clear()
                    revs_used.clear()
                revs_used[obs.submap_id] = revision.pose_revision
                reproj_centers.append(center)
                last_center, last_radius = center, radius
            current = current[interval_start:]
            obs_ids = list(dict.fromkeys(lk.observation_id for lk in current))
            app_keys = list(dict.fromkeys(lk.appearance_key for lk in current if lk.appearance_key in appearances))
            world_center = np.mean(reproj_centers, axis=0).tolist() if reproj_centers else None

            instances.append(
                {
                    "instance_id": inst_id,
                    "label": latest_link.label,
                    "confidence": max(lk.confidence for lk in current),
                    "existence_status": latest_link.existence_status,
                    "existence_interval_ns": [
                        current[0].timestamp_ns,
                        latest_link.timestamp_ns,
                    ],
                    "observation_ids": obs_ids,
                    "appearance_keys": app_keys,
                    "world_center_xyz": world_center,
                    "local_extent_xyz": [round(float(v), 6) for v in latest_link.local_extent_xyz],
                    "pose_revisions": revs_used,
                    "instance_version": latest_link.instance_version,
                    "history": [lk.to_dict() for lk in inst_links],
                }
            )

        submap_poses = {sm_id: rev.to_dict() for sm_id, rev in selected_poses.items() if rev is not None}

        return {
            "schema": CAUSAL_LEDGER_SCHEMA,
            "as_of_ns": cutoff,
            "pose_revision_cap": pose_revision,
            "observations": [o.to_dict() for o in obs_list],
            "submap_poses": submap_poses,
            "trajectory_chain": [e.to_dict() for e in edges],
            "reasoning_priors": [p.to_dict() for p in priors],
            "appearance_keys": sorted(appearances.keys()),
            "instances": instances,
        }

    # -- Serialization --

    @_serialized
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CAUSAL_LEDGER_SCHEMA,
            "observations": [
                self._observations[k].to_dict()
                for k in sorted(
                    self._observations.keys(),
                    key=lambda oid: (self._observations[oid].timestamp_ns, oid),
                )
            ],
            "submap_revisions": {
                sm_id: [rev.to_dict() for rev in revs]
                for sm_id, revs in sorted(self._submap_revisions.items())
            },
            "trajectory_chain": [
                e.to_dict(derived=False)
                for e in sorted(
                    self._trajectory_chain.values(),
                    key=lambda x: (x.visit_order, x.timestamp_ns, x.edge_id),
                )
            ],
            "reasoning_priors": [
                p.to_dict()
                for p in sorted(
                    self._priors.values(),
                    key=lambda x: (x.timestamp_ns, x.learned_ns, x.prior_id),
                )
            ],
            "appearance_index": {
                k: self._appearance_index[k].to_dict()
                for k in sorted(self._appearance_index.keys())
            },
            "instance_links": [
                lk.to_dict()
                for lk in sorted(
                    self._instance_links.values(),
                    key=lambda x: (x.timestamp_ns, x.learned_ns, x.instance_version, x.link_id),
                )
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CausalMemoryLedger":
        if data.get("schema") not in (CAUSAL_LEDGER_SCHEMA, _LEGACY_LEDGER_SCHEMA):
            raise ValueError(f"unsupported causal ledger schema: {data.get('schema')!r}")
        ledger = cls()
        for row in data.get("observations", []):
            ledger.record_observation(ImmutableObservation.from_dict(row))
        for sm_id, revs in (data.get("submap_revisions") or {}).items():
            for row in revs:
                rev = SubmapPoseRevision.from_dict(row)
                ledger.publish_submap_pose(
                    sm_id,
                    rev.pose_revision,
                    rev.T_world_submap,
                    published_ns=rev.published_ns,
                    source=rev.source,
                )
        for row in data.get("trajectory_chain", []):
            ledger.append_trajectory_step(EpisodicTrajectoryEdge.from_dict(row))
        for row in data.get("reasoning_priors", []):
            ledger.record_reasoning_prior(ReasoningPrior.from_dict(row))
        for row in (data.get("appearance_index") or {}).values():
            rec = AppearanceRecord.from_dict(row)
            ledger.attach_appearance_embedding(
                rec.observation_id,
                rec.frame_id,
                rec.feature_model_ver,
                rec.vector,
                produced_ns=rec.produced_ns,
                crop_id=rec.crop_id,
                source_label=rec.source_label,
            )
        for row in data.get("instance_links", []):
            link = InstanceObservationLink.from_dict(row)
            if data.get("schema") == _LEGACY_LEDGER_SCHEMA and link.appearance_key:
                # Older writers accepted links before their claimed input existed.
                # The earliest defensible availability is the later of the two times.
                appearance = ledger._appearance_index.get(link.appearance_key)
                if appearance is not None and link.learned_ns < appearance.produced_ns:
                    link = replace(link, learned_ns=appearance.produced_ns)
            ledger.attach_instance_observation(link)
        return ledger

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, self.to_dict())
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CausalMemoryLedger":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
