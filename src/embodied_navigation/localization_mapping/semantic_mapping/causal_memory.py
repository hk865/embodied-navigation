"""单一不可变因果记忆账本、SE(3) 不变情景链及 16 位深度图 I/O。

由 Habitat RGB-D 与 DynaNav/Isaac SLAM 栈共享的纯 CPU 实现（NumPy + Pillow + stdlib），
强制执行以下四项跨层不变量：

1. 单次查询仅采用单一 ``pose_revision`` 读取权威（严禁混用回环前后位姿）。
2. 迟到的异步视觉结果严格绑定到源 ``observation_id`` 与 ``frame_id``。
3. 负存在判定（``observed_empty_at_old_pose``）必须同时满足 ``in_fov``、
   ``not occluded`` 与 ``within_range``；否则退化为 ``not_visible``。
4. 因果前缀查询（``as_of_ns``）严格排除任何满足 ``timestamp_ns > as_of_ns`` 或
   ``learned_ns > as_of_ns`` 的观测、位姿修订、推理先验或视觉更新（零未来证据泄漏）。

外观特征向量严格按 ``observation_id``（或 ``observation_id::crop_id``）索引，
绝不拼接绝对世界坐标，从而保证全局回环闭合时无需重算外观特征。
"""

from __future__ import annotations

import copy
from collections import ChainMap
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import wraps
import json
import math
import os
from pathlib import Path
import tempfile
from threading import RLock
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.common.frozen_payload import as_payload
from embodied_navigation.common.geometry import wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json

from .core import validate_rigid_pose
from .memory_ir.log import event_key
from .memory_ir.log import LocalHistory
from .memory_ir import (
    EntityObservationEvent, ObservationEvent, SpatioTemporalMemoryLog,
    StateTransitionEvent, StopVerificationView, SubmapPoseEvent, TopologyEdgeEvent,
)

CAUSAL_LEDGER_SCHEMA = "embodied_navigation.causal_memory_ledger.v2"
_LEGACY_LEDGER_SCHEMA = "embodied_navigation.causal_memory_ledger.v1"
VALID_PRIOR_KINDS = frozenset(
    {"room_hypothesis", "failure_blacklist", "semantic_intuition", "target_clue"}
)
VALID_EXISTENCE_STATUSES = frozenset(
    {"observed", "not_visible", "observed_empty_at_old_pose", "identity_swapped"}
)
VALID_BELIEF_STATUSES = frozenset({"confirmed", "tentative", "candidate", "refuted"})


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
# 16 位无损压缩深度 PNG 辅助函数（Habitat 与 D 路径共用）
# ---------------------------------------------------------------------------


def save_depth_16bit_png(
    path: str | Path,
    depth_m: np.ndarray,
    *,
    scale_m_per_unit: float = 0.001,
    compress_level: int = 6,
) -> dict[str, Any]:
    """将米制深度（米）编码为无损 16 位压缩 PNG。

    0 值表示无效/缺失或超量程深度；可表示范围内的深度按最近单位取整。
    采用默认 ``scale_m_per_unit = 0.001``（1 mm）时，可表示范围为 ``0.001..65.535 m``。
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
    """使用冻结的尺度参数（或传入的旧版尺度）解码米制深度。

    未显式提供尺度且图像缺少标签的旧版图片默认按毫米单位解码。
    """
    from PIL import Image

    with Path(path).open("rb") as stream:
        # Pillow 可能将 16 位灰度 PNG 暴露为 32 位 mode I；须在任何 dtype 转换前，
        # 对同一解码输入流检查 IHDR 头。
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
    """将米制深度图反投影为三维点云（机体/局部坐标系或世界坐标系）。

    同时支持 ``robotics_zup``（与 ``DepthOccupancyGrid`` 及
    ``extract_rgbd_surface_voxels`` 一致的 Habitat Z-up 约定）与
    ``pinhole_optical``（标准 OpenCV/ROS 光学坐标系 + ``T_body_cam_optical``）。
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
# 不可变因果原语
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImmutableObservation:
    """Habitat 与 D 路径 SLAM 共用的单一不可变观测原语。"""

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
    """按 ``(submap_id, pose_revision)`` 索引的版本化子图位姿 ``T_world_submap``。"""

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
    """相邻观测之间满足 SE(3) 刚体不变性的里程计过程步。"""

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
        # 严格满足 SE(3) 不变性的相对增量：inv(T_a) @ T_b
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
    """锚定到某条观测的版本化探索推理先验 / 语义直觉。"""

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

    @property
    def needs_pose_binding(self) -> bool:
        return self.pose_revision is None and self.map_revision == 0 and not self._legacy_rounded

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
class DeferredScanDiscovery:
    """锚定到源关键帧与发现时刻 ``learned_ns`` 的延迟本地扫描发现记录。"""

    discovery_id: str
    observation_id: str
    frame_id: str
    timestamp_ns: int
    learned_ns: int
    query: str
    label: str
    score: float
    box_px: tuple[int, int, int, int]
    backend: str
    verified_instance_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "discovery_id", _require_nonempty_str(self.discovery_id, "discovery_id"))
        object.__setattr__(self, "observation_id", _require_nonempty_str(self.observation_id, "observation_id"))
        object.__setattr__(self, "frame_id", _require_nonempty_str(self.frame_id, "frame_id"))
        ts = _require_nonneg_int(self.timestamp_ns, "timestamp_ns")
        lns = _require_nonneg_int(self.learned_ns, "learned_ns")
        if lns < ts:
            raise ValueError("learned_ns must be >= timestamp_ns")
        object.__setattr__(self, "timestamp_ns", ts)
        object.__setattr__(self, "learned_ns", lns)
        object.__setattr__(self, "query", str(self.query or "").strip())
        object.__setattr__(self, "label", _require_nonempty_str(self.label, "label"))
        sc = float(self.score)
        if not math.isfinite(sc):
            raise ValueError("score must be finite")
        object.__setattr__(self, "score", sc)
        if len(self.box_px) != 4:
            raise ValueError("box_px must contain 4 integers")
        object.__setattr__(self, "box_px", tuple(int(v) for v in self.box_px))
        object.__setattr__(self, "backend", _require_nonempty_str(self.backend, "backend"))
        if self.verified_instance_id is not None:
            object.__setattr__(
                self, "verified_instance_id", _require_nonempty_str(self.verified_instance_id, "verified_instance_id")
            )

    def matches_payload(self, other: "DeferredScanDiscovery") -> bool:
        return (
            self.discovery_id == other.discovery_id
            and self.observation_id == other.observation_id
            and self.frame_id == other.frame_id
            and self.timestamp_ns == other.timestamp_ns
            and self.learned_ns == other.learned_ns
            and self.query == other.query
            and self.label == other.label
            and math.isclose(self.score, other.score, rel_tol=0.0, abs_tol=1e-9)
            and self.box_px == other.box_px
            and self.backend == other.backend
            and self.verified_instance_id == other.verified_instance_id
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovery_id": self.discovery_id,
            "observation_id": self.observation_id,
            "frame_id": self.frame_id,
            "timestamp_ns": self.timestamp_ns,
            "learned_ns": self.learned_ns,
            "query": self.query,
            "label": self.label,
            "score": self.score,
            "box_px": list(self.box_px),
            "backend": self.backend,
            "verified_instance_id": self.verified_instance_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeferredScanDiscovery":
        return cls(
            discovery_id=str(data["discovery_id"]),
            observation_id=str(data["observation_id"]),
            frame_id=str(data["frame_id"]),
            timestamp_ns=int(data["timestamp_ns"]),
            learned_ns=int(data["learned_ns"]),
            query=str(data.get("query", "")),
            label=str(data["label"]),
            score=float(data["score"]),
            box_px=tuple(int(v) for v in data["box_px"]),  # type: ignore[arg-type]
            backend=str(data["backend"]),
            verified_instance_id=data.get("verified_instance_id"),
        )


@dataclass(frozen=True)
class AppearanceRecord:
    """严格按 ``observation_id`` 索引的纯视觉嵌入向量（不含任何世界 XYZ 坐标）。"""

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
    """将语义实例严格绑定到其源不可变观测的溯源关联边。"""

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


@dataclass(frozen=True)
class BeliefStateEvent:
    """记录语义对象信念状态在特定因果时刻的不可变事件。"""

    event_id: str
    object_id: str
    status: str
    event_ns: int
    seq: int
    source_revision: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _require_nonempty_str(self.event_id, "event_id"))
        object.__setattr__(self, "object_id", _require_nonempty_str(self.object_id, "object_id"))
        norm_status = _require_nonempty_str(self.status, "status").lower()
        if norm_status not in VALID_BELIEF_STATUSES:
            raise ValueError(f"belief status must be one of {sorted(VALID_BELIEF_STATUSES)}")
        object.__setattr__(self, "status", norm_status)
        object.__setattr__(self, "event_ns", _require_nonneg_int(self.event_ns, "event_ns"))
        object.__setattr__(self, "seq", _require_nonneg_int(self.seq, "seq"))
        if self.source_revision is not None:
            object.__setattr__(
                self, "source_revision", _require_nonneg_int(self.source_revision, "source_revision")
            )
        object.__setattr__(self, "note", str(self.note or ""))

    def matches_payload(self, other: "BeliefStateEvent") -> bool:
        return (
            self.event_id == other.event_id
            and self.object_id == other.object_id
            and self.status == other.status
            and self.event_ns == other.event_ns
            and self.source_revision == other.source_revision
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "object_id": self.object_id,
            "status": self.status,
            "event_ns": self.event_ns,
            "seq": self.seq,
            "source_revision": self.source_revision,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BeliefStateEvent":
        src_rev = data.get("source_revision")
        return cls(
            event_id=str(data["event_id"]),
            object_id=str(data["object_id"]),
            status=str(data["status"]),
            event_ns=int(data["event_ns"]),
            seq=int(data.get("seq", 0)),
            source_revision=(None if src_rev is None else int(src_rev)),
            note=str(data.get("note", "")),
        )


# ---------------------------------------------------------------------------
# 因果记忆账本
# ---------------------------------------------------------------------------


def _serialized(method):
    """保证单次写入事件或前缀读取操作锁定在同一个账本状态上。"""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


@dataclass
class FrameEvidenceIndices:
    """帧级兼容索引，暂存层只分配本批触达的键。"""

    observations: dict[str, ImmutableObservation] = field(default_factory=dict)
    submap_revisions: dict[str, list[SubmapPoseRevision]] = field(default_factory=dict)
    trajectory_chain: dict[str, EpisodicTrajectoryEdge] = field(default_factory=dict)
    segment_tails: dict[str, EpisodicTrajectoryEdge] = field(default_factory=dict)
    step_by_source: dict[tuple[str, str], EpisodicTrajectoryEdge] = field(default_factory=dict)
    appearance_index: dict[str, AppearanceRecord] = field(default_factory=dict)
    instance_links: dict[str, InstanceObservationLink] = field(default_factory=dict)

    def overlay(self):
        delta = {f.name: ChainMap({}, getattr(self, f.name)) for f in fields(self)}
        delta["submap_revisions"] = LocalHistory({}, self.submap_revisions)
        return type(self)(**delta)

    def accept(self, staged):
        for f in fields(self):
            getattr(self, f.name).update(getattr(staged, f.name).maps[0])


class CausalMemoryLedger:
    """支持子图版本化且保证零未来证据泄漏的权威因果记忆账本。"""

    def __init__(self) -> None:
        self._lock = RLock()
        self.memory_log = SpatioTemporalMemoryLog(lock=self._lock)
        self._pending_events = None
        self.frame_indices = FrameEvidenceIndices()
        self._priors: dict[str, ReasoningPrior] = {}
        self._deferred_discoveries: dict[str, DeferredScanDiscovery] = {}
        self._belief_events: dict[str, BeliefStateEvent] = {}
        self._belief_events_by_object: dict[str, list[BeliefStateEvent]] = {}
        self._belief_dedup_keys: dict[tuple[str, int, str], str] = {}
        self._belief_event_seq: int = 0

    @property
    def _observations(self):
        return self.frame_indices.observations

    @property
    def _submap_revisions(self):
        return self.frame_indices.submap_revisions

    @property
    def _trajectory_chain(self):
        return self.frame_indices.trajectory_chain

    @property
    def _segment_tails(self):
        return self.frame_indices.segment_tails

    @property
    def _step_by_source(self):
        return self.frame_indices.step_by_source

    @property
    def _appearance_index(self):
        return self.frame_indices.appearance_index

    @property
    def _instance_links(self):
        return self.frame_indices.instance_links

    def __deepcopy__(self, memo):
        """兼容旧调用方的独立副本请求，按账本序列化协议恢复全部证据。"""
        clone = type(self).from_dict(self.to_dict())
        memo[id(self)] = clone
        return clone

    def transaction(self):
        """在同一提交边界内读取前序状态并提交派生证据。"""
        return self._lock

    @contextmanager
    def frame_batch(self):
        """暂存帧内的锚点位姿、观测、里程计、外观与实例，统一发布。"""
        with self._lock:
            with self.memory_log.staging() as draft_log:
                draft = copy.copy(self)
                draft.memory_log = draft_log
                draft.frame_indices = self.frame_indices.overlay()
                yield draft
            self.frame_indices.accept(draft.frame_indices)

    tracking_batch = frame_batch

    @_serialized
    def pose_preview(self) -> CausalMemoryLedger:
        """建立仅用于预演位姿发布的隔离账本，复用全部已有观测。"""
        staged = copy.copy(self)
        staged.memory_log = self.memory_log.fork(lock=self._lock)
        staged.frame_indices = replace(self.frame_indices, submap_revisions=LocalHistory({}, self._submap_revisions))
        return staged

    def _observation_record(self, event: ObservationEvent) -> ImmutableObservation:
        legacy = self._observations.get(event.observation_id)
        if legacy is not None:
            return legacy
        refs = event.media_refs if isinstance(event.media_refs, Mapping) else {}
        return ImmutableObservation(
            observation_id=event.observation_id, timestamp_ns=event.ts_ns,
            frame_id=refs.get("frame_id", event.observation_id), submap_id=event.submap_id,
            rgb_ref=refs.get("rgb"), depth_16bit_png_ref=refs.get("depth"), lidar_ref=refs.get("lidar"),
            depth_scale_m_per_unit=refs.get("depth_scale_m_per_unit", 0.001),
            extrinsic_ver=event.calib_ref, feature_model_ver=refs.get("feature_model_ver", "unknown"),
            lighting_anchor=refs.get("lighting_anchor", "default"), metadata=as_payload(refs.get("metadata", {})),
            T_submap_obs=event.T_submap_obs, action_epoch=event.action_epoch,
        )

    def _lookup_observation(self, observation_id: str) -> ImmutableObservation | None:
        event = self.memory_log.slice().observation(observation_id)
        return self._observation_record(event) if event is not None else None

    @_serialized
    def observations(self) -> tuple[ImmutableObservation, ...]:
        """返回观测记录的稳定枚举。"""
        return tuple(replace(self._observation_record(e)) for e in self.memory_log.slice()
                     if isinstance(e, ObservationEvent))

    @property
    def has_observations(self) -> bool:
        return bool(self._observations) or any(isinstance(e, ObservationEvent) for e in self.memory_log.slice())

    @_serialized
    def instance_links(self, object_id: str | None = None) -> tuple[InstanceObservationLink, ...]:
        """取得指定实体或全部实体的已提交关联边。"""
        return tuple(link for link in self._instance_links.values()
                     if object_id is None or link.instance_id == object_id)

    @_serialized
    def pose_revisions(self) -> tuple[SubmapPoseRevision, ...]:
        """列出所有子图的发布历史。"""
        return tuple(self._pose_record(e) for e in self.memory_log.slice() if isinstance(e, SubmapPoseEvent))

    def _pose_record(self, event: SubmapPoseEvent) -> SubmapPoseRevision:
        history = self._submap_revisions.get(event.submap_id, ())
        source = next((r.source for r in reversed(history) if r.pose_revision == event.pose_revision), "memory_log")
        return SubmapPoseRevision(event.submap_id, event.pose_revision, event.T_world_submap, event.published_ns, source)

    @_serialized
    def discoveries(self) -> tuple[DeferredScanDiscovery, ...]:
        return tuple(self._deferred_discoveries.values())

    @_serialized
    def reasoning_priors(self) -> tuple[ReasoningPrior, ...]:
        return tuple(self._priors.values())

    @_serialized
    def appearance(self, key: str) -> AppearanceRecord | None:
        return self._appearance_index.get(key)

    def _publish(self, *events):
        if self._pending_events is None:
            self.memory_log.append_batch(events)
        else:
            self._pending_events.extend(events)

    # -- 写入 / 摄入接口（对完全相同的重放具备幂等性） --

    @_serialized
    def record_observation(self, obs: ImmutableObservation) -> bool:
        """注册一条不可变观测记录；若为完全相同的重复写入则返回 False。"""
        existing = self._observations.get(obs.observation_id)
        if existing is not None:
            if existing.matches_payload(obs):
                return False
            raise ValueError(
                f"conflicting payload for immutable observation_id {obs.observation_id!r}"
            )
        sealed = replace(obs)
        self._publish(ObservationEvent(
            obs.observation_id, obs.timestamp_ns, obs.submap_id, obs.T_submap_obs, obs.extrinsic_ver,
            {"rgb": obs.rgb_ref, "depth": obs.depth_16bit_png_ref, "lidar": obs.lidar_ref,
             "frame_id": obs.frame_id, "depth_scale_m_per_unit": obs.depth_scale_m_per_unit,
             "metadata": obs.metadata, "feature_model_ver": obs.feature_model_ver, "lighting_anchor": obs.lighting_anchor},
            obs.action_epoch,
        ))
        self._observations[obs.observation_id] = sealed
        return True

    @_serialized
    def get_observation(self, observation_id: str) -> ImmutableObservation | None:
        """为绑定派生证据的下游消费者返回一份独立的源观测记录副本。"""
        record = self._lookup_observation(observation_id)
        return replace(record) if record is not None else None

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
        """发布单调递增的 ``(submap_id, pose_revision)`` 坐标变换。"""
        rev = SubmapPoseRevision(
            submap_id=submap_id,
            pose_revision=pose_revision,
            T_world_submap=T_world_submap,
            published_ns=published_ns,
            source=source,
        )
        return self._publish_poses((rev,))

    @_serialized
    def publish_pose_batch(
        self, poses: Mapping[str, np.ndarray], pose_revision: int, *, published_ns: int
    ) -> bool:
        """将同一次回环的多个子图变换作为单个事件批次发布。"""
        return self._publish_poses(tuple(
            SubmapPoseRevision(sid, pose_revision, pose, published_ns, "pose_revision_update")
            for sid, pose in poses.items()
        ))

    def _publish_poses(self, revisions: Sequence[SubmapPoseRevision]) -> bool:
        fresh = []
        for rev in revisions:
            history = self._submap_revisions.get(rev.submap_id, ())
            existing = next((old for old in history if old.pose_revision == rev.pose_revision), None)
            if existing:
                if not existing.matches_payload(rev):
                    raise ValueError(f"conflicting pose at revision {rev.pose_revision} for {rev.submap_id}")
            else:
                fresh.append(rev)
        self._publish(*(SubmapPoseEvent(r.submap_id, r.pose_revision, r.published_ns, r.T_world_submap)
                        for r in fresh))
        for rev in fresh:
            self._submap_revisions.setdefault(rev.submap_id, []).append(rev)
        return bool(fresh)

    @_serialized
    def append_trajectory_step(self, edge: EpisodicTrajectoryEdge) -> bool:
        """追加一条 SE(3) 不变的里程计过程边；重复写入时保持幂等。"""
        source = self._lookup_observation(edge.from_observation_id)
        if source is None:
            raise ValueError(f"unknown from_observation_id: {edge.from_observation_id!r}")
        target = self._lookup_observation(edge.to_observation_id)
        if target is None:
            raise ValueError(f"unknown to_observation_id: {edge.to_observation_id!r}")
        existing = self._trajectory_chain.get(edge.edge_id)
        if existing is not None:
            if existing.matches_payload(edge):
                return False
            raise ValueError(f"conflicting payload for trajectory edge {edge.edge_id!r}")
        if (source.timestamp_ns > target.timestamp_ns or edge.timestamp_ns != target.timestamp_ns
                or edge.dt_ns != target.timestamp_ns - source.timestamp_ns
                or edge.submap_id != target.submap_id):
            raise ValueError("trajectory edge must match its endpoints and cannot reverse capture time")
        source_key = (edge.segment_id, edge.from_observation_id)
        prior = self._step_by_source.get(source_key)
        if prior is not None:
            # 使用不同 edge_id 表示同一实测增量的写入视为重放。
            if prior.matches_payload(replace(edge, edge_id=prior.edge_id, visit_order=prior.visit_order)):
                return False
            raise ValueError("trajectory segment cannot fork")
        # visit_order 用于消解时间戳相同的不同采集步。
        # 由于时间戳不再自动排除同刻环路，此处需显式拒绝环边。
        if edge.from_observation_id == edge.to_observation_id or (
            edge.segment_id, edge.to_observation_id
        ) in self._step_by_source:
            raise ValueError("trajectory segment cannot revisit an observation")
        tail = self._segment_tails.get(edge.segment_id)
        if tail and (tail.to_observation_id != edge.from_observation_id or edge.visit_order != tail.visit_order + 1):
            raise ValueError("trajectory edge must extend the segment tail in visit order")
        sealed = replace(edge)
        self._publish(TopologyEdgeEvent(f"odometry:{edge.edge_id}", edge.from_observation_id, edge.to_observation_id,
                                        "odometry", edge.timestamp_ns, 0, edge.to_dict(derived=False)))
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
        """根据两条观测的位姿计算 SE(3) 不变相对增量 ``delta_T`` 并追加边。"""
        obs_from = self._lookup_observation(from_observation_id)
        obs_to = self._lookup_observation(to_observation_id)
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
        """记录一条锚定到既有观测的探索推理先验。"""
        obs = self._lookup_observation(prior.observation_id)
        if obs is None:
            raise ValueError(f"unknown observation_id for prior: {prior.observation_id!r}")
        if prior.submap_id != obs.submap_id or prior.timestamp_ns < obs.timestamp_ns:
            raise ValueError("prior source submap and time must match its observation")
        existing = self._priors.get(prior.prior_id)
        if prior.needs_pose_binding:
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
        self._publish(TopologyEdgeEvent(f"prior:{prior.prior_id}", prior.observation_id, prior.submap_id, "prior",
                                        prior.learned_ns, prior.pose_revision or 0, prior.to_dict()))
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
        """将外观特征向量严格绑定到 ``observation_id`` 与源 ``frame_id``。

        外观向量绝不包含世界坐标，且在 ``pose_revision`` 升级时永不修改。
        """
        obs = self._lookup_observation(observation_id)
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
    def attach_instance_observation(
        self, link: InstanceObservationLink, *, kinematics_hint: Mapping[str, Any] | None = None,
        transitions: Sequence[StateTransitionEvent] = (),
    ) -> bool:
        """将异步/延迟到达的检测结果严格绑定到其源 ``observation_id`` 与 ``frame_id``。"""
        obs = self._lookup_observation(link.observation_id)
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
        hint = {"instance_version": link.instance_version, "existence_status": link.existence_status,
                **(kinematics_hint or {})}
        entity = EntityObservationEvent(
            link.link_id, link.instance_id, link.observation_id, link.timestamp_ns, link.learned_ns,
            link.local_center_xyz, link.local_extent_xyz, link.label, link.confidence, link.appearance_key, hint,
        )
        kind = {"identity_swapped": "identity_swap", "observed_empty_at_old_pose": "ray_clear"}.get(
            link.existence_status, "existence"
        )
        state = StateTransitionEvent(
            f"state:{link.link_id}", link.instance_id, link.learned_ns, kind, link.existence_status,
            {"in_fov": link.in_fov, "occluded": link.occluded, "within_range": link.within_range,
             "pose_revision": hint.get("pose_revision", 0)}, "",
        )
        self._publish(entity, state, *transitions)
        self._instance_links[link.link_id] = link
        return True

    @_serialized
    def record_deferred_discovery(self, rec: DeferredScanDiscovery) -> bool:
        """将延迟局部视觉扫描发现记录写入不可变因果账本（绑定源帧、查询、框、分数与发现时刻）。"""
        obs = self._lookup_observation(rec.observation_id)
        if obs is None:
            raise ValueError(f"unknown observation_id for deferred discovery: {rec.observation_id!r}")
        if obs.frame_id != rec.frame_id:
            raise ValueError(
                f"frame_id mismatch for {rec.observation_id!r}: expected {obs.frame_id!r}, got {rec.frame_id!r}"
            )
        if obs.timestamp_ns != rec.timestamp_ns:
            raise ValueError(
                f"timestamp_ns mismatch for {rec.observation_id!r}: expected {obs.timestamp_ns}, got {rec.timestamp_ns}"
            )
        existing = self._deferred_discoveries.get(rec.discovery_id)
        if existing is not None:
            if existing.matches_payload(rec):
                return False
            raise ValueError(f"conflicting deferred discovery for {rec.discovery_id!r}")
        self._deferred_discoveries[rec.discovery_id] = rec
        return True

    @_serialized
    def record_belief_event(
        self,
        object_id: str,
        *,
        status: str,
        event_ns: int,
        event_id: str,
        source_revision: int | None = None,
        note: str = "",
    ) -> bool:
        """在账本锁保护下按 event_id 与 (object_id, source_revision, status) 原子去重写入信念事件。"""
        oid = _require_nonempty_str(object_id, "object_id")
        ev_id = _require_nonempty_str(event_id, "event_id")
        norm_status = _require_nonempty_str(status, "status").lower()
        if norm_status not in VALID_BELIEF_STATUSES:
            raise ValueError(f"belief status must be one of {sorted(VALID_BELIEF_STATUSES)}")
        ts_ns = _require_nonneg_int(event_ns, "event_ns")
        src_rev = None if source_revision is None else _require_nonneg_int(source_revision, "source_revision")
        clean_note = str(note or "")

        existing = self._belief_events.get(ev_id)
        if existing is not None:
            probe = BeliefStateEvent(
                event_id=ev_id,
                object_id=oid,
                status=norm_status,
                event_ns=ts_ns,
                seq=existing.seq,
                source_revision=src_rev,
                note=clean_note,
            )
            if existing.matches_payload(probe):
                return False
            raise ValueError(f"conflicting belief event for event_id {ev_id!r}")

        if src_rev is not None:
            dedup_key = (oid, src_rev, norm_status)
            if dedup_key in self._belief_dedup_keys:
                return False

        ev = BeliefStateEvent(
            event_id=ev_id,
            object_id=oid,
            status=norm_status,
            event_ns=ts_ns,
            seq=self._belief_event_seq + 1,
            source_revision=src_rev,
            note=clean_note,
        )
        self.restore_belief_event(ev)
        return True

    @_serialized
    def resolve_existing_belief_event(
        self,
        object_id: str,
        *,
        status: str,
        event_id: str,
        source_revision: int | None = None,
        event_ns: int | None = None,
    ) -> BeliefStateEvent | None:
        """在账本锁内查找是否已存在同 event_id 或同 (object_id, source_revision, status) 的原始信念事件。"""
        oid = _require_nonempty_str(object_id, "object_id")
        ev_id = _require_nonempty_str(event_id, "event_id")
        norm_status = _require_nonempty_str(status, "status").lower()
        if norm_status not in VALID_BELIEF_STATUSES:
            raise ValueError(f"belief status must be one of {sorted(VALID_BELIEF_STATUSES)}")
        src_rev = None if source_revision is None else _require_nonneg_int(source_revision, "source_revision")
        ts_ns = None if event_ns is None else _require_nonneg_int(event_ns, "event_ns")

        existing = self._belief_events.get(ev_id)
        if existing is not None:
            if ts_ns is not None:
                probe = BeliefStateEvent(
                    event_id=ev_id,
                    object_id=oid,
                    status=norm_status,
                    event_ns=ts_ns,
                    seq=existing.seq,
                    source_revision=src_rev,
                    note="",
                )
                if not existing.matches_payload(probe):
                    raise ValueError(f"conflicting belief event for event_id {ev_id!r}")
            elif (
                existing.object_id != oid
                or existing.status != norm_status
                or existing.source_revision != src_rev
            ):
                raise ValueError(f"conflicting belief event for event_id {ev_id!r}")
            return existing

        if src_rev is not None:
            orig_id = self._belief_dedup_keys.get((oid, src_rev, norm_status))
            if orig_id is not None:
                return self._belief_events.get(orig_id)
        return None

    @_serialized
    def commit_belief_transition(
        self,
        object_id: str,
        *,
        status: str,
        event_ns: int,
        event_id: str,
        source_revision: int | None = None,
        note: str = "",
        links: Sequence[InstanceObservationLink] = (),
    ) -> bool:
        """在账本锁内原子提交信念事件与对应实例关联边（边与事件纳入同一回滚事务；逻辑重复仅自愈原始边）。"""
        oid = _require_nonempty_str(object_id, "object_id")
        ev_id = _require_nonempty_str(event_id, "event_id")
        norm_status = _require_nonempty_str(status, "status").lower()
        if norm_status not in VALID_BELIEF_STATUSES:
            raise ValueError(f"belief status must be one of {sorted(VALID_BELIEF_STATUSES)}")
        ts_ns = _require_nonneg_int(event_ns, "event_ns")
        src_rev = None if source_revision is None else _require_nonneg_int(source_revision, "source_revision")
        clean_note = str(note or "")

        # 1) 写前在锁内解析是否已有原始事件（区分全新事件与已存在事件的精确/逻辑重放）
        existing_ev = self.resolve_existing_belief_event(
            oid,
            status=norm_status,
            event_id=ev_id,
            source_revision=src_rev,
            event_ns=ts_ns,
        )
        event_already_recorded = existing_ev is not None

        # 筛选本次允许提交的边：对所有已存在事件（含精确 event_id 与逻辑重复键）统一严格限定，
        # 只允许补全原始事件精确的 :close / :open 边，且严格锚定原始历史前缀（<= existing_ev.event_ns）的观测、版本与时点，
        # 绝不用待补边引用的未来观测抬高时间上限，也绝不接受版本 2 / T3 观测的关闭边
        eff_links: list[InstanceObservationLink] = []
        for link in links:
            if link.instance_id != oid:
                raise ValueError(
                    f"instance link {link.link_id!r} targets {link.instance_id!r}, expected {oid!r}"
                )
            if existing_ev is not None:
                allowed_close_id = f"link_belief:{existing_ev.event_id}:close"
                allowed_open_id = f"link_belief:{existing_ev.event_id}:open"
                if link.link_id not in (allowed_close_id, allowed_open_id):
                    continue
                if link.link_id in self._instance_links:
                    continue
                obs_rec = self._lookup_observation(link.observation_id)
                if obs_rec is None or int(obs_rec.timestamp_ns) > existing_ev.event_ns:
                    continue
                hist_links = [
                    cur
                    for cur in self._instance_links.values()
                    if cur.instance_id == oid
                    and cur.link_id not in (allowed_close_id, allowed_open_id)
                    and cur.learned_ns <= existing_ev.event_ns
                ]
                if not hist_links:
                    continue
                orig_latest = max(
                    hist_links,
                    key=lambda lnk: (lnk.instance_version, lnk.learned_ns, lnk.link_id),
                )
                if link.link_id == allowed_close_id:
                    if existing_ev.status != "refuted" or link.existence_status != "identity_swapped":
                        continue
                    if link.observation_id != orig_latest.observation_id:
                        continue
                    if link.instance_version != orig_latest.instance_version:
                        continue
                    if link.learned_ns != existing_ev.event_ns:
                        continue
                    already_has_close = any(
                        cur.instance_id == oid
                        and cur.existence_status == "identity_swapped"
                        and cur.instance_version == orig_latest.instance_version
                        and cur.learned_ns == existing_ev.event_ns
                        for cur in self._instance_links.values()
                    )
                    if already_has_close:
                        continue
                else:
                    if link.existence_status != "observed":
                        continue
                    if link.observation_id != orig_latest.observation_id:
                        continue
                    if link.instance_version > orig_latest.instance_version + 1:
                        continue
                    max_open_ns = (
                        existing_ev.event_ns + 1
                        if existing_ev.status == "refuted"
                        else existing_ev.event_ns
                    )
                    if link.learned_ns > max_open_ns:
                        continue
                    already_has_open = any(
                        cur.instance_id == oid
                        and cur.existence_status == "observed"
                        and cur.instance_version == link.instance_version
                        and cur.learned_ns == link.learned_ns
                        for cur in self._instance_links.values()
                    )
                    if already_has_open:
                        continue
            eff_links.append(link)

        # 2) 保存边表、信念事件表、对象桶、去重索引与序号的事务前快照，确保写边与写事件统一原子回滚
        new_link_ids = [link.link_id for link in eff_links if link.link_id not in self._instance_links]
        prev_belief_seq = self._belief_event_seq
        prev_event_present = ev_id in self._belief_events
        prev_bucket = list(self._belief_events_by_object.get(oid, ()))
        dedup_key = (oid, src_rev, norm_status) if src_rev is not None else None
        had_dedup = (dedup_key in self._belief_dedup_keys) if dedup_key is not None else False
        prev_dedup_val = self._belief_dedup_keys.get(dedup_key) if dedup_key is not None else None

        any_link_added = False
        recorded_event = False
        self._pending_events = []
        try:
            for link in eff_links:
                if self.attach_instance_observation(link):
                    any_link_added = True
            if not event_already_recorded:
                recorded_event = self.record_belief_event(
                    oid,
                    status=norm_status,
                    event_ns=ts_ns,
                    event_id=ev_id,
                    source_revision=src_rev,
                    note=clean_note,
                )
            self.memory_log.append_batch(self._pending_events)
        except Exception:
            # 边写入或事件写入任一步抛错时，统一回滚本次新增的全部边与全部事件索引状态（零孤立边/零孤立事件）
            for lid in new_link_ids:
                self._instance_links.pop(lid, None)
            if not prev_event_present:
                self._belief_events.pop(ev_id, None)
            if prev_bucket:
                self._belief_events_by_object[oid] = prev_bucket
            else:
                self._belief_events_by_object.pop(oid, None)
            if dedup_key is not None:
                if had_dedup and prev_dedup_val is not None:
                    self._belief_dedup_keys[dedup_key] = prev_dedup_val
                else:
                    self._belief_dedup_keys.pop(dedup_key, None)
            self._belief_event_seq = prev_belief_seq
            raise
        finally:
            self._pending_events = None

        return bool(recorded_event or any_link_added)

    @_serialized
    def restore_belief_event(self, ev: BeliefStateEvent) -> None:
        """反序列化恢复单条信念事件并保留原始序号，确保往返序列化完全等价。"""
        if ev.event_id in self._belief_events:
            return
        self._publish(StateTransitionEvent(f"belief:{ev.event_id}", ev.object_id, ev.event_ns, "belief", ev.status,
                                           {"source_revision": ev.source_revision, "seq": ev.seq}, ev.note))
        self._belief_events[ev.event_id] = ev
        bucket = self._belief_events_by_object.setdefault(ev.object_id, [])
        bucket.append(ev)
        bucket.sort(key=lambda item: (item.event_ns, item.seq, item.event_id))
        if ev.source_revision is not None:
            self._belief_dedup_keys[(ev.object_id, ev.source_revision, ev.status)] = ev.event_id
        if ev.seq > self._belief_event_seq:
            self._belief_event_seq = ev.seq

    @_serialized
    def belief_status_as_of(self, object_id: str, as_of_ns: int | None = None) -> str | None:
        """按因果时间上限回放对象信念状态（按 (event_ns, seq) 严格排序，零未来状态泄漏）。"""
        oid = _require_nonempty_str(object_id, "object_id")
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        view = StopVerificationView()
        view.apply(self.memory_log.slice(cutoff, None).entity_history(oid))
        return view.status(oid)

    @_serialized
    def belief_events_for_object(
        self, object_id: str, *, as_of_ns: int | None = None
    ) -> list[dict[str, Any]]:
        """返回指定对象在因果前缀内按 (event_ns, seq) 排序的信念事件快照列表。"""
        oid = _require_nonempty_str(object_id, "object_id")
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        return [
            ev.to_dict()
            for ev in self._belief_events_by_object.get(oid, ())
            if cutoff is None or ev.event_ns <= cutoff
        ]

    # -- 跨层物理不变量与因果前缀查询 --

    @staticmethod
    def evaluate_negative_existence(
        *,
        in_fov: bool,
        occluded: bool,
        within_range: bool,
    ) -> str:
        """执行 ADR-0005 负存在证据规则：必须同时满足全部 3 个条件才判定为空。"""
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
        """在单一修订号与时间上限约束下解析一致的子图位姿。"""
        event = self.memory_log.slice(as_of_ns, pose_revision).pose(submap_id)
        return self._pose_record(event) if event is not None else None

    @_serialized
    def resolve_observation_world_pose(
        self,
        observation_id: str,
        *,
        pose_revision: int | None = None,
        as_of_ns: int | None = None,
    ) -> tuple[np.ndarray | None, int | None]:
        """在单一修订号下计算 ``T_world_obs = T_world_submap(rev) @ T_submap_obs``。"""
        prefix = self.memory_log.slice(as_of_ns, pose_revision)
        obs = prefix.observation(observation_id)
        if obs is None:
            raise ValueError(f"unknown or future observation_id: {observation_id!r} at {as_of_ns}")
        sub_rev = prefix.pose(obs.submap_id)
        if sub_rev is None:
            return None, None
        return prefix.world_pose(observation_id), sub_rev.pose_revision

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
        """严格保证零未来证据泄漏的因果前缀查询。"""
        cutoff = None if as_of_ns is None else _require_nonneg_int(as_of_ns, "as_of_ns")
        if pose_revision is not None:
            _require_nonneg_int(pose_revision, "pose_revision")
        if action_epoch is not None:
            _require_nonneg_int(action_epoch, "action_epoch")

        prefix = self.memory_log.slice(cutoff, pose_revision)
        obs_list = [
            self._observation_record(event)
            for event in prefix if isinstance(event, ObservationEvent)
            and (submap_id is None or event.submap_id == submap_id)
            and (action_epoch is None or event.action_epoch == action_epoch)
        ]
        obs_list.sort(key=lambda o: (o.timestamp_ns, o.observation_id))
        obs_by_id = {obs.observation_id: obs for obs in obs_list}
        visible_obs_ids = obs_by_id.keys()

        edges = [
            e
            for e in self._trajectory_chain.values()
            if (cutoff is None or e.timestamp_ns <= cutoff)
            and e.from_observation_id in visible_obs_ids
            and e.to_observation_id in visible_obs_ids
        ]
        edges.sort(key=lambda e: (e.visit_order, e.timestamp_ns, e.edge_id))

        selected_poses = {
            sid: self._pose_record(pose) for sid in {
                e.submap_id for e in prefix if isinstance(e, SubmapPoseEvent)
                and (submap_id is None or submap_id == e.submap_id)
            } if (pose := prefix.pose(sid)) is not None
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

        links = []
        for event in prefix:
            if not isinstance(event, EntityObservationEvent) or event.observation_id not in visible_obs_ids:
                continue
            link = self._instance_links.get(event.event_id)
            if link is None:
                hint = event.kinematics_hint or {}
                if hint.get("tracking_only"):
                    continue
                obs = obs_by_id[event.observation_id]
                link = InstanceObservationLink(
                    event.event_id, event.entity_id, event.observation_id, obs.frame_id, event.ts_ns,
                    event.learned_ns, event.local_center_xyz, event.local_extent_xyz, event.label, event.score,
                    obs.feature_model_ver, event.appearance_ref, obs.action_epoch,
                    hint.get("existence_status", "observed"), hint.get("instance_version", 1),
                )
            if action_epoch is None or link.action_epoch == action_epoch:
                links.append(link)
        links.sort(key=lambda lk: (lk.timestamp_ns, lk.learned_ns, lk.instance_version, lk.link_id))

        # 将实例关联边按位姿同步聚合为实例级摘要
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

            # 已闭合的存在区间仅贡献历史证据。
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
                obs = obs_by_id[lk.observation_id]
                revision = selected_poses.get(obs.submap_id)
                if revision is None:
                    continue
                T_wo = prefix.world_pose(obs.observation_id)
                center = T_wo[:3, :3] @ np.asarray(lk.local_center_xyz) + T_wo[:3, 3]
                # 不相交的包围球证明这些观测不可能对应同一静止物体，
                # 即使跟踪器复用了相同的 instance_version。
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
        deferred_discoveries = [
            rec.to_dict()
            for rec in sorted(
                self._deferred_discoveries.values(),
                key=lambda x: (x.timestamp_ns, x.learned_ns, x.discovery_id),
            )
            if rec.observation_id in visible_obs_ids
            and (cutoff is None or (rec.timestamp_ns <= cutoff and rec.learned_ns <= cutoff))
        ]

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
            "deferred_discoveries": deferred_discoveries,
        }

    # -- 序列化 --

    def _extension_payload(self) -> dict[str, Any]:
        """仅序列化兼容格式尚未承载的运动学、反证与建筑拓扑。"""
        hints = {}
        order = []
        extra = {}
        for event in self.memory_log.slice():
            order.append(list(event_key(event)))
            if isinstance(event, ObservationEvent):
                if event.observation_id in self._observations:
                    continue
                key = "observations"
            elif isinstance(event, SubmapPoseEvent):
                if any(r.pose_revision == event.pose_revision for r in self._submap_revisions.get(event.submap_id, ())):
                    continue
                key = "poses"
            elif isinstance(event, EntityObservationEvent) and event.event_id not in self._instance_links:
                key = "entities"
            elif isinstance(event, EntityObservationEvent):
                values = {k: as_payload(v) for k, v in (event.kinematics_hint or {}).items()
                         if k not in {"instance_version", "existence_status"}}
                if values:
                    hints[event.event_id] = values
                continue
            elif isinstance(event, StateTransitionEvent):
                if event.event_id.startswith("belief:") and event.event_id[7:] in self._belief_events:
                    continue
                if event.event_id.startswith("state:") and event.event_id[6:] in self._instance_links:
                    continue
                key = "states"
            elif isinstance(event, TopologyEdgeEvent):
                if ((event.kind == "odometry" and event.event_id.startswith("odometry:")
                     and event.event_id.removeprefix("odometry:") in self._trajectory_chain)
                        or (event.kind == "prior" and event.event_id.startswith("prior:")
                            and event.event_id[6:] in self._priors)):
                    continue
                key = "topology"
            extra.setdefault(key, []).append({f.name: as_payload(getattr(event, f.name)) for f in fields(event)})
        if hints:
            extra["hints"] = hints
        if order:
            extra["order"] = order
        return {"memory_events": extra} if extra else {}

    @_serialized
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CAUSAL_LEDGER_SCHEMA,
            **self._extension_payload(),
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
            "deferred_discoveries": [
                rec.to_dict()
                for rec in sorted(
                    self._deferred_discoveries.values(),
                    key=lambda x: (x.timestamp_ns, x.learned_ns, x.discovery_id),
                )
            ],
            "belief_events": [
                ev.to_dict()
                for ev in sorted(
                    self._belief_events.values(),
                    key=lambda x: (x.event_ns, x.seq, x.event_id),
                )
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CausalMemoryLedger":
        if data.get("schema") not in (CAUSAL_LEDGER_SCHEMA, _LEGACY_LEDGER_SCHEMA):
            raise ValueError(f"unsupported causal ledger schema: {data.get('schema')!r}")
        ledger = cls()
        extra = data.get("memory_events", {})
        ledger.memory_log.append_batch(ObservationEvent(**row) for row in extra.get("observations", ()))
        for row in data.get("observations", []):
            ledger.record_observation(ImmutableObservation.from_dict(row))
        poses = [(SubmapPoseRevision.from_dict(row), False) for history in (data.get("submap_revisions") or {}).values()
                 for row in history]
        poses.extend((SubmapPoseEvent(**row), True) for row in extra.get("poses", ()))
        for rev, native in sorted(poses, key=lambda item: (item[0].submap_id, item[0].pose_revision)):
            if native:
                ledger.memory_log.append_batch((rev,))
            else:
                ledger.publish_submap_pose(
                    rev.submap_id, rev.pose_revision, rev.T_world_submap, published_ns=rev.published_ns,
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
                # 旧版写入器曾接受早于其所依赖输入存在时刻的关联边。
                # 可辩护的最早可用时间应取两者中的较晚者。
                appearance = ledger.appearance(link.appearance_key)
                if appearance is not None and link.learned_ns < appearance.produced_ns:
                    link = replace(link, learned_ns=appearance.produced_ns)
            ledger.attach_instance_observation(link, kinematics_hint=extra.get("hints", {}).get(link.link_id))
        for row in data.get("deferred_discoveries", []):
            ledger.record_deferred_discovery(DeferredScanDiscovery.from_dict(row))
        for row in data.get("belief_events", []):
            ledger.restore_belief_event(BeliefStateEvent.from_dict(row))
        ledger.memory_log.append_batch([
            *(EntityObservationEvent(**row) for row in extra.get("entities", ())),
            *(StateTransitionEvent(**row) for row in extra.get("states", ())),
            *(TopologyEdgeEvent(**row) for row in extra.get("topology", ())),
        ])
        if "order" in extra:
            ledger.memory_log = ledger.memory_log.replay_order(extra["order"])
        return ledger

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, self.to_dict())
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CausalMemoryLedger":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
