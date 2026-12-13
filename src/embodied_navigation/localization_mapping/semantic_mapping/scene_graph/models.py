from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..core import validate_rigid_pose

SCHEMA = "keyframe_scene_graph/v1"


@dataclass
class FloorNode:
    floor_id: str
    level_index: int
    z_mean_m: float
    z_min_m: float
    z_max_m: float
    keyframe_ids: list[str]


@dataclass
class StairEdge:
    edge_id: str
    from_floor: str
    to_floor: str
    keyframe_ids: list[str]
    start_xyz: list[float]
    end_xyz: list[float]


@dataclass
class RoomNode:
    room_id: str
    floor_id: str
    alias: str
    anchor_keyframe_ids: list[str]
    representative_rgb_paths: list[str]
    centroid_xyz: list[float]
    bounds_min_xyz: list[float]
    bounds_max_xyz: list[float]
    clearance_m: float
    merged_aliases: list[str] = field(default_factory=list)


@dataclass
class DoorwayEdge:
    room_a: str
    room_b: str
    gateway_xyz: list[float]
    clearance_m: float
    bottleneck_anchor_ids: list[str] = field(default_factory=list)
    doorway_id: str | None = None


@dataclass
class ObjectNode:
    object_id: str
    label: str
    anchor_keyframe_id: str
    local_center_xyz: list[float]
    local_extent_xyz: list[float]
    world_center_xyz: list[float]
    confidence: float
    producer: str
    room_id: str | None = None


def normalize_producer(raw: Any, *, default: str = "unknown") -> str:
    """归一化对象及关键帧观测来源标识，将 None、空串和字面字符串 'None' 统一收敛。"""
    if raw is None:
        return default
    text = str(raw).strip()
    if not text or text.casefold() == "none":
        return default
    return text


def _validate_pose(matrix: Any) -> np.ndarray:
    """Validate finite 4x4 SE(3) rigid transform and return writable float64 copy."""
    return np.array(validate_rigid_pose(matrix), dtype=np.float64, copy=True)


def _validate_vec3(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite 3D vector")
    return arr


def _validate_clearance(clearance_m: Any) -> float:
    if isinstance(clearance_m, bool):
        raise ValueError("clearance_m must be finite and nonnegative")
    val = float(clearance_m)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError("clearance_m must be finite and nonnegative")
    return val


def _validate_sector_clearances(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("sector_clearances must be a non-empty 1D array")
    if np.any(np.isnan(arr)) or np.any(arr < 0.0):
        raise ValueError("sector_clearances must be nonnegative without NaN")
    return np.array(arr, dtype=np.float64, copy=True)


def _infer_epoch(keyframe_id: str, explicit_epoch: int | None) -> int | None:
    if explicit_epoch is not None:
        if isinstance(explicit_epoch, bool) or not isinstance(explicit_epoch, int):
            raise ValueError("epoch must be an integer")
        return explicit_epoch
    prefix, sep, suffix = keyframe_id.partition(":")
    if sep == ":" and prefix.isdigit() and suffix.isdigit():
        return int(prefix)
    return None


def _dedup_ordered(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _segment_blocked_by_point(
    p_u: np.ndarray,
    p_v: np.ndarray,
    p_b: np.ndarray,
    clearance_radius: float,
) -> bool:
    uv = p_v - p_u
    len_sq = float(np.dot(uv, uv))
    if len_sq < 1e-12:
        return False
    t = float(np.dot(p_b - p_u, uv) / len_sq)
    if not (0.02 < t < 0.98):
        return False
    proj = p_u + t * uv
    return float(np.linalg.norm(p_b - proj)) <= clearance_radius


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    len_sq = float(np.dot(ab, ab))
    if len_sq < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab) / len_sq)))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _dist_to_polyline(point: Sequence[float], vertices: Sequence[Sequence[float]]) -> float:
    if not vertices:
        return float("inf")
    p = np.asarray(point, dtype=np.float64)
    pts = [np.asarray(v, dtype=np.float64) for v in vertices]
    if len(pts) == 1:
        return float(np.linalg.norm(p - pts[0]))
    return min(_point_to_segment_dist(p, pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def _bbox_2d_iou(
    min_a: Sequence[float],
    max_a: Sequence[float],
    min_b: Sequence[float],
    max_b: Sequence[float],
) -> float:
    ax0, ay0 = float(min_a[0]), float(min_a[1])
    ax1, ay1 = float(max_a[0]), float(max_a[1])
    bx0, by0 = float(min_b[0]), float(min_b[1])
    bx1, by1 = float(max_b[0]), float(max_b[1])

    # Pad degenerate 1D/0D room footprints so IoU remains meaningful.
    if ax1 - ax0 < 1e-6 or bx1 - bx0 < 1e-6:
        ax0, ax1 = ax0 - 0.5, ax1 + 0.5
        bx0, bx1 = bx0 - 0.5, bx1 + 0.5
    if ay1 - ay0 < 1e-6 or by1 - by0 < 1e-6:
        ay0, ay1 = ay0 - 0.5, ay1 + 0.5
        by0, by1 = by0 - 0.5, by1 + 0.5

    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _dist_to_aabb(point: Sequence[float], bmin: Sequence[float], bmax: Sequence[float]) -> float:
    dx = max(bmin[0] - point[0], 0.0, point[0] - bmax[0])
    dy = max(bmin[1] - point[1], 0.0, point[1] - bmax[1])
    dz = max(bmin[2] - point[2], 0.0, point[2] - bmax[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _select_representative_rgbs(
    keyframe_ids: Sequence[str],
    rgb_paths: dict[str, str],
    max_rep_images: int,
) -> list[str]:
    unique_paths = _dedup_ordered(
        [rgb_paths[k] for k in keyframe_ids if k in rgb_paths and rgb_paths[k]]
    )
    if max_rep_images <= 0:
        return []
    if len(unique_paths) <= max_rep_images:
        return unique_paths
    indices = np.linspace(0, len(unique_paths) - 1, max_rep_images, dtype=int)
    return [unique_paths[int(i)] for i in indices]
