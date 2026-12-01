"""Shared constants and geometry helpers for tree_graph_retrieval."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..core import validate_rigid_pose
from ..hierarchical_memory import (
    SUPPORT_SURFACE_KEYWORDS,
    label_match_score,
    label_strict_match,
    tokenize,
)

def _label_match_score(query: str | None, candidate_label: str) -> float:
    return label_match_score(query, candidate_label) / 100.0 if query else 0.0


_label_strict_match = label_strict_match
_tokenize = tokenize

EDGE_ODOMETRY_TEMPORAL = "odometry_temporal"
EDGE_TOPO_ADJACENCY = "topo_adjacency"
EDGE_APPEARANCE_CROSS_VIEW = "appearance_cross_view"
EDGE_REASONING_PRIOR = "reasoning_prior"

VALID_EDGE_KINDS = frozenset(
    {
        EDGE_ODOMETRY_TEMPORAL,
        EDGE_TOPO_ADJACENCY,
        EDGE_APPEARANCE_CROSS_VIEW,
        EDGE_REASONING_PRIOR,
    }
)

TREE_LEVELS = (
    "building",
    "floor",
    "room",
    "trajectory_segment",
    "leaf",
)


def _l2_normalize(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Appearance vector must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Appearance vector must contain only finite floats")
    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    scaled = arr / scale
    norm = float(np.linalg.norm(scaled))
    if scale <= 1e-12 / norm:
        return np.zeros_like(arr, dtype=np.float32)
    return (scaled / norm).astype(np.float32)


def prepare_submap_poses(submap_poses, history, published_ns):
    """Validate an entire loop-closure batch against immutable pose publications."""
    prepared = {}
    for sid, entry in submap_poses.items():
        if len(entry) not in (2, 3):
            raise ValueError("Expected (revision, transform[, published_ns])")
        revision, transform = int(entry[0]), np.asarray(entry[1], dtype=float).reshape(4, 4)
        known = history.get(sid, {}).get(revision)
        stamp = entry[2] if len(entry) == 3 else published_ns
        if stamp is None:
            if known is None:
                raise ValueError(f"published_ns required for new revision {revision} of {sid!r}")
            stamp = known[0]
        stamp = int(stamp)
        if known is not None and (stamp != known[0] or not np.array_equal(transform, known[1])):
            raise ValueError(f"Conflicting submap pose {sid!r} revision {revision}")
        prepared[sid] = (revision, validate_rigid_pose(transform).copy(), stamp)
    return prepared


def _transform_point(T_world_submap: np.ndarray, p_submap: np.ndarray) -> np.ndarray:
    T = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4)
    p = np.asarray(p_submap, dtype=np.float64).reshape(3)
    return (T[:3, :3] @ p + T[:3, 3]).astype(np.float64)


def _inverse_transform_point(T_world_submap: np.ndarray, p_world: np.ndarray) -> np.ndarray:
    T = np.asarray(T_world_submap, dtype=np.float64).reshape(4, 4)
    p = np.asarray(p_world, dtype=np.float64).reshape(3)
    R = T[:3, :3]
    t = T[:3, 3]
    return (R.T @ (p - t)).astype(np.float64)


__all__ = [
    "EDGE_APPEARANCE_CROSS_VIEW",
    "EDGE_ODOMETRY_TEMPORAL",
    "EDGE_REASONING_PRIOR",
    "EDGE_TOPO_ADJACENCY",
    "SUPPORT_SURFACE_KEYWORDS",
    "TREE_LEVELS",
    "VALID_EDGE_KINDS",
    "prepare_submap_poses",
    "_inverse_transform_point",
    "_l2_normalize",
    "_label_match_score",
    "_label_strict_match",
    "_tokenize",
    "_transform_point",
]
