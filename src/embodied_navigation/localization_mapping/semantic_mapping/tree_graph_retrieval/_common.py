"""Shared constants and geometry helpers for tree_graph_retrieval."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..hierarchical_memory import (
    SUPPORT_SURFACE_KEYWORDS,
    label_match_score,
    label_strict_match,
    tokenize,
)

_label_match_score = label_match_score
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
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Appearance vector must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Appearance vector must contain only finite floats")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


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
    "_inverse_transform_point",
    "_l2_normalize",
    "_label_match_score",
    "_label_strict_match",
    "_tokenize",
    "_transform_point",
]
