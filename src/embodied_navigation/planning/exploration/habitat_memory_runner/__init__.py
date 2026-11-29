"""Habitat-Sim HM3D closed-loop adapter for L0-L3 hierarchical memory & VLM planners.

Strictly enforces zero ground-truth leakage:
- The agent receives ONLY rendered egocentric RGB, depth-derived 2D occupancy maps,
  non-blacklisted frontier/memory candidates (F*/M*), and odometry poses.
- ``semantic_sensor`` is strictly private to the offline evaluator for constructing
  real 3D object ground truth and computing exact NavMesh geodesic SPL / SR / OSR.
- Observed landmarks reported by the VLM are independently grounded via real Habitat
  depth raycasting before entering :class:`HierarchicalMemoryStore`.
- Supports GOAT-Bench style sequential multi-subtask episodes with optional memory
  carryover ablation (persistent hierarchical memory vs. per-subtask memory reset).
"""

from __future__ import annotations

from .geometry import (
    _MATPLOTLIB_LOCK,
    _pose_matrix_zup,
    depth_bearing_to_local_xy,
    hab_quat_to_mem_yaw,
    hab_to_mem,
    measure_depth_bearing_patch,
    measure_depth_bearing_range,
    mem_to_hab,
    pose_matrix_zup,
)
from .gt_eval import (
    HabitatObjectGT,
    _dedup_viewpoints,
    build_private_hm3d_gt,
    compute_spl,
    is_geodesic_target_reached,
)
from .occupancy_grid import DepthOccupancyGrid
from .runner import HabitatMemoryRunner, HabitatSubtaskSpec

__all__ = [
    "DepthOccupancyGrid",
    "HabitatMemoryRunner",
    "HabitatObjectGT",
    "HabitatSubtaskSpec",
    "_MATPLOTLIB_LOCK",
    "_dedup_viewpoints",
    "_pose_matrix_zup",
    "build_private_hm3d_gt",
    "compute_spl",
    "depth_bearing_to_local_xy",
    "hab_quat_to_mem_yaw",
    "hab_to_mem",
    "is_geodesic_target_reached",
    "measure_depth_bearing_patch",
    "measure_depth_bearing_range",
    "mem_to_hab",
    "pose_matrix_zup",
]
