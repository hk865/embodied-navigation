"""Habitat 坐标、深度栅格、评测指标与任务规范的公共接口。"""

from __future__ import annotations

from .geometry import (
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
    dedup_viewpoints,
    build_private_hm3d_gt,
    compute_spl,
    is_geodesic_target_reached,
)
from .occupancy_grid import DepthOccupancyGrid
from .tasks import HabitatSubtaskSpec

__all__ = [
    "DepthOccupancyGrid",
    "HabitatObjectGT",
    "HabitatSubtaskSpec",
    "dedup_viewpoints",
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
