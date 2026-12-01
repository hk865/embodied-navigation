"""Data structures and anchor-frame transforms for :mod:`hybrid_store`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from embodied_navigation.localization_mapping.backend.pose_graph import invert

HYBRID_STORE_SCHEMA = "embodied_navigation.hybrid_scene_store.v1"

_SUPPORT_GEOM_CATEGORIES = frozenset(
    {"desk_or_table", "sofa_or_bench", "tall_cabinet_or_shelf", "cabinet_or_door_panel"}
)


def _to_anchor_local(points_world: np.ndarray, T_world_anchor: np.ndarray) -> np.ndarray:
    T_aw = invert(T_world_anchor)
    return points_world @ T_aw[:3, :3].T + T_aw[:3, 3]


def _to_world(points_anchor: np.ndarray, T_world_anchor: np.ndarray) -> np.ndarray:
    return points_anchor @ T_world_anchor[:3, :3].T + T_world_anchor[:3, 3]


@dataclass
class PlanarMeshPatch:
    """Compressed planar quad mesh (4 vertices, 2 triangles) in anchor-local frame."""

    plane_id: str
    plane_kind: str  # floor | ceiling | wall
    submap_id: str
    anchor_observation_id: str
    vertices_anchor: np.ndarray  # (4, 3) float64
    faces: np.ndarray  # (2, 3) int32
    normal_anchor: tuple[float, float, float]
    center_anchor_xyz: tuple[float, float, float]
    area_m2: float
    source_point_count: int
    residual_rms_m: float
    pose_revision: int = 0
    center_world_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_observation_ids: tuple[str, ...] = ()

    @property
    def compression_ratio(self) -> float:
        return float(self.source_point_count) / float(max(1, len(self.vertices_anchor)))

    def world_vertices(self, T_world_anchor: np.ndarray) -> np.ndarray:
        return _to_world(self.vertices_anchor, T_world_anchor)


@dataclass
class DetailPointResidual:
    """Anchor-local high-detail residual points retained alongside coarse/object meshes."""

    residual_id: str
    parent_entity_id: str
    submap_id: str
    anchor_observation_id: str
    points_anchor: np.ndarray  # (N, 3) float64
    mean_residual_m: float
    source_observation_ids: tuple[str, ...] = ()
    pose_revision: int = 0


@dataclass
class HybridObjectRecord:
    """Keyframe-anchored object combining local Surface Nets mesh + detail point residuals."""

    object_id: str
    geometric_category: str
    submap_id: str
    anchor_observation_id: str
    mesh_vertices_anchor: np.ndarray  # (V, 3) float64
    mesh_faces: np.ndarray  # (F, 3) int32
    mesh_colors_rgb: np.ndarray  # (V, 3) uint8
    center_anchor_xyz: tuple[float, float, float]
    center_world_xyz: tuple[float, float, float]
    obb_extent_lwh_m: tuple[float, float, float]
    obb_yaw_anchor_rad: float
    height_above_floor_m: float
    point_count: int
    obb_dir_anchor: tuple[float, float, float] = (1.0, 0.0, 0.0)
    residual_id: str | None = None
    pose_revision: int = 0
    semantic_label: str | None = None
    observation_ids: tuple[str, ...] = ()
    bottom_polygon_anchor: tuple[tuple[float, float, float], ...] = ()


@dataclass
class SupportSurfaceMeta:
    """Traversable floor or furniture support plane metadata in anchor-local frame."""

    surface_id: str
    parent_entity_id: str
    surface_kind: str  # floor | tabletop | bench_seat | cabinet_top | shelf
    submap_id: str
    anchor_observation_id: str
    center_anchor_xyz: tuple[float, float, float]
    normal_anchor: tuple[float, float, float]
    extent_xy_m: tuple[float, float]
    center_world_xyz: tuple[float, float, float]
    obb_yaw_anchor_rad: float = 0.0
    obb_yaw_world_rad: float = 0.0
    obb_dir_anchor: tuple[float, float, float] = (1.0, 0.0, 0.0)
    obb_dir_world: tuple[float, float, float] = (1.0, 0.0, 0.0)
    traversable: bool = False
    supported_object_ids: tuple[str, ...] = ()
    pose_revision: int = 0
    contact_polygon_anchor: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class SkeletonEdge:
    """Architectural or kinematic skeleton link connecting structural/object entities."""

    edge_id: str
    parent_id: str
    child_id: str
    relation: str  # supports | connects_room | stair_link | doorway_pass | anchored_to
    submap_id: str
    anchor_observation_id: str
    dof_kind: str = "static"  # static | rigid_6dof | revolute | prismatic
    joint_origin_anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_axis_anchor: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_limits: tuple[float, float] = (0.0, 0.0)
    clearance_m: float | None = None
    end_anchor_xyz: tuple[float, float, float] | None = None
    end_anchor_observation_id: str | None = None
    source_observation_ids: tuple[str, ...] = ()
