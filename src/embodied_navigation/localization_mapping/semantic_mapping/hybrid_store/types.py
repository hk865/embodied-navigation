""":mod:`hybrid_store` 的数据结构与锚点坐标系变换。"""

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
    """锚点局部坐标系下的压缩平面四边形网格（4 个顶点，2 个三角形）。"""

    plane_id: str
    plane_kind: str  # 类型：floor | ceiling | wall
    submap_id: str
    anchor_observation_id: str
    vertices_anchor: np.ndarray  # 形状 (4, 3)，float64
    faces: np.ndarray  # 形状 (2, 3)，int32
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
    """与粗略平面或物体网格并存的锚点局部高细节残差点云。"""

    residual_id: str
    parent_entity_id: str
    submap_id: str
    anchor_observation_id: str
    points_anchor: np.ndarray  # 形状 (N, 3)，float64
    mean_residual_m: float
    source_observation_ids: tuple[str, ...] = ()
    pose_revision: int = 0


@dataclass
class HybridObjectRecord:
    """锚定到关键帧的物体记录，结合局部 Surface Nets 网格与细节残差点。"""

    object_id: str
    geometric_category: str
    submap_id: str
    anchor_observation_id: str
    mesh_vertices_anchor: np.ndarray  # 形状 (V, 3)，float64
    mesh_faces: np.ndarray  # 形状 (F, 3)，int32
    mesh_colors_rgb: np.ndarray  # 形状 (V, 3)，uint8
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
    """锚点局部坐标系下的可通行地面或家具支撑面元数据。"""

    surface_id: str
    parent_entity_id: str
    surface_kind: str  # 类型：floor | tabletop | bench_seat | cabinet_top | shelf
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
    """连接结构或物体实体的建筑拓扑或运动学骨架边。"""

    edge_id: str
    parent_id: str
    child_id: str
    relation: str  # 关系：supports | connects_room | stair_link | doorway_pass | anchored_to
    submap_id: str
    anchor_observation_id: str
    dof_kind: str = "static"  # 自由度类型：static | rigid_6dof | revolute | prismatic
    joint_origin_anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_axis_anchor: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_limits: tuple[float, float] = (0.0, 0.0)
    clearance_m: float | None = None
    end_anchor_xyz: tuple[float, float, float] | None = None
    end_anchor_observation_id: str | None = None
    source_observation_ids: tuple[str, ...] = ()
    anchor_revisions: tuple[tuple[str, int], ...] = ()


def skeleton_edge_version_sig(edge: Any) -> tuple[Any, ...]:
    """生成骨架边精确结构与有序锚点签名（含首末锚、去重保序来源列表、锚修订绑定与几何参数），供图检索与快照去重共用。"""
    anchor = str(edge.anchor_observation_id)
    end = str(edge.end_anchor_observation_id or anchor)
    raw_sources = tuple(str(oid) for oid in (getattr(edge, "source_observation_ids", None) or ()))
    ordered_sources = tuple(dict.fromkeys([*raw_sources, anchor, end]))
    raw_revs = getattr(edge, "anchor_revisions", None) or ()
    norm_revs = tuple(
        (str(k), int(v))
        for k, v in sorted(dict((str(pair[0]), int(pair[1])) for pair in raw_revs).items())
    )
    return (
        str(edge.relation),
        str(edge.parent_id),
        str(edge.child_id),
        anchor,
        end,
        ordered_sources,
        tuple(float(v) for v in (getattr(edge, "joint_origin_anchor", None) or ())),
        tuple(float(v) for v in (getattr(edge, "end_anchor_xyz", None) or ())),
        float(getattr(edge, "clearance_m", 0.0) or 0.0),
        norm_revs,
    )
