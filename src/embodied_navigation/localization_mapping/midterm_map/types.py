"""中端局部时空地图的数据契约与只读快照类型。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


def _readonly_array(value: np.ndarray, dtype: np.dtype | type, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """规范化数组 dtype/shape 并设为只读，避免上层原地修改底层事实。"""
    arr = np.array(value, dtype=dtype, copy=True)
    if shape is not None and arr.shape != shape:
        raise ValueError(f"期望数组形状 {shape}，实际为 {arr.shape}")
    arr.setflags(write=False)
    return arr


def _readonly_unit_vector(value: np.ndarray) -> np.ndarray:
    """规范化三维法向量为单位向量并设为只读。"""
    vec = np.array(value, dtype=np.float64, copy=True)
    if vec.shape != (3,):
        raise ValueError(f"法向量形状必须为 (3,)，实际为 {vec.shape}")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("法向量必须是有限的非零向量")
    vec /= norm
    vec.setflags(write=False)
    return vec


class RayVerdict(Enum):
    """射线相对历史表面的物理误差死区判定结果。"""

    HIT = "hit"
    FREE = "free"
    OCCLUDED = "occluded"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class RawRayFrame:
    """前端导出的采集系不可变原始关键帧包。"""

    frame_id: int
    stamp_ns: int
    submap_id: str
    T_odom_body: np.ndarray
    T_body_lidar: np.ndarray
    points_lidar: np.ndarray
    ray_origins_lidar: np.ndarray
    point_time_offsets_ns: np.ndarray | None = None
    image_ref: str | None = None
    exposure_a: float = 1.0
    exposure_b: float = 0.0
    degeneracy_min_eigen: float | None = None
    degeneracy_axis_body: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not self.submap_id:
            raise ValueError("submap_id 不能为空")
        t_ob = _readonly_array(self.T_odom_body, np.float64, (4, 4))
        t_bl = _readonly_array(self.T_body_lidar, np.float64, (4, 4))
        pts = _readonly_array(self.points_lidar, np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points_lidar 形状必须为 (N, 3)，实际为 {pts.shape}")
        origins = _readonly_array(self.ray_origins_lidar, np.float32)
        if origins.shape not in ((3,), (pts.shape[0], 3)):
            raise ValueError(
                f"ray_origins_lidar 形状必须为 (3,) 或 ({pts.shape[0]}, 3)，实际为 {origins.shape}"
            )
        offsets: np.ndarray | None = None
        if self.point_time_offsets_ns is not None:
            offsets = _readonly_array(self.point_time_offsets_ns, np.int64, (pts.shape[0],))
        object.__setattr__(self, "T_odom_body", t_ob)
        object.__setattr__(self, "T_body_lidar", t_bl)
        object.__setattr__(self, "points_lidar", pts)
        object.__setattr__(self, "ray_origins_lidar", origins)
        object.__setattr__(self, "point_time_offsets_ns", offsets)


@dataclass
class SubmapPose:
    """子图全局位姿与极简整数脏标记（pose_seq 替代重型 MVCC 版本链）。"""

    submap_id: str
    T_world_submap: np.ndarray
    pose_seq: int = 0

    def __post_init__(self) -> None:
        self.T_world_submap = np.array(self.T_world_submap, dtype=np.float64, copy=True)
        if self.T_world_submap.shape != (4, 4):
            raise ValueError(f"T_world_submap 形状必须为 (4, 4)，实际为 {self.T_world_submap.shape}")
        if self.pose_seq < 0:
            raise ValueError("pose_seq 不能为负数")


@dataclass(frozen=True)
class SurfaceElement:
    """中端局部子图系下的共享表面元素。

    几何冻结（frozen=True）仅锁定 center/normal/radius/covariance/point_count，
    观测证据时间戳（first_hit_ns/last_hit_ns/last_free_ns）与计数仍可持续更新。
    """

    surface_id: int
    submap_id: str
    center: np.ndarray
    normal: np.ndarray
    radius: float
    covariance: np.ndarray
    point_count: int
    frozen: bool = False
    first_hit_ns: int = 0
    last_hit_ns: int = 0
    last_free_ns: int = 0
    hit_count: int = 0
    free_count: int = 0
    source_frames: tuple[int, ...] = ()
    visual_point_ids: tuple[int, ...] = ()
    semantic_movability_prior: str | None = None
    active: bool = True

    def __post_init__(self) -> None:
        if not self.submap_id:
            raise ValueError("submap_id 不能为空")
        if self.radius <= 0.0 or not np.isfinite(self.radius):
            raise ValueError("表面半径必须为有限正数")
        object.__setattr__(self, "center", _readonly_array(self.center, np.float64, (3,)))
        object.__setattr__(self, "normal", _readonly_unit_vector(self.normal))
        object.__setattr__(self, "covariance", _readonly_array(self.covariance, np.float64, (3, 3)))
        object.__setattr__(self, "source_frames", tuple(dict.fromkeys(int(f) for f in self.source_frames)))
        object.__setattr__(self, "visual_point_ids", tuple(dict.fromkeys(int(v) for v in self.visual_point_ids)))


@dataclass(frozen=True)
class VisualPatchRef:
    """视觉 Patch 与宿主物理表面的外键绑定记录。"""

    visual_point_id: int
    surface_id: int
    submap_id: str
    host_frame_id: int
    local_pos: np.ndarray
    valid: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "local_pos", _readonly_array(self.local_pos, np.float64, (3,)))


@dataclass(frozen=True)
class DegeneracyStatus:
    """同一激光时刻的可观测性。弱轴与细体素均在里程计系，零向量表示无约束。

    体素键按坐标除以边长向下取整。无细体素信息的旧调用仍可只给前四项。
    """

    stamp_ns: int
    min_eigenvalue: float
    weak_direction_odom: tuple[float, float, float]
    is_degenerate: bool
    fine_voxel_keys: tuple[tuple[int, int, int], ...] = ()
    fine_voxel_size_m: float | None = None

    def __post_init__(self) -> None:
        """冻结嵌套容器，避免发布后外部仍能修改方向或体素键。"""
        object.__setattr__(self, "weak_direction_odom", tuple(self.weak_direction_odom))
        object.__setattr__(self, "fine_voxel_keys", tuple(tuple(key) for key in self.fine_voxel_keys))


@dataclass(frozen=True)
class DynamicTrackSnapshot:
    """中端动态 Track 向上层规划/Agent 输出的只读快照。"""

    track_id: int
    stamp_ns: int
    center_odom: tuple[float, float, float]
    velocity_odom: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    confidence: float


@dataclass(frozen=True)
class ReanchorProposal:
    """极端漂移时供前端帧边界原子重锚定的 19 维状态与协方差包。"""

    stamp_ns: int
    T_odom_body: np.ndarray
    velocity_odom: np.ndarray
    bg: np.ndarray
    ba: np.ndarray
    gravity_odom: np.ndarray
    covariance_19x19: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "T_odom_body", _readonly_array(self.T_odom_body, np.float64, (4, 4)))
        object.__setattr__(self, "velocity_odom", _readonly_array(self.velocity_odom, np.float64, (3,)))
        object.__setattr__(self, "bg", _readonly_array(self.bg, np.float64, (3,)))
        object.__setattr__(self, "ba", _readonly_array(self.ba, np.float64, (3,)))
        object.__setattr__(self, "gravity_odom", _readonly_array(self.gravity_odom, np.float64, (3,)))
        object.__setattr__(self, "covariance_19x19", _readonly_array(self.covariance_19x19, np.float64, (19, 19)))


@dataclass(frozen=True)
class FrontendHotPatch:
    """中端在帧边界经由双缓冲交给前端热层的增量更新包。"""

    target_submap_id: str
    pose_seq: int
    updated_surfaces: tuple[SurfaceElement, ...]
    retired_surface_ids: tuple[int, ...]
    invalidated_visual_ids: tuple[int, ...]
    reanchor_proposal: ReanchorProposal | None = None


@dataclass(frozen=True)
class CrossLeafHit:
    """跨叶连续支撑射线查询命中结果。"""

    surface_id: int
    depth: float
    point: np.ndarray
    normal: np.ndarray
    used_cross_leaf: bool
    neighbor_surface_id: int | None = None


@dataclass(frozen=True)
class RaySurfaceVerdict:
    """单束射线与单个历史表面相交后的死区分类结果。"""

    surface_id: int
    depth: float
    residual: float
    sigma_e: float
    incidence_cos: float
    verdict: RayVerdict


@dataclass(frozen=True)
class RayTraceOutcome:
    """单束有序射线遍历输出（含安全收缩后的自由空间末端距离）。"""

    ray_index: int
    observed_range: float
    safe_free_end: float
    verdicts: tuple[RaySurfaceVerdict, ...]
