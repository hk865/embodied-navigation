"""已验证地图跨层共享的不可变值类型，长度单位为米，时间单位为纳秒。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from math import isfinite
from types import MappingProxyType
from typing import Any, Iterator, Literal, Optional, Protocol, Tuple, TypeVar


Vec3 = Tuple[float, float, float]
Mat4 = Tuple[Tuple[float, float, float, float], ...]
Cell = Tuple[int, int, int]
Bounds = Tuple[Vec3, Vec3]
Prob = Tuple[Tuple[str, float], ...]
LifecycleState = Literal["candidate", "verified", "tentative", "evicted"]
SurfaceRole = Literal["floor", "support_surface", "wall", "stair_tread", "stair_riser", "other"]
MapRole = Literal["permanent", "semi_static_aux"]
OccupancyLabel = Literal["unknown", "free", "occupied"]


def planning_effect(state: LifecycleState) -> str:
    return {
        "candidate": "immediate_obstacle_no_support",
        "tentative": "immediate_obstacle_no_support",
        "verified": "persistent_support_or_static_obstacle",
        "evicted": "revoke_old_static_handoff_4d",
    }[state]


def static_gate_weight(state: LifecycleState) -> float:
    return float(state == "verified")


_PRIMITIVE_TYPES = (int, float, str, bool, bytes, type(None))
_FIELD_NAMES_CACHE: dict[type, tuple[str, ...]] = {}


def immutable(value):
    """复制调用方可变的嵌套缓冲；已冻结的值对象可由多个快照共享。"""
    t = type(value)
    if t in _PRIMITIVE_TYPES or t is MappingProxyType or getattr(t, "_is_frozen_value", False):
        return value
    if t is tuple:
        res = tuple(immutable(item) for item in value)
        return value if all(a is b for a, b in zip(res, value)) else res
    if t is list:
        return tuple(immutable(item) for item in value)
    if t is dict or isinstance(value, Mapping):
        return MappingProxyType({key: immutable(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(immutable(item) for item in value)
    if hasattr(value, "tolist"):
        return immutable(value.tolist())
    return value


class FrozenFields:
    """在构造入口断开与调用方列表、矩阵和可变索引的别名。"""

    _is_frozen_value = True

    def __post_init__(self):
        cls = type(self)
        names = _FIELD_NAMES_CACHE.get(cls)
        if names is None:
            names = tuple(f.name for f in fields(cls))
            _FIELD_NAMES_CACHE[cls] = names
        for name in names:
            value = getattr(self, name)
            frozen = immutable(value)
            if frozen is not value:
                object.__setattr__(self, name, frozen)


@dataclass(frozen=True)
class SnapshotKey:
    map_id: str
    session_id: str
    epoch: int
    end_offset: int
    as_of_ns: int
    pose_revision: int
    config_digest: str


@dataclass(frozen=True)
class EvidenceRef:
    _is_frozen_value = True

    event_id: str
    observation_id: str
    capture_id: str
    anchor_id: str
    observed_ns: int
    learned_ns: int
    source_kind: str
    calib_ref: str
    block_digest: Optional[str] = None

    def __post_init__(self):
        if not all(isinstance(name, str) and name.strip() for name in (
                self.event_id, self.observation_id, self.capture_id, self.anchor_id, self.source_kind, self.calib_ref)):
            raise ValueError("missing evidence identity")
        if (type(self.observed_ns) is not int or type(self.learned_ns) is not int
                or not 0 <= self.observed_ns <= self.learned_ns):
            raise ValueError("invalid evidence timestamps")


@dataclass(frozen=True)
class ProjectedRay(EvidenceRef):
    """在本快照位姿下展开的一束，兼容只取事件引用的消费者。"""

    sample_id: str = ""
    origin_W: Optional[Vec3] = None
    endpoint_W: Vec3 = (0., 0., 0.)
    return_kind: str = "hit"
    time_offset_ns: int = 0
    range_sigma_m: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "origin_W", immutable(self.origin_W))
        object.__setattr__(self, "endpoint_W", immutable(self.endpoint_W))


@dataclass(frozen=True)
class AnchorContribution(FrozenFields):
    contribution_id: str
    anchor_id: str
    local_cell: Cell
    component_id: str
    moment10: Tuple[float, ...]
    point_count: int
    normal_K: Optional[Vec3]
    bounds_K: Bounds
    member_block: str
    evidence: EvidenceRef

    def __post_init__(self):
        super().__post_init__()
        if len(self.moment10) != 10 or not all(map(isfinite, self.moment10)):
            raise ValueError("expected ten finite moments")
        if (len(self.bounds_K) != 2 or any(len(v) != 3 or not all(map(isfinite, v)) for v in self.bounds_K)
                or any(low > high for low, high in zip(*self.bounds_K))):
            raise ValueError("invalid local support bounds")
        if self.normal_K is not None and (len(self.normal_K) != 3 or not all(map(isfinite, self.normal_K))):
            raise ValueError("expected finite local normal")
        if self.point_count <= 0 or self.anchor_id != self.evidence.anchor_id:
            raise ValueError("invalid contribution count or anchor")


@dataclass(frozen=True)
class VerifiedSurfaceCluster(FrozenFields):
    surface_id: str
    physical_group_id: str
    anchor_id: str
    cell: Cell
    component_id: str
    contributions: Tuple[AnchorContribution, ...]
    center_W: Vec3
    normal_W: Vec3
    offset_W: float
    scatter_eigenvalues: Vec3
    plane_cov: Optional[Tuple[float, ...]]
    support_bounds_W: Bounds
    local_polygon: Tuple[Vec3, ...]
    holes: Tuple[Tuple[Vec3, ...], ...]
    role: SurfaceRole
    map_role: MapRole
    state: LifecycleState
    first_ns: int
    last_hit_ns: int
    semantic_p: Prob
    static_prior: float
    evidence_ids: Tuple[str, ...]


@dataclass(frozen=True)
class VerifiedObjectPrimitive(FrozenFields):
    entity_id: str
    generation: int
    shape_kind: Literal["obb", "ellipsoid"]
    anchor_id: str
    T_K_object: Mat4
    half_axes_m: Vec3
    orientation_observable: Tuple[bool, bool, bool]
    T_W_object: Mat4
    semantic_p: Prob
    state: LifecycleState
    map_role: MapRole
    tau_first_ns: int
    tau_last_ns: Optional[int]
    last_positive_ns: int
    first_clear_ns: Optional[int]
    closed_learned_ns: Optional[int]
    evidence: Tuple[EvidenceRef, ...]
    track_ref: Optional[str]


@dataclass(frozen=True)
class VerifiedVoxelState(FrozenFields):
    cell: Cell
    component_id: Optional[str]
    state: Optional[LifecycleState]
    occupancy: OccupancyLabel
    log_odds: float
    hit_captures: int
    clear_since_hit: int
    first_ns: int
    last_hit_ns: Optional[int]
    last_clear_ns: Optional[int]
    recent_obstacle_until_ns: Optional[int]
    evidence: Tuple[EvidenceRef, ...]


@dataclass(frozen=True)
class DynamicTrackSnapshot(FrozenFields):
    instance_id: str
    anchor_id: str
    state: LifecycleState
    measured_ns: int
    available_ns: int
    valid_until_ns: Optional[int]
    local_box: Bounds
    velocity_W: Vec3
    covariance: Optional[Tuple[float, ...]]
    forecast: Tuple[Tuple[int, Vec3, Vec3], ...]
    clear_evidence_ids: Tuple[str, ...]


@dataclass(frozen=True)
class Coverage(FrozenFields):
    located_bounds_W: Tuple[Bounds, ...]
    source_kinds: Tuple[str, ...]
    evidence_watermark: int
    rays_available: bool
    missing_reasons: Tuple[str, ...]


T = TypeVar("T", covariant=True)


class ReadOnlySpatialIndex(Protocol[T]):
    def __iter__(self) -> Iterator[T]: ...
    def __len__(self) -> int: ...
    def within(self, bounds_W: Bounds) -> Tuple[T, ...]: ...


class ObjectIndex(ReadOnlySpatialIndex[VerifiedObjectPrimitive], Protocol):
    def history(self, entity_id: str, at_ns: int) -> Tuple[VerifiedObjectPrimitive, ...]: ...


@dataclass(frozen=True)
class VerifiedMapSnapshot(FrozenFields):
    key: SnapshotKey
    frame_id: str
    clock_id: str
    grid_origin_W: Vec3
    voxel_m: float
    anchors: Mapping[str, Mat4]
    surfaces: ReadOnlySpatialIndex[VerifiedSurfaceCluster]
    objects: ObjectIndex
    voxels: ReadOnlySpatialIndex[VerifiedVoxelState]
    rays: ReadOnlySpatialIndex[ProjectedRay]
    dynamic_tracks: ReadOnlySpatialIndex[DynamicTrackSnapshot]
    changed_bounds_W: Tuple[Bounds, ...]
    coverage: Coverage


@dataclass(frozen=True)
class MapChanges(FrozenFields):
    since: SnapshotKey
    until: SnapshotKey
    changed_bounds_W: Tuple[Bounds, ...]
    withdrawn_ids: Tuple[str, ...]
    added_ids: Tuple[str, ...]
    full_refresh: bool = False


@dataclass(frozen=True)
class CommitReceipt:
    batch_id: str
    end_offset: int
    pose_revision: int
    status: str


@dataclass(frozen=True)
class FrameEvidenceBatch(FrozenFields):
    map_id: str
    session_id: str
    batch_id: str
    capture_id: str
    observations: Tuple[Any, ...] = ()
    local_support: Tuple[Any, ...] = ()
    ray_blocks: Tuple[Any, ...] = ()
    object_measurements: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class PoseRevisionBatch(FrozenFields):
    batch_id: str
    base_pose_revision: int
    pose_revision: int
    published_ns: int
    anchor_poses: Mapping[str, Mat4]
    source: str
