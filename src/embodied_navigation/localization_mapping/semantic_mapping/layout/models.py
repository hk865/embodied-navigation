"""重力对齐布局的不可变切片、目标、几何和跨分支只读端口。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Optional, Protocol, Tuple

XY = Tuple[float, float]
XYZ = Tuple[float, float, float]
Ring = Tuple[XY, ...]
Ring3 = Tuple[XYZ, ...]
Mat4 = Tuple[Tuple[float, float, float, float], ...]
Refs = Tuple[str, ...]


class SnapshotKeyLike(Protocol):
    @property
    def map_id(self) -> str: ...

    @property
    def session_id(self) -> str: ...

    @property
    def epoch(self) -> int: ...

    @property
    def end_offset(self) -> int: ...

    @property
    def as_of_ns(self) -> int: ...

    @property
    def pose_revision(self) -> int: ...

    @property
    def config_digest(self) -> str: ...


@dataclass(frozen=True)
class SnapshotKey:
    map_id: str
    session_id: str
    epoch: int
    end_offset: int
    as_of_ns: int
    pose_revision: int
    config_digest: str

    @classmethod
    def from_key(cls, key: SnapshotKeyLike) -> SnapshotKey:
        return cls(key.map_id, key.session_id, key.epoch, key.end_offset,
                   key.as_of_ns, key.pose_revision, key.config_digest)


class EvidenceRefLike(Protocol):
    @property
    def event_id(self) -> str: ...

    @property
    def observation_id(self) -> str: ...

    @property
    def capture_id(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def observed_ns(self) -> int: ...

    @property
    def learned_ns(self) -> int: ...

    @property
    def source_kind(self) -> str: ...

    @property
    def calib_ref(self) -> str: ...

    @property
    def block_digest(self) -> Optional[str]: ...


class AnchorContributionLike(Protocol):
    @property
    def contribution_id(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def local_cell(self) -> Tuple[int, int, int]: ...

    @property
    def component_id(self) -> str: ...

    @property
    def moment10(self) -> Tuple[float, ...]: ...

    @property
    def point_count(self) -> int: ...

    @property
    def normal_K(self) -> Optional[XYZ]: ...

    @property
    def bounds_K(self) -> Tuple[XYZ, XYZ]: ...

    @property
    def member_block(self) -> str: ...

    @property
    def evidence(self) -> EvidenceRefLike: ...


class VerifiedSurfaceLike(Protocol):
    @property
    def surface_id(self) -> str: ...

    @property
    def physical_group_id(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def cell(self) -> Tuple[int, int, int]: ...

    @property
    def component_id(self) -> str: ...

    @property
    def contributions(self) -> Tuple[AnchorContributionLike, ...]: ...

    @property
    def offset_W(self) -> float: ...

    @property
    def scatter_eigenvalues(self) -> XYZ: ...

    @property
    def static_prior(self) -> float: ...

    @property
    def normal_W(self) -> XYZ: ...

    @property
    def center_W(self) -> XYZ: ...

    @property
    def support_bounds_W(self) -> Tuple[XYZ, XYZ]: ...

    @property
    def local_polygon(self) -> Ring3: ...

    @property
    def holes(self) -> Tuple[Ring3, ...]: ...

    @property
    def role(self) -> str: ...

    @property
    def map_role(self) -> str: ...

    @property
    def state(self) -> str: ...

    @property
    def first_ns(self) -> int: ...

    @property
    def last_hit_ns(self) -> int: ...

    @property
    def semantic_p(self) -> Tuple[Tuple[str, float], ...]: ...

    @property
    def evidence_ids(self) -> Refs: ...

    @property
    def plane_cov(self) -> Optional[Tuple[float, ...]]: ...


class VerifiedObjectLike(Protocol):
    @property
    def entity_id(self) -> str: ...

    @property
    def generation(self) -> int: ...

    @property
    def shape_kind(self) -> str: ...

    @property
    def anchor_id(self) -> str: ...

    @property
    def T_K_object(self) -> Mat4: ...

    @property
    def half_axes_m(self) -> XYZ: ...

    @property
    def orientation_observable(self) -> Tuple[bool, bool, bool]: ...

    @property
    def T_W_object(self) -> Mat4: ...

    @property
    def semantic_p(self) -> Tuple[Tuple[str, float], ...]: ...

    @property
    def state(self) -> str: ...

    @property
    def map_role(self) -> str: ...

    @property
    def tau_first_ns(self) -> int: ...

    @property
    def tau_last_ns(self) -> Optional[int]: ...

    @property
    def last_positive_ns(self) -> int: ...

    @property
    def first_clear_ns(self) -> Optional[int]: ...

    @property
    def closed_learned_ns(self) -> Optional[int]: ...

    @property
    def evidence(self) -> Tuple[EvidenceRefLike, ...]: ...

    @property
    def track_ref(self) -> Optional[str]: ...


class VerifiedVoxelLike(Protocol):
    @property
    def cell(self) -> Tuple[int, int, int]: ...

    @property
    def component_id(self) -> Optional[str]: ...

    @property
    def state(self) -> Optional[str]: ...

    @property
    def occupancy(self) -> Literal["unknown", "free", "occupied"]: ...

    @property
    def log_odds(self) -> float: ...

    @property
    def hit_captures(self) -> int: ...

    @property
    def clear_since_hit(self) -> int: ...

    @property
    def first_ns(self) -> int: ...

    @property
    def last_hit_ns(self) -> Optional[int]: ...

    @property
    def last_clear_ns(self) -> Optional[int]: ...

    @property
    def recent_obstacle_until_ns(self) -> Optional[int]: ...

    @property
    def evidence(self) -> Tuple[EvidenceRefLike, ...]: ...


class VerifiedMapSnapshotLike(Protocol):
    @property
    def key(self) -> SnapshotKeyLike: ...

    @property
    def frame_id(self) -> str: ...

    @property
    def clock_id(self) -> str: ...

    @property
    def grid_origin_W(self) -> XYZ: ...

    @property
    def voxel_m(self) -> float: ...

    @property
    def anchors(self) -> Mapping[str, Mat4]: ...

    @property
    def surfaces(self) -> Iterable[VerifiedSurfaceLike]: ...

    @property
    def objects(self) -> Iterable[VerifiedObjectLike]: ...

    @property
    def voxels(self) -> Iterable[VerifiedVoxelLike]: ...

    @property
    def rays(self) -> Iterable[Any]: ...

    @property
    def dynamic_tracks(self) -> Iterable[Any]: ...

    @property
    def changed_bounds_W(self) -> Tuple[Tuple[XYZ, XYZ], ...]: ...

    @property
    def coverage(self) -> Any: ...


class UnifiedMapView(Protocol):
    def latest(self) -> VerifiedMapSnapshotLike: ...

    def slice(self, as_of_ns: int, pose_revision: int, *,
              end_offset: Optional[int] = None) -> VerifiedMapSnapshotLike: ...

    def changes(self, since: SnapshotKeyLike, until: SnapshotKeyLike) -> Any: ...


@dataclass(frozen=True)
class MeasuredFace:
    surface_id: str
    outer_xyz: Ring3
    holes_xyz: Tuple[Ring3, ...]
    normal_W: XYZ
    anchor_id: str
    evidence_refs: Refs
    first_ns: int = 0
    map_role: str = "permanent"
    plane_cov: Optional[Tuple[float, ...]] = None
    boundary_source: str = "measured"
    physical_group_id: str = ""


@dataclass(frozen=True)
class Floor:
    floor_id: str
    z_m: float
    patches: Tuple[MeasuredFace, ...] = ()
    evidence_refs: Refs = ()


@dataclass(frozen=True)
class Wall:
    wall_id: str
    floor_id: str
    start_xy: XY
    end_xy: XY
    normal_xy: XY
    z_min_m: float
    z_max_m: float
    kind: str = "partial"
    evidence_refs: Refs = ()
    face: Optional[MeasuredFace] = None
    patches: Tuple[MeasuredFace, ...] = ()


@dataclass(frozen=True)
class SupportSurface:
    surface_id: str
    parent_id: str
    floor_id: str
    face: MeasuredFace
    kind: str = "support_surface"
    source: str = "measured"


@dataclass(frozen=True)
class Stair:
    stair_id: str
    floor_id: str
    treads: Tuple[MeasuredFace, ...]
    risers: Tuple[MeasuredFace, ...]
    direction_xy: XY
    evidence_refs: Refs = ()
    tread_patches: Tuple[Tuple[MeasuredFace, ...], ...] = ()


@dataclass(frozen=True)
class LayoutObject:
    entity_id: str
    floor_id: str
    center_W: XYZ
    footprint_xy: Ring
    bottom_xyz: Ring3
    T_W_object: Mat4
    half_axes_m: XYZ
    orientation_observable: Tuple[bool, bool, bool]
    map_role: str
    semantic_p: Tuple[Tuple[str, float], ...]
    evidence_refs: Refs
    anchor_id: str
    first_ns: int
    valid_until_ns: Optional[int]
    shape_kind: str = "obb"
    generation: int = 0
    capture_ids: Refs = ()
    visible_extent_only: bool = False


@dataclass(frozen=True)
class Doorway:
    doorway_id: str
    floor_id: str
    center_xy: XY
    normal_xy: XY
    width_m: float
    from_room: Optional[str] = None
    to_room: Optional[str] = None
    explored: bool = False
    near_anchor: Optional[XYZ] = None
    far_anchor: Optional[XYZ] = None
    jamb_ids: Refs = ()
    evidence_refs: Refs = ()


@dataclass(frozen=True)
class Room:
    room_id: str
    floor_id: str
    outer_xy: Ring
    holes_xy: Tuple[Ring, ...] = ()
    kind: str = "room"
    doorway_ids: Refs = ()
    anchor_ids: Refs = ()
    standing_xyz: Tuple[XYZ, ...] = ()
    evidence_refs: Refs = ()
    unknown_segments_xy: Tuple[Tuple[XY, XY], ...] = ()


@dataclass(frozen=True)
class SpatialRelation:
    subject_id: str
    predicate: Literal["on_top_of", "against_wall", "next_to", "inside_room"]
    object_id: str
    evidence_refs: Refs
    valid_from_ns: int
    valid_until_ns: Optional[int]
    pose_revision: int
    certainty: str = "confirmed"
    gap_m: Optional[float] = None
    overlap_ratio: Optional[float] = None


@dataclass(frozen=True)
class IdMigration:
    old_id: str
    new_ids: Refs
    kind: str


@dataclass(frozen=True)
class TargetResolution:
    target_id: str
    status: str
    reason: str
    near_anchor: Optional[XYZ] = None
    far_anchor: Optional[XYZ] = None
    candidates_xyz: Tuple[XYZ, ...] = ()
    evidence_refs: Refs = ()
    aliases: Refs = ()
    snapshot_key: Optional[SnapshotKey] = None
    object_center_W: Optional[XYZ] = None
    footprint_xy: Ring = ()


@dataclass(frozen=True)
class AnchorLandmark:
    anchor_id: str
    center_W: XYZ
    axes_W: Tuple[XYZ, ...]
    dimensions_m: XYZ
    covariance: Optional[Tuple[float, ...]]
    evidence_refs: Refs
    valid_from_ns: int
    valid_until_ns: Optional[int]
    source_kind: str


@dataclass(frozen=True)
class AnchorConstellation:
    room_id: str
    snapshot_key: SnapshotKey
    anchors: Tuple[AnchorLandmark, ...]


@dataclass(frozen=True)
class RoomFingerprint:
    room_id: str
    snapshot_key: SnapshotKey
    wall_angles_rad: Tuple[float, ...]
    door_positions: Tuple[XY, ...]
    shape_ratio: float
    pair_distances_m: Tuple[float, ...]
    height_differences_m: Tuple[float, ...]
    observed_area_m2: float
    observed_outer_xy: Ring = ()
    observed_holes_xy: Tuple[Ring, ...] = ()


@dataclass(frozen=True)
class DerivedGeometry:
    floors: Tuple[Floor, ...] = ()
    walls: Tuple[Wall, ...] = ()
    support_surfaces: Tuple[SupportSurface, ...] = ()
    stairs: Tuple[Stair, ...] = ()
    objects: Tuple[LayoutObject, ...] = ()


@dataclass(frozen=True)
class LayoutSnapshot:
    snapshot_key: SnapshotKey
    frame_id: str
    floors: Tuple[Floor, ...] = ()
    walls: Tuple[Wall, ...] = ()
    support_surfaces: Tuple[SupportSurface, ...] = ()
    stairs: Tuple[Stair, ...] = ()
    objects: Tuple[LayoutObject, ...] = ()
    doors: Tuple[Doorway, ...] = ()
    rooms: Tuple[Room, ...] = ()
    relations: Tuple[SpatialRelation, ...] = ()
    id_migrations: Tuple[IdMigration, ...] = ()
