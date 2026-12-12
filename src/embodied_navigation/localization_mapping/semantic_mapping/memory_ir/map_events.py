"""可按宿主重新投影的原始几何事实及可撤回的地图结论。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Optional, Tuple

from embodied_navigation.common.frozen_payload import freeze
from ...verified_map.types import AnchorContribution, EvidenceRef
from .values import DATACLASS_SLOTS, RigidTransform, nonnegative, require_names, vector


def semantic_weights(values):
    """保留证据似然，类别顺序不影响事实身份。"""
    pairs = tuple((name, float(weight)) for name, weight in values)
    require_names(*(name for name, _ in pairs))
    if len(dict(pairs)) != len(pairs) or any(not isfinite(w) or w < 0 for _, w in pairs):
        raise ValueError("invalid semantic weights")
    return tuple(sorted(pairs))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class LocalSurfaceSupportEvent:
    evidence: EvidenceRef
    contribution: AnchorContribution
    members: tuple
    role: str = "other"
    map_role: str = "permanent"
    physical_group_id: str = ""
    local_polygon: tuple = ()
    holes: tuple = ()
    semantic_p: tuple = ()

    def __post_init__(self):
        if self.role not in ("floor", "support_surface", "wall", "stair_tread", "stair_riser", "other"):
            raise ValueError("invalid surface role")
        if self.map_role not in ("permanent", "semi_static_aux"):
            raise ValueError("invalid map role")
        if self.contribution.evidence != self.evidence or self.contribution.anchor_id != self.evidence.anchor_id:
            raise ValueError("support and contribution must identify the same observation and anchor")
        members = tuple((sample, vector(p), float(w)) for sample, p, w in self.members)
        if members and (len(members) != self.contribution.point_count or len({m[0] for m in members}) != len(members)
                        or any(not isfinite(w) or w < 0 for _, _, w in members)):
            raise ValueError("invalid support member block")
        object.__setattr__(self, "members", members)
        outer = tuple(map(vector, self.local_polygon))
        holes = tuple(tuple(map(vector, ring)) for ring in self.holes)
        if (holes and not outer) or any(len(set(ring)) < 3 for ring in ((outer,) if outer else ()) + holes):
            raise ValueError("surface holes require an exterior and every ring requires three distinct vertices")
        object.__setattr__(self, "local_polygon", outer)
        object.__setattr__(self, "holes", holes)
        object.__setattr__(self, "semantic_p", semantic_weights(self.semantic_p))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class RaySample:
    sample_id: str
    origin_K: Optional[Tuple[float, float, float]]
    endpoint_K: Tuple[float, float, float]
    return_kind: str = "hit"
    time_offset_ns: int = 0
    range_sigma_m: float = 0.0

    def __post_init__(self):
        require_names(self.sample_id, self.return_kind)
        if self.origin_K is not None:
            object.__setattr__(self, "origin_K", vector(self.origin_K))
        object.__setattr__(self, "endpoint_K", vector(self.endpoint_K))
        if type(self.time_offset_ns) is not int or not isfinite(self.range_sigma_m) or self.range_sigma_m < 0:
            raise ValueError("invalid ray timing or range uncertainty")


@dataclass(frozen=True, **DATACLASS_SLOTS)
class LocalRayBlockEvent:
    evidence: EvidenceRef
    rays: Tuple[RaySample, ...]

    def __post_init__(self):
        object.__setattr__(self, "rays", tuple(self.rays))
        if len({ray.sample_id for ray in self.rays}) != len(self.rays):
            raise ValueError("duplicate ray sample")


@dataclass(frozen=True, **DATACLASS_SLOTS)
class LocalObjectMeasurementEvent:
    evidence: EvidenceRef
    entity_id: str
    T_K_object: tuple
    half_axes_m: tuple
    shape_kind: str = "obb"
    semantic_p: tuple = ()
    map_role: str = "semi_static_aux"
    beta: float = 1.0
    orientation_observable: Optional[Tuple[bool, bool, bool]] = None

    def __post_init__(self):
        require_names(self.entity_id)
        if self.map_role not in ("permanent", "semi_static_aux"):
            raise ValueError("invalid map role")
        axes = vector(self.half_axes_m)
        if min(axes) <= 0 or self.shape_kind not in ("ellipsoid", "obb") or not 0 <= self.beta <= 1:
            raise ValueError("invalid object shape or semantic weight")
        object.__setattr__(self, "T_K_object", RigidTransform(self.T_K_object))
        object.__setattr__(self, "half_axes_m", axes)
        object.__setattr__(self, "semantic_p", semantic_weights(self.semantic_p))
        if self.orientation_observable is not None:
            flags = tuple(self.orientation_observable)
            if len(flags) != 3 or any(type(flag) is not bool for flag in flags):
                raise ValueError("expected three orientation observability flags")
            object.__setattr__(self, "orientation_observable", flags)


LOCAL_MAP_EVENTS = (LocalSurfaceSupportEvent, LocalRayBlockEvent, LocalObjectMeasurementEvent)


@dataclass(frozen=True, **DATACLASS_SLOTS)
class MapDerivedEvent:
    """由一组原始事实及特定位姿推导，可显式替换早期结论。"""

    event_id: str
    source_event_ids: Tuple[str, ...]
    target_id: str
    generation: int
    evidence_kind: str
    effective_ns: int
    learned_ns: int
    basis_pose_revision: int
    supersedes: Tuple[str, ...] = ()
    payload: Mapping = field(default_factory=dict)

    def __post_init__(self):
        require_names(self.event_id, self.target_id, self.evidence_kind)
        for value in (self.generation, self.effective_ns, self.learned_ns, self.basis_pose_revision):
            nonnegative(value)
        if self.learned_ns < self.effective_ns:
            raise ValueError("derived fact cannot precede its effective time")
        for attr in ("source_event_ids", "supersedes"):
            values = tuple(getattr(self, attr))
            require_names(*values)
            object.__setattr__(self, attr, values)
        if self.evidence_kind == "retracted":
            if not self.supersedes:
                raise ValueError("a withdrawal must identify the previous conclusion")
        elif not self.source_event_ids:
            raise ValueError("derived map facts must identify their sources")
        if not isinstance(self.payload, Mapping):
            raise ValueError("derived map payload must be a mapping")
        data = dict(self.payload)
        if self.evidence_kind == "object_handoff":
            required = {"anchor_id", "T_K_object", "half_axes_m", "semantic_p", "last_positive_ns"}
            if not required.issubset(data):
                raise ValueError("object handoff lacks its anchored shape or positive observation time")
            require_names(data["anchor_id"])
            axes = vector(data["half_axes_m"])
            if (data.get("entity_id", self.target_id) != self.target_id
                    or data.get("generation", self.generation) != self.generation
                    or data.get("state", "evicted") != "evicted" or min(axes) <= 0
                    or nonnegative(data["last_positive_ns"]) > self.learned_ns):
                raise ValueError("invalid object identity, interval or shape in handoff")
            data.update(half_axes_m=axes, T_K_object=RigidTransform(data["T_K_object"]),
                        semantic_p=semantic_weights(data["semantic_p"]))
        object.__setattr__(self, "payload", freeze(data))
