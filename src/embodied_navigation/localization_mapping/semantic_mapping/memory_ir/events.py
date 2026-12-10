"""时空记忆的五类不可变事实，几何量始终保留在采集坐标系。"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Union

import numpy as np

from embodied_navigation.common.frozen_payload import freeze
from ..core import validate_rigid_pose


DATACLASS_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


class RigidTransform(tuple):
    """按值比较的刚体矩阵，可直接参与矩阵乘法。"""

    __slots__ = ()

    def __new__(cls, matrix):
        return super().__new__(cls, map(tuple, validate_rigid_pose(matrix).tolist()))

    def __matmul__(self, other):
        return np.asarray(self) @ other


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer")
    return value


def require_names(*values):
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError("expected nonempty identifier")


def vector(values):
    xyz = tuple(float(x) for x in values)
    if len(xyz) != 3 or not all(map(isfinite, xyz)):
        raise ValueError("expected finite xyz")
    return xyz


@dataclass(frozen=True, **DATACLASS_SLOTS)
class ObservationEvent:
    observation_id: str
    ts_ns: int
    submap_id: str
    T_submap_obs: RigidTransform
    calib_ref: str
    media_refs: Mapping | tuple
    action_epoch: int

    def __post_init__(self):
        require_names(self.observation_id, self.submap_id, self.calib_ref)
        nonnegative(self.ts_ns)
        nonnegative(self.action_epoch)
        object.__setattr__(self, "T_submap_obs", RigidTransform(self.T_submap_obs))
        object.__setattr__(self, "media_refs", freeze(self.media_refs))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class SubmapPoseEvent:
    submap_id: str
    pose_revision: int
    published_ns: int
    T_world_submap: RigidTransform

    def __post_init__(self):
        require_names(self.submap_id)
        nonnegative(self.pose_revision)
        nonnegative(self.published_ns)
        object.__setattr__(self, "T_world_submap", RigidTransform(self.T_world_submap))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class EntityObservationEvent:
    event_id: str
    entity_id: str
    observation_id: str
    ts_ns: int
    learned_ns: int
    local_center_xyz: tuple
    local_extent_xyz: tuple
    label: str
    score: float
    appearance_ref: str | None
    kinematics_hint: Mapping | None

    def __post_init__(self):
        require_names(self.event_id, self.entity_id, self.observation_id)
        nonnegative(self.ts_ns)
        nonnegative(self.learned_ns)
        if self.learned_ns < self.ts_ns or not isfinite(self.score):
            raise ValueError("invalid entity timestamp or score")
        if not isinstance(self.label, str) or not isinstance(self.appearance_ref, (str, type(None))):
            raise ValueError("invalid entity label or appearance reference")
        object.__setattr__(self, "local_center_xyz", vector(self.local_center_xyz))
        object.__setattr__(self, "local_extent_xyz", vector(self.local_extent_xyz))
        if self.kinematics_hint is not None and not isinstance(self.kinematics_hint, Mapping):
            raise ValueError("kinematics_hint must be a mapping")
        object.__setattr__(self, "score", float(self.score))
        object.__setattr__(self, "kinematics_hint", freeze(self.kinematics_hint))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class StateTransitionEvent:
    event_id: str
    entity_id: str
    ts_ns: int
    kind: str
    status: str
    evidence_flags: Mapping | tuple
    note: str

    def __post_init__(self):
        require_names(self.event_id, self.entity_id, self.status)
        nonnegative(self.ts_ns)
        if self.kind not in ("belief", "existence", "identity_swap", "ray_clear"):
            raise ValueError(f"unknown transition kind: {self.kind}")
        if not isinstance(self.note, str):
            raise ValueError("invalid transition note")
        object.__setattr__(self, "evidence_flags", freeze(self.evidence_flags))


@dataclass(frozen=True, **DATACLASS_SLOTS)
class TopologyEdgeEvent:
    event_id: str
    src_id: str
    dst_id: str
    kind: str
    ts_ns: int
    pose_revision: int
    payload: Mapping

    def __post_init__(self):
        require_names(self.event_id, self.src_id, self.dst_id)
        nonnegative(self.ts_ns)
        nonnegative(self.pose_revision)
        if self.kind not in ("odometry", "doorway", "stair", "open_passage", "prior"):
            raise ValueError(f"unknown topology kind: {self.kind}")
        if not isinstance(self.payload, Mapping):
            raise ValueError("topology payload must be a mapping")
        object.__setattr__(self, "payload", freeze(self.payload))


MemoryEvent = Union[ObservationEvent, SubmapPoseEvent, EntityObservationEvent, StateTransitionEvent, TopologyEdgeEvent]


def available_ns(event: MemoryEvent) -> int:
    if isinstance(event, SubmapPoseEvent):
        return event.published_ns
    if isinstance(event, EntityObservationEvent):
        return event.learned_ns
    return event.ts_ns


def required_pose_revision(event: MemoryEvent) -> int:
    """局部测量不绑定世界版本；依赖特定位姿推断的状态显式携带其修订下界。"""
    if isinstance(event, (TopologyEdgeEvent, SubmapPoseEvent)):
        return event.pose_revision
    if isinstance(event, EntityObservationEvent):
        evidence = event.kinematics_hint
    elif isinstance(event, StateTransitionEvent):
        evidence = event.evidence_flags
    else:
        return 0
    return nonnegative(evidence.get("pose_revision", 0)) if isinstance(evidence, Mapping) else 0
