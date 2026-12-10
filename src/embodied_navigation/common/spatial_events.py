"""感知、建图与任务仲裁共同使用的占据和场景变化值对象。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .geometry.rigid import finite_float


VALID_OCCUPANCY_SOURCES = ("lidar_measured", "vision_updated", "predicted")
VALID_OCCUPANCY_STATES = ("occupied", "unknown", "clear", "free")

VALID_SCENE_DELTA_KINDS = (
    "place_discovered",
    "target_candidate",
    "target_stale",
    "route_blocked",
    "junction_approaching",
)
VALID_EVIDENCE_STATUSES = (
    "observed",
    "not_visible",
    "observed_empty_at_old_pose",
    "identity_swapped",
    "pending",
)
SCENE_DELTA_SCHEMA = "embodied_navigation.scene_delta.v1"
DELTA_REASONS_BY_KIND = {
    "place_discovered": frozenset({"new_region", "revisit_confirmed"}),
    "target_candidate": frozenset({"retrieval_hit", "loop_reprojected", "revisit_confirmed", "identity_swapped"}),
    "target_stale": frozenset(
        {"observed_empty_at_old_pose", "moved_from_old_pose", "identity_swapped", "agent_refuted"}
    ),
}
VALID_DELTA_KINDS = frozenset(DELTA_REASONS_BY_KIND)
VALID_DELTA_REASONS = frozenset.union(*DELTA_REASONS_BY_KIND.values())



def finite_vec3(values: Sequence[Any], name: str) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"{name} must have length 3")
    return (
        finite_float(values[0], f"{name}[0]"),
        finite_float(values[1], f"{name}[1]"),
        finite_float(values[2], f"{name}[2]"),
    )


@dataclass(frozen=True)
class DynamicOccupancy:
    """动态轨迹的占据状态、协方差与时效。"""

    track_id: str
    frame_id: str = "map"
    state_time_s: float = 0.0
    last_measured_time_s: float = 0.0
    position_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_xyz_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    covariance: tuple[float, ...] = ()
    valid_until_s: float | None = None
    source: str = "lidar_measured"
    occupancy: str = "unknown"
    min_distance_m: float | None = None
    blocking_corridor: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.track_id, str) or not self.track_id.strip():
            raise ValueError("track_id must be a non-empty string")
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("frame_id must be a non-empty string")
        if self.source not in VALID_OCCUPANCY_SOURCES:
            raise ValueError(f"unsupported occupancy source: {self.source!r}")
        if self.occupancy not in VALID_OCCUPANCY_STATES:
            raise ValueError(f"unsupported occupancy state: {self.occupancy!r}")
        object.__setattr__(self, "state_time_s", finite_float(self.state_time_s, "state_time_s"))
        object.__setattr__(
            self,
            "last_measured_time_s",
            finite_float(self.last_measured_time_s, "last_measured_time_s"),
        )
        object.__setattr__(self, "position_xyz_m", finite_vec3(self.position_xyz_m, "position_xyz_m"))
        object.__setattr__(self, "velocity_xyz_mps", finite_vec3(self.velocity_xyz_mps, "velocity_xyz_mps"))
        cov = tuple(finite_float(v, "covariance") for v in self.covariance)
        object.__setattr__(self, "covariance", cov)
        if self.valid_until_s is not None:
            object.__setattr__(self, "valid_until_s", finite_float(self.valid_until_s, "valid_until_s"))
        if self.min_distance_m is not None:
            d = finite_float(self.min_distance_m, "min_distance_m")
            if d < 0.0:
                raise ValueError("min_distance_m must be non-negative")
            object.__setattr__(self, "min_distance_m", d)
        object.__setattr__(self, "blocking_corridor", bool(self.blocking_corridor))
        conf = finite_float(self.confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", conf)

    def is_fresh(self, now_s: float, *, max_future_skew_s: float = 0.05) -> bool:
        now = float(now_s)
        if not math.isfinite(now):
            return False
        if self.state_time_s > now + max_future_skew_s:
            return False
        if self.last_measured_time_s > now + max_future_skew_s:
            return False
        return self.valid_until_s is None or now <= self.valid_until_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_id": self.frame_id,
            "state_time_s": self.state_time_s,
            "last_measured_time_s": self.last_measured_time_s,
            "position_xyz_m": list(self.position_xyz_m),
            "velocity_xyz_mps": list(self.velocity_xyz_mps),
            "covariance": list(self.covariance),
            "valid_until_s": self.valid_until_s,
            "source": self.source,
            "occupancy": self.occupancy,
            "min_distance_m": self.min_distance_m,
            "blocking_corridor": self.blocking_corridor,
            "confidence": self.confidence,
        }

    def to_arbiter_dict(self) -> dict[str, Any]:
        """按规划端协议将可通行占据状态统一为 free。"""
        out = self.to_dict()
        if out["occupancy"] == "clear":
            out["occupancy"] = "free"
        return out


class TaskOccupancy(DynamicOccupancy):
    """兼容任务仲裁端的状态集合与原有回执字段。"""

    def __post_init__(self):
        if self.occupancy == "clear":
            raise ValueError(f"unsupported occupancy state: {self.occupancy!r}")
        super().__post_init__()

    def to_dict(self):
        record = super().to_dict()
        del record["covariance"]
        return record


@dataclass(frozen=True)
class SceneDelta:
    """任务端消费的因果场景变化。"""

    kind: str
    observation_id: str
    pose_revision: int = 0
    confidence: float = 0.0
    valid_until_s: float | None = None
    evidence_status: str = "observed"
    target_id: str | None = None
    label: str | None = None
    region_id: str | None = None
    goal_xyz_m: tuple[float, float, float] | None = None
    causal_valid: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        if self.kind not in VALID_SCENE_DELTA_KINDS:
            raise ValueError(f"unsupported scene delta kind: {self.kind!r}")
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if self.evidence_status not in VALID_EVIDENCE_STATUSES:
            raise ValueError(f"unsupported evidence_status: {self.evidence_status!r}")
        if isinstance(self.pose_revision, bool) or not isinstance(self.pose_revision, int) or self.pose_revision < 0:
            raise ValueError("pose_revision must be a non-negative integer")
        conf = finite_float(self.confidence, "confidence")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", conf)
        if self.valid_until_s is not None:
            object.__setattr__(
                self, "valid_until_s", finite_float(self.valid_until_s, "valid_until_s")
            )
        if self.goal_xyz_m is not None:
            object.__setattr__(self, "goal_xyz_m", finite_vec3(self.goal_xyz_m, "goal_xyz_m"))

    def is_valid(self, now_s: float, min_pose_revision: int = 0) -> bool:
        if not self.causal_valid:
            return False
        if self.pose_revision < min_pose_revision:
            return False
        if self.valid_until_s is not None and float(now_s) > self.valid_until_s:
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "observation_id": self.observation_id,
            "pose_revision": self.pose_revision,
            "confidence": self.confidence,
            "valid_until_s": self.valid_until_s,
            "evidence_status": self.evidence_status,
            "target_id": self.target_id,
            "label": self.label,
            "region_id": self.region_id,
            "goal_xyz_m": list(self.goal_xyz_m) if self.goal_xyz_m is not None else None,
            "causal_valid": self.causal_valid,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PublishedSceneDelta:
    """面向主线 1 消费发布的轻量级跨主线记忆事件。"""

    seq: int
    delta_kind: str  # 类型：place_discovered | target_candidate | target_stale
    entity_id: str
    label: str
    observation_id: str
    pose_revision: int
    timestamp_ns: int
    learned_ns: int
    confidence: float
    reason: str
    world_xyz: tuple[float, float, float] | None = None
    valid_until_ns: int | None = None
    action_epoch: int = 0
    required_revision: int | None = None
    in_fov: bool | None = None
    occluded: bool | None = None
    within_range: bool | None = None
    appearance_observation_id: str | None = None

    def __post_init__(self) -> None:
        required = self.pose_revision if self.required_revision is None else int(self.required_revision)
        object.__setattr__(self, "required_revision", max(self.pose_revision, required))
        if self.delta_kind not in VALID_DELTA_KINDS:
            raise ValueError(f"invalid delta_kind: {self.delta_kind!r}")
        if self.reason not in DELTA_REASONS_BY_KIND[self.delta_kind]:
            raise ValueError(f"invalid reason {self.reason!r} for {self.delta_kind}")
        if self.reason == "observed_empty_at_old_pose" and not (
            self.in_fov is True and self.occluded is False and self.within_range is True
        ):
            raise ValueError("confirmed absence requires in_fov, unoccluded, within_range evidence")
        if int(self.learned_ns) < int(self.timestamp_ns):
            raise ValueError("learned_ns must be >= timestamp_ns")
        conf = float(self.confidence)
        if not math.isfinite(conf) or conf < 0.0 or conf > 1.0:
            raise ValueError("confidence must be finite in [0, 1]")

    @property
    def visibility_revision(self) -> int:
        return max(self.pose_revision, self.required_revision)

    def is_valid_at(self, *, as_of_ns: int, pose_revision: int | None = None) -> bool:
        if self.timestamp_ns > int(as_of_ns) or self.learned_ns > int(as_of_ns):
            return False
        if self.valid_until_ns is not None and int(as_of_ns) > int(self.valid_until_ns):
            return False
        if pose_revision is not None and self.visibility_revision > int(pose_revision):
            return False
        return True

    def as_task_event(self) -> SceneDelta | None:
        """将发布信封内的证据和纳秒有效期投影到仲裁端事件。"""
        observation_id = self.observation_id.strip()
        if not observation_id:
            return None
        status = "observed"
        if self.reason == "observed_empty_at_old_pose":
            status = self.reason
        elif self.delta_kind != "target_stale" and self.reason == "identity_swapped":
            status = self.reason
        return SceneDelta(
            kind=self.delta_kind, observation_id=observation_id, pose_revision=self.pose_revision,
            confidence=float(self.confidence), evidence_status=status,
            valid_until_s=None if self.valid_until_ns is None else float(self.valid_until_ns) * 1e-9,
            target_id=self.entity_id, label=self.label, goal_xyz_m=self.world_xyz, reason=self.reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCENE_DELTA_SCHEMA,
            "seq": self.seq,
            "delta_kind": self.delta_kind,
            "entity_id": self.entity_id,
            "label": self.label,
            "observation_id": self.observation_id,
            "appearance_observation_id": self.appearance_observation_id,
            "pose_revision": self.pose_revision,
            "required_revision": self.required_revision,
            "timestamp_ns": self.timestamp_ns,
            "learned_ns": self.learned_ns,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "world_xyz": (
                [round(float(v), 4) for v in self.world_xyz]
                if self.world_xyz is not None
                else None
            ),
            "valid_until_ns": self.valid_until_ns,
            "action_epoch": self.action_epoch,
            "in_fov": self.in_fov,
            "occluded": self.occluded,
            "within_range": self.within_range,
        }
