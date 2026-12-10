"""停门声明、不可变观测和可组合判定的公共数据契约。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol


UNBOUND = None


def optional_score(raw: Any) -> float | None:
    """保留缺测与真实零分的区别。"""
    return None if raw is None else float(raw)


def freeze(value: Any) -> Any:
    """递归复制并冻结观测，隔离传感器缓冲区与调用方回执。"""
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    return value


def as_payload(value: Any) -> Any:
    """为工具回执生成独立的可序列化副本。"""
    if isinstance(value, Mapping):
        return {key: as_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [as_payload(item) for item in value]
    return value


def digest(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class StopClaim:
    target_label: str
    references: tuple[tuple[str, str], ...]
    disambiguate: bool
    confirm: bool
    confirmation_token: str
    claim_source: str

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]) -> StopClaim:
        def name(key: str) -> str:
            value = arguments.get(key)
            return value.strip() if isinstance(value, str) else ""

        token = arguments.get("confirmation_token")
        return cls(
            name("target_label"),
            tuple((key, name(key)) for key in ("object_id", "target_object_id", "target_id") if name(key)),
            arguments.get("disambiguate") is True,
            arguments.get("confirm") is True,
            token if isinstance(token, str) else "",
            name("claim_source"),
        )


@dataclass(frozen=True)
class ResolvedClaim:
    claim: StopClaim
    target_label: str
    object_id: str | None
    reference_error: str = ""
    hint: str = ""


@dataclass(frozen=True)
class Evidence:
    kind: str
    kf_id: str | None
    pose_revision: int | None
    payload: Mapping[str, Any]
    evidence_hash: str = field(init=False)

    def __post_init__(self):
        payload = freeze(self.payload)
        signature = digest([self.kind, self.kf_id, self.pose_revision, as_payload(payload)])
        object.__setattr__(self, "payload", payload)
        object.__setattr__(self, "evidence_hash", signature)

    @classmethod
    def capture(cls, kind, kf_id, pose_revision, payload) -> Evidence:
        return cls(kind, kf_id, pose_revision, payload)


@dataclass(frozen=True)
class EvidenceBundle:
    items: tuple[Evidence, ...]

    def __post_init__(self):
        object.__setattr__(self, "items", tuple(self.items))
        kinds = [item.kind for item in self.items]
        if len(set(kinds)) != len(kinds):
            raise ValueError("duplicate evidence kind")

    def get(self, kind: str) -> Mapping[str, Any]:
        return next((item.payload for item in self.items if item.kind == kind), MappingProxyType({}))

    @property
    def evidence_hash(self) -> str:
        return digest([item.evidence_hash for item in self.items])

    def with_details(self, details: Mapping[str, Mapping]) -> EvidenceBundle:
        """将派生的展示字段纳入交付快照，使回执内容可逐项复算摘要。"""
        items = tuple(
            Evidence.capture(item.kind, item.kf_id, item.pose_revision, {**item.payload, **details[item.kind]})
            if item.kind in details else item for item in self.items
        )
        return EvidenceBundle(items)

    def snapshot(self) -> dict[str, Any]:
        geometry = next(item for item in self.items if item.kind == "geometry_evidence")
        return dict(evidence_hash=self.evidence_hash, measured_surface_m=geometry.payload["surface_distance_m"],
                    surface_distance_source=geometry.payload["surface_distance_source"],
                    kf_id=geometry.kf_id, pose_revision=geometry.pose_revision)

    def receipt(self) -> dict[str, Any]:
        return {item.kind: {**as_payload(item.payload), "kf_id": item.kf_id,
                            "pose_revision": item.pose_revision, "evidence_hash": item.evidence_hash}
                for item in self.items}


class EvidenceCollector(Protocol):
    def collect(self, claim: ResolvedClaim, *, kf_id, pose_revision) -> Evidence: ...


class Severity(str, Enum):
    HARD_PROTOCOL = "HARD_PROTOCOL"
    SOFT_RISK = "SOFT_RISK"


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    metrics: Mapping[str, Any]

    def __post_init__(self):
        object.__setattr__(self, "metrics", freeze(self.metrics))

    def receipt(self):
        return {"code": self.code, "severity": self.severity.value, **as_payload(self.metrics)}


class Predicate(Protocol):
    def __call__(self, claim: ResolvedClaim, bundle: EvidenceBundle) -> Finding | Iterable[Finding]: ...
