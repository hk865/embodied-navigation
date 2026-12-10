"""将回环净空和四维实例核验接入停门证据管道。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from embodied_navigation.agent.runtime.loop_clearance_gate import (
    LoopClearanceGate,
    validate_stop_with_4d_memory,
)
from .types import Evidence, EvidenceBundle, Finding, ResolvedClaim, Severity


@dataclass(frozen=True)
class ClearanceSnapshot:
    """同一帧采集的回环姿态和四维实例，可按传感器接线独立提供。"""

    loop_inputs: Mapping[str, Any] | None = None
    memory_inputs: Mapping[str, Any] | None = None
    pose_revision: int | None = None


class ClearanceSource(Protocol):
    def __call__(
        self, claim: ResolvedClaim, *, kf_id: str | None, pose_revision: int | None
    ) -> ClearanceSnapshot: ...


class LoopClearanceCollector:
    """复用原生回环净空门与因果实例校验器，仅采集一次快照。"""

    def __init__(self, source: ClearanceSource, *, gate: LoopClearanceGate | None = None):
        self.source = source
        self.gate = gate if gate is not None else LoopClearanceGate()

    def collect(
        self, claim: ResolvedClaim, *, kf_id: str | None, pose_revision: int | None
    ) -> Evidence:
        snapshot = self.source(claim, kf_id=kf_id, pose_revision=pose_revision)
        source_revision = snapshot.pose_revision
        memory_revision = (snapshot.memory_inputs or {}).get("expected_pose_revision")
        revisions = {"requested": pose_revision, "source": source_revision, "memory": memory_revision}
        measurements = {"revisions": revisions}
        if source_revision is None:
            source_revision = memory_revision
        revision = source_revision if source_revision is not None else pose_revision
        if snapshot.loop_inputs is not None:
            decision = self.gate.evaluate(**snapshot.loop_inputs)
            measurements["loop"] = decision.to_dict()
        if snapshot.memory_inputs is not None:
            inputs = dict(snapshot.memory_inputs)
            inputs.update(
                expected_pose_revision=memory_revision if memory_revision is not None else revision,
                target_instance_id=claim.object_id,
                target_label=claim.target_label,
            )
            validation = validate_stop_with_4d_memory(**inputs)
            measurements["memory"] = validation.to_dict()
            if revision is None and validation.instance_id is not None:
                revision = validation.pose_revision
        return Evidence.capture("loop_clearance_4d", kf_id, revision, measurements)


def clearance_findings(claim: ResolvedClaim, bundle: EvidenceBundle) -> tuple[Finding, ...]:
    """按原生校验结论分别报告净空与实例错误，保留各自的测量出处。"""
    findings = []
    for item in bundle.items:
        if item.kind != "loop_clearance_4d":
            continue
        revisions = item.payload["revisions"]
        if len({rev for rev in revisions.values() if rev is not None}) > 1:
            findings.append(Finding("pose_revision_mismatch", Severity.HARD_PROTOCOL, revisions))
        loop = item.payload.get("loop")
        if loop is not None and not loop["safe"]:
            findings.append(Finding("loop_clearance_insufficient", Severity.HARD_PROTOCOL, loop))
        memory = item.payload.get("memory")
        if memory is not None and not memory["allowed"]:
            findings.append(Finding(memory["reason"], Severity.HARD_PROTOCOL, memory))
    return tuple(findings)
