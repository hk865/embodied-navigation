"""先解析本次声明与当前观测，再进入挑战生命周期。"""

from dataclasses import dataclass
from typing import Any

from .predicates import HARD_REFERENCE_ERRORS
from .types import ResolvedClaim, StopClaim, UNBOUND


@dataclass
class Resolution:
    resolved: ResolvedClaim
    reference: dict
    verification: Any
    snapshot: dict


class IdentityResolver:
    def resolve(self, gate, call, *, robot_xyz, kf_id, infer_instance=True, reference_only=False) -> Resolution:
        raw = StopClaim.from_arguments(call.arguments)
        ref = gate._resolve_explicit_instance_reference(raw)
        receipt = ref.get("receipt", {})
        oid = ref.get("resolved_object_id") or receipt.get("resolved_object_id", UNBOUND)
        error = ref.get("reason", "")
        hint = ref.get("hint", "")
        credential = gate.verified_credential_object_id
        if oid and credential and oid != credential and error not in HARD_REFERENCE_ERRORS:
            error, hint = "conflicting_target_references", "声明实例与已核验的实例凭据冲突。"
        oid = oid or credential
        ver, snapshot = None, {}
        if (infer_instance or reference_only) and error not in HARD_REFERENCE_ERRORS:
            if infer_instance:
                ver, snapshot = gate._soft_memory_claim(object_id=oid, robot_mem=robot_xyz, kf_id=kf_id)
                oid = oid or getattr(ver, "matched_object_id", None) or gate._soft_target_object_id(None)
            if oid and gate._soft_object_refuted(oid):
                error, hint = "target_object_refuted", "声明实例已被反证，请重新观测。"
            elif oid and oid not in gate._memory_objects():
                error, hint = "unknown_target_object_id", "当前实例已从记忆中移除。"
        return Resolution(ResolvedClaim(raw, gate.target_category, oid, error, hint), ref, ver, snapshot)
