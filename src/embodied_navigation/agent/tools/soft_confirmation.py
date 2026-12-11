"""多观测证据包与二次确认软门禁，仅由 ObjectNavFinishVerifier 在显式模式下调用。"""

from __future__ import annotations

import hashlib

from pathlib import Path
from typing import Any

from .stop_pipeline.collectors import (
    Frame, collect_frame, leading_scores, representative_detections, strongest_per_label,
)
from .stop_pipeline.predicates import RISK_PREDICATES, evaluate_predicates, reference_findings
from .stop_pipeline.resolver import IdentityResolver
from .stop_pipeline.types import Evidence, EvidenceBundle, Finding, Severity, as_payload


from embodied_navigation.agent.runtime import FinishCheckResult, ToolCall
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    is_frame_label_consistent_with_target,
    label_morphology_match,
)


class SoftConfirmationMixin:
    """封装软确认挑战、证据打包和正式放行，严格模式不会进入这些方法。"""

    def _soft_reject_protocol(
        self, call: ToolCall, reason: str, hint: str, receipt: dict[str, Any] | None = None
    ) -> FinishCheckResult:
        """记录软模式硬协议拒绝，不消耗语义、视觉或距离拒停配额。"""
        self.total_finish_attempts += 1
        exhausted = self.soft_confirm_budget.consume()
        meta = {
            "stop_decision": "reject",
            "gate_state": "protocol_reject",
            "reason_code": reason,
            "attempt_index": self.total_finish_attempts,
            "needs_confirmation": False,
            "reject_exhausted": False,
            "soft_confirm_exhausted": exhausted,
            "soft_confirm_attempts": self.soft_confirm_budget.attempts,
            "force_replan_or_abort": exhausted,
            "budget_exhausted": exhausted,
            "next_action": "REPLAN_OR_ABORT" if exhausted else "REACQUIRE_TARGET",
            "hint": hint,
            "finding": Finding(reason, Severity.HARD_PROTOCOL, {"message": hint}).receipt(),
            **(receipt or {}),
        }
        res = FinishCheckResult(allowed=False, reason=reason, metadata=meta)
        self._record_attempt_accounting(res)
        return res

    def _soft_target_object_id(self, explicit_obj_id: str | None) -> str | None:
        """选择当前声明所指实例，仅用于证据展示和令牌绑定。"""
        if explicit_obj_id:
            return explicit_obj_id
        cred_oid = self.verified_credential_object_id
        if cred_oid:
            return cred_oid
        for det in list(getattr(self.vision_provider, "current_detections", ()) or ()):
            oid = str(getattr(det, "object_id", "") or "").strip()
            if oid and label_morphology_match(self.target_category, str(getattr(det, "label", ""))):
                return oid
        candidates_fn = getattr(self.daemon, "current_candidates", None)
        if callable(candidates_fn):
            for cand in candidates_fn(self.target_category) or ():
                if isinstance(cand, dict) and str(cand.get("object_id") or "").strip():
                    return str(cand["object_id"]).strip()
        return None

    def invalidate_soft_challenge_if_moved(self) -> None:
        """即使机器人随后回到原位也要作废离开签发位置的旧挑战。"""
        challenge = self._soft_challenge
        if challenge is None:
            return
        xyz, _, _ = self.daemon.agent_pose()
        if (not challenge.valid(self.subtask_id, challenge.object_id, self._safe_xyz(xyz))
                or challenge.object_id not in self._memory_objects() or self._soft_object_refuted(challenge.object_id)):
            self._soft_challenge = None
            self._soft_repeat_prompts = 0

    def _soft_object_refuted(self, object_id: str) -> bool:
        """独立检查反证状态，避免标签不一致遮蔽已经 refuted 的硬协议错误。"""
        node = self._memory_objects().get(object_id)
        if node is None:
            return False
        meta_map = getattr(self.daemon.memory, "_object_meta", None)
        meta = meta_map.get(object_id) if isinstance(meta_map, dict) else None
        if meta is None:
            return False
        refuted_fn = getattr(self.daemon.memory, "_is_object_refuted_for_query", None)
        return bool(
            (callable(refuted_fn) and refuted_fn(node, meta, self.target_category))
            or str(getattr(meta, "epistemic_status", "") or "").strip().lower() == "refuted"
        )

    def _soft_accept(
        self,
        call: ToolCall,
        *,
        claim_key: str,
        object_id: str | None,
        distances: dict[str, Any],
        confirmed_after_evidence: bool,
        bundle: dict[str, Any],
        snapshots: dict[str, Any],
    ) -> FinishCheckResult:
        """软门禁放行并触发与严格门相同的正式 STOP 回调。"""
        self.total_finish_attempts += 1
        meta: dict[str, Any] = {
            "stop_decision": "accept",
            "gate_state": "accepted",
            "reason_code": "subtask_stop",
            "attempt_index": self.total_finish_attempts,
            "claim_key": claim_key,
            "matched_object_id": object_id,
            "confirmed_after_evidence": bool(confirmed_after_evidence),
            "distances": distances,
            "reject_exhausted": False,
            "force_replan_or_abort": False,
            "budget_exhausted": False,
            "next_action": "NONE",
            "soft_confirm_exhausted": False,
            **snapshots,
            "observation_bundle": bundle,
        }
        res = FinishCheckResult(
            allowed=True, reason="subtask_stop" if self.stop_advances_subtask else "soft_confirmed_stop", metadata=meta
        )
        self._soft_challenge = None
        self._record_attempt_accounting(res)
        if self.on_attempt_cb is not None:
            self.on_attempt_cb(res)
        return res

    def _soft_target_crop(self, det: Any, front_rgb_path: str | None) -> str | None:
        """从当前原始 RGB 裁切目标检测框并放大，用于下一轮 VLM 核对。"""
        if det is None or not front_rgb_path:
            return None
        box = getattr(det, "box_xyxy", None)
        if box is None:
            return None
        try:
            from PIL import Image

            with Image.open(front_rgb_path) as source:
                rgb = source.convert("RGB")
            x0, y0, x1, y1 = [int(round(float(v))) for v in box]
            x0, x1 = sorted((max(0, x0), min(rgb.width, x1)))
            y0, y1 = sorted((max(0, y0), min(rgb.height, y1)))
            if x1 <= x0 or y1 <= y0:
                return None
            crop = rgb.crop((x0, y0, x1, y1))
            crop = crop.resize((crop.width * 3, crop.height * 3))
            stem = hashlib.sha256(crop.tobytes()).hexdigest()[:20]
            out_path = Path(front_rgb_path).parent / f"soft_confirm_crop_{stem}.jpg"
            crop.save(out_path, quality=95)
            return str(out_path)
        except (OSError, TypeError, ValueError):
            return None

    def _soft_memory_claim(
        self, *, object_id: str | None, robot_mem: Any, kf_id: Any
    ) -> tuple[Any, dict[str, Any]]:
        """复用记忆层同一快照查询，为软证据包提供测距和信念状态。"""
        kwargs: dict[str, Any] = {
            "target_label": self.target_category,
            "stop_radius_m": self.stop_radius_m,
            "require_current_keyframe_id": kf_id,
            "excluded_producers": (
                ("opencode_vlm", "opencode_vlm_unverified", "vlm_depth_grounded", "agent_relabeled", "unknown")
                if (getattr(self.vision_provider, "vision_has_seg", False) and getattr(self.vision_provider, "vision_backend", None) == "sam3")
                else ("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown")
            ),
        }
        if object_id:
            kwargs["target_object_id"] = object_id
        verify_snapshot = getattr(self.daemon.memory, "verify_stop_claim_with_snapshot", None)
        if callable(verify_snapshot):
            kwargs["label_filter"] = lambda label: is_frame_label_consistent_with_target(self.target_category, label)
            ver, snapshot = verify_snapshot(robot_mem, readonly=True, **kwargs)
            return ver, snapshot if isinstance(snapshot, dict) else {}
        verify = getattr(self.daemon.memory, "verify_stop_claim", None)
        if callable(verify):
            # 兼容简易测试替身：查询前后恢复记忆审计计数，软证据不得污染拒停统计。
            mem = self.daemon.memory
            prev_prem = getattr(mem, "_premature_stop_rejects", None)
            prev_stale = getattr(mem, "_stale_belief_rejects", None)
            try:
                return verify(robot_mem, **kwargs), {}
            finally:
                if prev_prem is not None:
                    mem._premature_stop_rejects = prev_prem
                if prev_stale is not None:
                    mem._stale_belief_rejects = prev_stale
        return None, {}

    def _extra_evidence(self, claim, kf_id, pose_revision):
        return EvidenceBundle(tuple(collector.collect(claim, kf_id=kf_id, pose_revision=pose_revision)
                                    for collector in self.evidence_collectors))

    def _soft_handler(self, call, policy):
        """采集本次输入并生成发现，策略单独拥有发证和兑现权限。"""
        xyz, yaw, _ = self.daemon.agent_pose()
        xyz = self._safe_xyz(xyz)
        if xyz is None:
            self._soft_challenge = None
            return self._soft_reject_protocol(call, "invalid_robot_pose", "当前位姿无效，请重新定位后核验。")
        kf_id = self.daemon.current_kf_id
        resolution = IdentityResolver().resolve(self, call, robot_xyz=xyz, kf_id=kf_id)
        claim = resolution.resolved
        receipt = dict(resolution.reference.get("receipt", {}))
        revision = getattr(self.daemon, "pose_revision", None)
        reference = reference_findings(claim, EvidenceBundle(()))
        if reference and reference[0].severity == Severity.HARD_PROTOCOL:
            self._soft_challenge = None
            return self._soft_reject_protocol(call, reference[0].code, claim.hint, receipt)
        if claim.object_id is None:
            self._soft_challenge = None
            empty = Evidence.capture("memory_evidence", kf_id, revision, {"object_id": None})
            receipt.update(confirmation_token=None, observation_bundle=EvidenceBundle((empty,)).receipt())
            return self._soft_reject_protocol(call, "unbound_target_instance", "请重新观测目标并获取实例编号。", receipt)

        extra = self._extra_evidence(claim, kf_id, revision)
        frame = Frame.read(self, resolution, kf_id, xyz, yaw)
        bundle = collect_frame(frame, claim, kf_id=kf_id, pose_revision=revision,
                               measured=frame.measure(kf_id), additional=extra.items)
        findings = [*reference, *evaluate_predicates(claim, bundle, (*self.evidence_predicates, *RISK_PREDICATES))]
        for finding in findings:
            if finding.severity == Severity.HARD_PROTOCOL:
                self._soft_challenge = None
                receipt.update(finding=finding.receipt(), current_evidence=bundle.snapshot())
                return self._soft_reject_protocol(call, finding.code, finding.metrics.get("message", finding.code), receipt)

        warnings = [finding.receipt() for finding in findings]
        competing = [w for w in warnings if w["code"] == "confusable_or_competing_class"]
        visual = bundle.get("visual_evidence")
        detection = bundle.get("detection_evidence")
        distances = as_payload(bundle.get("geometry_evidence")["distances"])
        memory = bundle.get("memory_evidence")
        delivery = bundle.with_details({
            "visual_evidence": {"target_crop_path": self._soft_target_crop(frame.crop_det, visual["front_rgb_path"])},
            "detection_evidence": {
                "detections": representative_detections(
                    detection["detections"], getattr(frame.crop_det, "det_id", None),
                ),
                "candidate_scores": leading_scores(detection["candidate_scores"]),
                "competitors": list(strongest_per_label(detection["competitors"]).items()),
                "confusable_warnings": competing,
            },
            "geometry_evidence": {
                **{key: memory[key] for key in ("room_id", "room_label", "floor_id")},
                "robot_xyz": [round(value, 3) for value in xyz],
                # 完整测距回执在顶层，观测包只复述各口径的测量值。
                "distances": {key: value for key, value in distances.items() if key.startswith("base_to_")},
            },
        })
        snapshot = delivery.snapshot()
        action = policy.decide(self, claim, snapshot, xyz, has_risk=bool(warnings))
        observation = delivery.receipt()
        challenge = self._soft_challenge
        snapshots = {"current_evidence": snapshot, "issued_evidence": as_payload(challenge.issued_evidence) if challenge else None}
        if action in ("confirmed", "accept"):
            return self._soft_accept(call, claim_key=claim.object_id, object_id=claim.object_id, distances=distances,
                                     confirmed_after_evidence=action == "confirmed", bundle=observation, snapshots=snapshots)

        self.total_finish_attempts += 1
        exhausted = action == "exhausted"
        reason = "soft_confirm_exhausted" if exhausted else "soft_confirmation_required"
        guidance = ("确认预算已耗尽，请重新规划或退出。" if exhausted else
                    "核对观测与距离，确认到达后携 confirm=True 和原 confirmation_token 再次调用 finish_task。")
        if self._soft_repeat_prompts > 2 and not exhausted:
            guidance += " 已重复返回同一挑战，请原样回传令牌。"
        meta = {
            **({"confirmation_token": challenge.token} if not exhausted else {}),
            "needs_confirmation": not exhausted,
            "soft_confirm_exhausted": exhausted,
            "soft_confirm_attempts": self.soft_confirm_budget.attempts,
            "max_soft_confirm_attempts": self.soft_confirm_budget.limit,
            "next_action": "REPLAN_OR_ABORT" if exhausted else "REVIEW_EVIDENCE_THEN_CONFIRM",
            "guidance": guidance,
            "hint": "请重新规划或退出。" if exhausted else "请核对证据后回传原令牌。",
            "reason_code": reason,
            "gate_state": reason if exhausted else "needs_confirmation",
            "stop_decision": "reject",
            "claim_key": claim.object_id,
            "distances": distances,
            "warnings": warnings,
            "warning_codes": list(dict.fromkeys(w["code"] for w in warnings)),
            "reject_exhausted": exhausted,
            "force_replan_or_abort": exhausted,
            "budget_exhausted": exhausted,
            "attempt_index": self.total_finish_attempts,
            **receipt,
            **snapshots,
            "observation_bundle": observation,
        }
        res = FinishCheckResult(allowed=False, reason=reason, metadata=meta)
        self._record_attempt_accounting(res)
        return res
