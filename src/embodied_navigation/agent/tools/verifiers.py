"""可插拔的 BeforeFinishHook 任务完成校验器（ObjectNav、EQA、建图报告）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from embodied_navigation.agent.runtime import FinishCheckResult, ToolCall
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    measure_detection_foreground_surface,
)
from embodied_navigation.agent.tools.stop_pipeline.collectors import Frame, collect_frame, score_order
from embodied_navigation.agent.tools.stop_pipeline.types import optional_score
from embodied_navigation.agent.tools.soft_confirmation import SoftConfirmationMixin
from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_strict_match,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    COMPETING_LABEL_GROUPS,
    CONFUSABLE_FOR_TARGET,
    FLOOR_FOOTPRINT_INTERSECTION_TOL_M,
    _head_phrase_tokens,
    classify_target_morphology,
    compute_stop_distances,
    confusable_sets_for_target,
    is_confusable_label,
    is_frame_label_consistent_with_target,
    label_morphology_match,
    normalize_label_tokens,
)


# 兼容再导出：保持拆分前 verifiers 模块的完整导入面
from .verifier_surface_checks import (
    _quantize_pose_cluster,
    _safe_xyz_tuple,
    _COORDINATE_DRIFT_REJECT_M,
    _OWNERSHIP_AMBIGUITY_MARGIN_M,
    _REACQUIRE_REASONS,
)
from .verifier_surface_checks import ReadOnlySurfaceCheckMixin
from .stop_pipeline.clearance import clearance_findings
from .stop_pipeline.policies import BoundStopPolicy, BoundedAttemptBudget, Challenge, select_policy
from .stop_pipeline.predicates import HARD_REFERENCE_ERRORS, evaluate_predicates, label_findings
from .stop_pipeline.resolver import IdentityResolver, Resolution
from .stop_pipeline.types import EvidenceBundle, EvidenceCollector, Predicate, ResolvedClaim


_CONFUSABLE_FOR_TARGET: dict[str, frozenset[str]] = CONFUSABLE_FOR_TARGET


_COMPETING_LABEL_GROUPS: tuple[tuple[str, ...], ...] = COMPETING_LABEL_GROUPS


_MIN_TARGET_SCORE: dict[str, float] = {"table": 0.45}


class ReportFinishVerifier:
    """面向 EQA / 建图报告交付任务的任务无关 BeforeFinishHook。"""

    def __init__(self, daemon: Any) -> None:
        self.daemon = daemon

    def __call__(self, call: ToolCall) -> FinishCheckResult:
        summary = str(call.arguments.get("summary") or "").strip()
        if not summary:
            return FinishCheckResult(allowed=False, reason="missing_summary")
        ev_ids = call.arguments.get("evidence_ids") or []
        valid_ev = []
        if isinstance(ev_ids, (list, tuple)):
            for eid in ev_ids:
                s = str(eid).strip()
                if s in self.daemon.memory.graph.keyframe_poses or s in self.daemon.memory.graph.objects:
                    valid_ev.append(s)
        return FinishCheckResult(
            allowed=True,
            reason="report_verified",
            metadata={"summary": summary, "validated_evidence_ids": valid_ev},
        )


class ObjectNavFinishVerifier(ReadOnlySurfaceCheckMixin, SoftConfirmationMixin):
    """仅依赖传感器的 BeforeFinishHook，执行 3D 实例唯一绑定、分形态测距、统一质量门与严格有限状态退避。"""

    def __init__(
        self,
        *,
        daemon: Any,
        target_category: str,
        stop_radius_m: float,
        max_surface_distance_m: float | None = None,
        min_forward_clearance_m: float = 0.40,
        stop_advances_subtask: bool = False,
        pre_stop_sensor_gate: bool = False,
        stop_gate_mode: str = "strict",
        max_pre_stop_rejects: int = 2,
        enable_pixel_goal: bool = True,
        allow_obstacle_surface_bypass: bool = False,
        surface_measurer: Callable[..., tuple[float | None, float | None]] = measure_detection_foreground_surface,
        vision_provider: Any | None = None,
        evidence_collectors: tuple[EvidenceCollector, ...] = (),
        max_soft_confirm_attempts: int = 8,
        evidence_predicates: tuple[Predicate, ...] = (),
        on_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
        on_gate_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
    ) -> None:
        if stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(f"stop_gate_mode must be strict or soft_confirm, got {stop_gate_mode!r}")
        self.daemon = daemon
        self.evidence_collectors = tuple(evidence_collectors)
        self.evidence_predicates = (clearance_findings, *evidence_predicates)
        if max_soft_confirm_attempts < 1:
            raise ValueError("max_soft_confirm_attempts must be positive")
        self.soft_confirm_budget = BoundedAttemptBudget(max_soft_confirm_attempts)
        self.surface_measurer = surface_measurer
        self.vision_provider = daemon if vision_provider is None else vision_provider
        self.target_category = str(target_category).strip()
        self.target_morphology = classify_target_morphology(self.target_category)
        self.stop_radius_m = float(stop_radius_m)
        self.max_surface_distance_m = (
            float(max_surface_distance_m)
            if max_surface_distance_m is not None and float(max_surface_distance_m) > 0.0
            else None
        )
        self.min_forward_clearance_m = max(0.0, float(min_forward_clearance_m))
        self.stop_advances_subtask = bool(stop_advances_subtask)
        self.pre_stop_sensor_gate = bool(pre_stop_sensor_gate)
        self.stop_gate_mode = str(stop_gate_mode)
        self.max_pre_stop_rejects = max(0, int(max_pre_stop_rejects))
        self.max_subtask_pre_stop_rejects = (
            max(self.max_pre_stop_rejects * 3, self.max_pre_stop_rejects)
            if self.max_pre_stop_rejects > 0
            else 0
        )
        self._strict_total_budget = BoundedAttemptBudget(self.max_subtask_pre_stop_rejects)
        self.enable_pixel_goal = bool(enable_pixel_goal)
        self.allow_obstacle_surface_bypass = bool(allow_obstacle_surface_bypass)
        # 由上层 runner 经可信属性注入的跨子任务已核验实例凭据（绝不从工具参数读取，防覆盖绕过）。
        self.verified_credential_object_id: str | None = None
        self.verified_credential_map_revision: int | None = None
        self.verified_credential_keyframe_id: str | None = None
        self.verified_credential_detection_id: str | None = None
        self.verified_credential_modality_matched: bool | None = None
        self.pre_stop_rejects = 0
        self.pre_stop_reject_reasons: list[str] = []
        # 严格分离：整题总拒停、当前连续声明拒停（切声明自动重置）、按声明累计以及按同证据状态计数。
        self.front_evidence_rejects = 0
        self.front_evidence_reject_reasons: list[str] = []
        self._active_claim_key: str | None = None
        self._consecutive_claim_rejects = 0
        self._claim_reject_counts: dict[str, int] = {}
        self._evidence_reject_counts: dict[
            tuple[str, tuple[str, int], tuple[int, int, int] | None], int
        ] = {}
        self._cluster_reject_counts: dict[tuple[str, tuple[int, int, int] | None], int] = {}
        # 完整记录每次 finish_task 尝试（含 accept 与全部 reject）便于统一审计记账。
        self.total_finish_attempts = 0
        self.gate_attempt_records: list[dict[str, Any]] = []
        self.on_attempt_cb = on_attempt_cb
        self.on_gate_attempt_cb = on_gate_attempt_cb
        self.first_stop_attempted = False
        self.first_stop_success = False
        # 软确认挑战仅绑定子任务、目标实例和签发位置，不绑定视角、关键帧或地图修订。
        self.subtask_id = "subtask"
        self.goal_modality = "object"
        self.subtask_index = 1
        self.reference_image_path: str | None = None
        self._soft_challenge: Challenge | None = None
        self._soft_repeat_prompts = 0


    def set_soft_context(
        self,
        *,
        subtask_id: str,
        goal_modality: str,
        subtask_index: int,
        reference_image_path: str | Path | None = None,
    ) -> None:
        """注入当前子任务身份与公开参考图路径，用于软确认令牌和证据包。"""
        self.soft_confirm_budget.attempts = 0
        self.subtask_id = str(subtask_id)
        self.goal_modality = str(goal_modality or "object")
        self.subtask_index = max(1, int(subtask_index))
        self.reference_image_path = str(reference_image_path) if reference_image_path else None
        self.set_verified_credential_object_id(None)
        self._soft_challenge = None
        self._soft_repeat_prompts = 0

    def set_verified_credential_object_id(
        self,
        object_id: str | None,
        *,
        map_revision: int | None = None,
        keyframe_id: str | None = None,
        detection_id: str | None = None,
        modality_matched: bool | None = None,
    ) -> None:
        """同步上层 runner 签发的跨子任务核验实例凭据，用于正式 STOP 前做最终实例、修订与状态复核。"""
        self.verified_credential_object_id = (
            str(object_id).strip() if isinstance(object_id, str) and str(object_id).strip() else None
        )
        self.verified_credential_map_revision = (
            int(map_revision)
            if isinstance(map_revision, (int, np.integer)) and not isinstance(map_revision, bool)
            else None
        )
        self.verified_credential_keyframe_id = (
            str(keyframe_id).strip() if isinstance(keyframe_id, str) and str(keyframe_id).strip() else None
        )
        self.verified_credential_detection_id = (
            str(detection_id).strip() if isinstance(detection_id, str) and str(detection_id).strip() else None
        )
        self.verified_credential_modality_matched = (
            bool(modality_matched) if modality_matched is not None else None
        )

    def _normalized_target_key(self) -> str:
        """返回用于分桶追踪的规范目标键。"""
        toks = normalize_label_tokens(self.target_category)
        return " ".join(toks) if toks else self.target_category.casefold()

    def _map_revision(self) -> int:
        """安全读取当前记忆版本号。"""
        mem = getattr(self.daemon, "memory", None)
        raw_rev = getattr(mem, "map_revision", 0)
        return int(raw_rev) if isinstance(raw_rev, (int, np.integer)) and not isinstance(raw_rev, bool) else 0

    def _evidence_version(self, kf_id: Any) -> tuple[str, int]:
        """构造当前证据版本标识 (kf_id, map_revision)，用于识别固定输入重复调用。"""
        return (str(kf_id or ""), self._map_revision())

    def _target_head_noun(self) -> str:
        """提取目标类别的中心名词基类（如 dining table -> table、wall mirror -> mirror）。"""
        toks = normalize_label_tokens(self.target_category)
        if not toks:
            return self.target_category.casefold()
        head = _head_phrase_tokens(toks)
        return head[-1] if head else toks[-1]

    def _min_target_score(self) -> float:
        """查询目标最低置信度阈值，复合类别自动继承中心名词基类阈值。"""
        target_norm = self._normalized_target_key()
        head_noun = self._target_head_noun()
        if target_norm in _MIN_TARGET_SCORE:
            return float(_MIN_TARGET_SCORE[target_norm])
        return float(_MIN_TARGET_SCORE.get(head_noun, 0.35))

    def _confusable_sets(self) -> tuple[str, frozenset[str], set[str]]:
        """复用 retrieval.py 单一真源返回规范键、继承基类混淆词表与竞争标签集合（继承时自动排除基类自身）。"""
        target_norm, conf_set, competing = confusable_sets_for_target(self.target_category)
        return target_norm, conf_set, set(competing)

    def _is_confusable_label(
        self,
        label: str,
        *,
        target_norm: str,
        conf_set: frozenset[str],
        competing_labels: set[str],
    ) -> bool:
        """判断给定候选标签是否属于当前目标的高混淆错物或竞争类别。"""
        return is_confusable_label(
            self.target_category,
            label,
            target_norm=target_norm,
            conf_set=conf_set,
            competing_labels=competing_labels,
        )

    def evaluate_finish_latch_readiness(
        self,
        *,
        verified_object_id: str | None = None,
        min_det_score: float | None = None,
        hard_limit_m: float | None = None,
        credential_map_revision: int | None = None,
        credential_keyframe_id: str | None = None,
        credential_detection_id: str | None = None,
        credential_modality_matched: bool | None = None,
    ) -> dict[str, Any]:
        """只读无副作用判定 finish_latch 武装资格：与正式门完全共用完整凭据终检、深度复测、竞争分与阈值判定。"""
        kf_id = getattr(self.daemon, "current_kf_id", None)
        if kf_id is None:
            return {"can_arm": False, "reason": "missing_current_keyframe", "matched_object_id": None, "surface_m": None}
        robot_mem, yaw_rad, _ = self.daemon.agent_pose()
        snap_rev = self._map_revision()
        raw_oid = verified_object_id if verified_object_id is not None else self.verified_credential_object_id
        cred_oid = str(raw_oid).strip() if isinstance(raw_oid, str) and str(raw_oid).strip() else None
        cred_rev = (
            int(credential_map_revision)
            if isinstance(credential_map_revision, (int, np.integer)) and not isinstance(credential_map_revision, bool)
            else self.verified_credential_map_revision
        )
        raw_ckf = credential_keyframe_id if credential_keyframe_id is not None else self.verified_credential_keyframe_id
        cred_kf = str(raw_ckf).strip() if isinstance(raw_ckf, str) and str(raw_ckf).strip() else None
        raw_cdet = credential_detection_id if credential_detection_id is not None else self.verified_credential_detection_id
        cred_det = str(raw_cdet).strip() if isinstance(raw_cdet, str) and str(raw_cdet).strip() else None
        cred_mod = (
            bool(credential_modality_matched)
            if credential_modality_matched is not None
            else self.verified_credential_modality_matched
        )

        # 1) 与正式门共用完整凭据终检（含 map_revision / keyframe_id / detection_id / modality_matched）。
        cred_ok, cred_reason, _, _ = self._check_verified_credential_for_stop(
            final_obj_id=cred_oid,
            kf_id=kf_id,
            snap_rev=snap_rev,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            cred_oid=cred_oid,
            cred_kf=cred_kf,
            cred_rev=cred_rev,
            cred_det_id=cred_det,
            cred_modality_matched=cred_mod,
        )
        if not cred_ok:
            return {"can_arm": False, "reason": cred_reason, "matched_object_id": cred_oid, "surface_m": None}

        excluded: tuple[str, ...] = (
            ("opencode_vlm", "opencode_vlm_unverified", "vlm_depth_grounded", "agent_relabeled", "unknown")
            if (getattr(self.vision_provider, "vision_has_seg", False) and getattr(self.vision_provider, "vision_backend", None) == "sam3")
            else ("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown")
        )
        verify_kwargs: dict[str, Any] = {
            "target_label": self.target_category,
            "stop_radius_m": self.stop_radius_m,
            "require_current_keyframe_id": kf_id,
            "excluded_producers": excluded,
            "label_filter": lambda lbl: is_frame_label_consistent_with_target(self.target_category, lbl),
        }
        if cred_oid is not None:
            verify_kwargs["target_object_id"] = cred_oid
        mem = getattr(self.daemon, "memory", None)
        verify_with_snap = getattr(mem, "verify_stop_claim_with_snapshot", None)
        ver_snap: dict[str, Any] = {}
        if callable(verify_with_snap):
            ver, ver_snap = verify_with_snap(robot_mem, readonly=True, **verify_kwargs)
        elif mem is not None and hasattr(mem, "verify_stop_claim"):
            # 兼容不提供 readonly 的简易测试替身：提前保存/恢复计数器确保零副作用。
            prev_prem = getattr(mem, "_premature_stop_rejects", None)
            prev_stale = getattr(mem, "_stale_belief_rejects", None)
            verify_kwargs.pop("label_filter", None)
            ver = mem.verify_stop_claim(robot_mem, **verify_kwargs)
            if prev_prem is not None:
                mem._premature_stop_rejects = prev_prem
            if prev_stale is not None:
                mem._stale_belief_rejects = prev_stale
        else:
            return {"can_arm": False, "reason": "no_matching_target_in_memory", "matched_object_id": None, "surface_m": None}

        if not ver.allowed:
            return {"can_arm": False, "reason": str(ver.reason), "matched_object_id": getattr(ver, "matched_object_id", None), "surface_m": None}
        matched_obj_id = cred_oid or getattr(ver, "matched_object_id", None)
        if matched_obj_id:
            act_ok, act_reason, _ = self._check_object_active_for_stop(
                matched_obj_id, check_stale=True, expected_map_revision=cred_rev
            )
            if not act_ok:
                return {"can_arm": False, "reason": act_reason, "matched_object_id": matched_obj_id, "surface_m": None}

        inst_clean, inst_rejected = self._evaluate_candidate_detections(
            obj_id=matched_obj_id,
            kf_id=kf_id,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            max_surface_filter_m=None,
        )
        if inst_rejected and not inst_clean:
            return {"can_arm": False, "reason": "confusable_class_override", "matched_object_id": matched_obj_id, "surface_m": None}
        if not inst_clean:
            return {"can_arm": False, "reason": "missing_current_detection_for_surface_gate", "matched_object_id": matched_obj_id, "surface_m": None}

        best_det = max(inst_clean, key=score_order)
        best_score = optional_score(getattr(best_det, "score", None))
        overlap_conf = self._find_overlapping_confusor(
            matched_obj_id=matched_obj_id,
            kf_id=kf_id,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            target_score=best_score,
        )
        if overlap_conf is not None:
            return {"can_arm": False, "reason": "confusable_class_override", "matched_object_id": matched_obj_id, "surface_m": None}

        min_req = max(
            self._min_target_score() if getattr(self.vision_provider, "vision_has_seg", False) else 0.0,
            float(min_det_score or 0.0),
        )
        if (best_score is None or best_score < min_req) and not self._is_disambiguated_for_instance(
            kf_id=kf_id, matched_obj_id=matched_obj_id, det=best_det
        ):
            return {"can_arm": False, "reason": "low_confidence_target_detection", "matched_object_id": matched_obj_id, "surface_m": None}

        mem_dists = ver_snap.get("distances") if isinstance(ver_snap, dict) else None
        footprint_raw: float | None = (
            float(mem_dists["footprint_2d_raw_m"])
            if isinstance(mem_dists, dict) and mem_dists.get("footprint_2d_raw_m") is not None
            else None
        )
        cur_kf_obs_state = ver_snap.get("current_keyframe_obs_state") if isinstance(ver_snap, dict) else None
        true_floor_intersection = bool(
            self.target_morphology == "flat_floor"
            and cur_kf_obs_state != "contradicted"
            and footprint_raw is not None
            and footprint_raw <= min(FLOOR_FOOTPRINT_INTERSECTION_TOL_M, self.stop_radius_m)
        )
        # 严格表面距模式与正式门 100% 统一：不回退检测缓存，必须经对齐深度/冻结深度实测或真实足印相交。
        surf_eval = self._evaluate_surface_distance_readonly(
            surface_det=best_det,
            kf_id=kf_id,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            true_floor_intersection=true_floor_intersection,
            hard_limit_m=hard_limit_m,
        )
        if not surf_eval["ok"]:
            return {
                "can_arm": False,
                "reason": str(surf_eval["reason"]),
                "matched_object_id": matched_obj_id,
                "surface_m": surf_eval.get("measured_surface_m"),
            }
        return {
            "can_arm": True,
            "reason": "ready",
            "matched_object_id": matched_obj_id,
            "surface_m": surf_eval.get("measured_surface_m"),
        }

    def can_arm_finish_latch(
        self,
        *,
        verified_object_id: str | None = None,
        min_det_score: float | None = None,
        hard_limit_m: float | None = None,
        credential_map_revision: int | None = None,
        credential_keyframe_id: str | None = None,
        credential_detection_id: str | None = None,
        credential_modality_matched: bool | None = None,
    ) -> bool:
        """只读无副作用布尔入口：返回当前证据是否满足武装 finish_latch 的正式门全部前置条件。"""
        return bool(
            self.evaluate_finish_latch_readiness(
                verified_object_id=verified_object_id,
                min_det_score=min_det_score,
                hard_limit_m=hard_limit_m,
                credential_map_revision=credential_map_revision,
                credential_keyframe_id=credential_keyframe_id,
                credential_detection_id=credential_detection_id,
                credential_modality_matched=credential_modality_matched,
            )["can_arm"]
        )

    def _approach_hint_text(self, raw_surface_m: float, thresh_m: float) -> str:
        """按是否注册像素工具生成合法逼近指令提示，未启用像素工具时不推荐 goto_pixel。"""
        if not self.enable_pixel_goal:
            return "navigate_to(object_id=...) or maneuver(motion='forward', steps=1)"
        near_thresh = 1.50 if thresh_m <= 0.65 else 1.25
        if raw_surface_m <= near_thresh:
            return "goto_pixel(..., standoff_m=0.15)"
        return "goto_pixel(...) without overriding standoff_m"

    def _record_attempt_accounting(self, res: FinishCheckResult) -> None:
        """统一记录每次 finish_task 尝试审计账本并触发全量尝试回调。"""
        meta = res.metadata
        self.gate_attempt_records.append(
            {
                "attempt_index": int(meta.get("attempt_index", self.total_finish_attempts)),
                "allowed": bool(res.allowed),
                "reason": str(res.reason),
                "reason_code": str(meta.get("reason_code", res.reason)),
                "stop_decision": str(meta.get("stop_decision", "accept" if res.allowed else "reject")),
                "gate_state": str(meta.get("gate_state", "accepted" if res.allowed else "reject_retry")),
                "next_action": str(meta.get("next_action", "NONE")),
                "budget_exhausted": bool(meta.get("budget_exhausted", False)),
                "soft_confirm_exhausted": bool(meta.get("soft_confirm_exhausted", False)),
                "force_replan_or_abort": bool(meta.get("force_replan_or_abort", False)),
            }
        )
        if self.on_gate_attempt_cb is not None:
            self.on_gate_attempt_cb(res)

    def _finalize_gate_result(
        self,
        res: FinishCheckResult,
        *,
        claim_key: str,
        evidence_version: tuple[str, int],
        pose_cluster: tuple[int, int, int] | None,
        distances: dict[str, Any] | None = None,
    ) -> FinishCheckResult:
        """统一收口停前门控结果：拆分当前声明连续预算与整题总预算，超限固定证据绝不自动放行。"""
        self.total_finish_attempts += 1
        meta = dict(res.metadata)
        orig_reason = str(res.reason)
        dist_payload = distances if distances is not None else self._build_distances_payload()
        meta["reason_code"] = orig_reason
        meta["distances"] = dist_payload
        meta["attempt_index"] = self.total_finish_attempts
        meta["claim_key"] = claim_key
        meta["evidence_version"] = [evidence_version[0], evidence_version[1]]
        if pose_cluster is not None:
            meta["pose_cluster"] = list(pose_cluster)

        if not res.allowed:
            self.front_evidence_rejects += 1
            self.front_evidence_reject_reasons.append(orig_reason)

            cluster_key = (claim_key, pose_cluster)
            ev_key = (claim_key, evidence_version, pose_cluster)
            # 严格区分当前声明连续拒停（切到新声明立即重置为 1）与整题总拒停。
            if claim_key == self._active_claim_key:
                self._consecutive_claim_rejects += 1
            else:
                self._active_claim_key = claim_key
                self._consecutive_claim_rejects = 1
            consec_claim = self._consecutive_claim_rejects
            new_claim = self._claim_reject_counts.get(claim_key, 0) + 1
            new_cluster = self._cluster_reject_counts.get(cluster_key, 0) + 1
            new_ev = self._evidence_reject_counts.get(ev_key, 0) + 1
            self._claim_reject_counts[claim_key] = new_claim
            self._cluster_reject_counts[cluster_key] = new_cluster
            self._evidence_reject_counts[ev_key] = new_ev

            # 保持 stop_decision="reject" 兼容既有单测断言，同时提供细粒度 gate_state 与双预算状态。
            meta["stop_decision"] = "reject"
            meta["front_evidence_reject_count"] = self.front_evidence_rejects
            meta["consecutive_claim_reject_count"] = consec_claim
            meta["claim_reject_count"] = new_claim
            meta["cluster_reject_count"] = new_cluster
            meta["same_evidence_reject_count"] = new_ev
            total_exhausted = self._strict_total_budget.consume()
            if self.stop_advances_subtask:
                self.pre_stop_rejects += 1
                self.pre_stop_reject_reasons.append(orig_reason)
                meta.update(
                    pre_stop_reject_count=self.pre_stop_rejects,
                    max_pre_stop_rejects=self.max_pre_stop_rejects,
                    max_subtask_pre_stop_rejects=self.max_subtask_pre_stop_rejects,
                )
            claim_exhausted = (
                self.stop_advances_subtask or self.max_pre_stop_rejects > 0
            ) and consec_claim >= self.max_pre_stop_rejects
            subtask_exhausted = (
                self.stop_advances_subtask or self.max_subtask_pre_stop_rejects > 0
            ) and total_exhausted
            budget_exhausted = claim_exhausted or subtask_exhausted or (
                self.max_pre_stop_rejects > 0 and new_ev >= self.max_pre_stop_rejects
            )
            meta.update(
                claim_budget_exhausted=claim_exhausted,
                subtask_budget_exhausted=subtask_exhausted,
                budget_exhausted=budget_exhausted,
            )

            next_action = self._recommend_next_action(
                orig_reason, dist_payload, budget_exhausted=budget_exhausted
            )
            meta["next_action"] = next_action
            if budget_exhausted:
                meta["gate_state"] = "reject_exhausted"
                meta["reject_exhausted"] = True
                meta["force_replan_or_abort"] = True
                meta["terminal_guidance"] = "abort_or_replan"
                base_hint = str(meta.get("hint") or "").strip()
                exhaust_note = (
                    " Pre-stop reject budget is exhausted for this claim/evidence; "
                    "acquire genuinely new visual evidence from a new viewpoint, replan, or abort—do not repeat finish_task."
                )
                if exhaust_note.strip() not in base_hint:
                    meta["hint"] = f"{base_hint}{exhaust_note}".strip()
            else:
                meta["gate_state"] = "reject_retry"
                meta["reject_exhausted"] = False
                meta["force_replan_or_abort"] = False

            rej_res = FinishCheckResult(allowed=False, reason=orig_reason, metadata=meta)
            self._record_attempt_accounting(rej_res)
            if self.on_attempt_cb is not None and not self.stop_advances_subtask:
                self.on_attempt_cb(rej_res)
            return rej_res

        # 触发正式回调前对最终选中对象做最后一次存在性/反证/新鲜度兜底复核。
        final_oid = meta.get("matched_object_id") or meta.get("resolved_object_id")
        if isinstance(final_oid, str) and final_oid.strip():
            act_ok, act_reason, act_hint = self._check_object_active_for_stop(
                final_oid.strip(), check_stale=True
            )
            if not act_ok:
                self.total_finish_attempts -= 1
                rej_guard = FinishCheckResult(
                    allowed=False,
                    reason=act_reason,
                    metadata={**meta, "hint": act_hint},
                )
                return self._finalize_gate_result(
                    rej_guard,
                    claim_key=claim_key,
                    evidence_version=evidence_version,
                    pose_cluster=pose_cluster,
                    distances=dist_payload,
                )

        self._active_claim_key = None
        self._consecutive_claim_rejects = 0
        meta["stop_decision"] = str(meta.get("stop_decision") or "accept")
        meta["gate_state"] = "accepted"
        meta["reject_exhausted"] = False
        meta["force_replan_or_abort"] = False
        meta["next_action"] = "NONE"
        reason = "subtask_stop" if self.stop_advances_subtask else orig_reason
        ok_res = FinishCheckResult(allowed=True, reason=reason, metadata=meta)
        self._record_attempt_accounting(ok_res)
        if self.on_attempt_cb is not None:
            self.on_attempt_cb(ok_res)
        return ok_res

    @staticmethod
    def _safe_xyz(raw: Any) -> tuple[float, float, float] | None:
        """复用有限坐标解析，供软确认挑战计算空间位移。"""
        return _safe_xyz_tuple(raw)

    def __call__(self, call: ToolCall) -> FinishCheckResult:
        """按显式模式分派严格门或多观测二次确认软门禁。"""
        policy = select_policy(self.pre_stop_sensor_gate, self.stop_gate_mode)
        return BoundStopPolicy(policy, self)(call)

    def _strict_call(self, call: ToolCall, *, bypass: bool = False) -> FinishCheckResult:
        default_claim_key = self._normalized_target_key()
        target_norm, conf_set, competing_labels = self._confusable_sets()
        robot_mem, yaw_rad, _ = self.daemon.agent_pose()
        pose_cluster = _quantize_pose_cluster(robot_mem)
        kf_id = self.daemon.current_kf_id
        snap_rev = self._map_revision()
        ev_ver = (str(kf_id or ""), snap_rev)

        reference_only = bypass and self.stop_gate_mode != "strict"
        resolution = IdentityResolver().resolve(
            self, call, robot_xyz=robot_mem, kf_id=kf_id, infer_instance=False, reference_only=reference_only,
        )
        claimed = resolution.resolved.claim.target_label
        # 1) 目标标签合法性检查（纳入统一拒停计数与有界耗尽收口，杜绝永久 reject_retry 空转）。
        if not reference_only and tuple(label_findings(resolution.resolved, EvidenceBundle(()))):
            res = FinishCheckResult(
                allowed=False,
                reason="target_label_mismatch",
                metadata={
                    "claimed": claimed,
                    "expected": self.target_category,
                    "hint": (
                        f"STOP rejected: target_label '{claimed}' does not match '{self.target_category}'. "
                        f"Pass target_label='{self.target_category}' or omit target_label."
                    ),
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=f"label_mismatch:{default_claim_key}",
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=self._build_distances_payload(kf_id=kf_id, map_revision=snap_rev),
            )

        # 旁路只拦硬引用错误，包含被标签差异遮住的反证和凭据冲突。
        ref_check = resolution.reference
        ref_receipt = dict(ref_check.get("receipt") or {})
        if reference_only:
            ref_reason = resolution.resolved.reference_error
            reject_reference = ref_reason in HARD_REFERENCE_ERRORS
            ref_hint = resolution.resolved.hint
        else:
            reject_reference = not ref_check["ok"]
            ref_reason = ref_check.get("reason")
            ref_hint = ref_check.get("hint")
        if reject_reference:
            res = FinishCheckResult(
                allowed=False,
                reason=str(ref_reason),
                metadata={
                    **ref_receipt,
                    "hint": str(ref_hint),
                },
            )
            ref_claim_key = str(
                ref_receipt.get("resolved_object_id")
                or next(iter((ref_receipt.get("requested_references") or {}).values()), default_claim_key)
            )
            return self._finalize_gate_result(
                res,
                claim_key=ref_claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=self._build_distances_payload(kf_id=kf_id, map_revision=snap_rev),
            )

        explicit_obj_id: str | None = ref_check.get("resolved_object_id")
        claim_key = str(explicit_obj_id) if explicit_obj_id else default_claim_key

        # 2b) 仅从上层 runner 经可信属性注入的凭据读取持久对象 ID，严禁从 call.arguments 覆盖读取；
        # 正式门与旁路门统一经 _check_verified_credential_for_stop 核对对象、帧、修订、检测归属与模态。
        raw_cred_oid = self.verified_credential_object_id
        cred_oid: str | None = (
            str(raw_cred_oid).strip()
            if isinstance(raw_cred_oid, str) and raw_cred_oid.strip()
            else None
        )
        cred_kf = self.verified_credential_keyframe_id
        cred_rev = self.verified_credential_map_revision
        read_detection = not bypass or self.stop_gate_mode == "strict"
        cred_det = self.verified_credential_detection_id if read_detection else None
        cred_mod = self.verified_credential_modality_matched if read_detection else None

        if not reference_only and (
            cred_oid is not None
            or cred_kf is not None
            or cred_rev is not None
            or cred_det is not None
            or cred_mod is not None
        ):
            # 传感器门路径上保留对象 stale 交给 Step 6 返回带距离拆解的 target_evidence_stale；
            # 若存在明确凭据（含旁路门），则在进入旁路前完成全量凭据终检（含 detection_id 归属与反证）。
            cred_ok, cred_reason, cred_hint, cred_meta = self._check_verified_credential_for_stop(
                final_obj_id=explicit_obj_id,
                kf_id=kf_id,
                snap_rev=snap_rev,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
                cred_oid=cred_oid,
                cred_kf=cred_kf,
                cred_rev=cred_rev,
                cred_det_id=cred_det,
                cred_modality_matched=cred_mod,
            )
            if not cred_ok:
                res = FinishCheckResult(
                    allowed=False,
                    reason=cred_reason,
                    metadata={**ref_receipt, **cred_meta, "hint": cred_hint},
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=str(explicit_obj_id or cred_oid or claim_key),
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=self._build_distances_payload(
                        matched_obj_id=explicit_obj_id or cred_oid, kf_id=kf_id, map_revision=snap_rev
                    ),
                )

        # 严格模式沿用完整凭据终检，软模式无门臂只使用已经核对的引用。
        if bypass:
            final_bypass_oid = resolution.resolved.object_id if reference_only else explicit_obj_id or cred_oid
            if not reference_only and final_bypass_oid is not None:
                bp_ok, bp_reason, bp_hint, bp_meta = self._check_verified_credential_for_stop(
                    final_obj_id=final_bypass_oid,
                    kf_id=kf_id,
                    snap_rev=snap_rev,
                    robot_mem=robot_mem,
                    yaw_rad=yaw_rad,
                    cred_oid=cred_oid,
                    cred_kf=cred_kf,
                    cred_rev=cred_rev,
                    cred_det_id=cred_det,
                    cred_modality_matched=cred_mod,
                )
                if not bp_ok:
                    fail_meta: dict[str, Any] = {
                        **ref_receipt,
                        **bp_meta,
                        "matched_object_id": final_bypass_oid,
                        "hint": bp_hint,
                    }
                    res = FinishCheckResult(
                        allowed=False,
                        reason=bp_reason,
                        metadata=fail_meta,
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=final_bypass_oid,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=self._build_distances_payload(
                            matched_obj_id=final_bypass_oid, kf_id=kf_id, map_revision=snap_rev
                        ),
                    )
            self.total_finish_attempts += 1
            bypass_meta: dict[str, Any] = {
                **ref_receipt,
                "stop_decision": "bypassed_sensor_gate_disabled",
                "gate_state": "bypassed",
                "reject_exhausted": False,
                "force_replan_or_abort": False,
                "reason_code": "subtask_stop",
                "next_action": "NONE",
                "attempt_index": self.total_finish_attempts,
                "claim_key": final_bypass_oid or claim_key,
            }
            if cred_oid is not None:
                bypass_meta["verified_credential_object_id"] = cred_oid
            if final_bypass_oid is not None:
                bypass_meta["matched_object_id"] = final_bypass_oid
            res = FinishCheckResult(
                allowed=True,
                reason="subtask_stop",
                metadata=bypass_meta,
            )
            self._record_attempt_accounting(res)
            if self.on_attempt_cb is not None:
                self.on_attempt_cb(res)
            return res

        # 4) 当前前视关键帧存在性检查（任何低分/混淆分支之前必须先过此硬门）。
        if kf_id is None:
            res = FinishCheckResult(
                allowed=False,
                reason="missing_current_keyframe",
                metadata={
                    **ref_receipt,
                    "hint": "STOP rejected: no active front keyframe observation is anchored yet.",
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=self._build_distances_payload(
                    matched_obj_id=explicit_obj_id, kf_id=None, map_revision=snap_rev
                ),
            )

        # 5) 帧级高混淆前置拦截：当整帧（或显式绑定实例）的全部匹配近检均被混淆压倒时立即拒停。
        if getattr(self.vision_provider, "vision_has_seg", False) and getattr(self.vision_provider, "current_detections", None):
            pre_clean, pre_rejected = self._evaluate_candidate_detections(
                obj_id=explicit_obj_id,
                kf_id=kf_id,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
                max_surface_filter_m=self.stop_radius_m + 0.6,
            )
            if pre_rejected and not pre_clean:
                bad_det, cname, competitor_score = max(pre_rejected, key=lambda item: score_order(item[0]))
                dists = self._build_distances_payload(
                    mem_dists=None,
                    det=bad_det,
                    matched_obj_id=explicit_obj_id,
                    kf_id=kf_id,
                    map_revision=snap_rev,
                )
                res = FinishCheckResult(
                    allowed=False,
                    reason="confusable_class_override",
                    metadata={
                        **ref_receipt,
                        "target_score": None,
                        "competitor_score": competitor_score,
                        "confusable_label": cname,
                        "hint": (
                            f"STOP rejected: this object looks more like '{cname}' than a genuine "
                            f"'{self.target_category}'. Step back to re-verify or refute it with "
                            f"update_belief and keep searching."
                        ),
                    },
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=claim_key,
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=dists,
                )

        # 6) 记忆层硬校验：在同一快照返回判定、距离与修订；类别级查询先过滤混淆节点再排序。
        excluded: tuple[str, ...] = (
            ("opencode_vlm", "opencode_vlm_unverified", "vlm_depth_grounded", "agent_relabeled", "unknown")
            if (self.vision_provider.vision_has_seg and self.vision_provider.vision_backend == "sam3")
            else ("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown")
        )
        verify_kwargs: dict[str, Any] = {
            "target_label": self.target_category,
            "stop_radius_m": self.stop_radius_m,
            "require_current_keyframe_id": kf_id,
            "excluded_producers": excluded,
        }
        if explicit_obj_id is not None:
            verify_kwargs["target_object_id"] = explicit_obj_id

        verify_with_snap = getattr(self.daemon.memory, "verify_stop_claim_with_snapshot", None)
        ver_snap: dict[str, Any] = {}
        if callable(verify_with_snap):
            # 显式 ID 与类别级 STOP 均传入统一帧内标签/混淆过滤器，杜绝帧内错类标签（如 bedside table）漏判。
            verify_kwargs["label_filter"] = lambda lbl: is_frame_label_consistent_with_target(
                self.target_category, lbl
            )
            ver, ver_snap = verify_with_snap(robot_mem, **verify_kwargs)
        else:
            ver = self.daemon.memory.verify_stop_claim(robot_mem, **verify_kwargs)
        matched_obj_id = explicit_obj_id or getattr(ver, "matched_object_id", None)
        claim_key = str(matched_obj_id) if matched_obj_id else claim_key
        if isinstance(ver_snap, dict) and ver_snap.get("map_revision") is not None:
            snap_rev = int(ver_snap["map_revision"])
            ev_ver = (str(kf_id or ""), snap_rev)
        mem_dists = ver_snap.get("distances") if isinstance(ver_snap, dict) else None

        # 6a) 核对跨题/当前帧已签发凭据与记忆层最终选中实例的一致性（防止省略 ID 时滑向另一同类对象）。
        if cred_oid is not None and (
            (matched_obj_id is not None and matched_obj_id != cred_oid)
            or (ver.allowed and matched_obj_id is None)
        ):
            dists = self._build_distances_payload(
                mem_dists=mem_dists,
                ver=ver,
                matched_obj_id=matched_obj_id,
                kf_id=kf_id,
                map_revision=snap_rev,
            )
            res = FinishCheckResult(
                allowed=False,
                reason="credential_object_mismatch",
                metadata={
                    **ref_receipt,
                    **ver.to_dict(),
                    "verified_credential_object_id": cred_oid,
                    "matched_object_id": matched_obj_id,
                    "hint": (
                        f"STOP rejected: verified credential belongs to instance '{cred_oid}', "
                        f"but stop verification selected '{matched_obj_id}'. Explicitly target or "
                        f"re-verify the intended '{self.target_category}' instance."
                    ),
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=dists,
            )

        # 6b) 省略 ID 时对记忆选中的最终节点同样执行标签反证检查（兜底自定义记忆实现）。
        if matched_obj_id:
            matched_node = self._memory_objects().get(matched_obj_id)
            if matched_node is not None:
                m_lbl = str(getattr(matched_node, "label", "") or "")
                if self._is_confusable_label(
                    m_lbl,
                    target_norm=target_norm,
                    conf_set=conf_set,
                    competing_labels=competing_labels,
                ):
                    dists = self._build_distances_payload(
                        mem_dists=mem_dists,
                        ver=ver,
                        matched_obj_id=matched_obj_id,
                        kf_id=kf_id,
                        map_revision=snap_rev,
                    )
                    res = FinishCheckResult(
                        allowed=False,
                        reason="confusable_class_override",
                        metadata={
                            **ref_receipt,
                            **ver.to_dict(),
                            "confusable_label": m_lbl.strip().lower(),
                            "hint": (
                                f"STOP rejected: matched memory object '{matched_obj_id}' has confusable "
                                f"label '{m_lbl}' rather than a genuine '{self.target_category}'."
                            ),
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=dists,
                    )

        if not ver.allowed:
            dists = self._build_distances_payload(
                mem_dists=mem_dists,
                ver=ver,
                matched_obj_id=matched_obj_id,
                kf_id=kf_id,
                map_revision=snap_rev,
            )
            extra_meta: dict[str, Any] = {}
            if ver.reason == "confusable_class_override":
                conf_lbl = str(ver_snap.get("confusable_label") or "").strip() if isinstance(ver_snap, dict) else ""
                if conf_lbl:
                    extra_meta["confusable_label"] = conf_lbl
                hint = (
                    f"STOP rejected: only confusable memory node '{conf_lbl or matched_obj_id}' was found "
                    f"instead of a genuine '{self.target_category}'. Keep searching."
                )
            elif ver.reason == "requires_current_frame_visual_confirmation":
                near_valid = bool(
                    matched_obj_id
                    and bool(getattr(ver, "same_floor", False))
                    and not bool(getattr(ver, "evidence_stale", False))
                    and ver.distance_m is not None
                    and float(ver.distance_m) <= self.stop_radius_m
                )
                if near_valid:
                    action_tip = (
                        "step back slightly so the floor target re-enters view"
                        if self.target_morphology == "flat_floor"
                        else "turn in place toward the target or run inspect_vision"
                    )
                    hint = (
                        f"STOP rejected (requires_current_frame_visual_confirmation): verified "
                        f"'{self.target_category}' is close ({dists['metric_used']}={ver.distance_m} m <= "
                        f"{self.stop_radius_m:.2f} m) but missing from current front keyframe '{kf_id}'; "
                        f"{action_tip}."
                    )
                else:
                    hint = (
                        f"STOP rejected (requires_current_frame_visual_confirmation, dist={ver.distance_m}): "
                        f"no confirmed observation of '{self.target_category}' on current keyframe '{kf_id}'. "
                        f"Move to a clear viewing standoff and inspect."
                    )
            elif ver.reason == "different_floor_z_mismatch":
                hint = (
                    f"STOP rejected (different_floor_z_mismatch): matched '{self.target_category}' is on a "
                    f"different floor (|dz|={dists.get('vertical_delta_m')} m). Change floor or reacquire."
                )
            elif ver.reason == "no_matching_target_in_memory":
                hint = (
                    f"STOP rejected (no_matching_target_in_memory): no verified '{self.target_category}' "
                    f"exists in memory. Continue searching and acquire grounded visual evidence."
                )
            elif ver.reason == "unverified_self_reported_evidence":
                hint = (
                    f"STOP rejected (unverified_self_reported_evidence): only unverified self-reported belief "
                    f"exists for '{self.target_category}'. Obtain grounded sensor verification first."
                )
            elif ver.reason == "target_evidence_stale":
                hint = (
                    f"STOP rejected (target_evidence_stale): memory anchor for '{self.target_category}' is stale. "
                    f"Re-observe the target with fresh sensors before stopping."
                )
            elif ver.reason == "target_beyond_stop_radius":
                hint = (
                    f"STOP rejected (target_beyond_stop_radius): '{self.target_category}' "
                    f"{dists['metric_used']}={ver.distance_m} m exceeds {self.stop_radius_m:.2f} m. "
                    f"Move to a closer navigable standoff."
                )
            else:
                hint = f"STOP rejected ({ver.reason}, dist={ver.distance_m}). Re-verify target before stopping."
            res = FinishCheckResult(
                allowed=False,
                reason=ver.reason,
                metadata={**ref_receipt, **ver.to_dict(), **extra_meta, "hint": hint},
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=dists,
            )

        # 7) 选定实例后的统一质量门：严格绑定到 matched_obj_id，杜绝从原始检测中捞回不合格检测！
        claim = ResolvedClaim(resolution.resolved.claim, self.target_category, matched_obj_id)
        frame = Frame.read(self, Resolution(claim, ref_check, ver, ver_snap), kf_id, robot_mem, yaw_rad)
        inst_rejected = frame.rejected
        if inst_rejected and frame.best is None:
            bad_det, cname, competitor_score = max(inst_rejected, key=lambda item: score_order(item[0]))
            dists = self._build_distances_payload(
                mem_dists=mem_dists,
                ver=ver,
                det=bad_det,
                matched_obj_id=matched_obj_id,
                kf_id=kf_id,
                map_revision=snap_rev,
            )
            res = FinishCheckResult(
                allowed=False,
                reason="confusable_class_override",
                metadata={
                    **ref_receipt,
                    **ver.to_dict(),
                    "target_score": None,
                    "competitor_score": competitor_score,
                    "confusable_label": cname,
                    "hint": (
                        f"STOP rejected: matched instance '{matched_obj_id}' looks more like '{cname}' "
                        f"than a genuine '{self.target_category}'. Re-verify or refute it before stopping."
                    ),
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=dists,
            )

        best_det = frame.best
        best_score: float | None = optional_score(getattr(best_det, "score", None))

        # 8) 检查与目标足印/边界重叠的当前帧混淆错物（考虑相对置信度，防止弱窗口误杀清晰镜子且防止大毯边缘 rug 漏拦）。
        overlap_conf = self._find_overlapping_confusor(
            matched_obj_id=matched_obj_id,
            kf_id=kf_id,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            target_score=best_score,
        )
        if overlap_conf is not None:
            conf_det, cname = overlap_conf
            dists = self._build_distances_payload(
                mem_dists=mem_dists,
                ver=ver,
                det=conf_det,
                matched_obj_id=matched_obj_id,
                kf_id=kf_id,
                map_revision=snap_rev,
            )
            res = FinishCheckResult(
                allowed=False,
                reason="confusable_class_override",
                metadata={
                    **ref_receipt,
                    **ver.to_dict(),
                    "target_score": round(best_score, 3) if best_score is not None else None,
                    "competitor_score": optional_score(getattr(conf_det, "score", None)),
                    "confusable_label": cname,
                    "hint": (
                        f"STOP rejected: current frame sees high-confidence '{cname}' overlapping "
                        f"the claimed '{self.target_category}' footprint. Re-verify before stopping."
                    ),
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=dists,
            )

        # 9) 最低分硬拦截（复合目标继承基类阈值，消歧凭据严格绑定非空三元组 keyframe_id + object_id + detection_id）。
        if getattr(self.vision_provider, "vision_has_seg", False) and best_det is not None:
            min_req = self._min_target_score()
            if (best_score is None or best_score < min_req) and not self._is_disambiguated_for_instance(
                kf_id=kf_id,
                matched_obj_id=matched_obj_id,
                det=best_det,
            ):
                dists = self._build_distances_payload(
                    mem_dists=mem_dists,
                    ver=ver,
                    det=best_det,
                    matched_obj_id=matched_obj_id,
                    kf_id=kf_id,
                    map_revision=snap_rev,
                )
                res = FinishCheckResult(
                    allowed=False,
                    reason="low_confidence_target_detection",
                    metadata={
                        **ref_receipt,
                        **ver.to_dict(),
                        "target_score": round(best_score, 3) if best_score is not None else None,
                        "min_required": min_req,
                        "hint": (
                            f"STOP rejected: '{self.target_category}' score={best_score} < {min_req:.2f}. "
                            f"Step back slightly or run inspect_vision(prompts=['{self.target_category}', ...], "
                            f"mode='disambiguate') with confusors to verify this exact instance before stopping."
                        ),
                    },
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=claim_key,
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=dists,
                )

        # 10) 严格前景表面距离门控（仅使用通过统一质量门且唯一绑定到 matched_obj_id 的 best_det）。
        surface_gate = self.pre_stop_sensor_gate or self.max_surface_distance_m is not None
        footprint_raw: float | None = (
            float(mem_dists["footprint_2d_raw_m"])
            if isinstance(mem_dists, dict) and mem_dists.get("footprint_2d_raw_m") is not None
            else None
        )
        cur_kf_obs_state = ver_snap.get("current_keyframe_obs_state") if isinstance(ver_snap, dict) else None
        true_floor_intersection = bool(
            self.target_morphology == "flat_floor"
            and cur_kf_obs_state != "contradicted"
            and footprint_raw is not None
            and footprint_raw <= min(FLOOR_FOOTPRINT_INTERSECTION_TOL_M, self.stop_radius_m)
        )

        revision = getattr(self.daemon, "pose_revision", None)
        extra = self._extra_evidence(claim, kf_id, revision)
        surf_eval = frame.measure(kf_id, floor_intersection=true_floor_intersection) if surface_gate else {}
        bundle = collect_frame(frame, claim, kf_id=kf_id, pose_revision=revision, measured=surf_eval,
                               additional=extra.items)
        ref_receipt["observation_bundle"] = bundle.receipt()
        findings = evaluate_predicates(claim, bundle, self.evidence_predicates)
        if findings:
            finding = findings[0]
            return self._finalize_gate_result(
                FinishCheckResult(False, finding.code, {**ref_receipt, "finding": finding.receipt()}),
                claim_key=claim_key, evidence_version=ev_ver, pose_cluster=pose_cluster,
            )
        if surface_gate:
            surface_det = best_det
            if surface_det is None:
                dists = self._build_distances_payload(
                    mem_dists=mem_dists,
                    ver=ver,
                    matched_obj_id=matched_obj_id,
                    kf_id=kf_id,
                    map_revision=snap_rev,
                )
                if (
                    true_floor_intersection
                    and cur_kf_obs_state != "contradicted"
                    and getattr(ver, "range_source", None) == "floor_footprint_overlap"
                ):
                    res = FinishCheckResult(
                        allowed=True,
                        reason=ver.reason,
                        metadata={
                            **ref_receipt,
                            **ver.to_dict(),
                            "floor_footprint_accepted": True,
                            "hint": "Verified flat floor target proximity via true 2D footprint intersection.",
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=dists,
                    )
                res = FinishCheckResult(
                    allowed=False,
                    reason="missing_current_detection_for_surface_gate",
                    metadata={
                        **ref_receipt,
                        **ver.to_dict(),
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "hint": (
                            "STOP rejected: strict surface distance gate requires a quality-verified foreground "
                            "detection uniquely bound to the claimed target instance on the current frame."
                        ),
                    },
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=claim_key,
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=dists,
                )

            det_id_out = getattr(surface_det, "det_id", None)
            det_receipt = {"measured_det_id": det_id_out} if det_id_out is not None else {}
            surf_reason = str(surf_eval["reason"])
            measured_surface_m = surf_eval.get("measured_surface_m")
            bearing_deg = float(surf_eval.get("bearing_deg", 0.0))
            eff_surface_thresh = surf_eval.get("eff_surface_thresh")
            sweep = surf_eval.get("sweep")
            obstacle = surf_eval.get("obstacle_m")

            if not surf_eval["ok"]:
                if surf_reason == "corrupt_frozen_depth_for_surface_gate":
                    res = FinishCheckResult(
                        allowed=False,
                        reason="corrupt_frozen_depth_for_surface_gate",
                        metadata={
                            **ref_receipt,
                            **ver.to_dict(),
                            "current_kf_id": kf_id,
                            "error": str(surf_eval.get("error") or ""),
                            "hint": "Frozen keyframe depth PNG is unreadable or shape-mismatched; re-inspect before stopping.",
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=self._build_distances_payload(
                            mem_dists=mem_dists,
                            ver=ver,
                            det=surface_det,
                            matched_obj_id=matched_obj_id,
                            kf_id=kf_id,
                            map_revision=snap_rev,
                        ),
                    )
                if surf_reason == "stale_current_keyframe_for_surface_gate":
                    res = FinishCheckResult(
                        allowed=False,
                        reason="stale_current_keyframe_for_surface_gate",
                        metadata={
                            **ref_receipt,
                            **ver.to_dict(),
                            "current_kf_id": kf_id,
                            "hint": "Current keyframe observation is misaligned or missing live/frozen depth; re-inspect before stopping.",
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=self._build_distances_payload(
                            mem_dists=mem_dists,
                            ver=ver,
                            det=surface_det,
                            matched_obj_id=matched_obj_id,
                            kf_id=kf_id,
                            map_revision=snap_rev,
                        ),
                    )
                if surf_reason == "unmeasurable_surface_distance_for_gate":
                    dists = self._build_distances_payload(
                        mem_dists=mem_dists,
                        ver=ver,
                        det=surface_det,
                        matched_obj_id=matched_obj_id,
                        kf_id=kf_id,
                        map_revision=snap_rev,
                    )
                    res = FinishCheckResult(
                        allowed=False,
                        reason="unmeasurable_surface_distance_for_gate",
                        metadata={
                            **ref_receipt,
                            **det_receipt,
                            **ver.to_dict(),
                            "max_surface_distance_m": self.max_surface_distance_m,
                            "hint": (
                                "STOP rejected: valid foreground depth could not be measured under strict "
                                "surface distance gate. Step back slightly or adjust heading."
                            ),
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=dists,
                    )

                raw_surface_m = float(measured_surface_m)
                eff_thresh_val = float(eff_surface_thresh if eff_surface_thresh is not None else self.stop_radius_m)
                clearance_m = sweep["verified_free_m"] if sweep else None
                dists = self._build_distances_payload(
                    mem_dists=mem_dists,
                    ver=ver,
                    det=surface_det,
                    measured_surface_m=raw_surface_m,
                    metric_override="foreground_surface_2d",
                    threshold_override=eff_thresh_val,
                    matched_obj_id=matched_obj_id,
                    kf_id=kf_id,
                    map_revision=snap_rev,
                )
                if surf_reason == "target_surface_unreachable_behind_obstacle":
                    res = FinishCheckResult(
                        allowed=False,
                        reason="target_surface_unreachable_behind_obstacle",
                        metadata={
                            **ref_receipt,
                            **det_receipt,
                            **ver.to_dict(),
                            "measured_surface_m": raw_surface_m,
                            "max_surface_distance_m": self.max_surface_distance_m,
                            "forward_clearance_m": clearance_m,
                            "forward_clearance_evidence": sweep,
                            "blocked_by_obstacle": True,
                            "bearing_deg": round(bearing_deg, 1),
                            "hint": (
                                f"STOP rejected: visible '{self.target_category}' surface is "
                                f"{raw_surface_m:.2f} m (> {eff_thresh_val:.2f} m active surface gate) "
                                f"behind an obstacle at {float(obstacle):.2f} m. Detour and re-select a walkable standoff."
                            ),
                        },
                    )
                    return self._finalize_gate_result(
                        res,
                        claim_key=claim_key,
                        evidence_version=ev_ver,
                        pose_cluster=pose_cluster,
                        distances=dists,
                    )
                clr_note = f"{clearance_m:.2f} m confirmed" if sweep else "unknown"
                approach_hint = self._approach_hint_text(raw_surface_m, eff_thresh_val)
                res = FinishCheckResult(
                    allowed=False,
                    reason="target_surface_too_far",
                    metadata={
                        **ref_receipt,
                        **det_receipt,
                        **ver.to_dict(),
                        "measured_surface_m": raw_surface_m,
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "forward_clearance_m": clearance_m,
                        "forward_clearance_evidence": sweep,
                        "bearing_deg": round(bearing_deg, 1),
                        "hint": (
                            f"STOP rejected: visible '{self.target_category}' foreground depth is "
                            f"{raw_surface_m:.2f} m (> {eff_thresh_val:.2f} m strict gate) "
                            f"with {clr_note} walkable clearance ahead (bearing {bearing_deg:+.0f}deg). "
                            f"Approach closer via {approach_hint} before stopping."
                        ),
                    },
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=claim_key,
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=dists,
                )

            if surf_eval.get("floor_footprint_accepted"):
                dists = self._build_distances_payload(
                    mem_dists=mem_dists,
                    ver=ver,
                    det=surface_det,
                    measured_surface_m=(float(measured_surface_m) if measured_surface_m is not None else None),
                    matched_obj_id=matched_obj_id,
                    kf_id=kf_id,
                    map_revision=snap_rev,
                )
                fp_meta: dict[str, Any] = {
                    **ref_receipt,
                    **det_receipt,
                    **ver.to_dict(),
                    "floor_footprint_accepted": True,
                    "hint": (
                        "Verified flat floor target via true 2D footprint intersection (measured far-edge depth retained separately)."
                        if measured_surface_m is not None
                        else "Verified flat floor target proximity via true 2D footprint intersection."
                    ),
                }
                if measured_surface_m is not None:
                    fp_meta["measured_surface_m"] = float(measured_surface_m)
                res = FinishCheckResult(
                    allowed=True,
                    reason=ver.reason,
                    metadata=fp_meta,
                )
                return self._finalize_gate_result(
                    res,
                    claim_key=claim_key,
                    evidence_version=ev_ver,
                    pose_cluster=pose_cluster,
                    distances=dists,
                )

            raw_surface_m = float(measured_surface_m)
            dists = self._build_distances_payload(
                mem_dists=mem_dists,
                ver=ver,
                det=surface_det,
                measured_surface_m=raw_surface_m,
                matched_obj_id=matched_obj_id,
                kf_id=kf_id,
                map_revision=snap_rev,
            )
            res = FinishCheckResult(
                allowed=True,
                reason=ver.reason,
                metadata={
                    **ref_receipt,
                    **det_receipt,
                    **ver.to_dict(),
                    "measured_surface_m": raw_surface_m,
                    "hint": "Verified target proximity within stop_radius.",
                },
            )
            return self._finalize_gate_result(
                res,
                claim_key=claim_key,
                evidence_version=ev_ver,
                pose_cluster=pose_cluster,
                distances=dists,
            )

        dists = self._build_distances_payload(
            mem_dists=mem_dists,
            ver=ver,
            det=best_det,
            matched_obj_id=matched_obj_id,
            kf_id=kf_id,
            map_revision=snap_rev,
        )
        res = FinishCheckResult(
            allowed=True,
            reason=ver.reason,
            metadata={
                **ref_receipt,
                **ver.to_dict(),
                "hint": "Verified target proximity within stop_radius.",
            },
        )
        return self._finalize_gate_result(
            res,
            claim_key=claim_key,
            evidence_version=ev_ver,
            pose_cluster=pose_cluster,
            distances=dists,
        )
