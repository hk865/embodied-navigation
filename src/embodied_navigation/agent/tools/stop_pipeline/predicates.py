"""从声明和不可变证据生成发现，规则不读取运行时或改变挑战状态。"""

from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    confusable_sets_for_target, is_confusable_label, label_morphology_match,
)

from .collectors import strongest_per_label
from .types import Finding, Severity

HARD_REFERENCE_ERRORS = frozenset({
    "target_reference_drifted_or_reassigned", "conflicting_target_references",
    "unknown_target_object_id", "target_object_refuted",
})


def reference_findings(claim, bundle):
    if claim.reference_error:
        hard = claim.reference_error in HARD_REFERENCE_ERRORS
        return (Finding(claim.reference_error if hard else "target_reference_mismatch",
                        Severity.HARD_PROTOCOL if hard else Severity.SOFT_RISK,
                        {"message": claim.hint, "reason": claim.reference_error}),)
    return ()


def memory_findings(claim, bundle):
    memory = bundle.get("memory_evidence")
    if memory.get("refuted"):
        yield Finding("target_object_refuted", Severity.HARD_PROTOCOL, {"message": "声明的目标实例已被反证。"})
    if claim.object_id and not memory["present"]:
        yield Finding("unknown_target_object_id", Severity.HARD_PROTOCOL, {"message": "绑定实例已从记忆中移除。"})
    if memory["verification_error"]:
        yield risk("target_not_verified_in_current_frame", memory["hint"] or "当前帧记忆核验未通过。",
                   reason=memory["verification_error"])
    if memory["from_prior_subtask"]:
        yield risk("cross_subtask_carryover", "请重新核对共享记忆中的实例。",
                   from_prior_subtask=memory["from_prior_subtask"], source_subtask_id=memory["source_subtask_id"])


def risk(code, message, **metrics):
    return Finding(code, Severity.SOFT_RISK, {"message": message, **metrics})


def modality_findings(claim, bundle):
    modality = bundle.get("modality")["goal_modality"]
    if modality in ("image", "description"):
        yield risk("modality_visual_check", "请将当前观测与任务参考目标核对。", goal_modality=modality)


def label_findings(claim, bundle):
    label = claim.claim.target_label
    if label:
        target_norm, conf_set, competing = confusable_sets_for_target(claim.target_label)
        if not label_morphology_match(claim.target_label, label) or is_confusable_label(
            claim.target_label, label, target_norm=target_norm, conf_set=conf_set, competing_labels=competing,
        ):
            yield risk("target_label_mismatch", "声明标签与任务目标不一致。",
                       claimed_label=label, expected_label=claim.target_label)


def detection_findings(claim, bundle):
    data = bundle.get("detection_evidence")
    score = data["target_score"]
    if not data["target_detected"]:
        yield risk("not_detected_in_current_frame", "当前帧没有通过实例绑定与质量门的目标检测。")
    elif score is None or score < data["min_required"]:
        yield risk("low_confidence_detection", "缺少达到门槛的目标分数。", score=score, min_required=data["min_required"])
    for label, competitor in strongest_per_label(data["competitors"]).items():
        yield risk("confusable_or_competing_class", f"当前检测存在竞争标签 {label!r}。",
                   target_score=score, competing_label=label, competing_score=competitor)


def geometry_findings(claim, bundle):
    item = next(item for item in bundle.items if item.kind == "geometry_evidence")
    geo = item.payload
    if not item.kf_id:
        yield risk("missing_current_keyframe", "缺少当前前视关键帧。")
    if geo["measurement_error"]:
        yield risk("unmeasurable_surface_distance", "当前目标前景深度不可测。", reason=geo["measurement_error"])
    clearance = geo["forward_clearance_m"]
    if (clearance is not None and clearance < geo["min_clearance_m"]
            and (geo["surface_distance_m"] is None or geo["surface_distance_m"] > clearance + 0.25)):
        yield risk("obstacle_ahead", "前方净空不足。", obstacle_distance_m=clearance, min_clearance_m=geo["min_clearance_m"])
    if geo["memory_distance_m"] is None:
        yield risk("distance_unverified", "缺少可核验的记忆距离。")
    for key in ("surface_distance_m", "memory_distance_m"):
        if geo[key] is not None and geo[key] > geo["stop_radius_m"]:
            yield risk("distance_above_stop_radius", "目标距离大于停靠半径。",
                       **{key: geo[key]}, stop_radius_m=geo["stop_radius_m"])
            break


RISK_PREDICATES = (memory_findings, label_findings, modality_findings, detection_findings, geometry_findings)


def evaluate_predicates(claim, bundle, predicates):
    """组合彼此独立的发现，优先报告硬错误并保留所有风险。"""
    findings = []
    for predicate in predicates:
        result = predicate(claim, bundle)
        if isinstance(result, Finding):
            findings.append(result)
        else:
            findings.extend(result)
    return sorted(findings, key=lambda finding: finding.severity != Severity.HARD_PROTOCOL)
