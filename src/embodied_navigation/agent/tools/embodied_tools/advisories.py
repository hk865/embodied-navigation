"""从当前工具回执生成停靠前的只读提醒。"""

from __future__ import annotations

import math
from typing import Any, Collection, Mapping

from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    is_confusable_label,
    is_frame_label_consistent_with_target,
)


def _measurement(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return float(value)
    return None


def _vision_reminders(target: str, detections: list, radius: float | None) -> list[str]:
    """选取最强竞争标签与最近的匹配检测，沿用实例分割的前景测距。"""
    competitor = None
    nearest = None
    for detection in detections:
        if not isinstance(detection, Mapping):
            continue
        label = detection.get("label")
        if not isinstance(label, str):
            continue
        scores = detection.get("candidate_scores")
        alternatives = list(scores.items()) if isinstance(scores, Mapping) else []
        alternatives.append((label, detection.get("score")))
        for name, raw_score in alternatives:
            score = _measurement(raw_score)
            if (isinstance(name, str) and score is not None and score >= 0.35
                    and is_confusable_label(target, name)):
                if competitor is None or score > competitor[1]:
                    competitor = (name, score)
        if is_frame_label_consistent_with_target(target, label):
            distance = _measurement(detection.get("candidate_surface_distance_m"))
            if distance is None:
                distance = _measurement(detection.get("surface_dist_m"))
            if distance is not None and (nearest is None or distance < nearest):
                nearest = distance

    reminders = []
    if competitor is not None:
        name, score = competitor
        reminders.append(f"检测到竞争类别 {name[:48]}({score:.2f})，请结合外观/参考特征区分后再结束。")
    if nearest is not None and radius is not None and nearest > radius:
        reminders.append(
            f"当前测量距目标约 {nearest:.2f}m（大于停靠阈值 {radius:.2f}m），建议继续靠近再调用 finish_task。"
        )
    return reminders


def _object_distance(candidate: Mapping[str, Any]) -> float | None:
    surface = _measurement(candidate.get("candidate_surface_distance_m"))
    return surface if surface is not None else _measurement(candidate.get("anchor_distance_m"))


def build_reminders(
    tool_name: str,
    target_label: str,
    payload: Mapping[str, Any],
    *,
    stop_radius_m: float = 1.0,
    prior_object_ids: Collection[str] = (),
    enable_pixel_goal: bool = True,
) -> list[str]:
    """只读取已交付的检测和已关联对象，缺少依据时省略提醒。"""
    if not target_label:
        return []
    if tool_name == "inspect_vision":
        return _vision_reminders(target_label, payload.get("detections") or [], _measurement(stop_radius_m))
    if tool_name not in ("navigate_to", "goto_pixel", "maneuver"):
        return []

    object_id = payload.get("resolved_object_id")
    candidate = None
    distance = _object_distance(payload) if object_id else None
    for row in payload.get("candidates") or payload.get("available_candidates") or ():
        if not isinstance(row, Mapping) or not row.get("object_id"):
            continue
        if object_id:
            if row["object_id"] == object_id:
                candidate = row
                if distance is None:
                    distance = _object_distance(row)
                break
        elif is_frame_label_consistent_with_target(target_label, row.get("label")):
            row_distance = _object_distance(row)
            if candidate is None or (row_distance is not None and (distance is None or row_distance < distance)):
                candidate, distance = row, row_distance

    if candidate is None and not object_id:
        distances = (
            _object_distance(det)
            for det in payload.get("detections") or ()
            if isinstance(det, Mapping) and is_frame_label_consistent_with_target(target_label, det.get("label"))
        )
        distance = min((d for d in distances if d is not None), default=None)

    associated = candidate or payload
    resolved_label = payload.get("resolved_target_label") or associated.get("label")
    if object_id and resolved_label and not is_frame_label_consistent_with_target(target_label, resolved_label):
        distance = None
    reminders = []
    if distance is not None and 0.25 < distance <= 1.0:
        tools = "query_pixel_3d / goto_pixel / maneuver" if enable_pixel_goal else "navigate_to / maneuver"
        reminders.append(
            f"距候选目标约 {distance:.2f}m（>0.25m），若需精细视点请继续用 {tools} 贴近后再调用 finish_task。"
        )
    if associated.get("from_prior_subtask") or (object_id or associated.get("object_id")) in prior_object_ids:
        reminders.append("该候选来自上一子任务历史记忆，请在当前视角核对确认后再结束。")
    return reminders


def layout_reminders(payload: Mapping[str, Any]) -> list[str]:
    """将门后未知和边界接触的不确定性附在已返回的几何证据上。"""
    notes = []
    if payload.get("reason") == "far_side_unknown" or any(
        door.get("to_room") is None for door in payload.get("doors", ())
    ):
        notes.append("门后仍缺观测。可到近侧观察点补测远侧支撑。")
    if any(row.get("certainty") != "confirmed" for row in payload.get("relations", ())):
        notes.append("部分空间关系接近测量边界，可结合新视角复核。")
    return notes
