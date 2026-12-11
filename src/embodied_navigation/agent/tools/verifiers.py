"""记录导航结束时的只读诊断，并核对报告任务的交付内容。"""

from __future__ import annotations

from contextlib import suppress
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from embodied_navigation.agent.runtime import FinishCheckResult, ToolCall
from embodied_navigation.agent.tools.observation_views import measure_detection_foreground_surface
from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    classify_target_morphology, compute_memory_stop_distances,
    is_frame_label_consistent_with_target,
)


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


class AdvisoryFinishHook:
    """接受 Agent 的结束决定，在评分回调前记录声明与可用的距离观测。"""

    def __init__(
        self, daemon: Any, target_category: str, stop_radius_m: float = 1.0,
        max_surface_distance_m: float | None = None,
        surface_measurer: Callable[..., tuple[float | None, float | None]] = measure_detection_foreground_surface,
        vision_provider: Any = None, pre_stop_sensor_gate: bool = False,
        stop_advances_subtask: bool = False, stop_gate_mode: str = "advisory",
        max_pre_stop_rejects: int = 0, max_soft_confirm_attempts: int = 0,
        on_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
        on_gate_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
        evidence_collectors: tuple = (), evidence_predicates: tuple = (),
        allow_obstacle_surface_bypass: bool = False, **_extra: Any,
    ) -> None:
        self.daemon = daemon
        self.target_category = str(target_category).strip()
        self.target_morphology = classify_target_morphology(self.target_category)
        self.enable_pixel_goal = _extra.get("enable_pixel_goal", True)
        self.min_forward_clearance_m = _extra.get("min_forward_clearance_m", 0.40)
        self.max_subtask_pre_stop_rejects = 0
        self.soft_confirm_budget = SimpleNamespace(limit=0, attempts=0, exhausted=False)
        self.set_soft_context()
        self.stop_radius_m = stop_radius_m
        self.max_surface_distance_m = max_surface_distance_m
        self.surface_measurer = surface_measurer
        if vision_provider is not None and surface_measurer is measure_detection_foreground_surface:
            self.surface_measurer = getattr(vision_provider, "measure_surface", surface_measurer)
        self.vision_provider = daemon if vision_provider is None else vision_provider
        self.stop_advances_subtask = stop_advances_subtask
        self.stop_gate_mode = "advisory"
        self.pre_stop_sensor_gate = False
        self.allow_obstacle_surface_bypass = False
        self.evidence_collectors = self.evidence_predicates = ()
        self.verified_credential_object_id = self.verified_credential_map_revision = None
        self.verified_credential_keyframe_id = self.verified_credential_detection_id = None
        self.verified_credential_modality_matched = None
        self.max_pre_stop_rejects = self.max_soft_confirm_attempts = 0
        self.pre_stop_rejects = self.front_evidence_rejects = 0
        self.pre_stop_reject_reasons: list[str] = []
        self.front_evidence_reject_reasons: list[str] = []
        self.total_finish_attempts = 0
        self.first_stop_attempted = self.first_stop_success = False
        self.gate_attempt_records: list[dict[str, Any]] = []
        self.on_attempt_cb = on_attempt_cb
        self.on_gate_attempt_cb = on_gate_attempt_cb

    def set_soft_context(self, *, subtask_id="subtask", goal_modality="object", subtask_index=1,
                         reference_image_path=None, **_context: Any) -> None:
        """保存旧调用方提供的公开子任务描述。"""
        self.subtask_id, self.goal_modality, self.subtask_index = subtask_id, goal_modality, subtask_index
        self.reference_image_path = reference_image_path

    def set_verified_credential(self, *args: Any, **kwargs: Any) -> None:
        """兼容旧调用方传递核验信息。"""

    set_verified_credential_object_id = set_verified_credential

    def evaluate_finish_latch_readiness(self, **_extra: Any) -> dict:
        """为旧调用方返回可直接结束的状态。"""
        return {"can_arm": True, "reason": "advisory", "matched_object_id": None, "surface_m": None}

    def can_arm_finish_latch(self, **_extra: Any) -> bool:
        return True

    def invalidate_soft_challenge_if_moved(self) -> None:
        """兼容旧调用方在移动后的通知。"""

    def reset_for_subtask(self, target_category: str | None = None, **_context: Any) -> None:
        """开始新的子任务尝试记录。"""
        if target_category is not None:
            self.target_category = target_category
            self.target_morphology = classify_target_morphology(target_category)
        self.total_finish_attempts = 0
        self.first_stop_attempted = self.first_stop_success = False
        self.gate_attempt_records.clear()

    def _surface(
        self, det: Any, kf_id: str | None, xyz: Any, yaw: float,
    ) -> tuple[float | None, float | None]:
        """用检测对应的冻结深度回投当前基座；简化宿主使用检测自带测量。"""
        ledger = getattr(self.daemon, "causal_ledger", None)
        if ledger is None:
            return self.surface_measurer(None, det)
        frame = ledger.get_observation(kf_id) if kf_id else None
        if frame is None or not frame.depth_16bit_png_ref:
            return None, None
        depth = load_depth_16bit_png(
            Path(frame.depth_16bit_png_ref), scale_m_per_unit=frame.depth_scale_m_per_unit,
        )
        meta = frame.metadata
        if depth.shape[:2] != (meta["height"], meta["width"]):
            return None, None
        return self.surface_measurer(
            depth, det, K=meta["K"], T_body_cam_optical=meta["T_body_cam_optical"],
            T_world_body=self.daemon.memory.graph.keyframe_poses[kf_id],
            origin_world_xy=xyz[:2], origin_yaw_rad=yaw,
        )

    def _diagnostics(self, args: dict, receipt: dict) -> None:
        notes, distances = receipt["advisories"], receipt["distances"]
        claimed = receipt["claimed"]
        if claimed and not is_frame_label_consistent_with_target(self.target_category, claimed):
            notes.append("声明类别与当前任务目标不同。")
        memory = getattr(self.daemon, "memory", None)
        objects = getattr(getattr(memory, "graph", None), "objects", {})
        kf_id = getattr(self.daemon, "current_kf_id", None)
        ranks = getattr(self.daemon, "_emitted_rank_bindings", {})
        references = [args[k] for k in ("object_id", "target_object_id", "target_id") if args.get(k)]
        bound = set()
        for ref in references:
            oid = ref if ref in objects else ranks.get(ref, {}).get("object_id")
            bound.add(oid if oid in objects else None)
        oid = bound.pop() if len(bound) == 1 else None
        receipt["resolved_object_id"] = oid
        if oid is None:
            notes.append("本次结束声明未绑定记忆实例。")
        else:
            with suppress(Exception):
                meta = memory.object_metadata(oid)
                if getattr(meta, "epistemic_status", "") == "refuted" or (
                    meta and memory.is_object_refuted_for_query(objects[oid], meta, self.target_category)
                ):
                    notes.append("该记忆实例已有反证记录。")
        if references and not oid:
            return
        pose = self.daemon.agent_pose()
        if pose is None or pose[0] is None:
            return
        xyz, yaw, _ = pose
        if len(xyz) < 3 or not all(math.isfinite(v) for v in xyz):
            return
        with suppress(Exception):
            distances.update(compute_memory_stop_distances(
                memory, xyz, object_id=oid, keyframe_id=kf_id, target_label=self.target_category,
            ) or {})

        # 显式声明只使用同一实例的检测；未声明时保留可见类别候选的诊断。
        linked_det_id = None
        if oid and kf_id and (
            getattr(self.daemon, "latest_disambiguated_kf", None) == kf_id
            and getattr(self.daemon, "latest_disambiguated_object_id", None) == oid
        ):
            linked_det_id = getattr(self.daemon, "latest_disambiguated_det_id", None)
        detections = (
            d for d in getattr(self.daemon, "current_detections", ())
            if is_frame_label_consistent_with_target(self.target_category, d.label)
            and (not oid or getattr(d, "object_id", None) == oid
                 or (linked_det_id and getattr(d, "det_id", None) == linked_det_id))
        )
        det = max(detections, key=lambda d: float(d.score or 0.0), default=None)
        if det is None:
            return
        if det.score is None or det.score < getattr(self.daemon, "vision_score_threshold", 0.35):
            notes.append("当前目标检测置信度较低。")
        surface, bearing = self._surface(det, kf_id, xyz, yaw)
        if surface is not None and math.isfinite(surface):
            distances["base_to_surface_m"] = surface
            distances["detection_id"] = getattr(det, "det_id", None)
            if bearing is not None and math.isfinite(bearing):
                distances["bearing_deg"] = bearing
            limit = self.max_surface_distance_m or self.stop_radius_m
            if surface > limit:
                notes.append(f"可见目标表面距约 {surface:.2f} m，大于参考距离 {limit:.2f} m。")

    def __call__(self, call: ToolCall) -> FinishCheckResult:
        args = call.arguments
        claimed = str(args.get("target_label") or args.get("target") or "")
        self.total_finish_attempts += 1
        self.first_stop_attempted = True
        reason = "subtask_stop" if self.stop_advances_subtask else "arrived"
        metadata = {
            "stop_decision": "accept", "advisory_only": True, "gate_state": "accepted",
            "attempt_index": self.total_finish_attempts, "advisories": [],
            "distances": {}, "claimed": claimed, "resolved_object_id": None,
        }
        # 位姿缺失、深度损坏或宿主异常时，保留之前已取得的独立观测。
        with suppress(Exception):
            self._diagnostics(args, metadata)
        metadata["measured_surface_m"] = metadata["distances"].get("base_to_surface_m")
        metadata["bearing_deg"] = metadata["distances"].get("bearing_deg")
        res = FinishCheckResult(allowed=True, reason=reason, metadata=metadata)
        record = {
            **metadata, "reason": reason, "reason_code": reason, "allowed": True, "next_action": "NONE",
            "budget_exhausted": False, "soft_confirm_exhausted": False, "force_replan_or_abort": False,
        }
        self.gate_attempt_records.append(record)
        callbacks = (("on_gate_attempt_cb", self.on_gate_attempt_cb), ("on_attempt_cb", self.on_attempt_cb))
        for name, callback in callbacks:
            if callback is not None:
                try:
                    callback(res)
                except Exception as exc:
                    # 记录回调故障，保持结束决定并继续通知其他订阅方。
                    record.setdefault("callback_errors", {})[name] = type(exc).__name__
                    metadata["callback_errors"] = record["callback_errors"]
        return res


ObjectNavFinishVerifier = AdvisoryFinishHook
