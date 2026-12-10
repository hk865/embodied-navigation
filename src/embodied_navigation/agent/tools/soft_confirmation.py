"""多观测证据包与二次确认软门禁，仅由 ObjectNavFinishVerifier 在显式模式下调用。"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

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
        meta = {
            **(receipt or {}),
            "hint": hint,
            "stop_decision": "reject",
            "gate_state": "protocol_reject",
            "reason_code": reason,
            "attempt_index": self.total_finish_attempts,
            "needs_confirmation": False,
            "reject_exhausted": False,
            "force_replan_or_abort": False,
            "budget_exhausted": False,
            "next_action": "REACQUIRE_TARGET",
        }
        res = FinishCheckResult(allowed=False, reason=reason, metadata=meta)
        self._record_attempt_accounting(res)
        if self.on_attempt_cb is not None and not self.stop_advances_subtask:
            self.on_attempt_cb(res)
        return res

    def _soft_target_object_id(self, explicit_obj_id: str | None) -> str | None:
        """选择当前声明所指实例，仅用于证据展示和令牌绑定。"""
        if explicit_obj_id:
            return explicit_obj_id
        cred_oid = self.verified_credential_object_id
        if cred_oid:
            return cred_oid
        for det in list(getattr(self.daemon, "current_detections", ()) or ()):
            oid = str(getattr(det, "object_id", "") or "").strip()
            if oid and label_morphology_match(self.target_category, str(getattr(det, "label", ""))):
                return oid
        candidates_fn = getattr(self.daemon, "current_candidates", None)
        if callable(candidates_fn):
            for cand in candidates_fn(self.target_category) or ():
                if isinstance(cand, dict) and str(cand.get("object_id") or "").strip():
                    return str(cand["object_id"]).strip()
        return None

    def _soft_challenge_is_valid(
        self, *, claimed_target_key: str, object_id: str | None, robot_xyz: Any
    ) -> bool:
        """复核挑战身份、位移和目标反证状态，视角与地图修订变化不影响有效性。"""
        challenge = self._soft_challenge
        if not challenge:
            return False
        if challenge["subtask_id"] != self.subtask_id or challenge["claimed_target_key"] != claimed_target_key:
            return False
        if object_id is not None and challenge.get("object_id") not in (None, object_id):
            return False
        origin = self._safe_xyz(challenge.get("robot_xyz"))
        current = self._safe_xyz(robot_xyz)
        if origin is None or current is None or math.dist(origin, current) > 0.75:
            return False
        challenge_oid = challenge.get("object_id")
        if challenge_oid and self._soft_object_refuted(str(challenge_oid)):
            return False
        if challenge_oid and str(challenge_oid) not in self._memory_objects():
            return False
        return True

    def invalidate_soft_challenge_if_moved(self) -> None:
        """在每次工具执行后检查位移，即使离开后又返回原点也使旧挑战失效。"""
        challenge = self._soft_challenge
        if not challenge:
            return
        robot_xyz, _, _ = self.daemon.agent_pose()
        if not self._soft_challenge_is_valid(
            claimed_target_key=str(challenge["claimed_target_key"]),
            object_id=challenge.get("object_id"), robot_xyz=robot_xyz,
        ):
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
        bundle: dict[str, Any] | None = None,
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
        }
        if bundle is not None:
            meta["observation_bundle"] = bundle
        res = FinishCheckResult(
            allowed=True, reason="subtask_stop" if self.stop_advances_subtask else "soft_confirmed_stop", metadata=meta
        )
        self._soft_challenge = None
        self._record_attempt_accounting(res)
        if self.on_attempt_cb is not None:
            self.on_attempt_cb(res)
        return res

    @staticmethod
    def _soft_detection_payload(det: Any) -> dict[str, Any]:
        """输出本帧真实检测分数与竞争分，不把缺失值伪造为零。"""
        payload: dict[str, Any] = {
            "label": str(getattr(det, "label", "") or ""),
            "score": float(getattr(det, "score", 0.0) or 0.0),
        }
        det_id = getattr(det, "det_id", None)
        if det_id:
            payload["detection_id"] = str(det_id)
        oid = getattr(det, "object_id", None)
        if oid:
            payload["object_id"] = str(oid)
        box = getattr(det, "box_xyxy", None)
        if box is not None:
            payload["box_xyxy"] = [int(round(float(v))) for v in box]
        scores = getattr(det, "candidate_scores", None) or {}
        payload["candidate_scores"] = {str(k): float(v) for k, v in scores.items()}
        surface = getattr(det, "surface_distance_m", None)
        if surface is not None:
            payload["surface_distance_m"] = float(surface)
        return payload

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
            stem = hashlib.sha256(str(getattr(det, "det_id", "") or box).encode()).hexdigest()[:12]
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
                if (getattr(self.daemon, "vision_has_seg", False) and getattr(self.daemon, "vision_backend", None) == "sam3")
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

    def _soft_handler(self, call: ToolCall) -> FinishCheckResult:
        """执行多观测证据软门禁：协议错误硬拒，其余风险交给 Agent 核对后二次确认。"""
        robot_mem, yaw_rad, _ = self.daemon.agent_pose()
        kf_id = self.daemon.current_kf_id
        ref_check = self._resolve_explicit_instance_reference(call)
        receipt = dict(ref_check.get("receipt") or {})
        if not ref_check["ok"]:
            reason = str(ref_check["reason"])
            if reason in self._soft_hard_reasons():
                return self._soft_reject_protocol(call, reason, str(ref_check["hint"]), receipt)
        explicit_obj_id = ref_check.get("resolved_object_id") or receipt.get("resolved_object_id")
        object_id = explicit_obj_id or self.verified_credential_object_id
        if object_id:
            if self._soft_object_refuted(object_id):
                return self._soft_reject_protocol(
                    call, "target_object_refuted",
                    f"STOP rejected: target object {object_id!r} has been explicitly refuted.", receipt,
                )
            active_ok, active_reason, active_hint = self._check_object_active_for_stop(object_id, check_stale=False)
            if not active_ok and active_reason in self._soft_hard_reasons():
                return self._soft_reject_protocol(call, active_reason, active_hint, receipt)

        confirm = call.arguments.get("confirm") is True
        supplied_token = str(call.arguments.get("confirmation_token") or "").strip()
        challenge = self._soft_challenge
        token_matches = bool(
            supplied_token and challenge and supplied_token == challenge.get("confirmation_token")
        )
        # 第二次调用允许只回传确认参数；从当前挑战恢复实例，避免退化成类别键而误判令牌失效。
        if not object_id and challenge and (confirm or token_matches):
            object_id = challenge.get("object_id")
        claimed_target_key = str(object_id or self._normalized_target_key())
        challenge_valid = self._soft_challenge_is_valid(
            claimed_target_key=claimed_target_key, object_id=object_id, robot_xyz=robot_mem
        )
        if confirm and challenge_valid and object_id is not None and (token_matches or not supplied_token):
            ver, snapshot = self._soft_memory_claim(object_id=object_id, robot_mem=robot_mem, kf_id=kf_id)
            if object_id and self._soft_object_refuted(object_id):
                return self._soft_reject_protocol(
                    call, "target_object_refuted",
                    f"STOP rejected: target object {object_id!r} has been explicitly refuted.", receipt,
                )
            distances = self._build_distances_payload(
                mem_dists=snapshot.get("distances"), ver=ver, matched_obj_id=object_id, kf_id=kf_id,
                map_revision=snapshot.get("map_revision"),
            )
            return self._soft_accept(
                call, claim_key=claimed_target_key, object_id=object_id, distances=distances,
                confirmed_after_evidence=True,
            )
        if challenge and not challenge_valid:
            self._soft_challenge = None
            self._soft_repeat_prompts = 0

        ver, snapshot = self._soft_memory_claim(object_id=object_id, robot_mem=robot_mem, kf_id=kf_id)
        if not object_id:
            object_id = getattr(ver, "matched_object_id", None) if ver is not None else None
            object_id = str(object_id) if object_id else None
        object_id = object_id or self._soft_target_object_id(None)
        claimed_target_key = str(object_id or self._normalized_target_key())
        if object_id and self._soft_object_refuted(object_id):
            return self._soft_reject_protocol(
                call, "target_object_refuted",
                f"STOP rejected: target object {object_id!r} has been explicitly refuted.", receipt,
            )
        distances = self._build_distances_payload(
            mem_dists=snapshot.get("distances"), ver=ver, matched_obj_id=object_id, kf_id=kf_id,
            map_revision=snapshot.get("map_revision"),
        )
        all_dets = sorted(
            list(getattr(self.daemon, "current_detections", ()) or ()),
            key=lambda det: float(getattr(det, "score", 0.0) or 0.0), reverse=True,
        )
        clean_dets, rejected_dets = self._evaluate_candidate_detections(
            obj_id=object_id, kf_id=kf_id, robot_mem=robot_mem, yaw_rad=yaw_rad, max_surface_filter_m=None,
        )
        target_det = max(clean_dets, key=lambda det: float(getattr(det, "score", 0.0))) if clean_dets else None
        warnings: list[dict[str, Any]] = []

        def warn(code: str, message: str, **data: Any) -> None:
            """追加结构化风险告警，保留可供 Agent 复核的实测值。"""
            warnings.append({"code": code, "message": message, **data})

        target_norm, conf_set, competing_labels = self._confusable_sets()
        claimed_label = call.arguments.get("target_label")
        if isinstance(claimed_label, str) and claimed_label.strip():
            claimed_ok = label_morphology_match(self.target_category, claimed_label) and not self._is_confusable_label(
                claimed_label,
                target_norm=target_norm, conf_set=conf_set, competing_labels=competing_labels,
            )
            if not claimed_ok:
                warn(
                    "target_label_mismatch",
                    f"声明标签 {claimed_label!r} 与目标 {self.target_category!r} 不一致，请核对证据。",
                    claimed_label=claimed_label, expected_label=self.target_category,
                )
        node = self._memory_objects().get(object_id) if object_id else None
        if node is None:
            warn("target_not_verified_in_memory", "当前声明所指对象没有已核验的记忆信念，不能直接放行。")
        if ver is not None and not getattr(ver, "allowed", False):
            memory_reason = getattr(ver, "reason", "unknown")
            warn(
                "target_not_verified_in_current_frame",
                str(getattr(ver, "hint", "") or f"记忆核验未通过：{memory_reason}。"),
                reason=memory_reason,
            )
        meta_map = getattr(self.daemon.memory, "_object_meta", None)
        obj_meta = meta_map.get(object_id) if object_id and isinstance(meta_map, dict) else None
        source_subtask = next(
            (getattr(obj, "subtask_id", None) for obj in (node, obj_meta) if getattr(obj, "subtask_id", None)),
            None,
        )
        from_prior = bool(source_subtask and str(source_subtask) != self.subtask_id)
        if from_prior or (self.subtask_index > 1 and object_id):
            warn(
                "cross_subtask_carryover",
                "目标信念来自此前子任务或共享记忆，必须重新核对当前目标实例。",
                from_prior_subtask=from_prior, source_subtask_id=source_subtask,
            )
        if self.goal_modality in ("image", "description"):
            warn(
                "modality_visual_check",
                f"当前为 {self.goal_modality} 模态，请将当前观测与任务参考目标仔细核对。",
                goal_modality=self.goal_modality,
            )
        if not ref_check["ok"] and str(ref_check["reason"]) not in self._soft_hard_reasons():
            warn("target_reference_mismatch", str(ref_check["hint"]), reason=ref_check["reason"])
        if not kf_id:
            warn("missing_current_keyframe", "当前没有有效前视关键帧，不能确认目标身份。")
        if target_det is None:
            warn("not_detected_in_current_frame", "当前帧没有通过实例绑定与质量门的目标检测。")
        elif float(getattr(target_det, "score", 0.0)) < self._min_target_score():
            score = float(getattr(target_det, "score", 0.0))
            warn(
                "low_confidence_detection",
                f"目标检测置信度 {score:.2f} 低于阈值 {self._min_target_score():.2f}。",
                score=score, min_required=self._min_target_score(),
            )
        for det, confusable in rejected_dets:
            score = float(getattr(det, "score", 0.0))
            target_score = float(getattr(target_det, "score", score) if target_det else score)
            warn(
                "confusable_or_competing_class",
                f"{confusable}({score:.2f}) vs {self.target_category}({target_score:.2f})",
                target_score=target_score, competing_label=confusable, competing_score=score,
            )
        for det in all_dets[:5]:
            det_score = float(getattr(det, "score", 0.0))
            for label, raw_score in (getattr(det, "candidate_scores", None) or {}).items():
                label_norm = str(label).strip().lower()
                score = float(raw_score)
                if score < det_score - 0.08:
                    continue
                if self._is_confusable_label(
                    label_norm, target_norm=target_norm, conf_set=conf_set, competing_labels=competing_labels
                ):
                    warn(
                        "confusable_or_competing_class",
                        f"{label_norm}({score:.2f}) vs {self.target_category}({det_score:.2f})",
                        target_score=det_score, competing_label=label_norm,
                        competing_score=score,
                    )

        surface_m = distances.get("base_to_surface_m")
        obstacle_m: float | None = None
        sweep: dict[str, Any] | None = None
        if target_det is not None and kf_id:
            surf_eval = self._evaluate_surface_distance_readonly(
                surface_det=target_det, kf_id=kf_id, robot_mem=robot_mem, yaw_rad=yaw_rad,
                hard_limit_m=self.stop_radius_m,
            )
            measured = surf_eval.get("measured_surface_m")
            if measured is not None:
                surface_m = float(measured)
                distances["base_to_surface_m"] = round(surface_m, 3)
                distances["surface_distance_source"] = "foreground_depth"
            sweep = surf_eval.get("sweep")
            obstacle_m = surf_eval.get("obstacle_m")
            if not surf_eval.get("ok") and measured is None:
                warn(
                    "unmeasurable_surface_distance", str(surf_eval.get("reason") or "前景深度不可测。"),
                    reason=surf_eval.get("reason"),
                )
            clearance = sweep.get("verified_free_m") if isinstance(sweep, dict) else None
            if clearance is not None and float(clearance) < self.min_forward_clearance_m:
                obstacle_m = float(clearance)
                warn(
                    "obstacle_ahead",
                    f"前方净空 {float(clearance):.2f}m 低于安全阈值 {self.min_forward_clearance_m:.2f}m。",
                    obstacle_distance_m=float(clearance), min_clearance_m=self.min_forward_clearance_m,
                )
        memory_values = [
            float(distances[key]) for key in (
                "base_to_footprint_2d_m", "base_to_horizontal_2d_m", "base_to_anchor_3d_m"
            ) if distances.get(key) is not None
        ]
        memory_distance = min(memory_values) if memory_values else None
        near_values = memory_values + ([float(surface_m)] if surface_m is not None else [])
        if memory_distance is None:
            warn("distance_unverified", "当前没有可核验的前景、记忆质心或测地距离，不能直接放行。")
        if surface_m is not None and surface_m > self.stop_radius_m:
            warn(
                "distance_above_stop_radius",
                f"实测前景表面距离 {surface_m:.2f}m 大于停靠半径 {self.stop_radius_m:.2f}m。",
                surface_distance_m=round(surface_m, 3), stop_radius_m=self.stop_radius_m,
            )
        elif memory_distance is not None and memory_distance > self.stop_radius_m:
            warn(
                "distance_above_stop_radius",
                f"记忆距离 {memory_distance:.2f}m 大于停靠半径 {self.stop_radius_m:.2f}m。",
                memory_distance_m=round(memory_distance, 3), stop_radius_m=self.stop_radius_m,
            )

        front_path = getattr(self.daemon, "current_raw_rgb_path", None) or getattr(
            self.daemon, "current_vis_rgb_path", None
        )
        front_rgb_path = str(front_path) if front_path else None
        crop_det = target_det or next((
            det for det in all_dets
            if label_morphology_match(self.target_category, str(getattr(det, "label", "")))
        ), None)
        crop_path = self._soft_target_crop(crop_det, front_rgb_path)
        reference_path = self.reference_image_path or getattr(self.daemon, "soft_reference_image_path", None)
        status = str(getattr(obj_meta, "epistemic_status", "") or getattr(node, "status", "") or "unknown")
        room_id = getattr(node, "room_id", None) or getattr(self.daemon, "current_zone_id", None)
        graph = getattr(self.daemon.memory, "graph", None)
        room = getattr(graph, "rooms", {}).get(room_id) if room_id else None
        floor_for_object = getattr(self.daemon.memory, "_floor_for_object", None)
        floor_id = (
            floor_for_object(node) if node is not None and callable(floor_for_object)
            else getattr(room, "floor_id", None)
        )
        bundle = {
            "visual_evidence": {
                "front_rgb_path": front_rgb_path,
                "target_crop_path": crop_path,
                "reference_image_path": reference_path,
            },
            "detection_evidence": {
                "detections": [self._soft_detection_payload(det) for det in all_dets[:5]],
                "candidate_scores": (
                    {str(k): float(v) for k, v in (getattr(crop_det, "candidate_scores", None) or {}).items()}
                    if crop_det is not None else {}
                ),
                "confusable_warnings": [w for w in warnings if w["code"] == "confusable_or_competing_class"],
            },
            "geometry_evidence": {
                "surface_distance_m": surface_m,
                "surface_distance_source": distances.get("surface_distance_source", "detection_cache"),
                "memory_distance_m": memory_distance,
                "geodesic_distance_m": snapshot.get("geodesic_distance_m", distances.get("geodesic_distance_m")),
                "obstacle_distance_m": obstacle_m,
                "forward_clearance_m": sweep.get("verified_free_m") if isinstance(sweep, dict) else None,
                "floor_id": floor_id or getattr(self.daemon, "current_floor_id", None),
                "room_id": room_id,
                "room_label": getattr(room, "alias", None) or getattr(self.daemon, "current_zone_label", None),
                "robot_xyz": [float(v) for v in robot_mem],
                "distances": distances,
            },
            "memory_evidence": {
                "object_id": object_id,
                "label": str(getattr(node, "label", "") or self.target_category),
                "from_prior_subtask": from_prior,
                "source_subtask_id": source_subtask,
                "belief_status": status,
                "map_revision": snapshot.get("map_revision", self._map_revision()),
                "target_key": claimed_target_key,
            },
        }
        if not warnings:
            return self._soft_accept(
                call, claim_key=claimed_target_key, object_id=object_id, distances=distances,
                confirmed_after_evidence=False, bundle=bundle,
            )

        challenge = self._soft_challenge
        if challenge is None or challenge.get("claimed_target_key") != claimed_target_key:
            origin = tuple(float(v) for v in robot_mem)
            # 确定性递增挑战代次区分离开后返回原点的旧令牌，不引入随机数或环境状态。
            self._soft_challenge_generation += 1
            token_payload = (
                f"{self.subtask_id}\0{claimed_target_key}\0{origin}\0{self._soft_challenge_generation}"
            )
            confirmation_token = hashlib.sha256(token_payload.encode("utf-8")).hexdigest()[:24]
            challenge = {
                "subtask_id": self.subtask_id,
                "claimed_target_key": claimed_target_key,
                "object_id": object_id,
                "robot_xyz": origin,
                "confirmation_token": confirmation_token,
            }
            self._soft_challenge = challenge
            self._soft_repeat_prompts = 0
        else:
            self._soft_repeat_prompts += 1
        guidance = (
            "请核对 observation_bundle 中的当前 RGB、目标裁切、参考图、检测竞争分与实测距离。"
            "若认错物体或距离过远，先移动靠近或继续探索纠偏；若确认目标正确且已到达，"
            "立即携带 confirm=True 与 confirmation_token 再次调用 finish_task。"
        )
        if self._soft_repeat_prompts > 2:
            guidance += " 已重复返回同一挑战，请原样回传 confirmation_token，不要遗漏 confirm=True。"
        if confirm and not challenge_valid:
            guidance += " 上一次 confirmation_token 已失效，请使用本次签发的新令牌。"
        elif confirm and supplied_token and not token_matches:
            guidance += " 提供的 confirmation_token 与当前挑战不匹配，请原样回传本次令牌。"
        self.total_finish_attempts += 1
        meta = {
            **receipt,
            "needs_confirmation": True,
            "confirmation_token": challenge["confirmation_token"],
            "warnings": warnings,
            "warning_codes": [w["code"] for w in warnings],
            "observation_bundle": bundle,
            "guidance": guidance,
            "hint": guidance,
            "stop_decision": "reject",
            "gate_state": "needs_confirmation",
            "reason_code": "soft_confirmation_required",
            "attempt_index": self.total_finish_attempts,
            "claim_key": claimed_target_key,
            "distances": distances,
            "reject_exhausted": False,
            "force_replan_or_abort": False,
            "budget_exhausted": False,
            "next_action": "REVIEW_EVIDENCE_THEN_CONFIRM",
        }
        res = FinishCheckResult(allowed=False, reason="soft_confirmation_required", metadata=meta)
        self._record_attempt_accounting(res)
        if self.on_attempt_cb is not None and not self.stop_advances_subtask:
            self.on_attempt_cb(res)
        return res
