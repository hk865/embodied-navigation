"""只读表面与凭据复核工具集：无副作用的活性判定、检测绑定与表面深度复测。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools.capture_observation import capture_sensor_poses
from embodied_navigation.agent.tools.observation_views import (
    SURROUND_VIEW_SPECS,
    measure_detection_foreground_surface,
)
from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.retrieval import (
    compute_stop_distances,
    is_frame_label_consistent_with_target,
    label_morphology_match,
)


_COORDINATE_DRIFT_REJECT_M = 1.0


_OWNERSHIP_AMBIGUITY_MARGIN_M = 0.15


_REACQUIRE_REASONS: frozenset[str] = frozenset(
    {
        "missing_current_keyframe",
        "no_matching_target_in_memory",
        "unverified_self_reported_evidence",
        "target_evidence_stale",
        "target_object_refuted",
        "confusable_class_override",
        "corrupt_frozen_depth_for_surface_gate",
        "stale_current_keyframe_for_surface_gate",
        "unknown_target_object_id",
        "conflicting_target_references",
        "target_reference_drifted_or_reassigned",
        "target_object_label_mismatch",
        "target_surface_unreachable_behind_obstacle",
        "credential_object_mismatch",
        "credential_evidence_stale",
        "snapshot_revision_conflict",
    }
)


def _quantize_pose_cluster(robot_xyz: Any) -> tuple[int, int, int] | None:
    """将机器人三维位姿量化为 0.5m 水平网格 + 1.0m 垂直层簇，用于按证据状态追踪重复拒停。"""
    if robot_xyz is None:
        return None
    try:
        x, y, z = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
        return (int(round(x / 0.5)), int(round(y / 0.5)), int(round(z / 1.0)))
    except (TypeError, ValueError, IndexError):
        return None


def _safe_xyz_tuple(raw: Any) -> tuple[float, float, float] | None:
    """安全解析有限三维坐标，失败返回 None。"""
    if raw is None or isinstance(raw, (str, bytes)):
        return None
    try:
        if len(raw) < 3:
            return None
        x, y, z = float(raw[0]), float(raw[1]), float(raw[2])
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            return (x, y, z)
    except (TypeError, ValueError):
        return None
    return None


class ReadOnlySurfaceCheckMixin:
    """汇集只读无副作用的活性、凭据、检测绑定与表面深度复测判定，供 ObjectNavFinishVerifier 复用。"""

    def _check_object_active_for_stop(
        self,
        obj_id: str,
        *,
        check_stale: bool = True,
        expected_map_revision: int | None = None,
    ) -> tuple[bool, str, str]:
        """在触发正式 STOP 回调前复核记忆对象的存在性（含空图必拒）、标签一致性、反证状态、新鲜度与签发修订。"""
        mem = getattr(self.daemon, "memory", None)
        graph = getattr(mem, "graph", None)
        objs = getattr(graph, "objects", None)
        # 仅当测试替身完全不含图对象字典时跳过图查找；一旦图对象表存在（即便为空字典），指定对象缺失必须拒停。
        if not isinstance(objs, dict):
            return True, "", ""
        node = objs.get(obj_id)
        if node is None:
            return (
                False,
                "unknown_target_object_id",
                f"STOP rejected: target object '{obj_id}' does not exist in memory.",
            )
        node_lbl = str(getattr(node, "label", "") or "")
        if not is_frame_label_consistent_with_target(self.target_category, node_lbl):
            return (
                False,
                "target_object_label_mismatch",
                f"STOP rejected: object '{obj_id}' has label '{node_lbl}', which does not match '{self.target_category}'.",
            )
        meta_map = getattr(mem, "_object_meta", None)
        meta = meta_map.get(obj_id) if isinstance(meta_map, dict) else None
        if meta is not None:
            refuted_fn = getattr(mem, "_is_object_refuted_for_query", None)
            is_refuted = bool(callable(refuted_fn) and refuted_fn(node, meta, self.target_category))
            if not is_refuted and str(getattr(meta, "epistemic_status", "") or "").strip().lower() == "refuted":
                is_refuted = True
            if is_refuted:
                return (
                    False,
                    "target_object_refuted",
                    f"STOP rejected: target object '{obj_id}' has been refuted for '{self.target_category}'.",
                )
            if check_stale and bool(getattr(meta, "stale", False)):
                return (
                    False,
                    "target_evidence_stale",
                    f"STOP rejected: target object '{obj_id}' is stale and requires fresh re-verification.",
                )
        cred_rev = (
            expected_map_revision
            if expected_map_revision is not None
            else (
                self.verified_credential_map_revision
                if obj_id == self.verified_credential_object_id
                else None
            )
        )
        if cred_rev is not None:
            cur_rev = self._map_revision()
            obj_rev = getattr(meta, "map_revision", None) if meta is not None else None
            if cur_rev != cred_rev or (
                isinstance(obj_rev, (int, np.integer))
                and not isinstance(obj_rev, bool)
                and int(obj_rev) > cred_rev
            ):
                return (
                    False,
                    "credential_evidence_stale",
                    (
                        f"STOP rejected: memory revision changed since credential issuance for '{obj_id}' "
                        f"(issued_rev={cred_rev}, current_rev={cur_rev}, object_rev={obj_rev}). Re-verify before stopping."
                    ),
                )
        return True, "", ""

    def _check_verified_credential_for_stop(
        self,
        *,
        final_obj_id: str | None,
        kf_id: Any,
        snap_rev: int,
        robot_mem: Any,
        yaw_rad: float,
        cred_oid: str | None = None,
        cred_kf: str | None = None,
        cred_rev: int | None = None,
        cred_det_id: str | None = None,
        cred_modality_matched: bool | None = None,
    ) -> tuple[bool, str, str, dict[str, Any]]:
        """正式门、旁路门与只读 finish_latch 共用的完整凭据终检：核对对象、帧、修订、检测归属与模态结论。"""
        meta_out: dict[str, Any] = {}
        if cred_oid is not None:
            meta_out["verified_credential_object_id"] = cred_oid
        if cred_kf is not None and str(kf_id or "") != cred_kf:
            meta_out["verified_credential_keyframe_id"] = cred_kf
            meta_out["current_keyframe_id"] = kf_id
            return (
                False,
                "credential_evidence_stale",
                (
                    f"STOP rejected: verification credential was issued on keyframe '{cred_kf}', "
                    f"not current keyframe '{kf_id}'. Re-verify the target before stopping."
                ),
                meta_out,
            )
        if cred_rev is not None and snap_rev != cred_rev:
            meta_out["verified_credential_map_revision"] = cred_rev
            meta_out["current_map_revision"] = snap_rev
            return (
                False,
                "credential_evidence_stale",
                (
                    f"STOP rejected: verification credential was issued at map_revision={cred_rev}, "
                    f"not current map_revision={snap_rev}. Re-verify the target before stopping."
                ),
                meta_out,
            )
        if cred_modality_matched is False:
            meta_out["modality_matched"] = False
            return (
                False,
                "credential_evidence_stale",
                (
                    "STOP rejected: verification credential modality match was invalidated. "
                    "Re-verify the target attributes/appearance before stopping."
                ),
                meta_out,
            )
        if cred_oid is not None and final_obj_id is not None and final_obj_id != cred_oid:
            meta_out["claimed_object_id"] = final_obj_id
            return (
                False,
                "credential_object_mismatch",
                (
                    f"STOP rejected: verified credential belongs to instance '{cred_oid}', "
                    f"not claimed instance '{final_obj_id}'. Verify the claimed instance or "
                    f"pass object_id='{cred_oid}'."
                ),
                meta_out,
            )
        check_oid = final_obj_id or cred_oid
        if check_oid is not None:
            active_ok, active_reason, active_hint = self._check_object_active_for_stop(
                check_oid, check_stale=True, expected_map_revision=cred_rev
            )
            if not active_ok:
                meta_out["matched_object_id"] = check_oid
                return False, active_reason, active_hint, meta_out
        if cred_det_id is not None:
            # 只要凭据携带 detection_id，即使 current_detections 为空且 vision_has_seg=False 也严禁跳过存在性与归属检查。
            all_dets = list(getattr(self.daemon, "current_detections", ()) or ())
            det_match = next(
                (
                    d
                    for d in all_dets
                    if str(getattr(d, "det_id", "") or "").strip() == cred_det_id
                ),
                None,
            )
            if det_match is None:
                meta_out["verified_credential_detection_id"] = cred_det_id
                return (
                    False,
                    "credential_evidence_stale",
                    (
                        f"STOP rejected: verified credential detection '{cred_det_id}' is no longer "
                        f"present on current keyframe '{kf_id}'. Re-verify before stopping."
                    ),
                    meta_out,
                )
            inst_clean, inst_rejected = self._evaluate_candidate_detections(
                obj_id=check_oid,
                kf_id=kf_id,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
                max_surface_filter_m=None,
            )
            clean_ids = {str(getattr(d, "det_id", "") or "").strip() for d in inst_clean}
            if cred_det_id not in clean_ids:
                rej_hit = next(
                    (
                        cname
                        for d, cname in inst_rejected
                        if str(getattr(d, "det_id", "") or "").strip() == cred_det_id
                    ),
                    None,
                )
                meta_out["verified_credential_detection_id"] = cred_det_id
                if rej_hit is not None:
                    meta_out["confusable_label"] = rej_hit
                    return (
                        False,
                        "confusable_class_override",
                        (
                            f"STOP rejected: credential detection '{cred_det_id}' is contradicted by "
                            f"competing class '{rej_hit}'."
                        ),
                        meta_out,
                    )
                return (
                    False,
                    "credential_evidence_stale",
                    (
                        f"STOP rejected: credential detection '{cred_det_id}' no longer uniquely binds "
                        f"to '{check_oid}' on current keyframe '{kf_id}'."
                    ),
                    meta_out,
                )
        return True, "", "", meta_out

    def _memory_objects(self) -> dict[str, Any]:
        """安全获取记忆对象字典；若为测试 Mock 或无图对象则返回空字典。"""
        mem = getattr(self.daemon, "memory", None)
        graph = getattr(mem, "graph", None)
        objs = getattr(graph, "objects", None)
        return objs if isinstance(objs, dict) else {}

    def _detection_world_xyz(
        self,
        det: Any,
        *,
        kf_id: Any,
        robot_mem: Any,
        yaw_rad: float,
    ) -> tuple[float, float, float] | None:
        """将当前帧检测的机体系 local_xyz 变换到世界三维坐标（含高度），用于 3D 实例归属校验。"""
        local = _safe_xyz_tuple(getattr(det, "local_xyz", None))
        if local is None:
            return None
        mem = getattr(self.daemon, "memory", None)
        kf_poses = getattr(getattr(mem, "graph", None), "keyframe_poses", None)
        kf_pose = kf_poses.get(kf_id) if (isinstance(kf_poses, dict) and kf_id is not None) else None
        if kf_pose is not None:
            try:
                pose_arr = np.asarray(kf_pose, dtype=np.float64)
                if pose_arr.shape == (4, 4) and np.all(np.isfinite(pose_arr)):
                    w_pt = pose_arr[:3, :3] @ np.asarray(local, dtype=np.float64) + pose_arr[:3, 3]
                    return (float(w_pt[0]), float(w_pt[1]), float(w_pt[2]))
            except (TypeError, ValueError):
                pass
        rob = _safe_xyz_tuple(robot_mem)
        if rob is None:
            return None
        cos_y = math.cos(float(yaw_rad))
        sin_y = math.sin(float(yaw_rad))
        wx = rob[0] + cos_y * local[0] - sin_y * local[1]
        wy = rob[1] + sin_y * local[0] + cos_y * local[1]
        wz = rob[2] + local[2]
        return (wx, wy, wz)

    def _object_anchor_xyz(self, obj_id: str | None, kf_id: Any) -> tuple[float, float, float] | None:
        """获取指定记忆对象在当前帧（优先）或全局记忆中的世界三维坐标。"""
        if not obj_id:
            return None
        objs = self._memory_objects()
        node = objs.get(obj_id)
        if node is None:
            return None
        obj_meta_map = getattr(getattr(self.daemon, "memory", None), "_object_meta", None)
        meta = obj_meta_map.get(obj_id) if isinstance(obj_meta_map, dict) else None
        if (
            kf_id is not None
            and meta is not None
            and isinstance(getattr(meta, "keyframe_verified_obs", None), dict)
            and kf_id in meta.keyframe_verified_obs
        ):
            kf_item = meta.keyframe_verified_obs[kf_id]
            if len(kf_item) >= 2:
                xyz = _safe_xyz_tuple(kf_item[1])
                if xyz is not None:
                    return xyz
        return _safe_xyz_tuple(getattr(node, "world_center_xyz", None))

    def _instance_tolerances(self, node: Any) -> tuple[float, float]:
        """根据对象三维跨度返回水平与垂直关联容差 (tol_xy, tol_z)。"""
        ext = _safe_xyz_tuple(getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0))) or (0.0, 0.0, 0.0)
        tol_xy = max(0.75, 0.5 * max(abs(ext[0]), abs(ext[1])) + 0.35)
        tol_z = max(0.65, 0.5 * abs(ext[2]) + 0.35)
        return tol_xy, tol_z

    def _detection_matches_object(
        self,
        det: Any,
        *,
        obj_id: str | None,
        kf_id: Any,
        robot_mem: Any,
        yaw_rad: float,
    ) -> bool:
        """执行 3D（水平+高度）+ 显式归属 ID + 最近唯一性关联检查，防止相邻/跨层同类 B 顶替 A。"""
        if not obj_id:
            return True
        objs = self._memory_objects()
        node = objs.get(obj_id)
        if node is None:
            return True

        # 1) 若检测本身携带显式持久对象归属 ID，直接按持久 ID 严格判定。
        det_bound_oid = getattr(det, "object_id", None) or getattr(det, "matched_object_id", None)
        if isinstance(det_bound_oid, str) and det_bound_oid.strip():
            return det_bound_oid.strip() == obj_id

        # 2) 3D 空间容差（同时校核水平距离与垂直高度差，阻断上下楼层/高低层错绑）。
        anchor_xyz = self._object_anchor_xyz(obj_id, kf_id)
        det_xyz = self._detection_world_xyz(det, kf_id=kf_id, robot_mem=robot_mem, yaw_rad=yaw_rad)
        if anchor_xyz is None or det_xyz is None:
            return False
        tol_xy, tol_z = self._instance_tolerances(node)
        xy_self = math.hypot(det_xyz[0] - anchor_xyz[0], det_xyz[1] - anchor_xyz[1])
        z_self = abs(det_xyz[2] - anchor_xyz[2])
        if xy_self > tol_xy or z_self > tol_z:
            return False
        dist_self_3d = math.dist(det_xyz, anchor_xyz)

        # 3) 最近归属唯一性校验：同时纳入处于 stale 状态的同类记忆对象，
        # 当无持久 ID 的重现检测同时落入 A 与 stale B 容差内时按待重关联歧义拒绝由 B 顶替 A。
        for other_id, other_node in objs.items():
            if other_id == obj_id:
                continue
            if not label_morphology_match(self.target_category, str(getattr(other_node, "label", "") or "")):
                continue
            other_xyz = self._object_anchor_xyz(other_id, kf_id)
            if other_xyz is None:
                continue
            o_tol_xy, o_tol_z = self._instance_tolerances(other_node)
            xy_other = math.hypot(det_xyz[0] - other_xyz[0], det_xyz[1] - other_xyz[1])
            z_other = abs(det_xyz[2] - other_xyz[2])
            if xy_other <= o_tol_xy and z_other <= o_tol_z:
                dist_other_3d = math.dist(det_xyz, other_xyz)
                if dist_other_3d < dist_self_3d - 1e-3:
                    return False
                if abs(dist_other_3d - dist_self_3d) <= _OWNERSHIP_AMBIGUITY_MARGIN_M:
                    return False
        return True

    def _resolve_explicit_instance_reference(
        self,
        call: ToolCall,
    ) -> dict[str, Any]:
        """统一解析 finish_task 的 object_id / target_object_id / target_id，严格拦截未知、冲突或漂移引用。"""
        provided: list[tuple[str, str]] = []
        for key in ("object_id", "target_object_id", "target_id"):
            val = call.arguments.get(key)
            if isinstance(val, str) and val.strip():
                provided.append((key, val.strip()))
        if not provided:
            return {"explicit": False, "ok": True, "resolved_object_id": None, "receipt": {}}

        objs = self._memory_objects()
        rank_bindings = getattr(self.daemon, "_emitted_rank_bindings", None)
        obj_coords = getattr(self.daemon, "_emitted_object_coords", None)

        slot_to_oid: dict[str, str] = {}
        needs_candidates = any(ref not in objs for _, ref in provided)
        if needs_candidates and callable(getattr(self.daemon, "current_candidates", None)):
            try:
                cands = self.daemon.current_candidates(self.target_category)
            except Exception:
                cands = ()
            if isinstance(cands, (list, tuple)):
                for cand in cands:
                    if not isinstance(cand, dict):
                        continue
                    cid = str(cand.get("id") or cand.get("candidate_rank") or "").strip()
                    oid = str(cand.get("object_id") or "").strip()
                    if cid and oid:
                        slot_to_oid[cid] = oid

        resolved_entries: list[tuple[str, str, str | None, str | None]] = []
        id_reassigned_warning = False
        reassigned_from_object_id: str | None = None
        coordinate_drift_m: float | None = None

        for key, ref in provided:
            if ref in objs:
                resolved_oid: str | None = ref
                via_slot: str | None = None
            elif ref in slot_to_oid and slot_to_oid[ref] in objs:
                resolved_oid = slot_to_oid[ref]
                via_slot = ref
            else:
                resolved_oid = None
                via_slot = ref if ref.startswith("M") else None
            resolved_entries.append((key, ref, resolved_oid, via_slot))

        receipt: dict[str, Any] = {
            "requested_references": {k: v for k, v in provided},
            "resolved_object_id": None,
        }

        unresolved = [(k, ref) for k, ref, oid, _ in resolved_entries if oid is None]
        if unresolved:
            receipt["unresolved_references"] = {k: ref for k, ref in unresolved}
            return {
                "explicit": True,
                "ok": False,
                "reason": "unknown_target_object_id",
                "hint": (
                    f"STOP rejected: explicit target reference {receipt['unresolved_references']} "
                    f"does not exist in memory; refusing category-level fallback."
                ),
                "receipt": receipt,
            }

        distinct_oids = {oid for _, _, oid, _ in resolved_entries if oid is not None}
        if len(distinct_oids) > 1:
            receipt["resolved_references"] = {k: oid for k, _, oid, _ in resolved_entries}
            return {
                "explicit": True,
                "ok": False,
                "reason": "conflicting_target_references",
                "hint": (
                    f"STOP rejected: conflicting target references {receipt['resolved_references']}. "
                    f"Pass a single consistent persistent object_id."
                ),
                "receipt": receipt,
            }

        resolved_oid = next(iter(distinct_oids))
        receipt["resolved_object_id"] = resolved_oid
        node = objs[resolved_oid]
        cur_xyz = _safe_xyz_tuple(getattr(node, "world_center_xyz", None))
        if cur_xyz is not None:
            receipt["resolved_object_xyz"] = [round(v, 3) for v in cur_xyz]

        for _, _, _, via_slot in resolved_entries:
            if via_slot and isinstance(rank_bindings, dict) and via_slot in rank_bindings:
                prev = rank_bindings[via_slot]
                prev_oid = str(prev.get("object_id") or "").strip() or None
                prev_xyz = _safe_xyz_tuple(prev.get("world_xyz") or prev.get("goal_xyz"))
                if prev_xyz is not None and cur_xyz is not None:
                    coordinate_drift_m = round(math.dist(cur_xyz, prev_xyz), 3)
                if prev_oid and prev_oid != resolved_oid:
                    id_reassigned_warning = True
                    reassigned_from_object_id = prev_oid
                elif coordinate_drift_m is not None and coordinate_drift_m > _COORDINATE_DRIFT_REJECT_M:
                    id_reassigned_warning = True
        if not id_reassigned_warning and isinstance(obj_coords, dict) and resolved_oid in obj_coords:
            prev_xyz = _safe_xyz_tuple(obj_coords.get(resolved_oid))
            if prev_xyz is not None and cur_xyz is not None:
                coordinate_drift_m = round(math.dist(cur_xyz, prev_xyz), 3)
                if coordinate_drift_m > _COORDINATE_DRIFT_REJECT_M:
                    id_reassigned_warning = True

        if id_reassigned_warning:
            receipt["id_reassigned_warning"] = True
            if reassigned_from_object_id is not None:
                receipt["reassigned_from_object_id"] = reassigned_from_object_id
            if coordinate_drift_m is not None:
                receipt["coordinate_drift_m"] = coordinate_drift_m
            return {
                "explicit": True,
                "ok": False,
                "reason": "target_reference_drifted_or_reassigned",
                "hint": (
                    f"STOP rejected: target reference for '{resolved_oid}' was reassigned or drifted "
                    f"(reassigned_from={reassigned_from_object_id}, drift={coordinate_drift_m}m). "
                    f"Re-verify the target object before stopping."
                ),
                "receipt": receipt,
            }

        node_label = str(getattr(node, "label", "") or "")
        if not is_frame_label_consistent_with_target(self.target_category, node_label):
            receipt["resolved_object_label"] = node_label
            return {
                "explicit": True,
                "ok": False,
                "reason": "target_object_label_mismatch",
                "hint": (
                    f"STOP rejected: object '{resolved_oid}' has label '{node_label}', which does not "
                    f"match target '{self.target_category}'."
                ),
                "receipt": receipt,
            }
        # 显式引用的对象若已被反证，在进入任何旁路门或传感器门之前即直接拦下。
        active_ok, active_reason, active_hint = self._check_object_active_for_stop(
            resolved_oid, check_stale=False
        )
        if not active_ok:
            return {
                "explicit": True,
                "ok": False,
                "reason": active_reason,
                "hint": active_hint,
                "receipt": receipt,
            }

        return {
            "explicit": True,
            "ok": True,
            "resolved_object_id": resolved_oid,
            "receipt": receipt,
        }

    def _find_overlapping_confusor(
        self,
        *,
        matched_obj_id: str | None,
        kf_id: Any,
        robot_mem: Any,
        yaw_rad: float,
        target_score: float | None = None,
    ) -> tuple[Any, str] | None:
        """在世界系检查当前帧混淆错物是否与目标朝向足印/边界重叠，并兼顾相对置信度防弱噪声误杀。"""
        if not (getattr(self.daemon, "vision_has_seg", False) and getattr(self.daemon, "current_detections", None)):
            return None
        target_norm, conf_set, competing_labels = self._confusable_sets()
        if not conf_set and not competing_labels:
            return None

        objs = self._memory_objects()
        node = objs.get(matched_obj_id) if matched_obj_id else None
        anchor_xyz = self._object_anchor_xyz(matched_obj_id, kf_id)
        kf_poses = getattr(getattr(getattr(self.daemon, "memory", None), "graph", None), "keyframe_poses", None)
        anchor_pose = (
            kf_poses.get(node.anchor_keyframe_id)
            if (node is not None and isinstance(kf_poses, dict) and getattr(node, "anchor_keyframe_id", None))
            else None
        )
        node_extent = getattr(node, "local_extent_xyz", (0.0, 0.0, 0.0)) if node is not None else (0.0, 0.0, 0.0)
        tol_z = self._instance_tolerances(node)[1] if node is not None else 1.2
        # 当本帧已存在清晰目标检测时，仅允许与目标得分可竞争（>= target_score - 0.05）的错物压倒目标；
        # 当仅依赖历史足印/记忆（target_score is None）时，高置信度（>= 0.45）重叠错物即足以否决历史足印。
        min_conf_score = (
            max(0.45, float(target_score) - 0.05) if target_score is not None else 0.45
        )
        rob_xyz = _safe_xyz_tuple(robot_mem)

        for det in self.daemon.current_detections:
            det_score = float(getattr(det, "score", 0.0))
            if det_score < min_conf_score:
                continue
            det_lbl = str(getattr(det, "label", "")).strip().lower()
            if not self._is_confusable_label(
                det_lbl,
                target_norm=target_norm,
                conf_set=conf_set,
                competing_labels=competing_labels,
            ):
                continue
            surf = float(getattr(det, "surface_distance_m", float("inf")))
            if surf > (self.stop_radius_m + 0.6):
                continue
            det_xyz = self._detection_world_xyz(det, kf_id=kf_id, robot_mem=robot_mem, yaw_rad=yaw_rad)
            if anchor_xyz is not None and det_xyz is not None:
                if abs(det_xyz[2] - anchor_xyz[2]) > tol_z:
                    continue
                # 既检查距目标朝向 2D 足印/边界（适配 4m 长地毯边缘踩踏场景），也检查机器人近旁重叠。
                fp_info = compute_stop_distances(
                    det_xyz,
                    anchor_xyz,
                    extent_xyz=node_extent,
                    morphology="flat_floor",
                    anchor_pose_wb=anchor_pose,
                )
                fp_dist = float(fp_info["footprint_2d_raw_m"])
                center_xy = math.hypot(det_xyz[0] - anchor_xyz[0], det_xyz[1] - anchor_xyz[1])
                near_robot = (
                    rob_xyz is not None
                    and math.hypot(det_xyz[0] - rob_xyz[0], det_xyz[1] - rob_xyz[1]) <= (self.stop_radius_m + 0.35)
                )
                if center_xy <= 0.65 or (fp_dist <= 0.65 and near_robot):
                    return det, det_lbl
            elif surf <= self.stop_radius_m:
                return det, det_lbl
        return None

    def _evaluate_candidate_detections(
        self,
        *,
        obj_id: str | None,
        kf_id: Any,
        robot_mem: Any,
        yaw_rad: float,
        max_surface_filter_m: float | None,
    ) -> tuple[list[Any], list[tuple[Any, str]]]:
        """统一质量门：按实例绑定筛选候选检测，对全部匹配候选执行混淆、abstain、竞争分与空间重叠检查。"""
        target_norm, conf_set, competing_labels = self._confusable_sets()
        all_dets = list(getattr(self.daemon, "current_detections", ()) or ())
        if not all_dets:
            return [], []

        def is_confusable(label: str) -> bool:
            return self._is_confusable_label(
                label,
                target_norm=target_norm,
                conf_set=conf_set,
                competing_labels=competing_labels,
            )

        matched_dets = [
            g
            for g in all_dets
            if label_morphology_match(self.target_category, getattr(g, "label", ""))
            and (
                max_surface_filter_m is None
                or float(getattr(g, "surface_distance_m", float("inf"))) <= max_surface_filter_m
            )
            and self._detection_matches_object(
                g,
                obj_id=obj_id,
                kf_id=kf_id,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
            )
        ]
        if not matched_dets:
            return [], []

        clean_matches: list[Any] = []
        rejected_reasons: list[tuple[Any, str]] = []
        has_seg = bool(getattr(self.daemon, "vision_has_seg", False))
        for cand in matched_dets:
            conf_winner: tuple[str, float] | None = None
            cand_lbl_norm = str(getattr(cand, "label", "")).strip().lower()
            if is_confusable(cand_lbl_norm):
                conf_winner = (cand_lbl_norm, float(getattr(cand, "score", 0.0)))
            cand_scores = getattr(cand, "candidate_scores", None) or {}
            if conf_winner is None and cand_scores:
                for clbl, csc in cand_scores.items():
                    cl_norm = str(clbl).strip().lower()
                    if is_confusable(cl_norm) and float(csc) >= float(getattr(cand, "score", 0.0)) - 0.08:
                        if conf_winner is None or float(csc) > conf_winner[1]:
                            conf_winner = (cl_norm, float(csc))
            if conf_winner is None and has_seg and (conf_set or competing_labels):
                cand_xyz = _safe_xyz_tuple(getattr(cand, "local_xyz", None))
                for other in all_dets:
                    ol_norm = str(getattr(other, "label", "")).strip().lower()
                    if not is_confusable(ol_norm):
                        continue
                    other_xyz = _safe_xyz_tuple(getattr(other, "local_xyz", None))
                    if cand_xyz is None or other_xyz is None:
                        continue
                    if (
                        math.hypot(other_xyz[0] - cand_xyz[0], other_xyz[1] - cand_xyz[1]) <= 0.65
                        and abs(other_xyz[2] - cand_xyz[2]) <= 0.85
                        and float(getattr(other, "score", 0.0)) >= float(getattr(cand, "score", 0.0)) - 0.05
                    ):
                        conf_winner = (ol_norm, float(getattr(other, "score", 0.0)))
                        break
            if bool(getattr(cand, "abstain", False)) or conf_winner is not None:
                cname = conf_winner[0] if conf_winner is not None else "ambiguous_confusor"
                rejected_reasons.append((cand, cname))
            else:
                clean_matches.append(cand)
        return clean_matches, rejected_reasons

    def _is_disambiguated_for_instance(
        self,
        *,
        kf_id: Any,
        matched_obj_id: str | None,
        det: Any,
    ) -> bool:
        """校验消歧凭据严格绑定非空三元组 (keyframe_id, object_id, detection_id)，缺任一项均不可豁免低分。"""
        if not bool(getattr(self.daemon, "latest_disambiguated_ok", False)):
            return False
        if kf_id is None or getattr(self.daemon, "latest_disambiguated_kf", None) != kf_id:
            return False
        if not label_morphology_match(
            self.target_category,
            str(getattr(self.daemon, "latest_disambiguated_target", "") or ""),
        ):
            return False
        if not isinstance(matched_obj_id, str) or not matched_obj_id.strip():
            return False
        if getattr(self.daemon, "latest_disambiguated_object_id", None) != matched_obj_id:
            return False
        det_id = getattr(det, "det_id", None)
        cred_det_id = getattr(self.daemon, "latest_disambiguated_det_id", None)
        if not isinstance(det_id, str) or not det_id.strip():
            return False
        if not isinstance(cred_det_id, str) or cred_det_id.strip() != det_id.strip():
            return False
        return True

    def _evaluate_surface_distance_readonly(
        self,
        *,
        surface_det: Any,
        kf_id: Any,
        robot_mem: Any,
        yaw_rad: float,
        true_floor_intersection: bool = False,
        hard_limit_m: float | None = None,
    ) -> dict[str, Any]:
        """只读无副作用深度选取、冻结深度完整性校验、前景复测与有效阈值判定（正式门与 finish_latch 完全共用）。"""
        depth_m = None
        sim = getattr(self.daemon, "sim", None)
        if sim is not None and hasattr(sim, "get_sensor_observations"):
            obs = sim.get_sensor_observations()
            if isinstance(obs, dict):
                depth_m = obs.get("depth_sensor")
        cur_obs = (
            self.daemon.causal_ledger.get_observation(kf_id)
            if (
                kf_id is not None
                and hasattr(self.daemon, "causal_ledger")
                and self.daemon.causal_ledger is not None
            )
            else None
        )
        obs_meta = cur_obs.metadata if cur_obs is not None else {}
        meas_K: Any = obs_meta.get("K")
        meas_T_bc: Any = obs_meta.get("T_body_cam_optical")
        meas_T_wb: Any = None
        meas_origin_xy: tuple[float, float] | None = None
        meas_origin_yaw: float | None = None
        live_depth_ok = (
            isinstance(depth_m, np.ndarray)
            and (
                depth_m.ndim == 2
                or (depth_m.ndim == 3 and depth_m.shape[2] == 1)
            )
            and depth_m.shape[0] > 0
            and depth_m.shape[1] > 0
        )
        if (
            sim is not None
            and hasattr(self.daemon, "_resolve_view_pose_mem")
            and hasattr(self.daemon, "_build_camera_K")
        ):
            sensor_poses = capture_sensor_poses(sim)
            _, _, _, live_T_wb, live_T_bc, live_has_sp = self.daemon._resolve_view_pose_mem(
                SURROUND_VIEW_SPECS[0], robot_mem, yaw_rad, sensor_poses
            )
            aligned_live = False
            if (
                live_depth_ok
                and cur_obs is not None
                and "K" in obs_meta
                and "T_body_cam_optical" in obs_meta
                and int(obs_meta.get("height", -1)) == int(depth_m.shape[0])  # type: ignore[union-attr]
                and int(obs_meta.get("width", -1)) == int(depth_m.shape[1])  # type: ignore[union-attr]
            ):
                live_K = self.daemon._build_camera_K(depth_m, has_sensor_pose=live_has_sp)
                kf_pose = self.daemon.memory.graph.keyframe_poses.get(kf_id)
                aligned_live = bool(
                    kf_pose is not None
                    and np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4)
                    and np.allclose(live_T_bc, np.asarray(obs_meta["T_body_cam_optical"], dtype=np.float64), rtol=0.0, atol=1e-4)
                    and np.allclose(live_K, np.asarray(obs_meta["K"], dtype=np.float64), rtol=0.0, atol=1e-4)
                )
            else:
                live_K = (
                    self.daemon._build_camera_K(depth_m, has_sensor_pose=live_has_sp)
                    if live_depth_ok
                    else None
                )
            if aligned_live:
                meas_K = live_K
                meas_T_bc = live_T_bc
                meas_T_wb = live_T_wb
                meas_origin_xy = (float(robot_mem[0]), float(robot_mem[1]))
                meas_origin_yaw = float(yaw_rad)
            elif (
                cur_obs is not None
                and cur_obs.depth_16bit_png_ref
                and Path(cur_obs.depth_16bit_png_ref).is_file()
                and "K" in obs_meta
                and "T_body_cam_optical" in obs_meta
                and "height" in obs_meta
                and "width" in obs_meta
                and self.daemon.memory.graph.keyframe_poses.get(kf_id) is not None
            ):
                try:
                    exp_h = int(obs_meta["height"])
                    exp_w = int(obs_meta["width"])
                    depth_m = load_depth_16bit_png(
                        Path(cur_obs.depth_16bit_png_ref),
                        scale_m_per_unit=float(cur_obs.depth_scale_m_per_unit),
                    )
                    if exp_h <= 0 or exp_w <= 0 or int(depth_m.shape[0]) != exp_h or int(depth_m.shape[1]) != exp_w:
                        raise ValueError(
                            f"frozen depth shape {depth_m.shape[:2]} mismatches metadata ({exp_h}, {exp_w})"
                        )
                except (OSError, ValueError) as exc:
                    return {
                        "ok": False,
                        "reason": "corrupt_frozen_depth_for_surface_gate",
                        "error": str(exc),
                        "measured_surface_m": None,
                        "bearing_deg": float(getattr(surface_det, "bearing_deg", 0.0) or 0.0),
                        "eff_surface_thresh": None,
                        "sweep": None,
                        "obstacle_m": None,
                        "blocked_near": False,
                        "floor_footprint_accepted": False,
                    }
                meas_K = obs_meta["K"]
                meas_T_bc = obs_meta["T_body_cam_optical"]
                meas_T_wb = self.daemon.memory.graph.keyframe_poses[kf_id]
                meas_origin_xy = (float(robot_mem[0]), float(robot_mem[1]))
                meas_origin_yaw = float(yaw_rad)
            elif cur_obs is not None:
                return {
                    "ok": False,
                    "reason": "stale_current_keyframe_for_surface_gate",
                    "error": None,
                    "measured_surface_m": None,
                    "bearing_deg": float(getattr(surface_det, "bearing_deg", 0.0) or 0.0),
                    "eff_surface_thresh": None,
                    "sweep": None,
                    "obstacle_m": None,
                    "blocked_near": False,
                    "floor_footprint_accepted": False,
                }
            else:
                meas_K = live_K
                meas_T_bc = live_T_bc
                meas_T_wb = live_T_wb
                meas_origin_xy = (float(robot_mem[0]), float(robot_mem[1]))
                meas_origin_yaw = float(yaw_rad)
        elif (
            not live_depth_ok
            and cur_obs is not None
            and cur_obs.depth_16bit_png_ref
            and Path(cur_obs.depth_16bit_png_ref).is_file()
        ):
            try:
                depth_m = load_depth_16bit_png(
                    Path(cur_obs.depth_16bit_png_ref),
                    scale_m_per_unit=float(getattr(cur_obs, "depth_scale_m_per_unit", 0.001)),
                )
                exp_h = obs_meta.get("height")
                exp_w = obs_meta.get("width")
                if (
                    exp_h is not None
                    and exp_w is not None
                    and (int(exp_h) <= 0 or int(exp_w) <= 0 or int(depth_m.shape[0]) != int(exp_h) or int(depth_m.shape[1]) != int(exp_w))
                ):
                    raise ValueError(
                        f"frozen depth shape {depth_m.shape[:2]} mismatches metadata ({exp_h}, {exp_w})"
                    )
            except (OSError, ValueError) as exc:
                return {
                    "ok": False,
                    "reason": "corrupt_frozen_depth_for_surface_gate",
                    "error": str(exc),
                    "measured_surface_m": None,
                    "bearing_deg": float(getattr(surface_det, "bearing_deg", 0.0) or 0.0),
                    "eff_surface_thresh": None,
                    "sweep": None,
                    "obstacle_m": None,
                    "blocked_near": False,
                    "floor_footprint_accepted": False,
                }

        measured_surface_m, live_bearing_deg = measure_detection_foreground_surface(
            depth_m,
            surface_det,
            K=meas_K,
            T_body_cam_optical=meas_T_bc,
            T_world_body=meas_T_wb,
            origin_world_xy=meas_origin_xy,
            origin_yaw_rad=meas_origin_yaw,
        )

        bearing_deg = (
            float(live_bearing_deg)
            if live_bearing_deg is not None
            else float(getattr(surface_det, "bearing_deg", 0.0) or 0.0)
        )
        base_thresh = (
            min(self.max_surface_distance_m, self.stop_radius_m)
            if self.max_surface_distance_m is not None
            else float(self.stop_radius_m)
        )
        eff_surface_thresh = (
            min(float(hard_limit_m), base_thresh)
            if hard_limit_m is not None
            else base_thresh
        )

        if measured_surface_m is None:
            if true_floor_intersection:
                return {
                    "ok": True,
                    "reason": "floor_footprint_accepted",
                    "error": None,
                    "measured_surface_m": None,
                    "bearing_deg": bearing_deg,
                    "eff_surface_thresh": eff_surface_thresh,
                    "sweep": None,
                    "obstacle_m": None,
                    "blocked_near": False,
                    "floor_footprint_accepted": True,
                }
            return {
                "ok": False,
                "reason": "unmeasurable_surface_distance_for_gate",
                "error": None,
                "measured_surface_m": None,
                "bearing_deg": bearing_deg,
                "eff_surface_thresh": eff_surface_thresh,
                "sweep": None,
                "obstacle_m": None,
                "blocked_near": False,
                "floor_footprint_accepted": False,
            }

        raw_surface_m = float(measured_surface_m)
        grid = getattr(self.daemon, "occ_grid", None)
        sweep = (
            grid.swept_clearance(robot_mem, yaw_rad + math.radians(bearing_deg))
            if grid is not None
            else None
        )
        obstacle = sweep["obstacle_m"] if sweep else None
        if true_floor_intersection:
            return {
                "ok": True,
                "reason": "floor_footprint_accepted",
                "error": None,
                "measured_surface_m": raw_surface_m,
                "bearing_deg": bearing_deg,
                "eff_surface_thresh": eff_surface_thresh,
                "sweep": sweep,
                "obstacle_m": obstacle,
                "blocked_near": False,
                "floor_footprint_accepted": True,
            }

        blocked_near = obstacle is not None and float(obstacle) < self.min_forward_clearance_m
        if raw_surface_m > eff_surface_thresh:
            # 仅在显式启用历史兼容开关 allow_obstacle_surface_bypass 且未开启 pre_stop_sensor_gate、
            # 且表面距仍在 stop_radius_m 内时保留近障碍兼容放行；默认一律严守生效表面距上限。
            legacy_blocked_allow = bool(
                self.allow_obstacle_surface_bypass
                and (not self.pre_stop_sensor_gate)
                and raw_surface_m <= self.stop_radius_m
                and blocked_near
            )
            if not legacy_blocked_allow:
                return {
                    "ok": False,
                    "reason": (
                        "target_surface_unreachable_behind_obstacle"
                        if blocked_near
                        else "target_surface_too_far"
                    ),
                    "error": None,
                    "measured_surface_m": raw_surface_m,
                    "bearing_deg": bearing_deg,
                    "eff_surface_thresh": eff_surface_thresh,
                    "sweep": sweep,
                    "obstacle_m": obstacle,
                    "blocked_near": blocked_near,
                    "floor_footprint_accepted": False,
                }

        return {
            "ok": True,
            "reason": "ready",
            "error": None,
            "measured_surface_m": raw_surface_m,
            "bearing_deg": bearing_deg,
            "eff_surface_thresh": eff_surface_thresh,
            "sweep": sweep,
            "obstacle_m": obstacle,
            "blocked_near": blocked_near,
            "floor_footprint_accepted": False,
        }

    def _build_distances_payload(
        self,
        *,
        mem_dists: dict[str, Any] | None = None,
        ver: Any = None,
        det: Any = None,
        measured_surface_m: float | None = None,
        metric_override: str | None = None,
        threshold_override: float | None = None,
        matched_obj_id: str | None = None,
        kf_id: Any = None,
        map_revision: int | None = None,
    ) -> dict[str, Any]:
        """无状态构造绑定同一修订快照的多口径测距字典：缺测严格保留 None，绝不跨口径回填或串题污染。"""
        bd = dict(mem_dists) if isinstance(mem_dists, dict) else {}

        base_to_surface_m: float | None = (
            round(float(measured_surface_m), 3)
            if measured_surface_m is not None and math.isfinite(float(measured_surface_m))
            else None
        )
        if base_to_surface_m is None and det is not None:
            raw_surf = getattr(det, "surface_distance_m", None)
            if raw_surf is not None:
                try:
                    fval = float(raw_surf)
                    if math.isfinite(fval):
                        base_to_surface_m = round(fval, 3)
                except (TypeError, ValueError):
                    pass

        base_to_horizontal_2d_m = bd.get("base_to_horizontal_2d_m")
        base_to_footprint_2d_m = bd.get("base_to_footprint_2d_m")
        base_to_anchor_3d_m = bd.get("base_to_anchor_3d_m")
        vertical_delta_m = bd.get("vertical_delta_m")

        if not bd and det is not None:
            local = _safe_xyz_tuple(getattr(det, "local_xyz", None))
            if local is not None:
                h2d = math.hypot(local[0], local[1])
                base_to_horizontal_2d_m = round(h2d, 3)
                base_to_anchor_3d_m = round(math.hypot(h2d, local[2]), 3)
                vertical_delta_m = round(abs(local[2]), 3)

        if not bd and ver is not None:
            ver_dist = getattr(ver, "distance_m", None)
            if ver_dist is not None:
                try:
                    vdf = float(ver_dist)
                    if math.isfinite(vdf):
                        if self.target_morphology == "flat_floor":
                            base_to_footprint_2d_m = round(vdf, 3)
                        elif self.target_morphology == "elevated_wall":
                            base_to_horizontal_2d_m = round(vdf, 3)
                        else:
                            base_to_anchor_3d_m = round(vdf, 3)
                except (TypeError, ValueError):
                    pass

        default_metric = (
            "footprint_2d_floor"
            if self.target_morphology == "flat_floor"
            else ("horizontal_2d_elevated" if self.target_morphology == "elevated_wall" else "anchor_3d")
        )
        metric_used = str(metric_override or bd.get("metric_used") or default_metric)
        threshold_m = (
            float(threshold_override)
            if threshold_override is not None
            else float(self.stop_radius_m)
        )
        return {
            "base_to_surface_m": base_to_surface_m,
            "base_to_footprint_2d_m": base_to_footprint_2d_m,
            "base_to_horizontal_2d_m": base_to_horizontal_2d_m,
            "base_to_anchor_3d_m": base_to_anchor_3d_m,
            "vertical_delta_m": vertical_delta_m,
            "metric_used": metric_used,
            "threshold_m": round(threshold_m, 3),
            "morphology": self.target_morphology,
            "matched_object_id": matched_obj_id,
            "evidence_keyframe_id": kf_id,
            "evidence_map_revision": self._map_revision() if map_revision is None else int(map_revision),
            "range_source": getattr(ver, "range_source", None) if ver is not None else None,
        }

    def _recommend_next_action(
        self,
        reason: str,
        distances: dict[str, Any],
        *,
        budget_exhausted: bool,
    ) -> str:
        """按具体拒因与实测几何距离给出明确可执行的下一步动作指令。"""
        if reason == "target_label_mismatch":
            return "REACQUIRE_TARGET" if budget_exhausted else "PASS_EXPECTED_TARGET_LABEL"
        if reason == "different_floor_z_mismatch":
            return "CHANGE_FLOOR_OR_REACQUIRE"
        if reason in _REACQUIRE_REASONS:
            return "REACQUIRE_TARGET"

        surf_m = distances.get("base_to_surface_m")
        foot_m = distances.get("base_to_footprint_2d_m")
        horiz_m = distances.get("base_to_horizontal_2d_m")
        near_ref = next(
            (float(v) for v in (foot_m, horiz_m, surf_m) if v is not None),
            None,
        )
        is_near = near_ref is not None and near_ref <= (self.stop_radius_m + 0.6)

        if reason == "low_confidence_target_detection":
            if budget_exhausted:
                return "REACQUIRE_TARGET"
            if surf_m is not None and float(surf_m) < 0.55:
                return "STEP_BACK_TO_VISIBILITY"
            return "DISAMBIGUATE_TARGET"
        if reason == "requires_current_frame_visual_confirmation":
            if budget_exhausted:
                return "REACQUIRE_TARGET"
            if self.target_morphology == "flat_floor" and is_near:
                return "STEP_BACK_TO_VISIBILITY"
            if is_near:
                return "TURN_TO_TARGET"
            return "MOVE_TO_STANDOFF"
        if reason in ("missing_current_detection_for_surface_gate", "unmeasurable_surface_distance_for_gate"):
            if budget_exhausted:
                return "REACQUIRE_TARGET"
            if self.target_morphology == "flat_floor" or (near_ref is not None and near_ref < 0.55):
                return "STEP_BACK_TO_VISIBILITY"
            return "TURN_TO_TARGET"
        if reason == "target_beyond_stop_radius":
            return "REACQUIRE_TARGET" if budget_exhausted else "MOVE_TO_STANDOFF"
        if reason == "target_surface_too_far":
            return "MOVE_TO_STANDOFF"
        return "REACQUIRE_TARGET" if budget_exhausted else "MOVE_TO_STANDOFF"


def measure_detection_foreground_surface(*args: Any, **kwargs: Any) -> Any:
    """惰性转发到 verifiers 模块的符号，保证外部 mock.patch 对该属性的替换仍然生效。"""
    from embodied_navigation.agent.tools import verifiers as _verifiers_mod

    return _verifiers_mod.measure_detection_foreground_surface(*args, **kwargs)
