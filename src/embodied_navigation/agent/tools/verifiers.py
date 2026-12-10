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

# 兼容别名：混淆词表与竞争近义分组统一由 retrieval.py 单一真源维护。
_CONFUSABLE_FOR_TARGET: dict[str, frozenset[str]] = CONFUSABLE_FOR_TARGET
_COMPETING_LABEL_GROUPS: tuple[tuple[str, ...], ...] = COMPETING_LABEL_GROUPS

_MIN_TARGET_SCORE: dict[str, float] = {"table": 0.45}
_COORDINATE_DRIFT_REJECT_M = 1.0
_OWNERSHIP_AMBIGUITY_MARGIN_M = 0.15
_SOFT_HARD_REASONS = frozenset(
    {
        "target_reference_drifted_or_reassigned",
        "conflicting_target_references",
        "unknown_target_object_id",
        "target_object_refuted",
    }
)

# 需直接重新搜寻/重观测的硬拒因集合。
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


class ObjectNavFinishVerifier(SoftConfirmationMixin):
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
        on_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
        on_gate_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
    ) -> None:
        if stop_gate_mode not in ("strict", "soft_confirm"):
            raise ValueError(f"stop_gate_mode must be strict or soft_confirm, got {stop_gate_mode!r}")
        self.daemon = daemon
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
        self._soft_challenge: dict[str, Any] | None = None
        self._soft_repeat_prompts = 0
        self._soft_challenge_generation = 0

    def set_soft_context(
        self,
        *,
        subtask_id: str,
        goal_modality: str,
        subtask_index: int,
        reference_image_path: str | Path | None = None,
    ) -> None:
        """注入当前子任务身份与公开参考图路径，用于软确认令牌和证据包。"""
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
            if (getattr(self.daemon, "vision_has_seg", False) and getattr(self.daemon, "vision_backend", None) == "sam3")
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

        best_det = max(inst_clean, key=lambda d: float(getattr(d, "score", 0.0)))
        best_score = float(getattr(best_det, "score", 0.0))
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
            self._min_target_score() if getattr(self.daemon, "vision_has_seg", False) else 0.0,
            float(min_det_score or 0.0),
        )
        if best_score < min_req and not self._is_disambiguated_for_instance(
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
            if self.stop_advances_subtask:
                self.pre_stop_rejects += 1
                self.pre_stop_reject_reasons.append(orig_reason)
                claim_exhausted = bool(consec_claim >= self.max_pre_stop_rejects)
                subtask_exhausted = bool(self.pre_stop_rejects >= self.max_subtask_pre_stop_rejects)
                budget_exhausted = bool(
                    claim_exhausted
                    or subtask_exhausted
                    or (self.max_pre_stop_rejects > 0 and new_ev >= self.max_pre_stop_rejects)
                )
                meta["pre_stop_reject_count"] = self.pre_stop_rejects
                meta["max_pre_stop_rejects"] = self.max_pre_stop_rejects
                meta["max_subtask_pre_stop_rejects"] = self.max_subtask_pre_stop_rejects
                meta["claim_budget_exhausted"] = claim_exhausted
                meta["subtask_budget_exhausted"] = subtask_exhausted
                meta["budget_exhausted"] = budget_exhausted
            else:
                claim_exhausted = bool(self.max_pre_stop_rejects > 0 and consec_claim >= self.max_pre_stop_rejects)
                subtask_exhausted = bool(
                    self.max_subtask_pre_stop_rejects > 0
                    and self.front_evidence_rejects >= self.max_subtask_pre_stop_rejects
                )
                budget_exhausted = bool(
                    claim_exhausted
                    or subtask_exhausted
                    or (self.max_pre_stop_rejects > 0 and new_ev >= self.max_pre_stop_rejects)
                )
                meta["claim_budget_exhausted"] = claim_exhausted
                meta["subtask_budget_exhausted"] = subtask_exhausted
                meta["budget_exhausted"] = budget_exhausted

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
    def _soft_hard_reasons() -> frozenset[str]:
        """返回软模式仍必须硬拦截的四类协议错误。"""
        return _SOFT_HARD_REASONS

    @staticmethod
    def _safe_xyz(raw: Any) -> tuple[float, float, float] | None:
        """复用有限坐标解析，供软确认挑战计算空间位移。"""
        return _safe_xyz_tuple(raw)

    def __call__(self, call: ToolCall) -> FinishCheckResult:
        """按显式模式分派严格门或多观测二次确认软门禁。"""
        if self.stop_gate_mode == "soft_confirm":
            return self._soft_handler(call)
        return self._strict_call(call)

    def _strict_call(self, call: ToolCall) -> FinishCheckResult:
        claimed = call.arguments.get("target_label")
        default_claim_key = self._normalized_target_key()
        target_norm, conf_set, competing_labels = self._confusable_sets()
        robot_mem, yaw_rad, _ = self.daemon.agent_pose()
        pose_cluster = _quantize_pose_cluster(robot_mem)
        kf_id = self.daemon.current_kf_id
        snap_rev = self._map_revision()
        ev_ver = (str(kf_id or ""), snap_rev)

        # 1) 目标标签合法性检查（纳入统一拒停计数与有界耗尽收口，杜绝永久 reject_retry 空转）。
        if isinstance(claimed, str) and claimed.strip():
            claimed_ok = label_morphology_match(self.target_category, claimed) and not self._is_confusable_label(
                claimed,
                target_norm=target_norm,
                conf_set=conf_set,
                competing_labels=competing_labels,
            )
            if not claimed_ok:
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

        # 2) 统一解析显式实例引用（置于传感器门控旁路之前，防止旁路放过未知/冲突/漂移/错类 ID）。
        ref_check = self._resolve_explicit_instance_reference(call)
        ref_receipt = dict(ref_check.get("receipt") or {})
        if not ref_check["ok"]:
            res = FinishCheckResult(
                allowed=False,
                reason=str(ref_check["reason"]),
                metadata={
                    **ref_receipt,
                    "hint": str(ref_check["hint"]),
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
        cred_det = self.verified_credential_detection_id
        cred_mod = self.verified_credential_modality_matched

        if (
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

        # 3) 停前传感器门控显式关闭时按原契约旁路放行（触发回调前必经完整对象与凭据终检）。
        if self.stop_advances_subtask and not self.pre_stop_sensor_gate:
            final_bypass_oid = explicit_obj_id or cred_oid
            if final_bypass_oid is not None:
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
        if getattr(self.daemon, "vision_has_seg", False) and getattr(self.daemon, "current_detections", None):
            pre_clean, pre_rejected = self._evaluate_candidate_detections(
                obj_id=explicit_obj_id,
                kf_id=kf_id,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
                max_surface_filter_m=self.stop_radius_m + 0.6,
            )
            if pre_rejected and not pre_clean:
                bad_det, cname = max(pre_rejected, key=lambda item: float(getattr(item[0], "score", 0.0)))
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
                        "target_score": round(float(getattr(bad_det, "score", 0.0)), 3),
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
            if (self.daemon.vision_has_seg and self.daemon.vision_backend == "sam3")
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
        inst_clean, inst_rejected = self._evaluate_candidate_detections(
            obj_id=matched_obj_id,
            kf_id=kf_id,
            robot_mem=robot_mem,
            yaw_rad=yaw_rad,
            max_surface_filter_m=None,
        )
        if inst_rejected and not inst_clean:
            bad_det, cname = max(inst_rejected, key=lambda item: float(getattr(item[0], "score", 0.0)))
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
                    "target_score": round(float(getattr(bad_det, "score", 0.0)), 3),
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

        best_det: Any = max(inst_clean, key=lambda d: float(getattr(d, "score", 0.0))) if inst_clean else None
        best_score: float | None = float(getattr(best_det, "score", 0.0)) if best_det is not None else None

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
                    "target_score": round(float(getattr(conf_det, "score", 0.0)), 3),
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
        if getattr(self.daemon, "vision_has_seg", False) and best_det is not None:
            min_req = self._min_target_score()
            if float(getattr(best_det, "score", 0.0)) < min_req and not self._is_disambiguated_for_instance(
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
                        "target_score": round(float(getattr(best_det, "score", 0.0)), 3),
                        "min_required": min_req,
                        "hint": (
                            f"STOP rejected: '{self.target_category}' score={float(best_det.score):.2f} < {min_req:.2f}. "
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
        if self.pre_stop_sensor_gate or self.max_surface_distance_m is not None:
            surface_det = best_det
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

            # 调用与 finish_latch 完全共用的只读深度选取、冻结深度完整性校验、前景复测与阈值判定。
            surf_eval = self._evaluate_surface_distance_readonly(
                surface_det=surface_det,
                kf_id=kf_id,
                robot_mem=robot_mem,
                yaw_rad=yaw_rad,
                true_floor_intersection=true_floor_intersection,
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
