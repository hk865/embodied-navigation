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
    is_valid_real_depth_array,
    measure_detection_foreground_surface,
    validate_camera_intrinsics_matrix,
)
from embodied_navigation.localization_mapping.semantic_mapping import load_depth_16bit_png
from embodied_navigation.localization_mapping.semantic_mapping.core import validate_rigid_pose
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    label_strict_match,
)


class ObjectNavFinishVerifier:
    """仅依赖传感器的 BeforeFinishHook，强制检查当前帧接近度与分割掩码共识。"""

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
        max_pre_stop_rejects: int = 2,
        on_attempt_cb: Callable[[FinishCheckResult], None] | None = None,
    ) -> None:
        self.daemon = daemon
        self.target_category = str(target_category).strip()
        self.stop_radius_m = float(stop_radius_m)
        self.max_surface_distance_m = (
            float(max_surface_distance_m)
            if max_surface_distance_m is not None and float(max_surface_distance_m) > 0.0
            else None
        )
        self.min_forward_clearance_m = max(0.0, float(min_forward_clearance_m))
        self.stop_advances_subtask = bool(stop_advances_subtask)
        self.pre_stop_sensor_gate = bool(pre_stop_sensor_gate)
        self.max_pre_stop_rejects = max(0, int(max_pre_stop_rejects))
        self.pre_stop_rejects = 0
        self.pre_stop_reject_reasons: list[str] = []
        # 将前视证据校验拒绝与 B1 首停限次旁路计数分列统计，防止语义混淆
        self.front_evidence_rejects = 0
        self.front_evidence_reject_reasons: list[str] = []
        self.on_attempt_cb = on_attempt_cb
        self.first_stop_attempted = False
        self.first_stop_success = False

    def _finalize_gate_result(self, res: FinishCheckResult) -> FinishCheckResult:
        """统一收口停前门控结果：分列记录前视证据拒绝与 B1 首停限次状态。"""
        if not res.allowed:
            self.front_evidence_rejects += 1
            self.front_evidence_reject_reasons.append(str(res.reason))
        if self.stop_advances_subtask:
            if not res.allowed:
                self.pre_stop_rejects += 1
                self.pre_stop_reject_reasons.append(str(res.reason))
                meta = dict(res.metadata)
                meta["pre_stop_reject_count"] = self.pre_stop_rejects
                meta["max_pre_stop_rejects"] = self.max_pre_stop_rejects
                meta["front_evidence_reject_count"] = self.front_evidence_rejects
                return FinishCheckResult(allowed=False, reason=res.reason, metadata=meta)
            res = FinishCheckResult(allowed=True, reason="subtask_stop", metadata=dict(res.metadata))
        if self.on_attempt_cb:
            self.on_attempt_cb(res)
        return res

    def __call__(self, call: ToolCall) -> FinishCheckResult:
        claimed = call.arguments.get("target_label")
        if (
            isinstance(claimed, str)
            and claimed.strip()
            and not label_strict_match(self.target_category, claimed)
        ):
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
            if self.on_attempt_cb and not self.stop_advances_subtask:
                self.on_attempt_cb(res)
            return res

        # 仅当显式关闭停前传感器门控时直接放行；开启严格门控后先完成前视帧与检测核验，仅对超距拒停计次放行
        if self.stop_advances_subtask and not self.pre_stop_sensor_gate:
            res = FinishCheckResult(allowed=True, reason="subtask_stop", metadata={})
            if self.on_attempt_cb:
                self.on_attempt_cb(res)
            return res

        robot_mem, yaw_rad, _ = self.daemon.agent_pose()
        kf_id = self.daemon.current_kf_id
        best_det: Any = None

        # 当前帧检测结果的易混淆类别与低置信度停止拦截（防止卧室床头柜/
        # 斗柜/玄关桌绕过 'table' 停止门控，并防止镜面/窗户/门框误触发 'mirror' 早停）。
        _CONFUSABLE_FOR_TARGET: dict[str, frozenset[str]] = {
            "table": frozenset(
                {
                    "nightstand",
                    "bedside table",
                    "dresser",
                    "chest of drawers",
                    "cabinet",
                    "vanity",
                    "counter",
                    "kitchen counter",
                    "shelf",
                    "bookshelf",
                    "console",
                    "stair railing",
                    "railing",
                }
            ),
            "chair": frozenset({"bed", "couch", "sofa", "table", "cabinet", "toilet"}),
            "couch": frozenset({"bed", "chair", "table", "ottoman", "bench"}),
            "bed": frozenset({"couch", "sofa", "table", "dresser"}),
            "mirror": frozenset({"window", "window with daylight", "glass", "door", "picture", "painting", "tv", "screen"}),
        }
        _MIN_TARGET_SCORE: dict[str, float] = {"table": 0.45}

        if self.daemon.vision_has_seg and self.daemon.current_detections:
            conf_set = _CONFUSABLE_FOR_TARGET.get(self.target_category, frozenset())
            min_req = _MIN_TARGET_SCORE.get(self.target_category, 0.35)
            near_matches = [
                g
                for g in self.daemon.current_detections
                if label_strict_match(self.target_category, g.label)
                and float(g.surface_distance_m) <= (self.stop_radius_m + 0.6)
            ]
            if near_matches:
                # 逐个评估近距同类检测是否被混淆类别压倒，避免单块噪声检测连累同帧的清晰目标实例
                clean_matches: list[Any] = []
                rejected_reasons: list[tuple[Any, str]] = []
                for cand in near_matches:
                    conf_winner: tuple[str, float] | None = None
                    for clbl, csc in (cand.candidate_scores or {}).items():
                        cl_norm = str(clbl).strip().lower()
                        if (
                            any(cf in cl_norm for cf in conf_set)
                            and float(csc) >= float(cand.score) - 0.08
                        ):
                            if conf_winner is None or float(csc) > conf_winner[1]:
                                conf_winner = (cl_norm, float(csc))
                    # 同时检查同一帧上空间重叠且置信度更高的易混淆类别检测框
                    if conf_winner is None and conf_set:
                        for other in self.daemon.current_detections:
                            ol_norm = str(other.label).strip().lower()
                            if not any(cf in ol_norm for cf in conf_set):
                                continue
                            dx = float(other.local_xyz[0]) - float(cand.local_xyz[0])
                            dy = float(other.local_xyz[1]) - float(cand.local_xyz[1])
                            if math.hypot(dx, dy) <= 0.65 and float(other.score) >= float(cand.score) - 0.05:
                                conf_winner = (ol_norm, float(other.score))
                                break
                    if cand.abstain or conf_winner is not None:
                        cname = conf_winner[0] if conf_winner is not None else "ambiguous_confusor"
                        rejected_reasons.append((cand, cname))
                    else:
                        clean_matches.append(cand)

                if not clean_matches:
                    bad_det, cname = max(rejected_reasons, key=lambda item: float(item[0].score))
                    res = FinishCheckResult(
                        allowed=False,
                        reason="confusable_class_override",
                        metadata={
                            "target_score": round(float(bad_det.score), 3),
                            "confusable_label": cname,
                            "hint": (
                                f"STOP rejected: this object looks more like '{cname}' than a genuine "
                                f"'{self.target_category}'. Refute it with update_belief and keep searching."
                            ),
                        },
                    )
                    return self._finalize_gate_result(res)
                best_det = max(clean_matches, key=lambda d: float(d.score))
                if float(best_det.score) < min_req and not (
                    self.daemon.latest_disambiguated_ok
                    and self.daemon.latest_disambiguated_kf == kf_id
                    and self.daemon.latest_disambiguated_target == self.target_category.strip().casefold()
                ):
                    res = FinishCheckResult(
                        allowed=False,
                        reason="low_confidence_target_detection",
                        metadata={
                            "target_score": round(float(best_det.score), 3),
                            "min_required": min_req,
                            "hint": (
                                f"STOP rejected: '{self.target_category}' score={best_det.score:.2f} < {min_req:.2f}. "
                                f"Run inspect_vision(prompts=['{self.target_category}', ...], mode='disambiguate') "
                                f"with confusors to verify before stopping."
                            ),
                        },
                    )
                    return self._finalize_gate_result(res)

        # 无论是否启用语义分割后端，均要求存在当前前视关键帧 ID，禁止回退到对象级跨帧来源。
        if kf_id is None:
            res = FinishCheckResult(
                allowed=False,
                reason="missing_current_keyframe",
                metadata={
                    "hint": "STOP rejected: no active front keyframe observation is anchored yet."
                },
            )
            return self._finalize_gate_result(res)
        excluded: tuple[str, ...] = (
            ("opencode_vlm", "opencode_vlm_unverified", "vlm_depth_grounded", "agent_relabeled", "unknown")
            if (self.daemon.vision_has_seg and self.daemon.vision_backend == "sam3")
            else ("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown")
        )
        ver = self.daemon.memory.verify_stop_claim(
            robot_mem,
            target_label=self.target_category,
            stop_radius_m=self.stop_radius_m,
            require_current_keyframe_id=kf_id,
            excluded_producers=excluded,
        )
        if ver.allowed and (self.pre_stop_sensor_gate or self.max_surface_distance_m is not None):
            surface_det = best_det
            if surface_det is None:
                cand_matches = [
                    g
                    for g in (getattr(self.daemon, "current_detections", ()) or ())
                    if label_strict_match(self.target_category, getattr(g, "label", ""))
                    and not bool(getattr(g, "abstain", False))
                ]
                if cand_matches:
                    surface_det = min(
                        cand_matches,
                        key=lambda d: float(getattr(d, "surface_distance_m", float("inf"))),
                    )
            if surface_det is None:
                res = FinishCheckResult(
                    allowed=False,
                    reason="missing_current_detection_for_surface_gate",
                    metadata={
                        **ver.to_dict(),
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "hint": "STOP rejected: strict surface distance gate requires a matching foreground detection on the current frame.",
                    },
                )
                return self._finalize_gate_result(res)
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
            obs_k_arr: np.ndarray | None = None
            obs_t_arr: np.ndarray | None = None
            try:
                # 在实时对齐检查与冻结 PNG 回退前先做刚体/内参合同校验，防止坏标定退化成 stale_current_keyframe
                if "K" in obs_meta:
                    obs_k_arr = validate_camera_intrinsics_matrix(obs_meta["K"])
                if "T_body_cam_optical" in obs_meta:
                    obs_t_arr = validate_rigid_pose(obs_meta["T_body_cam_optical"])
            except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
                res = FinishCheckResult(
                    allowed=False,
                    reason="corrupt_calibration_for_surface_gate",
                    metadata={
                        **ver.to_dict(),
                        "current_kf_id": kf_id,
                        "error": str(exc),
                        "hint": "Calibration metadata K/T_body_cam_optical failed validation under strict surface distance gate.",
                    },
                )
                return self._finalize_gate_result(res)
            meas_K: Any = obs_meta.get("K")
            meas_T_bc: Any = obs_meta.get("T_body_cam_optical")
            meas_T_wb: Any = None
            meas_origin_xy: tuple[float, float] | None = None
            meas_origin_yaw: float | None = None
            live_depth_ok = is_valid_real_depth_array(depth_m)
            if depth_m is not None and not live_depth_ok:
                # 实时深度传感器返回布尔/字符串/非实数等非法数组时直接拒停，严禁借冻结 PNG 回退掩盖传感器损坏
                res = FinishCheckResult(
                    allowed=False,
                    reason="corrupt_live_depth_for_surface_gate",
                    metadata={
                        **ver.to_dict(),
                        "current_kf_id": kf_id,
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "hint": "STOP rejected: live depth sensor returned a non-real or corrupt array under strict surface distance gate.",
                    },
                )
                return self._finalize_gate_result(res)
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
                    and obs_k_arr is not None
                    and obs_t_arr is not None
                    and not isinstance(obs_meta.get("height"), bool)
                    and isinstance(obs_meta.get("height"), (int, np.integer))
                    and not isinstance(obs_meta.get("width"), bool)
                    and isinstance(obs_meta.get("width"), (int, np.integer))
                    and int(obs_meta["height"]) == int(depth_m.shape[0])  # type: ignore[union-attr]
                    and int(obs_meta["width"]) == int(depth_m.shape[1])  # type: ignore[union-attr]
                ):
                    live_K = self.daemon._build_camera_K(depth_m, has_sensor_pose=live_has_sp)
                    kf_pose = self.daemon.memory.graph.keyframe_poses.get(kf_id)
                    aligned_live = bool(
                        kf_pose is not None
                        and np.allclose(live_T_wb, kf_pose, rtol=0.0, atol=1e-4)
                        and np.allclose(live_T_bc, obs_t_arr, rtol=0.0, atol=1e-4)
                        and np.allclose(live_K, obs_k_arr, rtol=0.0, atol=1e-4)
                    )
                else:
                    live_K = (
                        self.daemon._build_camera_K(depth_m, has_sensor_pose=live_has_sp)
                        if live_depth_ok
                        else None
                    )
                if aligned_live:
                    # 对齐实时分支同样投影到机器人基座世界坐标并扣减 yaw_rad，避免相机偏航安装角与 swept_clearance 错位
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
                    # 仅在实时深度缺失或已移位且存在合法冻结深度时，回读冻结深度并严格核对观测尺寸
                    try:
                        raw_h = obs_meta["height"]
                        raw_w = obs_meta["width"]
                        if (
                            isinstance(raw_h, bool)
                            or not isinstance(raw_h, (int, np.integer))
                            or isinstance(raw_w, bool)
                            or not isinstance(raw_w, (int, np.integer))
                        ):
                            raise ValueError("non-integer observation dimensions")
                        exp_h = int(raw_h)
                        exp_w = int(raw_w)
                        depth_m = load_depth_16bit_png(
                            Path(cur_obs.depth_16bit_png_ref),
                            scale_m_per_unit=float(cur_obs.depth_scale_m_per_unit),
                        )
                        if exp_h <= 0 or exp_w <= 0 or int(depth_m.shape[0]) != exp_h or int(depth_m.shape[1]) != exp_w:
                            raise ValueError(
                                f"frozen depth shape {depth_m.shape[:2]} mismatches metadata ({exp_h}, {exp_w})"
                            )
                    except (OSError, ValueError, TypeError, OverflowError) as exc:
                        res = FinishCheckResult(
                            allowed=False,
                            reason="corrupt_frozen_depth_for_surface_gate",
                            metadata={
                                **ver.to_dict(),
                                "current_kf_id": kf_id,
                                "error": str(exc),
                                "hint": "Frozen keyframe depth PNG is unreadable or shape-mismatched; re-inspect before stopping.",
                            },
                        )
                        return self._finalize_gate_result(res)
                    meas_K = obs_meta["K"]
                    meas_T_bc = obs_meta["T_body_cam_optical"]
                    meas_T_wb = self.daemon.memory.graph.keyframe_poses[kf_id]
                    meas_origin_xy = (float(robot_mem[0]), float(robot_mem[1]))
                    meas_origin_yaw = float(yaw_rad)
                elif cur_obs is not None:
                    res = FinishCheckResult(
                        allowed=False,
                        reason="stale_current_keyframe_for_surface_gate",
                        metadata={
                            **ver.to_dict(),
                            "current_kf_id": kf_id,
                            "hint": "Current keyframe observation is misaligned or missing live/frozen depth; re-inspect before stopping.",
                        },
                    )
                    return self._finalize_gate_result(res)
                else:
                    meas_K = live_K
                    meas_T_bc = live_T_bc
                    meas_T_wb = live_T_wb
                    meas_origin_xy = (float(robot_mem[0]), float(robot_mem[1]))
                    meas_origin_yaw = float(yaw_rad)
            try:
                if meas_K is not None:
                    validate_camera_intrinsics_matrix(meas_K)
                if meas_T_bc is not None:
                    validate_rigid_pose(meas_T_bc)
                if meas_T_wb is not None:
                    validate_rigid_pose(meas_T_wb)
                measured_surface_m, live_bearing_deg = measure_detection_foreground_surface(
                    depth_m,
                    surface_det,
                    K=meas_K,
                    T_body_cam_optical=meas_T_bc,
                    T_world_body=meas_T_wb,
                    origin_world_xy=meas_origin_xy,
                    origin_yaw_rad=meas_origin_yaw,
                )
            except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
                res = FinishCheckResult(
                    allowed=False,
                    reason="corrupt_calibration_for_surface_gate",
                    metadata={
                        **ver.to_dict(),
                        "current_kf_id": kf_id,
                        "error": str(exc),
                        "hint": "Calibration metadata K/T_body_cam_optical failed validation under strict surface distance gate.",
                    },
                )
                return self._finalize_gate_result(res)
            if measured_surface_m is None or not math.isfinite(float(measured_surface_m)):
                res = FinishCheckResult(
                    allowed=False,
                    reason="unmeasurable_surface_distance_for_gate",
                    metadata={
                        **ver.to_dict(),
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "hint": "STOP rejected: valid foreground depth could not be measured under strict surface distance gate.",
                    },
                )
                return self._finalize_gate_result(res)
            bearing_deg = (
                float(live_bearing_deg)
                if live_bearing_deg is not None
                else float(getattr(surface_det, "bearing_deg", 0.0) or 0.0)
            )
            grid = getattr(self.daemon, "occ_grid", None)
            sweep = (grid.swept_clearance(robot_mem, yaw_rad + math.radians(bearing_deg))
                     if grid is not None else None)
            obstacle = sweep["obstacle_m"] if sweep else None
            if (
                self.max_surface_distance_m is not None
                and measured_surface_m > self.max_surface_distance_m
                and (obstacle is None or obstacle >= self.min_forward_clearance_m)
            ):
                if (
                    self.stop_advances_subtask
                    and self.pre_stop_sensor_gate
                    and self.pre_stop_rejects >= self.max_pre_stop_rejects
                ):
                    res = FinishCheckResult(
                        allowed=True,
                        reason="subtask_stop",
                        metadata={
                            **ver.to_dict(),
                            "measured_surface_m": measured_surface_m,
                            "max_surface_distance_m": self.max_surface_distance_m,
                            "pre_stop_bypassed_after_limit": True,
                            "pre_stop_reject_count": self.pre_stop_rejects,
                            "max_pre_stop_rejects": self.max_pre_stop_rejects,
                        },
                    )
                    if self.on_attempt_cb:
                        self.on_attempt_cb(res)
                    return res
                clearance_m = sweep["verified_free_m"] if sweep else None
                clr_note = f"{clearance_m:.2f} m confirmed" if sweep else "unknown"
                near_thresh = 1.50 if self.max_surface_distance_m <= 0.65 else 1.25
                approach_hint = (
                    "goto_pixel(..., standoff_m=0.15)"
                    if float(measured_surface_m) <= near_thresh
                    else "goto_pixel(...) without overriding standoff_m"
                )
                res = FinishCheckResult(
                    allowed=False,
                    reason="target_surface_too_far",
                    metadata={
                        **ver.to_dict(),
                        "measured_surface_m": measured_surface_m,
                        "max_surface_distance_m": self.max_surface_distance_m,
                        "forward_clearance_m": clearance_m,
                        "forward_clearance_evidence": sweep,
                        "bearing_deg": round(bearing_deg, 1),
                        "hint": (
                            f"STOP rejected: visible '{self.target_category}' foreground depth is "
                            f"{measured_surface_m:.2f} m (> {self.max_surface_distance_m:.2f} m strict gate) "
                            f"with {clr_note} walkable clearance ahead (bearing {bearing_deg:+.0f}deg). "
                            f"Approach closer via {approach_hint} or maneuver before stopping."
                        ),
                    },
                )
                return self._finalize_gate_result(res)

        if not ver.allowed and self.daemon.vision_has_seg and self.daemon.vision_backend == "sam3":
            hint = (
                f"STOP rejected ({ver.reason}, dist={ver.distance_m}): no verified SAM 3 pixel mask "
                f"consensus for '{self.target_category}' on current keyframe '{kf_id}' within "
                f"{self.stop_radius_m:.1f} m. Run inspect_vision or move closer with direct LOS."
            )
        elif not ver.allowed:
            hint = f"STOP rejected ({ver.reason}, dist={ver.distance_m}). Move closer or inspect."
        else:
            hint = "Verified target proximity within stop_radius."
        res = FinishCheckResult(
            allowed=ver.allowed,
            reason=ver.reason,
            metadata={**ver.to_dict(), "hint": hint},
        )
        return self._finalize_gate_result(res)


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
