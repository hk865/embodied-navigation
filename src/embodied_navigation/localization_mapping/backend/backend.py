"""编排点云预处理、回环搜索、图优化和地图到里程计的校正准入。"""

from __future__ import annotations

from collections import deque
from copy import copy
from pathlib import Path
from dataclasses import replace
import numpy as np

from . import accel
from ...perception.dynamic_lidar_filter import Se3Trajectory
from ...perception.dynamic_track_estimator import localization_health_from_backend_status
from .keyframes import Keyframe, voxel_downsample
from .map_store import MapStore
from .planar_ba import PlanarBaResult, refine_poses_oriented_planar_ba
from .pose_graph import invert, pose_difference
from .registration import icp_point_to_plane
from .scan_context import descriptor
from .static_landmarks import extract_keyframe_static_landmarks
from .config import BackendConfig, anisotropic_information, information
from .factor_graph import FactorGraph, GravityPrior, OrientedPlaneCluster, ProprioPreint, RelativeSE3
from .loop_proposer import LoopProposer, yaw_pose
from .optimizer import OptimizationScheduler
from .scan_preprocessor import ScanPreprocessor
from .verifier import LoopVerifierGate
from .session import MappingSession
from .map_core_bridge import capture_anchor
from .adaptive_scan import scan_health, update_scan
from .modality_scheduler import windows_overlap


class _FrameCheckpoint:
    """保存本地可变索引与游标，保留关键帧云和只读证据负载的共享引用。"""

    def __init__(self, session):
        owners = [session, session.graph, session.map, session.index, session.admission,
                  session.visual_index, session.color_index, session.dynamic_filter,
                  session.static_landmarks, session.subspace_hysteresis, session.optimizer,
                  session.scan_preprocessor, session.loop_proposer]
        if session.static_landmarks is not None:
            # 地标融合替换点云数组，原地修改的是属性和已观测关键帧集合。
            owners.extend(session.static_landmarks._landmarks.values())
        self.saved = [
            (owner, {key: copy(value) if isinstance(value, (dict, set, list, deque)) else value
                     for key, value in vars(owner).items()})
            for owner in owners if owner is not None
        ]

    def restore(self):
        for owner, attributes in self.saved:
            owner.__dict__ = attributes


class SlamBackend(MappingSession):
    def __init__(
        self,
        config: BackendConfig,
        *,
        prior_map: MapStore | None = None,
        map_bridge=None,
        frame_id="map",
        downsample=voxel_downsample,
        icp=icp_point_to_plane,
        global_solver=refine_poses_oriented_planar_ba,
    ):
        if prior_map is not None and map_bridge is not None:
            map_bridge = map_bridge.for_prior_session()
        super().__init__(config, prior_map, map_bridge=map_bridge, frame_id=frame_id)
        self.pending_publication = None
        self.scan_preprocessor = ScanPreprocessor(self, downsample=downsample)
        self.optimizer = OptimizationScheduler(self, global_solver=global_solver)
        self.verifier = LoopVerifierGate(self, icp=icp)
        self.loop_proposer = LoopProposer(self, self.verifier)

    @property
    def T_world_odom(self) -> np.ndarray | None:
        if self.pending_publication is not None:
            return self.pending_publication[3]
        return self._correction

    def observability_stats(self) -> dict:
        stats = dict(self.counters)
        if self.prior is not None:
            travel_m = None
            travel_since_last_loop_m = None
            last_loop_age_s = None
        else:
            raw_travel = 0.0 if self.previous_frame is None else float(self.path_m.get(self.previous_frame.key, 0.0))
            travel_m = raw_travel if np.isfinite(raw_travel) else None
            if travel_m is None:
                travel_since_last_loop_m = None
            elif self.loop_proposer.last_loop_path_m is None:
                travel_since_last_loop_m = travel_m
            else:
                delta_travel = float(travel_m - self.loop_proposer.last_loop_path_m)
                travel_since_last_loop_m = max(0.0, delta_travel) if np.isfinite(delta_travel) else None
            if self.previous_frame is None or self.loop_proposer.last_loop_stamp_ns is None:
                last_loop_age_s = None
            elif self.previous_frame.stamp_ns < self.loop_proposer.last_loop_stamp_ns:
                last_loop_age_s = None
            else:
                age = float((self.previous_frame.stamp_ns - self.loop_proposer.last_loop_stamp_ns) * 1e-9)
                last_loop_age_s = age if np.isfinite(age) else None
        stats.update(
            {
                "mode": "prior_localization" if self.prior is not None else "mapping",
                "travel_m": travel_m,
                "travel_since_last_loop_m": travel_since_last_loop_m,
                "last_loop_age_s": last_loop_age_s,
                "zupt_active": self.scan_preprocessor.zupt_anchor_kf is not None,
                "measured_query_submaps": int(self.measured_query_submaps),
                "measured_query_frames_total": int(self.measured_query_frames_total),
                "measured_target_submaps": int(self.measured_target_submaps),
                "measured_target_frames_total": int(self.measured_target_frames_total),
                "surface_checks": int(self.surface_checks),
                "surface_accepted": int(self.surface_accepted),
                "surface_rejected_by_reason": dict(self.surface_rejected_by_reason),
                "visual_candidates_proposed": int(self.visual_candidates_proposed),
                "visual_verified_count": int(self.visual_verified_count),
                "visual_fallback_count": int(self.visual_fallback_count),
                "visual_disagreement_count": int(self.visual_disagreement_count),
                "visual_loops_accepted": int(self.visual_loops_accepted),
                "visual_only_loops_accepted": int(self.visual_only_loops_accepted),
                "visual_seq_rejected": int(
                    0 if self.visual_index is None else self.visual_index.seq_rejected_count
                ),
                "color_sc_rescored": int(self.color_sc_rescored),
                "color_sc_rejected": int(self.color_sc_rejected),
                "hybrid_same_heading_visual_accepted": int(self.hybrid_same_heading_visual_accepted),
                "hybrid_same_heading_visual_rejected": int(self.hybrid_same_heading_visual_rejected),
                "hybrid_reverse_lidar_accepted": int(self.hybrid_reverse_lidar_accepted),
                "planar_ba_enabled": bool(self.config.planar_ba_enabled),
                "planar_ba_cpp_available": bool(accel.get_accel_status()[0]),
                "planar_ba_degraded": bool(self.config.planar_ba_enabled and not accel.get_accel_status()[0]),
                "cpp_accel_error": accel.get_accel_status()[1],
                "floor_gravity_world_calibration_enabled": bool(self.config.floor_gravity_world_calibration),
                "gravity_world_calibrated": bool(self.gravity_world_calibrated),
                "gravity_world": self.gravity_world.tolist(),
                "static_landmarks_total": 0 if self.static_landmarks is None else int(self.static_landmarks.landmark_count),
                "static_landmarks_evicted": 0 if self.static_landmarks is None else int(self.static_landmarks.evicted_count),
            }
        )
        return stats

    def save_map(self, directory: Path) -> None:
        self.map.save(directory)

    def localization_health(self) -> dict:
        """返回定位健康摘要。"""
        health = localization_health_from_backend_status(self.observability_stats())
        if self.pose_health is not None:
            payload = self.pose_health.as_dict()
            if self.pose_health.source_snapshot_key is None and self.pose_health.tracking_status_after_aid != "lost":
                payload.update({k: health[k] for k in health.keys() & payload.keys()})
            health.update(payload)
        return health

    def ingest(
        self,
        keyframe: Keyframe,
        *,
        point_times_s: np.ndarray | None = None,
        trajectory: Se3Trajectory | None = None,
        proprio_preint: ProprioPreint | None = None,
        available_ns: int | None = None,
        aid_candidates=(),
        consumed_pixel_ids=(),
        consumed_imu_windows=(),
    ) -> dict:
        """处理一个关键帧，将失败原因写入事件。"""
        event = {"key": keyframe.key, "stamp_ns": keyframe.stamp_ns}
        if self.pending_publication is not None:
            pending_frame = self.pending_publication[0]
            if pending_frame.key != keyframe.key:
                return dict(event, error="previous pose publication pending", retryable=True)
            return self._finish_publication()
        previous_correction = self._correction
        checkpoint = _FrameCheckpoint(self) if self.map_bridge is not None else None
        try:
            self.available_ns = keyframe.stamp_ns if available_ns is None else available_ns
            if self.available_ns < keyframe.stamp_ns:
                raise ValueError("scan publication predates observation")
            if self.pose_health is not None and self.pose_health.epoch != keyframe.key[0]:
                self.subspace_hysteresis.reset()
            self.scan_snapshot = self.map_bridge.freeze(self.available_ns) if self.map_bridge is not None else None
            self.evidence_snapshot = (self.map_bridge.freeze_evidence(self.available_ns)
                                      if self.map_bridge is not None and self.prior is not None else self.scan_snapshot)
            self.scan_matrices = None
            if proprio_preint is not None:
                if (
                    self.prior is not None or self.previous_frame is None
                    or proprio_preint.source != self.previous_frame.key or proprio_preint.target != keyframe.key
                    or proprio_preint.prior.timestamp_ns != keyframe.stamp_ns or not proprio_preint.prior.valid
                    or proprio_preint.prior.window_start_ns not in (None, self.previous_frame.stamp_ns)
                ):
                    raise ValueError("本体增量必须有效并对应本次建图相邻关键帧和窗尾时间")
            active_kf = self.scan_preprocessor.prepare(keyframe, event, point_times_s, trajectory)
            if active_kf is None:
                self.pose_health = scan_health(self, keyframe)
                event["pose_health"] = self.pose_health.as_dict()
                event["T_world_odom"] = None if self._correction is None else self._correction.tolist()
                return event
            self.used_observations.update(keyframe.selected_observation_ids)
            self.used_pixels.update(consumed_pixel_ids)
            self.used_windows = list(dict.fromkeys((*self.used_windows, *consumed_imu_windows)))
            active_kf = update_scan(self, active_kf, aid_candidates, consumed_pixel_ids, consumed_imu_windows)
            if active_kf.measurement_information:
                event["measurement_information"] = dict(active_kf.measurement_information,
                                                       tangent_order="scaled_rot_B_trans_odom", scale_l0_m=2.)
            desc = descriptor(active_kf.points_body(), self.config.scan_context)
            if self.prior is None:
                event.update(self._map_step(active_kf, desc, proprio_preint))
            else:
                event.update(self._relocalize_step(active_kf, desc))
            health = scan_health(self, active_kf, lost=event.get("lost", False))
            if self.config.use_measured_submaps and self.config.measured_submap.use_query_submap:
                sub_cfg = self.config.measured_submap
                keep_history = max(sub_cfg.max_frames - 1, sub_cfg.submap_window or 0)
                if keep_history > 0:
                    self.source_frames.append(active_kf)
                    if len(self.source_frames) > keep_history:
                        self.source_frames = self.source_frames[-keep_history:]
            if self.map_bridge is not None and (self.prior is None or self._tracking):
                self.pending_publication = (active_kf, dict(event), health, previous_correction, checkpoint)
                return self._finish_publication()
            self.pose_health = health
            event["pose_health"] = health.as_dict()
        except OSError as error:
            if checkpoint is not None:
                checkpoint.restore()
            self.last_error = str(error)
            event.update(error=self.last_error, retryable=True)
        except Exception as error:  # 单帧异常记录在回执中，后续帧仍可进入后端。
            if checkpoint is not None:
                checkpoint.restore()
            self.last_error = f"{type(error).__name__}: {error}"
            event["error"] = self.last_error
        finally:
            self.current_static_persistence = None
        event["T_world_odom"] = None if self._correction is None else self._correction.tolist()
        return event

    def _finish_publication(self):
        """回执丢失时重送原事务，收到回执后才交付同一次解的健康度。"""
        frame, before, health, _, checkpoint = self.pending_publication
        event = dict(before)
        try:
            revision = self.publish_map_poses("causal_online", frame)
        except (OSError, ValueError, RuntimeError) as error:
            if isinstance(error, ValueError) and str(error) in (
                    "stale base pose revision", "pose publication time precedes earlier revision"):
                # 核心先核对幂等回执，再检查父版本；明确拒绝证明本事务从未提交。
                checkpoint.restore()
                rejected = {key: before[key] for key in ("key", "stamp_ns", "coverage_receipt") if key in before}
                return dict(rejected, skipped=True, skipped_reason="stale_pose_revision",
                            T_world_odom=None if self._correction is None else self._correction.tolist())
            self.last_error = f"{type(error).__name__}: {error}"
            return dict(event, error=self.last_error, retryable=True)
        self.pose_health = replace(health, pose_revision=revision)
        self.pending_publication = None
        self.last_error = None
        event.update(pose_revision=revision, pose_health=self.pose_health.as_dict(),
                     T_world_odom=None if self._correction is None else self._correction.tolist())
        return event

    def _map_step(self, keyframe: Keyframe, desc: np.ndarray, proprio_preint: ProprioPreint | None) -> dict:
        prev_kf = self.previous_frame
        zupt_mode, delta_use, odom_repaired = self.scan_preprocessor.add_node(keyframe)
        if proprio_preint is not None:
            prior = proprio_preint.prior
            # 旧的整窗本体增量同时吸收了惯导传播与足端信息，不能再叠加其中任一来源。
            window = (prev_kf.stamp_ns, prior.timestamp_ns)
            sources = ((prior.imu_source_id, *window), ("contact:" + prior.imu_source_id, *window))
            if self.used_observations.isdisjoint(prior.observation_ids) and not windows_overlap(self.used_windows, sources):
                self.graph.add_factor(proprio_preint)
                self.used_observations.update(prior.observation_ids)
                self.used_windows.extend(sources)
        self.graph_version += 1
        self.current_visual_pair = self.visual_index.extract(keyframe) if self.visual_index is not None else None
        self.current_color_desc = self.color_index.compute(keyframe) if self.color_index is not None else None
        if self.static_landmarks is not None and len(keyframe.points_lidar) > 0:
            pts_body = keyframe.points_body()
            pw = (
                self.current_static_persistence
                if self.current_static_persistence is not None and len(self.current_static_persistence) == len(pts_body)
                else None
            )
            self.current_static_obs = extract_keyframe_static_landmarks(
                pts_body,
                self.graph.pose(keyframe.key),
                self.static_landmarks.config,
                persistence_weights=pw,
            )
        else:
            self.current_static_obs = []
        try:
            loop_key, rejected, rejected_kind = self.loop_proposer.find_loop(keyframe, desc, is_zupt=zupt_mode is not None)
            self.map.add(keyframe, self.graph.pose(keyframe.key), desc)
            self.index.add(keyframe.key, desc)
            if self.visual_index is not None:
                self.visual_index.add(self.map.keyframes[keyframe.key], precomputed=self.current_visual_pair)
            if self.color_index is not None:
                self.color_index.add(keyframe.key, self.current_color_desc)
            if self.static_landmarks is not None:
                self.static_landmarks.add_keyframe(
                    keyframe.key,
                    keyframe.points_body(),
                    self.graph.pose(keyframe.key),
                    precomputed_obs=self.current_static_obs,
                )
        finally:
            self.current_visual_pair = None
            self.current_color_desc = None
            self.current_static_obs = []
        optimized = self.optimizer.after_keyframe(loop_key, zupt_mode)
        if self._correction is None:
            self._correction = np.eye(4)
        C_graph = self.graph.pose(keyframe.key) @ invert(keyframe.T_odom_body)
        if odom_repaired and prev_kf is not None:
            # 仅基于“已发布 C + 经前后帧点云 ICP 验证的局部相对运动 delta_use”构造即时修复候选，
            # 杜绝把同帧未经多帧确认的回环/BA 图修正夹带进单帧即时采纳通道。
            C_local_repair = (self._correction @ prev_kf.T_odom_body @ delta_use) @ invert(keyframe.T_odom_body)
            status = self._propose_immediate(C_local_repair, keyframe)
            if optimized:
                dt_opt, dr_opt = pose_difference(
                    C_local_repair @ keyframe.T_odom_body, C_graph @ keyframe.T_odom_body
                )
                if dt_opt > 1e-4 or dr_opt > 1e-4:
                    opt_status = self.offer_correction(C_graph, keyframe)
                    if opt_status == "pending":
                        self.admission.seed_anchored(C_graph, keyframe.T_odom_body, keyframe.stamp_ns)
        elif zupt_mode is not None and not optimized:
            status = self._propose_anchored(C_graph, keyframe)
        else:
            status = self.offer_correction(C_graph, keyframe)
            if optimized and status == "pending":
                self.admission.seed_anchored(C_graph, keyframe.T_odom_body, keyframe.stamp_ns)
        event = {"loop": loop_key is not None, "loop_key": loop_key, "adopted": status == "adopted"}
        if optimized:
            event["graph_optimized"] = True
        if odom_repaired:
            event["odom_repaired"] = True
        if zupt_mode is not None:
            event["zupt"] = zupt_mode
        if rejected is not None:
            event["loop_rejected"] = rejected
            event["loop_rejected_kind"] = rejected_kind
        return event

    def _relocalize_step(self, keyframe: Keyframe, desc: np.ndarray) -> dict:
        if self.static_landmarks is not None:
            self.current_static_obs = extract_keyframe_static_landmarks(
                keyframe.points_body(), keyframe.T_odom_body, self.static_landmarks.config)
        search = None
        T_world_body = None
        if not self._tracking:
            search = "global"
            match = self.loop_proposer.search(self.prior, keyframe, desc, None, self._prior_submap)
            T_world_body = None if match is None else match[1].T_target_source
        else:
            self._since_check += 1
            if self._since_check >= self.config.relocalize_every:
                self._since_check = 0
                search = "local"
                T_world_body = self._track(keyframe)
        status = None
        if T_world_body is not None:
            status = self.offer_correction(T_world_body @ invert(keyframe.T_odom_body), keyframe)
        if search == "local":
            self._count_failure(status in (None, "rejected"))
        if status == "adopted":
            self._tracking, self._failures, self._since_check = True, 0, 0
        if self._tracking and self._correction is not None:
            self.map.add(keyframe, self._correction @ keyframe.T_odom_body, desc)
        return {
            "search": search,
            "relocalized": status in ("adopted", "pending"),
            "adopted": status == "adopted",
            "lost": not self._tracking,
        }

    def _track(self, keyframe: Keyframe) -> np.ndarray | None:
        T_init = self._correction @ keyframe.T_odom_body
        target = self.prior.submap(T_init[:3, 3], self.config.submap_radius_m)
        result = self.verifier.register(keyframe.points_body(), target, T_init)
        return None if result is None else result.T_target_source

    def _prior_submap(self, key, *, exclude_keys: set | None = None) -> np.ndarray:
        return self.prior.submap(self.prior.poses[key][:3, 3], self.config.submap_radius_m,
                                 exclude_keys=exclude_keys or ())

    def _count_failure(self, failed: bool) -> None:
        """连续重定位失败后重启全局搜索，保留最后发布的校正。"""
        self._failures = self._failures + 1 if failed else 0
        if self._failures >= self.config.lost_after:
            self._tracking, self._failures = False, 0
            self.admission = self._new_admission()

    def refine_planar_ba(
        self,
        *,
        outer_rounds: int | None = None,
        inner_iterations: int | None = None,
        update_correction: bool = False,
    ) -> PlanarBaResult:
        return self.optimizer.refine_planar_ba(outer_rounds=outer_rounds, inner_iterations=inner_iterations, update_correction=update_correction)

    def refine_window_planar_ba(
        self,
        window_size: int | None = None,
        *,
        outer_rounds: int = 1,
        inner_iterations: int | None = None,
    ) -> PlanarBaResult:
        return self.optimizer.refine_window_planar_ba(window_size, outer_rounds=outer_rounds, inner_iterations=inner_iterations)

    def publish_map_poses(self, stage, keyframe=None):
        """将本次已提交的全部变形锚一次提交，普通图计数不充当对外修订。"""
        local_id = self.map_bridge.local_id
        poses = {local_id(capture_anchor(k)): pose for k, pose in self.optimizer.pending_poses.items()}
        if keyframe is not None:
            poses[local_id(capture_anchor(keyframe.key))] = self.map.poses[keyframe.key]
        poses.update(self.scan_preprocessor.bootstrap_poses(poses, keyframe))
        parent = self.evidence_snapshot if stage == "causal_online" else self.map_bridge.evidence_view.latest()
        if poses:
            receipt = self.map_bridge.publish(poses, self.available_ns, stage, parent=parent)
            self.optimizer.pending_poses.clear()
            if receipt is not None:
                return receipt.pose_revision
        return parent.key.pose_revision

    def finalize(self) -> dict:
        if self.pending_publication is not None:
            event = self._finish_publication()
            if "error" in event:
                raise RuntimeError(event["error"])
        result = self.optimizer.finalize()
        if self.map_bridge is not None and self.prior is None and self.optimizer.pending_poses:
            result["pose_revision"] = self.publish_map_poses("global_final")
        return result
