"""编排点云预处理、回环搜索、图优化和地图到里程计的校正准入。"""

from __future__ import annotations

from pathlib import Path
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


class SlamBackend(MappingSession):
    def __init__(
        self,
        config: BackendConfig,
        *,
        prior_map: MapStore | None = None,
        downsample=voxel_downsample,
        icp=icp_point_to_plane,
        global_solver=refine_poses_oriented_planar_ba,
    ):
        super().__init__(config, prior_map)
        self.scan_preprocessor = ScanPreprocessor(self, downsample=downsample)
        self.optimizer = OptimizationScheduler(self, global_solver=global_solver)
        self.verifier = LoopVerifierGate(self, icp=icp)
        self.loop_proposer = LoopProposer(self, self.verifier)

    @property
    def T_world_odom(self) -> np.ndarray | None:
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
        return localization_health_from_backend_status(self.observability_stats())

    def ingest(
        self,
        keyframe: Keyframe,
        *,
        point_times_s: np.ndarray | None = None,
        trajectory: Se3Trajectory | None = None,
        proprio_preint: ProprioPreint | None = None,
    ) -> dict:
        """处理一个关键帧，将失败原因写入事件。"""
        event = {"key": keyframe.key, "stamp_ns": keyframe.stamp_ns}
        try:
            if proprio_preint is not None:
                if (
                    self.prior is not None or self.previous_frame is None
                    or proprio_preint.source != self.previous_frame.key or proprio_preint.target != keyframe.key
                    or proprio_preint.prior.timestamp_ns != keyframe.stamp_ns or not proprio_preint.prior.valid
                ):
                    raise ValueError("本体增量必须有效并对应本次建图相邻关键帧和窗尾时间")
            active_kf = self.scan_preprocessor.prepare(keyframe, event, point_times_s, trajectory)
            if active_kf is None:
                event["T_world_odom"] = None if self._correction is None else self._correction.tolist()
                return event
            desc = descriptor(active_kf.points_body(), self.config.scan_context)
            if self.prior is None:
                event.update(self._map_step(active_kf, desc, proprio_preint))
            else:
                event.update(self._relocalize_step(active_kf, desc))
            if self.config.use_measured_submaps and self.config.measured_submap.use_query_submap:
                sub_cfg = self.config.measured_submap
                keep_history = max(sub_cfg.max_frames - 1, sub_cfg.submap_window or 0)
                if keep_history > 0:
                    self.source_frames.append(active_kf)
                    if len(self.source_frames) > keep_history:
                        self.source_frames = self.source_frames[-keep_history:]
        except Exception as error:  # 单帧异常记录在回执中，后续帧仍可进入后端。
            self.last_error = f"{type(error).__name__}: {error}"
            event["error"] = self.last_error
        finally:
            self.current_static_persistence = None
        event["T_world_odom"] = None if self._correction is None else self._correction.tolist()
        return event

    def _map_step(self, keyframe: Keyframe, desc: np.ndarray, proprio_preint: ProprioPreint | None) -> dict:
        prev_kf = self.previous_frame
        zupt_mode, delta_use, odom_repaired = self.scan_preprocessor.add_node(keyframe)
        if proprio_preint is not None:
            self.graph.add_factor(proprio_preint)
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
        if self._correction is not None:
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
        return self.prior.submap(self.prior.poses[key][:3, 3], self.config.submap_radius_m)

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

    def finalize(self) -> dict:
        return self.optimizer.finalize()
