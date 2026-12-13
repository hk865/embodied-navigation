"""由后端各求解服务共同持有的建图会话。"""

from __future__ import annotations

import numpy as np

from ...perception.dynamic_lidar_filter import DynamicLidarFilterConfig, PerPointDynamicLidarFilter
from .color_scan_context import ColorScanContextIndex
from .correction import CorrectionAdmission
from .keyframes import Keyframe
from .map_store import MapStore
from .scan_context import ScanContextIndex
from .static_landmarks import StaticLandmarkMap, StaticLandmarkObs
from .visual_retrieval import VisualIndex
from .config import BackendConfig
from .factor_graph import FactorGraph
from .observability import SubspaceHysteresis


class MappingSession:
    """保存一轮建图或重定位共享的图、索引、里程及校正状态。"""
    def __init__(self, config: BackendConfig, prior_map: MapStore | None = None, *, map_bridge=None, frame_id="map"):
        self.frame_id = frame_id
        self.map_bridge = map_bridge
        self.scan_snapshot = None
        self.evidence_snapshot = None
        self.pose_health = None
        self.scan_matrices = None
        self.subspace_hysteresis = SubspaceHysteresis()
        self.used_observations = set()
        self.used_pixels = set()
        self.used_windows = []
        self.available_ns = 0
        self.config = config
        self.prior = prior_map
        store_voxel_m = (
            config.map_voxel_m
            if config.fine_icp_voxel_m is None
            else min(config.map_voxel_m, config.fine_icp_voxel_m)
        )
        self.map = MapStore(store_voxel_m)
        self.graph = FactorGraph(cauchy_scale=config.cauchy_scale)
        self.index = ScanContextIndex(config.scan_context)
        self.visual_index = (
            VisualIndex(config.visual_retrieval, seq_consistency=config.visual_seq_consistency)
            if config.use_visual_retrieval
            else None
        )
        self.color_index = (
            ColorScanContextIndex(
                config.scan_context,
                min_color_bins=config.color_sc_min_bins,
                color_weight=config.color_sc_weight,
                max_color_distance=config.color_sc_max_distance,
                max_time_delta_s=config.visual_retrieval.max_time_delta_s,
            )
            if config.color_sc_enabled
            else None
        )
        self.admission = self._new_admission()
        self.loop_count = 0
        self.visual_candidates_proposed = 0
        self.visual_verified_count = 0
        self.visual_fallback_count = 0
        self.visual_disagreement_count = 0
        self.visual_loops_accepted = 0
        self.visual_only_loops_accepted = 0
        self.color_sc_rescored = 0
        self.color_sc_rejected = 0
        self.hybrid_same_heading_visual_accepted = 0
        self.hybrid_same_heading_visual_rejected = 0
        self.hybrid_reverse_lidar_accepted = 0
        self.last_match_visual = False
        self.last_match_visual_only = False
        self.current_visual_pair = None
        self.current_color_desc = None
        self.last_loop_query_keys: tuple = ()
        self.last_loop_target_keys: tuple = ()
        self.measured_query_submaps = 0
        self.measured_target_submaps = 0
        self.measured_query_frames_total = 0
        self.measured_target_frames_total = 0
        self.surface_checks = 0
        self.surface_accepted = 0
        self.surface_rejected_by_reason: dict[str, int] = {}
        self.last_error: str | None = None
        self.previous_frame: Keyframe | None = None
        self.source_frames: list[Keyframe] = []
        self.up_body: dict = {}
        self.floor_normal_body: dict = {}
        self.gravity_world: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.gravity_world_calibrated: bool = False
        self.graph_version: int = 0
        self.path_m: dict = {}  # 各关键帧对应的累计里程
        self.counters = {
            "loops_skipped_spacing": 0,
            "loops_skipped_zupt": 0,
            "loops_rejected_tilt": 0,
            "loops_rejected_degenerate": 0,
            "zupt_full_stop_count": 0,
            "zupt_pivot_count": 0,
            "floor_planes_detected": 0,
            "floor_coplanar_edges": 0,
            "floor_gravity_priors_added": 0,
            "xicp_degenerate_loops": 0,
            "odometry_icp_checked": 0,
            "odometry_icp_repaired": 0,
            "planar_ba_attempts": 0,
            "planar_ba_runs": 0,
            "planar_ba_window_runs": 0,
            "planar_ba_global_runs": 0,
            "planar_ba_committed": 0,
            "planar_ba_skipped_no_cpp": 0,
            "planar_ba_clusters": 0,
            "planar_ba_obs": 0,
            "planar_ba_wall_s": 0.0,
            "retroactive_pruned_keyframes": 0,
            "retroactive_pruned_points": 0,
            "semi_static_voxels_evicted": 0,
            "static_landmarks_total": 0,
            "static_landmarks_evicted": 0,
            "static_landmark_candidates_proposed": 0,
            "static_landmark_loops_accepted": 0,
            "dynamic_points_filtered": 0,
            "static_points_kept": 0,
            "dynamic_clusters_detected": 0,
        }
        self._correction: np.ndarray | None = None
        self._tracking = False
        self._failures = 0
        self._since_check = 0
        self.dynamic_filter = (
            PerPointDynamicLidarFilter(
                DynamicLidarFilterConfig(
                    voxel_m=config.dynamic_voxel_m,
                    surface_tolerance_m=config.dynamic_surface_tolerance_m,
                    vertical_beam_gait_margin_deg=config.dynamic_vertical_beam_gait_margin_deg,
                    azimuth_guard_deg=config.dynamic_azimuth_guard_deg,
                    semi_static_evict_clears=config.dynamic_semi_static_evict_clears,
                )
            )
            if config.dynamic_filter_enabled
            else None
        )
        self.static_landmarks: StaticLandmarkMap | None = (
            StaticLandmarkMap(config.static_landmark)
            if (config.static_landmark_loop_enabled or config.static_landmark_surface_aug_enabled)
            else None
        )
        self.current_static_obs: list[StaticLandmarkObs] = []
        self.current_static_persistence: np.ndarray | None = None
        self.last_match_constellation: bool = False
        # 最近一帧预处理器检出的动态簇（重力对齐 odom 系与机体系 (2, 3) AABB，供 LVFT 无俯仰偏置发布）。
        self.latest_dynamic_clusters_body: tuple[np.ndarray, ...] = ()
        self.latest_dynamic_clusters_odom: tuple[np.ndarray, ...] = ()
        if prior_map is not None:
            for key, desc in prior_map.descriptors.items():
                self.index.add(key, desc)
                prior_kf = prior_map.keyframes[key]
                if self.static_landmarks is not None:
                    self.static_landmarks.add_keyframe(key, prior_kf.points_body(), prior_map.poses[key])
                if self.visual_index is not None:
                    self.visual_index.add(prior_kf)
                if self.color_index is not None:
                    self.color_index.add_keyframe(prior_kf)

    def offer_correction(self, C: np.ndarray, keyframe: Keyframe) -> str:
        """通过校正准入门提交候选并返回状态。"""
        rejections = len(self.admission.rejections)
        ref = self._correction if (self.prior is None and self.config.zupt_enabled) else None
        adopted = self.admission.propose(C, keyframe.T_odom_body, keyframe.stamp_ns, reference_C=ref)
        if adopted is not None:
            self._correction = adopted
            return "adopted"
        return "rejected" if len(self.admission.rejections) > rejections else "pending"

    def _propose_anchored(self, C: np.ndarray, keyframe: Keyframe) -> str:
        """将零速锚定的校正提交给时间窗与跳变门。"""
        rejections = len(self.admission.rejections)
        adopted = self.admission.propose_anchored(
            C, keyframe.T_odom_body, keyframe.stamp_ns, reference_C=self._correction
        )
        if adopted is not None:
            self._correction = adopted
            return "adopted"
        return "rejected" if len(self.admission.rejections) > rejections else "pending"

    def _propose_immediate(self, C: np.ndarray, keyframe: Keyframe) -> str:
        """通过跳变门采纳点云验证的里程计修复。"""
        rejections = len(self.admission.rejections)
        adopted = self.admission.propose_immediate(
            C, keyframe.T_odom_body, keyframe.stamp_ns, reference_C=self._correction
        )
        if adopted is not None:
            self._correction = adopted
            return "adopted"
        return "rejected" if len(self.admission.rejections) > rejections else "pending"

    def _new_admission(self) -> CorrectionAdmission:
        c = self.config
        mapping = self.prior is None
        return CorrectionAdmission(
            confirmations=c.confirmations,
            window_s=c.window_s,
            agree_translation_m=c.agree_translation_m,
            agree_rotation_rad=c.agree_rotation_rad,
            max_jump_translation_m=c.loop_max_jump_translation_m if mapping else c.max_jump_translation_m,
            max_jump_rotation_rad=c.loop_max_jump_rotation_rad if mapping else c.max_jump_rotation_rad,
        )
