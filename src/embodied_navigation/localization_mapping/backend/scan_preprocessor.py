"""关键帧点云预处理、零速检测和里程计边修复。"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import hashlib

import numpy as np
from scipy.spatial import cKDTree
from ...perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig, Se3Trajectory, ray_protection, scan_ray_geometry,
)
from .map_core_bridge import BeamEvidence, build_frame_batch, capture_anchor
from .floor_plane import FloorPlaneMeasurement, detect_floor_plane, project_coplanar_odom_delta
from .keyframes import Keyframe, transform_points, voxel_downsample
from .pose_graph import invert, project_so3, rotation_angle
from .registration import plane_correspondences, estimate_normals, icp_point_to_plane
from .scan_context import descriptor
from .config import anisotropic_information
from .factor_graph import RelativeSE3, GravityPrior
from .session import MappingSession


class ScanPreprocessor:
    def __init__(self, state: MappingSession, *, downsample=voxel_downsample):
        self.state = state
        self.downsample = downsample
        self._prev_odom_check_pts: tuple[object, np.ndarray] | None = None
        self.zupt_anchor_kf: Keyframe | None = None
        self._zupt_recovery_anchor: Keyframe | None = None
        self._floor_measurements: dict[object, FloorPlaneMeasurement] = {}
        self._latest_capture_host = {}
        self._bootstrap_hosts = {}
        self._unlocated_epochs = set()
        self._input_odom_pose = None

    def _retroactively_prune_history(
        self,
        cleared_voxel_keys: frozenset[tuple[int, int, int]],
        *,
        exclude_key: object = None,
    ) -> tuple[int, int]:
        """Layer 2 非因果回溯：剔除滞后窗口内历史关键帧残留的已清空体素动态残影并刷新 SC 索引。"""
        if self.state.dynamic_filter is None or not cleared_voxel_keys or len(self.state.map.keyframes) == 0:
            return 0, 0
        lag = self.state.config.dynamic_retroactive_lag_keyframes
        min_rem = self.state.config.dynamic_retroactive_min_removed_points
        inv_voxel = 1.0 / float(self.state.dynamic_filter.config.voxel_m)
        recent_keys = list(self.state.map.keyframes)[-lag:]
        pruned_kfs = 0
        pruned_pts = 0
        source_by_key = {sf.key: i for i, sf in enumerate(self.state.source_frames)}
        for old_key in recent_keys:
            if old_key == exclude_key:
                continue
            kf_old = self.state.map.keyframes.get(old_key)
            if kf_old is None or len(kf_old.points_lidar) < 8:
                continue
            # 前端体素网格运行于连续 odom 系（无回环跳变），必须用 T_odom_body 对齐后再比对体素键。
            pts_odom = transform_points(kf_old.T_odom_body @ kf_old.T_body_lidar, kf_old.points_lidar)
            v_idx = np.floor(pts_odom * inv_voxel).astype(np.int64)
            hit_cleared = np.fromiter(
                ((int(r[0]), int(r[1]), int(r[2])) in cleared_voxel_keys for r in v_idx),
                dtype=bool,
                count=len(v_idx),
            )
            n_hit = int(np.count_nonzero(hit_cleared))
            if n_hit < min_rem or int(len(pts_odom) - n_hit) < 8:
                continue
            pts_lidar_clean = kf_old.points_lidar[~hit_cleared]
            pts_body_clean = transform_points(kf_old.T_body_lidar, pts_lidar_clean)
            desc_clean = descriptor(pts_body_clean, self.state.config.scan_context)
            removed = self.state.map.update_points(old_key, pts_lidar_clean, desc_clean)
            if removed <= 0:
                continue
            self.state.index.update(old_key, desc_clean)
            if old_key in source_by_key:
                src_i = source_by_key[old_key]
                self.state.source_frames[src_i] = self.state.map.keyframes[old_key]
            pruned_kfs += 1
            pruned_pts += removed
        self.state.counters["retroactive_pruned_keyframes"] += pruned_kfs
        self.state.counters["retroactive_pruned_points"] += pruned_pts
        return pruned_kfs, pruned_pts

    @staticmethod
    def _estimate_zero_translation_shift(
        p_rot: np.ndarray,
        prev_pts: np.ndarray,
        tree: cKDTree,
        inlier_dist_m: float,
        *,
        init_shift: np.ndarray | None = None,
        iterations: int = 3,
    ) -> tuple[np.ndarray, float] | None:
        """估计点到平面平移及残差均方根；对应点不足或退化时返回空值。"""
        if len(prev_pts) < 50:
            return None
        normals = estimate_normals(prev_pts, tree)
        shift = np.zeros(3, dtype=np.float64) if init_shift is None else np.array(init_shift, dtype=np.float64)
        res = np.empty(0, dtype=np.float64)
        for _ in range(iterations):
            moved = p_rot + shift
            _, res, n = plane_correspondences(moved, prev_pts, normals, tree, inlier_dist_m)
            if len(res) < 50:
                return None
            H = n.T @ n
            eig = np.linalg.eigvalsh(H)
            if eig[-1] <= 0.0 or eig[0] <= 0.02 * eig[-1]:
                return None
            step = np.linalg.solve(H, -(n.T @ res))
            shift += step
            if float(np.linalg.norm(step)) < 1e-4:
                break
        _, res_final, _ = plane_correspondences(p_rot + shift, prev_pts, normals, tree, inlier_dist_m)
        if len(res_final) < 50:
            return None
        rms = float(np.sqrt(np.mean(res_final * res_final)))
        return shift, rms

    def _shift_is_zero(self, est: tuple[np.ndarray, float] | None) -> bool:
        """估计的平移须同时满足绝对阈值与残差噪声门。"""
        if est is None:
            return False
        shift, rms = est
        norm = float(np.linalg.norm(shift))
        return norm <= self.state.config.zupt_max_measured_shift_m and norm <= 2.5 * rms + 0.005

    def _detect_zupt(
        self, previous: Keyframe, keyframe: Keyframe, delta_odom: np.ndarray
    ) -> tuple[str | None, np.ndarray | None]:
        """通过点云几何检测平移静止，区分完全静止与原地旋转。"""
        c = self.state.config
        if not c.stationary.enabled:
            return None, None
        anchor = self.zupt_anchor_kf if self.zupt_anchor_kf is not None else previous
        # 同时检查前一帧和静止段锚点，在重力对齐的平面中比较平移。

        step_dxy = float(
            np.hypot(
                keyframe.T_odom_body[0, 3] - previous.T_odom_body[0, 3],
                keyframe.T_odom_body[1, 3] - previous.T_odom_body[1, 3],
            )
        )
        anchor_dxy = float(
            np.hypot(
                keyframe.T_odom_body[0, 3] - anchor.T_odom_body[0, 3],
                keyframe.T_odom_body[1, 3] - anchor.T_odom_body[1, 3],
            )
        )
        if step_dxy > c.stationary.max_odom_xy_m or anchor_dxy > c.stationary.max_odom_xy_m:
            return None, None
        zupt_voxel_m = max(c.map_voxel_m, 0.2)
        anchor_pts = self.downsample(anchor.points_body(), zupt_voxel_m)
        curr_pts = self.downsample(keyframe.points_body(), zupt_voxel_m)
        if len(anchor_pts) < 50 or len(curr_pts) < 50:
            return None, None
        delta_anchor = invert(anchor.T_odom_body) @ keyframe.T_odom_body
        R_odom_anchor = project_so3(delta_anchor[:3, :3])
        R_anchor_prev = project_so3((invert(self.state.graph.pose(anchor.key)) @ self.state.graph.pose(previous.key))[:3, :3])
        R_prev_step = project_so3(R_anchor_prev @ delta_odom[:3, :3])
        tree = cKDTree(anchor_pts)
        p_rot = curr_pts @ R_prev_step.T
        d_zero, _ = tree.query(p_rot)
        R_pivot = R_prev_step
        if rotation_angle(R_prev_step, R_odom_anchor) > 1e-4:
            p_odom = curr_pts @ R_odom_anchor.T
            d_odom, _ = tree.query(p_odom)
            if float(np.mean(d_odom)) + 1e-4 < float(np.mean(d_zero)):
                p_rot, d_zero, R_pivot = p_odom, d_odom, R_odom_anchor
        rot_anchor = rotation_angle(np.eye(3), R_pivot)
        # 无旋转假设配准更好时拒绝虚假的航向漂移。

        if c.stationary.full_stop_rot_rad > 0.0:
            d_id_anchor, _ = tree.query(curr_pts)
            id_fit = float(np.mean(d_id_anchor <= c.stationary.inlier_dist_m))
            id_med = float(np.median(d_id_anchor))
            id_better_than_rot = float(np.mean(d_id_anchor)) + 0.002 < float(np.mean(d_zero))
            id_as_good_small_rot = (
                rot_anchor <= c.stationary.full_stop_rot_rad
                and float(np.mean(d_id_anchor)) <= float(np.mean(d_zero)) + 0.002
                and float(np.percentile(d_id_anchor, 90)) <= float(np.percentile(d_zero, 90)) + 0.005
            )
            if id_fit >= c.stationary.min_fitness and id_med <= c.stationary.max_median_dist_m and (id_better_than_rot or id_as_good_small_rot):
                est_id = self._estimate_zero_translation_shift(curr_pts, anchor_pts, tree, c.stationary.inlier_dist_m)
                if self._shift_is_zero(est_id):
                    return "full_stop", None

        med_zero = float(np.median(d_zero))
        fit_zero = float(np.mean(d_zero <= c.stationary.inlier_dist_m))
        if fit_zero < c.stationary.min_fitness or med_zero > c.stationary.max_median_dist_m:
            return None, None
        est_rot = self._estimate_zero_translation_shift(p_rot, anchor_pts, tree, c.stationary.inlier_dist_m)
        if not self._shift_is_zero(est_rot):
            return None, None
        return "pivot", R_pivot

    def _estimate_anchor_exit_delta(
        self, anchor: Keyframe, previous: Keyframe, keyframe: Keyframe, delta_step: np.ndarray
    ) -> np.ndarray | None:
        """以图中已校正的锚点到前帧变换恢复静止段退出运动。"""
        c = self.state.config
        zupt_voxel_m = max(c.map_voxel_m, 0.2)
        anchor_pts = self.downsample(anchor.points_body(), zupt_voxel_m)
        curr_pts = self.downsample(keyframe.points_body(), zupt_voxel_m)
        if len(anchor_pts) < 50 or len(curr_pts) < 50:
            return None
        T_anchor_prev = invert(self.state.graph.pose(anchor.key)) @ self.state.graph.pose(previous.key)
        R_anchor_prev = project_so3(T_anchor_prev[:3, :3])
        R_anchor = project_so3(R_anchor_prev @ delta_step[:3, :3])
        init_shift = T_anchor_prev[:3, 3] + R_anchor_prev @ delta_step[:3, 3]
        if float(np.linalg.norm(init_shift)) > 2.0:
            return None
        p_rot = curr_pts @ R_anchor.T
        tree = cKDTree(anchor_pts)
        search_r = max(c.stationary.inlier_dist_m, 0.25)
        est = self._estimate_zero_translation_shift(
            p_rot, anchor_pts, tree, search_r, init_shift=init_shift, iterations=5
        )
        if est is None:
            return None
        shift, _ = est
        if float(np.linalg.norm(shift - init_shift)) > 0.5:
            return None
        dists, _ = tree.query(p_rot + shift)
        if float(np.mean(dists <= c.stationary.inlier_dist_m)) < c.stationary.min_fitness:
            return None
        if float(np.median(dists)) > c.stationary.max_median_dist_m:
            return None
        T_measured = np.eye(4, dtype=np.float64)
        T_measured[:3, :3] = R_anchor
        T_measured[:3, 3] = shift
        return T_measured

    def _repair_odometry_delta(
        self,
        previous: Keyframe,
        keyframe: Keyframe,
        delta_use: np.ndarray,
        prev_floor: FloorPlaneMeasurement | None,
        cur_floor: FloorPlaneMeasurement | None,
    ) -> tuple[np.ndarray, bool]:
        """比较相邻扫描与地面测量，仅在三维误差显著降低且无旋转跳变时采纳修复。"""
        c = self.state.config
        check_voxel = max(c.map_voxel_m, 0.25)
        if self._prev_odom_check_pts is not None and self._prev_odom_check_pts[0] == previous.key:
            prev_pts = self._prev_odom_check_pts[1]
        else:
            prev_pts = self.downsample(previous.points_body(), check_voxel)
        curr_pts = self.downsample(keyframe.points_body(), check_voxel)
        self._prev_odom_check_pts = (keyframe.key, curr_pts)
        if len(prev_pts) < 50 or len(curr_pts) < 50:
            return delta_use, False

        tree = cKDTree(prev_pts)
        d_odom, _ = tree.query(transform_points(delta_use, curr_pts))
        med_odom = float(np.median(d_odom))

        floor_disagreement = False
        if prev_floor is not None and cur_floor is not None:
            dz_odom = float(prev_floor.normal_body @ delta_use[:3, 3])
            dz_floor = float(cur_floor.height_below_body_m - prev_floor.height_below_body_m)
            floor_disagreement = abs(dz_odom - dz_floor) > c.floor_plane_max_step_dz_m

        if med_odom <= c.odometry_icp_repair_max_median_m and not floor_disagreement:
            return delta_use, False

        self.state.counters["odometry_icp_checked"] += 1
        icp_voxel = c.fine_icp_voxel_m if c.fine_icp_voxel_m is not None else c.icp_voxel_m
        iters = min(c.icp_iterations, 20)
        p_prev_full = previous.points_body()
        p_curr_full = keyframe.points_body()

        init_level = np.array(delta_use, dtype=np.float64, copy=True)
        if prev_floor is not None and cur_floor is not None:
            n_a = prev_floor.normal_body
            dz_odom = float(n_a @ init_level[:3, 3])
            dz_floor = float(cur_floor.height_below_body_m - prev_floor.height_below_body_m)
            init_level[:3, 3] = init_level[:3, 3] + (dz_floor - dz_odom) * n_a
        else:
            init_level[2, 3] = 0.0

        candidates = [
            icp_point_to_plane(
                p_curr_full,
                p_prev_full,
                init_level,
                voxel_m=icp_voxel,
                max_correspondence_m=0.8,
                iterations=iters,
            ),
            icp_point_to_plane(
                p_curr_full,
                p_prev_full,
                delta_use,
                voxel_m=icp_voxel,
                max_correspondence_m=0.8,
                iterations=iters,
            ),
        ]
        valid = [
            r
            for r in candidates
            if r.converged
            and r.fitness >= c.odometry_icp_repair_min_fitness
            and r.rmse_m <= c.odometry_icp_repair_max_rmse_m
            and rotation_angle(delta_use[:3, :3], r.T_target_source[:3, :3]) <= 0.15
        ]
        if not valid:
            return delta_use, False

        # 保留惯导短时旋转，仅以点云修复明显的平移滑移。


        best_T = None
        best_med = med_odom
        for r in valid:
            T_cand = np.array(delta_use, dtype=np.float64, copy=True)
            T_cand[:3, 3] = r.T_target_source[:3, 3]
            if float(np.linalg.norm(T_cand[:3, 3] - delta_use[:3, 3])) < 0.05:
                continue
            d_cand, _ = tree.query(transform_points(T_cand, curr_pts))
            med_cand = float(np.median(d_cand))
            if med_cand < best_med:
                best_med = med_cand
                best_T = T_cand

        if best_T is None or best_med + 0.04 >= med_odom:
            return delta_use, False
        self.state.counters["odometry_icp_repaired"] += 1
        return best_T, True

    def add_node(self, keyframe: Keyframe) -> tuple[str | None, np.ndarray, bool]:
        """用里程计或零速约束从前一优化位姿推导新节点。"""
        c = self.state.config
        previous = self.state.previous_frame
        zupt_mode: str | None = None
        odom_repaired = False
        delta_use = np.eye(4, dtype=np.float64)
        floor_meas: FloorPlaneMeasurement | None = None
        if (
            c.floor_plane_enabled
            or c.floor_normal_gravity_enabled
            or c.floor_normal_graph_sigma_rad is not None
            or c.floor_gravity_world_calibration
        ):
            if previous is None:
                R_floor_hint = keyframe.T_odom_body[:3, :3]
            else:
                R_step = project_so3((invert(previous.T_odom_body) @ keyframe.T_odom_body)[:3, :3])
                R_floor_hint = project_so3(self.state.graph.pose(previous.key)[:3, :3] @ R_step)
            floor_meas = detect_floor_plane(
                keyframe.points_body(),
                R_floor_hint,
                max_body_tilt_deg=c.floor_plane_max_tilt_deg,
            )
            if floor_meas is not None:
                self.state.counters["floor_planes_detected"] += 1
                self._floor_measurements[keyframe.key] = floor_meas
                if c.floor_normal_gravity_enabled:
                    self.state.floor_normal_body[keyframe.key] = floor_meas.normal_body
        if previous is None:
            self.state.graph.add_node(keyframe.key, keyframe.T_odom_body)
            self.state.path_m[keyframe.key] = 0.0
            if c.floor_gravity_world_calibration and floor_meas is not None:
                g_w = project_so3(keyframe.T_odom_body[:3, :3]) @ floor_meas.normal_body
                g_norm = float(np.linalg.norm(g_w))
                if g_norm > 1e-6:
                    self.state.gravity_world = g_w / g_norm
                    self.state.gravity_world_calibrated = True
                    self.state.graph.set_gravity_world(self.state.gravity_world)
                up_body = floor_meas.normal_body.copy()
            else:
                up_body = keyframe.T_odom_body[2, :3].copy()
        else:
            delta = invert(previous.T_odom_body) @ keyframe.T_odom_body
            zupt_mode, pivot_rot = self._detect_zupt(previous, keyframe, delta)
            parent_key = previous.key
            exited_zupt = False
            if zupt_mode == "full_stop":
                self.state.counters["zupt_full_stop_count"] += 1
                if self.zupt_anchor_kf is not None:
                    parent_key = self.zupt_anchor_kf.key
                delta_use = np.eye(4, dtype=np.float64)
                odometry = anisotropic_information(c.stationary.sigma_m, c.stationary.sigma_m, c.stationary.sigma_rad, c.stationary.sigma_rad)
                step_dist = 0.0
            elif zupt_mode == "pivot":
                self.state.counters["zupt_pivot_count"] += 1
                delta_use = np.eye(4, dtype=np.float64)
                if self.zupt_anchor_kf is not None:
                    parent_key = self.zupt_anchor_kf.key
                delta_use[:3, :3] = pivot_rot if pivot_rot is not None else delta[:3, :3]
                sigma_yaw = c.odometry_sigma_rad if c.odometry_sigma_yaw_rad is None else c.odometry_sigma_yaw_rad
                odometry = anisotropic_information(c.stationary.sigma_m, c.stationary.sigma_m, c.odometry_sigma_rad, sigma_yaw)
                step_dist = 0.0
            else:
                delta_use = delta
                odometry = c.odometry_information()
                step_dist = float(np.linalg.norm(delta[:3, 3]))
                exited_zupt = self.zupt_anchor_kf is not None
                # 相对停驻锚点恢复真实缓行，稀疏退出帧之后允许重试。


                recovery_anchor = self.zupt_anchor_kf if self.zupt_anchor_kf is not None else self._zupt_recovery_anchor
                if recovery_anchor is not None:
                    T_anchor_prev = invert(self.state.graph.pose(recovery_anchor.key)) @ self.state.graph.pose(previous.key)
                    est_shift = T_anchor_prev[:3, 3] + T_anchor_prev[:3, :3] @ delta[:3, 3]
                    if float(np.linalg.norm(est_shift)) > 2.0:
                        self._zupt_recovery_anchor = None
                    else:
                        measured_exit = self._estimate_anchor_exit_delta(recovery_anchor, previous, keyframe, delta)
                        if measured_exit is not None:
                            parent_key = recovery_anchor.key
                            delta_use = measured_exit
                            step_dist = float(np.linalg.norm(measured_exit[:3, 3]))
                            self._zupt_recovery_anchor = None
                        else:
                            self._zupt_recovery_anchor = recovery_anchor
                if c.odometry_icp_repair_enabled and parent_key == previous.key:
                    parent_floor = self._floor_measurements.get(parent_key)
                    delta_use, repaired = self._repair_odometry_delta(
                        previous,
                        keyframe,
                        delta_use,
                        parent_floor,
                        floor_meas,
                    )
                    if repaired:
                        odom_repaired = True
                        step_dist = float(np.linalg.norm(delta_use[:3, 3]))
                if c.floor_plane_enabled and floor_meas is not None and parent_key == previous.key:
                    parent_floor = self._floor_measurements.get(parent_key)
                    if parent_floor is not None:
                        delta_use, leveled = project_coplanar_odom_delta(
                            delta_use,
                            parent_floor,
                            floor_meas,
                            max_step_dz_m=c.floor_plane_max_step_dz_m,
                        )
                        if leveled:
                            self.state.counters["floor_coplanar_edges"] += 1
            if zupt_mode is not None:
                self._zupt_recovery_anchor = None
                if self.zupt_anchor_kf is None:
                    self.zupt_anchor_kf = previous
            else:
                self.zupt_anchor_kf = None
            new_pose = self.state.graph.pose(parent_key) @ delta_use
            self.state.graph.add_node(keyframe.key, new_pose)
            self.state.graph.add_factor(RelativeSE3(
                parent_key,
                keyframe.key,
                delta_use,
                odometry,
                robust=(c.odometry_robust and zupt_mode is None),
            ))
            if zupt_mode is not None:
                path_step = 0.0
            elif parent_key == previous.key or exited_zupt:
                path_step = step_dist
            else:
                path_step = min(
                    float(np.linalg.norm(delta[:3, 3])),
                    float(np.linalg.norm(new_pose[:3, 3] - self.state.graph.pose(previous.key)[:3, 3])),
                )
            self.state.path_m[keyframe.key] = self.state.path_m[previous.key] + path_step
            up_body = project_so3(delta_use[:3, :3]).T @ self.state.up_body[parent_key]
            up_norm = float(np.linalg.norm(up_body))
            if up_norm > 1e-9:
                up_body = up_body / up_norm
            if (
                c.floor_gravity_world_calibration
                and not self.state.gravity_world_calibrated
                and self.state.loop_count == 0
                and floor_meas is not None
            ):
                g_w = project_so3(new_pose[:3, :3]) @ floor_meas.normal_body
                g_norm = float(np.linalg.norm(g_w))
                if g_norm > 1e-6:
                    self.state.gravity_world = g_w / g_norm
                    self.state.gravity_world_calibrated = True
                    self.state.graph.set_gravity_world(self.state.gravity_world)
                    up_body = floor_meas.normal_body.copy()
        if c.graph_gravity_sigma_rad is not None:
            self.state.graph.add_factor(GravityPrior(
                keyframe.key,
                up_body,
                c.graph_gravity_sigma_rad,
                robust=c.graph_gravity_robust,
            ))
        if c.floor_normal_graph_sigma_rad is not None and floor_meas is not None and zupt_mode is None:
            self.state.graph.add_factor(GravityPrior(
                keyframe.key,
                floor_meas.normal_body,
                c.floor_normal_graph_sigma_rad,
                robust=True,
            ))
            self.state.counters["floor_gravity_priors_added"] += 1
        self.state.previous_frame = keyframe
        self.state.up_body[keyframe.key] = up_body
        return zupt_mode, delta_use, odom_repaired

    def bootstrap_poses(self, poses, keyframe):
        """首个定位成功的关键帧使启动射线可见，后续解只随该宿主整体修订。"""
        snapshot = self.state.evidence_snapshot
        local_id = self.state.map_bridge.local_id
        if keyframe is not None:
            epoch = keyframe.key[0]
            host = (keyframe.key, self._input_odom_pose)
            self._latest_capture_host[epoch] = host
            if (local_id(f"odom:{epoch}") not in snapshot.anchors and
                    (epoch in self._unlocated_epochs or "unlocated_anchor" in snapshot.coverage.missing_reasons)):
                self._bootstrap_hosts.setdefault(epoch, host)
        return {local_id(f"odom:{epoch}"): np.asarray(poses[local_id(capture_anchor(key))]) @ invert(odom)
                for epoch, (key, odom) in self._bootstrap_hosts.items() if local_id(capture_anchor(key)) in poses}

    def _capture_anchor(self, frame):
        snapshot = self.state.evidence_snapshot
        local_id = self.state.map_bridge.local_id
        epoch = frame.key[0]
        host = self._latest_capture_host.get(epoch)
        if host is not None and local_id(capture_anchor(host[0])) in snapshot.anchors:
            anchor = local_id(capture_anchor(host[0]))
            return anchor, np.asarray(snapshot.anchors[anchor]), invert(host[1]) @ frame.T_odom_body
        # 启动原点有稳定身份，原始观测先落日志，首个可靠宿主在新事务里给它定位。
        anchor = local_id(f"odom:{epoch}")
        if anchor not in snapshot.anchors:
            self._unlocated_epochs.add(epoch)
        initial = np.eye(4) if self.state._correction is None else self.state._correction
        return anchor, np.asarray(snapshot.anchors.get(anchor, initial)), frame.T_odom_body

    def archive_scan(self, frame, event, point_times_s, trajectory):
        """在筛选与定位前提交每一束，包括无法定位或只有稀疏返回的扫描。"""
        if self.state.map_bridge is None or frame.evidence_spooled:
            return
        n = len(frame.points_lidar)
        ref = frame.stamp_ns * 1e-9
        origins = times = unobstructed = None
        points = frame.points_body()
        limits = np.zeros(n)
        cfg = self.state.config
        if n and point_times_s is not None and trajectory is not None:
            beam_times = np.asarray(point_times_s, dtype=float)
            start, end, pose_ref = scan_ray_geometry(frame.points_lidar, beam_times, trajectory, frame.T_body_lidar, ref)
            to_ref = invert(pose_ref)
            origins, points = transform_points(to_ref, start), transform_points(to_ref, end)
            guard = self.state.dynamic_filter.config if self.state.dynamic_filter is not None else DynamicLidarFilterConfig(
                voxel_m=cfg.dynamic_voxel_m, surface_tolerance_m=cfg.dynamic_surface_tolerance_m,
                vertical_beam_gait_margin_deg=cfg.dynamic_vertical_beam_gait_margin_deg,
                azimuth_guard_deg=cfg.dynamic_azimuth_guard_deg)
            limits, unobstructed = ray_protection(end, start, guard)
            times = np.rint((beam_times - ref) * 1e9).astype(np.int64)
        anchor, world, T_anchor_capture = self._capture_anchor(frame)
        points = transform_points(T_anchor_capture, points)
        if origins is not None:
            origins = transform_points(T_anchor_capture, origins)
        samples = frame.sample_indices or range(n)
        beams = BeamEvidence(points, origins, times, limits, np.asarray(samples),
                             cfg.adaptive_geometry.range_sigma_m, unobstructed)
        calib = hashlib.sha256(np.asarray(frame.T_body_lidar, dtype="<f8").tobytes()).hexdigest()
        batch = build_frame_batch(self.state.evidence_snapshot.key, self.state.map_bridge.local_id(frame.capture_id), anchor,
                                  frame.stamp_ns, self.state.available_ns, calib, beams, world, cfg.surface, T_anchor_capture=T_anchor_capture,
                                  source_kind="lidar" if origins is not None else "lio_deskewed_map",
                                  lifecycle=self.state.map_bridge.lifecycle)
        receipt = self.state.map_bridge.submit(batch)
        event["coverage_receipt"] = dict(batch_id=receipt.batch_id, end_offset=receipt.end_offset,
                                         pose_revision=receipt.pose_revision, rays=n, status=receipt.status)

    @staticmethod
    def _extract_dynamic_boxes_body(
        dynamic_points_body: np.ndarray,
        *,
        voxel_m: float = 0.50,
        min_points: int = 8,
        max_clusters: int = 16,
    ) -> tuple[np.ndarray, ...]:
        """将机体系动态点按 0.50m 六连通体素聚簇，过滤扁平掠射贴地碎片后生成 (2, 3) 包围盒。"""
        pts = np.asarray(dynamic_points_body, dtype=np.float64).reshape(-1, 3)
        if len(pts) < min_points:
            return ()
        finite_mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite_mask]
        if len(pts) < min_points:
            return ()
        vkeys = np.floor(pts / voxel_m).astype(np.int64)
        by_voxel: dict[tuple[int, int, int], list[int]] = {}
        for idx, k in enumerate(vkeys.tolist()):
            key = (k[0], k[1], k[2])
            by_voxel.setdefault(key, []).append(idx)
        visited: set[tuple[int, int, int]] = set()
        clusters: list[tuple[int, np.ndarray]] = []
        neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        for start in by_voxel:
            if start in visited:
                continue
            q = deque([start])
            visited.add(start)
            pt_indices: list[int] = []
            while q:
                cur = q.popleft()
                pt_indices.extend(by_voxel[cur])
                cx, cy, cz = cur
                for dx, dy, dz in neighbors:
                    nb = (cx + dx, cy + dy, cz + dz)
                    if nb in by_voxel and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            if len(pt_indices) < min_points:
                continue
            sub = pts[np.asarray(pt_indices, dtype=np.int64)]
            lo = np.min(sub, axis=0)
            hi = np.max(sub, axis=0)
            extent = hi - lo
            # 要求至少具备 0.25m 垂向高度以过滤贴地掠射条带，并限制水平/垂向尺度符合真实动态障碍。
            if float(extent[2]) < 0.25 or max(float(extent[0]), float(extent[1])) > 3.5 or float(extent[2]) > 3.0:
                continue
            clusters.append((len(pt_indices), np.stack([lo, hi], axis=0)))
        clusters.sort(key=lambda item: item[0], reverse=True)
        return tuple(box for _, box in clusters[:max_clusters])

    def prepare(self, keyframe, event, point_times_s, trajectory):
        self.state.latest_dynamic_clusters_body = ()
        self.state.latest_dynamic_clusters_odom = ()
        self._input_odom_pose = keyframe.T_odom_body
        self.archive_scan(keyframe, event, point_times_s, trajectory)
        if len(keyframe.points_lidar) == 0:
            raise ValueError(f"keyframe {keyframe.key} has no points")
        active_kf = keyframe
        if self.state.dynamic_filter is not None:
            ref_t = float(keyframe.stamp_ns) * 1e-9
            if point_times_s is not None and trajectory is not None:
                use_times = point_times_s
                use_traj = trajectory
            else:
                # 离线评估等无逐点时间戳场景：复用已去畸变帧与连续 T_odom_body 构造局部轨迹
                use_times = np.full(len(keyframe.points_lidar), ref_t, dtype=np.float64)
                use_traj = Se3Trajectory(
                    [
                        (ref_t - 0.005, keyframe.T_odom_body),
                        (ref_t, keyframe.T_odom_body),
                    ]
                )
            filt = self.state.dynamic_filter.filter_scan(
                keyframe.points_lidar,
                use_times,
                use_traj,
                T_body_lidar=keyframe.T_body_lidar,
                ref_time_s=ref_t,
            )
            static_mask = ~filt.dynamic_mask
            static_count = int(np.count_nonzero(static_mask))
            dyn_count = int(np.count_nonzero(filt.dynamic_mask))
            event["dynamic_points_filtered"] = dyn_count
            event["static_points_kept"] = static_count
            self.state.counters["dynamic_points_filtered"] += dyn_count
            self.state.counters["static_points_kept"] += static_count
            clusters_odom = self._extract_dynamic_boxes_body(filt.dynamic_points_world)
            self.state.latest_dynamic_clusters_odom = clusters_odom
            self.state.counters["dynamic_clusters_detected"] += len(clusters_odom)
            if static_count < 8:
                event["skipped"] = True
                event["skipped_reason"] = "insufficient_static_points"
                return None
            T_bl_inv = invert(keyframe.T_body_lidar)
            static_lidar = transform_points(T_bl_inv, filt.static_points_ref)
            indices = np.asarray(keyframe.sample_indices or range(len(static_mask)))
            active_kf = replace(keyframe, points_lidar=static_lidar,
                                sample_indices=tuple(map(int, indices[static_mask])))
            self.state.counters["semi_static_voxels_evicted"] += len(filt.evicted_static_voxel_keys)
            if self.state.static_landmarks is not None:
                self.state.current_static_persistence = self.state.dynamic_filter.query_voxel_persistence(
                    filt.static_points_world
                )
                if filt.cleared_voxel_keys:
                    odom_poses = {k: kf.T_odom_body for k, kf in self.state.map.keyframes.items()}
                    self.state.static_landmarks.evict_cleared_voxels(
                        filt.cleared_voxel_keys,
                        self.state.dynamic_filter.config.voxel_m,
                        poses_override=odom_poses,
                    )
            if self.state.config.dynamic_retroactive_prune_enabled and filt.cleared_voxel_keys:
                pruned_kfs, pruned_pts = self._retroactively_prune_history(
                    filt.cleared_voxel_keys, exclude_key=keyframe.key
                )
                if pruned_kfs > 0:
                    event["retroactive_pruned_keyframes"] = pruned_kfs
                    event["retroactive_pruned_points"] = pruned_pts
        return active_kf
