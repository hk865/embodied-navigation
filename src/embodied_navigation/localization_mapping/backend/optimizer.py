"""管理滑窗、全局优化与会话终局提交。"""

from __future__ import annotations

from copy import copy

import numpy as np

from . import accel
from .planar_ba import PlanarBaResult, free_plane_points, refine_poses_oriented_planar_ba, refine_window_oriented_planar_ba
from .pose_graph import invert, pose_difference
from .session import MappingSession


class OptimizationScheduler:
    def __init__(self, state: MappingSession, *, global_solver=refine_poses_oriented_planar_ba):
        self.state = state
        self.global_solver = global_solver
        self.pending_poses = {}
        self._last_window_ba_nodes: int = 0
        self._last_global_ba_nodes: int = 0
        self._last_gravity_opt_count: int = 0
        self._finalized_graph_version: int | None = None

    def _sync_map_poses(self, poses: dict) -> None:
        """同步更新地图缓存与静态持久地标的世界系位姿（零重算锚点重投影）。"""
        self.state.map.update_poses(poses)
        if self.state.map_bridge is not None:
            self.pending_poses.update(poses)
        if self.state.static_landmarks is not None:
            self.state.static_landmarks.update_poses(poses)

    def _node_points_body(self, node_idx: int) -> np.ndarray:
        """按图节点下标懒加载单帧 body 系点云（供滑窗 BA 避免全图拷贝）。"""
        key = self.state.graph.keys[node_idx]
        frame = self.state.map.keyframes.get(key)
        if frame is not None and not frame.selected_observation_ids:
            return frame.points_body()
        return np.empty((0, 3), dtype=np.float64)

    def _graph_points_body_list(self) -> list[np.ndarray]:
        return free_plane_points(self.state.graph, range(len(self.state.graph.keys)), self._node_points_body)

    def _trial_graph(self, poses):
        """原目标与试算共用只读因子，求解器仅持有隔离的位姿。"""
        trial = copy(self.state.graph)
        trial.poses = [pose.copy() for pose in poses]
        return trial

    def _pgo_trial(self):
        """返回严格降低原图目标的粗解，异常与退化试算均不会发布中间位姿。"""
        original = self.state.graph.poses
        trial = self._trial_graph(original)
        summary = trial.optimize(self.state.config.optimize_iterations)
        before, after = summary["error_before"], summary["error_after"]
        if not (np.isfinite(before) and np.isfinite(after) and after < before):
            return None
        from ...perception.dynamic_lidar_filter import _validate_se3

        if len(trial.poses) != len(original) or not np.array_equal(trial.poses[0], original[0]):
            return None
        try:
            return [_validate_se3(pose) for pose in trial.poses]
        except ValueError:
            return None

    def _commit_poses(self, poses):
        self.state.graph.poses = [pose.copy() for pose in poses]
        self._sync_map_poses(dict(zip(self.state.graph.keys, self.state.graph.poses)))
        self.state.graph_version += 1

    def _commit_pgo(self, poses):
        if poses is None:
            return False
        self._commit_poses(poses)
        return True

    def _record_planar_ba_stats(
        self,
        result: PlanarBaResult,
        *,
        is_window: bool,
        committed: bool,
        eligible: bool = True,
    ) -> None:
        self.state.counters["planar_ba_attempts"] += 1
        if result.used_cpp:
            self.state.counters["planar_ba_runs"] += 1
            self.state.counters["planar_ba_window_runs" if is_window else "planar_ba_global_runs"] += 1
            self.state.counters["planar_ba_clusters"] = int(result.clusters_used)
            self.state.counters["planar_ba_obs"] = int(result.obs_used)
            self.state.counters["planar_ba_wall_s"] = float(self.state.counters["planar_ba_wall_s"]) + float(result.wall_s)
            if committed:
                self.state.counters["planar_ba_committed"] += 1
        elif eligible and accel.get_accel_lib() is None:
            self.state.counters["planar_ba_skipped_no_cpp"] += 1

    def refine_planar_ba(
        self,
        *,
        outer_rounds: int | None = None,
        inner_iterations: int | None = None,
        update_correction: bool = False,
        seed_poses=None,
    ) -> PlanarBaResult:
        """对全图执行法向定向 3D 平面 BA，并仅在实际降低代价时提交图与地图位姿。"""
        if accel.get_accel_lib() is None:
            result = PlanarBaResult(
                poses=[p.copy() for p in self.state.graph.poses],
                converged=False,
                clusters_used=0,
                obs_used=0,
                accepted_steps=0,
                error_before=0.0,
                error_after=0.0,
                wall_s=0.0,
                used_cpp=False,
            )
            self._record_planar_ba_stats(
                result,
                is_window=False,
                committed=False,
                eligible=len(self.state.graph.poses) > 1,
            )
            return result
        c = self.state.config
        initial = self.state.graph.poses if seed_poses is None else seed_poses
        result = self.global_solver(
            self._trial_graph(initial),
            self._graph_points_body_list(),
            voxel_m=c.planar.voxel_m,
            min_frame_pts=c.planar.min_frame_pts,
            plane_ratio_max=c.planar.plane_ratio_max,
            plane_thickness_max_m=c.planar.plane_thickness_max_m,
            min_normal_cos=c.planar.min_normal_cos,
            max_plane_offset_m=c.planar.max_offset_m,
            max_frames_per_cluster=c.planar.max_frames_per_cluster,
            plane_sigma_m=c.planar.sigma_m,
            cauchy_scale=c.cauchy_scale,
            outer_rounds=c.planar.outer_rounds if outer_rounds is None else int(outer_rounds),
            inner_iterations=c.planar.iterations if inner_iterations is None else int(inner_iterations),
        )
        result = result.validated(initial, 1 if len(initial) > 1 else 0)
        committed = result.accepted_steps > 0
        self._record_planar_ba_stats(
            result,
            is_window=False,
            committed=committed,
            eligible=len(self.state.graph.poses) > 1,
        )
        if committed:
            self._commit_poses(result.poses)
            if update_correction and self.state.previous_frame is not None and self.state.previous_frame.key in self.state.graph.index:
                # 统一经由 CorrectionAdmission 发布，保持 admission.current 与 _correction 严格一致。
                C_new = self.state.graph.pose(self.state.previous_frame.key) @ invert(self.state.previous_frame.T_odom_body)
                self.state.offer_correction(C_new, self.state.previous_frame)
        return result

    def refine_window_planar_ba(
        self,
        window_size: int | None = None,
        *,
        outer_rounds: int = 1,
        inner_iterations: int | None = None,
    ) -> PlanarBaResult:
        """对最新关键帧窗口执行低延迟在线定向平面 BA（按需懒加载窗口内点云）。"""
        c = self.state.config
        win = c.planar.window_size if window_size is None else int(window_size)
        updated_map, result = refine_window_oriented_planar_ba(
            self.state.graph,
            self._node_points_body,
            win,
            voxel_m=c.planar.voxel_m,
            min_frame_pts=c.planar.min_frame_pts,
            plane_ratio_max=c.planar.plane_ratio_max,
            plane_thickness_max_m=c.planar.plane_thickness_max_m,
            min_normal_cos=c.planar.min_normal_cos,
            max_plane_offset_m=c.planar.max_offset_m,
            max_frames_per_cluster=c.planar.max_frames_per_cluster,
            plane_sigma_m=c.planar.sigma_m,
            cauchy_scale=c.cauchy_scale,
            outer_rounds=int(outer_rounds),
            inner_iterations=c.planar.online_iterations if inner_iterations is None else int(inner_iterations),
        )
        committed = bool(result.used_cpp and result.clusters_used > 0 and result.accepted_steps > 0 and updated_map)
        self._record_planar_ba_stats(
            result,
            is_window=True,
            committed=committed,
            eligible=(len(self.state.graph.poses) > 2 and win > 1),
        )
        if committed:
            pose_updates = {}
            for node_idx, pose in updated_map.items():
                self.state.graph.poses[node_idx] = pose.copy()
                pose_updates[self.state.graph.keys[node_idx]] = pose
            self._sync_map_poses(pose_updates)
            self.state.graph_version += 1
        return result

    def finalize(self) -> dict:
        """会话结束时执行一次幂等的终局全局定向平面 BA（不越权绕过准入门修改在线 C）。"""
        if self.state.prior is not None or not self.state.config.planar_ba_enabled or len(self.state.graph.keys) <= 1:
            return {"ran": False, "committed": False}
        if self._finalized_graph_version == self.state.graph_version:
            return {"ran": False, "committed": False, "already_finalized": True}
        result = self.refine_planar_ba(update_correction=False)
        committed = bool(result.used_cpp and result.clusters_used > 0 and result.accepted_steps > 0)
        if result.used_cpp:
            self._finalized_graph_version = self.state.graph_version
        return {
            "ran": result.used_cpp,
            "used_cpp": result.used_cpp,
            "committed": committed,
            "converged": result.converged,
            "clusters_used": result.clusters_used,
            "obs_used": result.obs_used,
            "accepted_steps": result.accepted_steps,
            "error_before": result.error_before,
            "error_after": result.error_after,
            "wall_s": result.wall_s,
            "rejection_reason": result.rejection_reason,
        }

    def after_keyframe(self, loop_key, zupt_mode):
        optimized = False
        c = self.state.config
        n_nodes = len(self.state.graph.keys)
        cpp_ba_available = accel.get_accel_lib() is not None
        online_ba_configured = cpp_ba_available and c.planar.enabled and (
            c.planar.global_every > 0
            or (c.planar.every > 0 and c.planar.window_size > 1)
        )
        online_global_ba = cpp_ba_available and c.planar.enabled and c.planar.global_every > 0 and n_nodes >= 4
        online_window_ba = (
            cpp_ba_available
            and c.planar.enabled
            and c.planar.every > 0
            and c.planar.window_size > 1
            and n_nodes >= 4
        )
        online_ba_active = online_global_ba or online_window_ba

        if loop_key is not None:
            self.state.loop_count += 1
            if self.state.last_match_visual:
                self.state.visual_loops_accepted += 1
                if self.state.last_match_visual_only:
                    self.state.visual_only_loops_accepted += 1
            if self.state.last_match_constellation:
                self.state.counters["static_landmark_loops_accepted"] += 1
            if online_global_ba:
                # 统一目标函数：仅当新回环残差超出体素聚类吸引域时先运行纯 PGO 拉近拓扑初值，
                # 随后立即在同一帧内执行联合 3D 平面 BA，杜绝裸 PGO 覆盖已收敛 BA 位姿造成乒乓抖动。
                need_coarse_pgo = False
                if self.state.graph.edges:
                    a_idx, b_idx, Z_inv, _, _ = self.state.graph.edges[-1]
                    loop_dt, loop_dr = pose_difference(
                        self.state.graph.poses[a_idx] @ invert(Z_inv),
                        self.state.graph.poses[b_idx],
                    )
                    need_coarse_pgo = loop_dt > 0.35 * c.planar.voxel_m or loop_dr > 0.10
                coarse = self._pgo_trial() if need_coarse_pgo else None
                need_global_for_loop = (
                    need_coarse_pgo
                    or not online_window_ba
                    or (n_nodes - self._last_global_ba_nodes) >= max(1, c.planar.global_every // 2)
                )
                if need_global_for_loop:
                    ba_res = self.refine_planar_ba(
                        outer_rounds=1,
                        inner_iterations=c.planar.online_iterations,
                        update_correction=False, seed_poses=coarse,
                    )
                    self._last_global_ba_nodes = n_nodes
                    self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
                    if ba_res.used_cpp and ba_res.clusters_used > 0:
                        self._last_window_ba_nodes = n_nodes
                    if ba_res.accepted_steps > 0:
                        optimized = True
                    elif ba_res.rejection_reason is None:
                        if not need_coarse_pgo and ba_res.clusters_used == 0:
                            coarse = self._pgo_trial()
                        optimized = self._commit_pgo(coarse)
                else:
                    # 近期已执行过全局 BA 且新回环残差较小：用滑窗联合 BA（锚定跨窗回环端）低抖动吸收。
                    ba_res = self.refine_window_planar_ba(
                        c.planar.window_size,
                        outer_rounds=1,
                        inner_iterations=c.planar.online_iterations,
                    )
                    self._last_window_ba_nodes = n_nodes
                    self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
                    if ba_res.used_cpp and ba_res.clusters_used > 0:
                        if ba_res.accepted_steps > 0:
                            optimized = True
                    else:
                        optimized = self._commit_pgo(self._pgo_trial())
            else:
                optimized = self._commit_pgo(self._pgo_trial())
                self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
        elif (
            not online_ba_configured
            and c.gravity_optimize_every > 0
            and (self.state.counters["floor_gravity_priors_added"] - self._last_gravity_opt_count)
            >= c.gravity_optimize_every
        ):
            optimized = self._commit_pgo(self._pgo_trial())
            self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
        elif online_ba_active:
            run_global_ba = online_global_ba and (
                (n_nodes - self._last_global_ba_nodes) >= c.planar.global_every
            )
            if run_global_ba:
                ba_res = self.refine_planar_ba(
                    outer_rounds=1,
                    inner_iterations=c.planar.online_iterations,
                    update_correction=False,
                )
                self._last_global_ba_nodes = n_nodes
                self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
                if ba_res.used_cpp and ba_res.clusters_used > 0:
                    self._last_window_ba_nodes = n_nodes
                    if ba_res.accepted_steps > 0:
                        optimized = True
            elif (
                online_window_ba
                and zupt_mode is None
                and (n_nodes - self._last_window_ba_nodes) >= c.planar.every
            ):
                ba_res = self.refine_window_planar_ba(
                    c.planar.window_size,
                    outer_rounds=1,
                    inner_iterations=c.planar.online_iterations,
                )
                self._last_window_ba_nodes = n_nodes
                self._last_gravity_opt_count = self.state.counters["floor_gravity_priors_added"]
                if ba_res.used_cpp and ba_res.clusters_used > 0 and ba_res.accepted_steps > 0:
                    optimized = True
        return optimized
