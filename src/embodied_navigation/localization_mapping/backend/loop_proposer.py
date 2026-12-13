"""产生扫描、视觉及静态地标回环候选并构建查询与目标子图。"""

from __future__ import annotations

import numpy as np

from ...common.geometry import wrap_angle
from .keyframes import Keyframe, transform_points, voxel_downsample
from .map_store import MapStore
from .factor_graph import RelativeSE3
from .pose_graph import invert, pose_difference
from .registration import IcpResult
from .submaps import build_submap
from .surfaces import compare_surfaces, model_surfaces
from .visual import verify_visual
from .session import MappingSession
from .verifier import LoopVerifierGate


def yaw_pose(yaw: float) -> np.ndarray:
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return T


class LoopProposer:
    def __init__(self, state: MappingSession, verifier: LoopVerifierGate):
        self.verifier = verifier
        self.state = state
        self.last_loop_stamp_ns: int | None = None
        self.last_loop_path_m: float | None = None
        self._candidate_target_keys: dict = {}

    def find_loop(self, keyframe: Keyframe, desc: np.ndarray, *, is_zupt: bool = False):
        """添加验证通过的回环边，返回配对键或拒绝原因及类型。"""
        c = self.state.config
        if is_zupt and c.zupt_skip_loop_search:
            self.state.counters["loops_skipped_zupt"] += 1
            return None, None, None
        curr_path = self.state.path_m[keyframe.key]
        if self.last_loop_path_m is not None:
            if c.min_loop_spacing_m > 0.0 and (curr_path - self.last_loop_path_m) < c.min_loop_spacing_m:
                self.state.counters["loops_skipped_spacing"] += 1
                return None, None, None
            if (
                c.min_loop_interval_s > 0.0
                and self.last_loop_stamp_ns is not None
                and (keyframe.stamp_ns - self.last_loop_stamp_ns) < c.min_loop_interval_s * 1e9
            ):
                self.state.counters["loops_skipped_spacing"] += 1
                return None, None, None

        recent = set(list(self.state.map.keyframes)[-c.exclude_recent :]) if c.exclude_recent > 0 else set()
        gap_ns = c.min_loop_gap_s * 1e9
        excluded = {
            key
            for key, old in self.state.map.keyframes.items()
            if key in recent
            or keyframe.stamp_ns - old.stamp_ns < gap_ns
            or (c.min_loop_travel_m > 0.0 and (curr_path - self.state.path_m.get(key, curr_path)) < c.min_loop_travel_m)
        }
        self._candidate_target_keys = {}
        match, rejected, rejected_kind = self.search_with_rejection(
            self.state.map,
            keyframe,
            desc,
            lambda key: key in excluded,
            lambda key, exclude_keys=None: self._loop_submap(key, excluded, exclude_keys=exclude_keys),
            apply_tilt_gate=True,
            apply_degeneracy_gate=True,
            apply_odom_gate=True,
            use_gravity_prior=True,
            return_hessian=(c.xicp_enabled or c.min_translation_observability is not None),
        )
        if match is None:
            return None, rejected, rejected_kind
        key, result = match
        self.state.last_loop_target_keys = tuple(self._candidate_target_keys.get(key, ()))
        T_world_new = result.T_target_source
        if c.use_measured_submaps and c.measured_submap.anchor_mode == "candidate":
            anchor = key
        else:
            anchor_ex = excluded | set(self.state.last_loop_query_keys)
            anchor = min(
                self._loop_window(key, anchor_ex),
                key=lambda k: np.linalg.norm(self.state.map.poses[k][:3, 3] - T_world_new[:3, 3]),
            )
        loop = c.loop_information()
        if c.xicp_enabled:
            loop, is_degenerate = self.verifier.modulate_loop_information(
                loop, result.hessian, T_world_new[:3, :3]
            )
            if is_degenerate:
                self.state.counters["xicp_degenerate_loops"] += 1
        self.state.graph.add_factor(RelativeSE3(
            anchor, keyframe.key, invert(self.state.graph.pose(anchor)) @ T_world_new, loop, robust=True,
        ))
        self.last_loop_path_m = curr_path
        self.last_loop_stamp_ns = keyframe.stamp_ns
        return anchor, None, None

    def _loop_window(self, key, excluded: set) -> list:
        """截取候选时间邻域并排除其他经过区段及查询自身。"""
        keys = list(self.state.map.keyframes)
        i = keys.index(key)
        n = self.state.config.loop_submap_neighbors
        return [k for k in keys[max(0, i - n) : i + n + 1] if k not in excluded]

    def _loop_submap(self, key, excluded: set, *, exclude_keys: set | None = None) -> np.ndarray:
        """构建候选的世界系窗口点云或有界实测子图。"""
        effective_excluded = excluded if not exclude_keys else (excluded | exclude_keys)
        if self.state.config.use_measured_submaps and self.state.config.measured_submap.use_history_submap:
            anchor = self.state.map.keyframes[key]
            measured = build_submap(
                self.state.map.keyframes.values(),
                anchor,
                self.state.config.measured_submap,
                excluded=excluded,
                exclude_keys=exclude_keys,
                track_sources=False,
            )
            self._candidate_target_keys[key] = tuple(measured.source_keys)
            self.state.measured_target_submaps += 1
            self.state.measured_target_frames_total += len(measured.source_keys)
            base_world = transform_points(self.state.map.poses[key], measured.points_body)
        else:
            window = set(self._loop_window(key, effective_excluded))
            self._candidate_target_keys[key] = tuple(k for k in self.state.map.keyframes if k in window)
            others = [k for k in self.state.map.keyframes if k not in window]
            base_world = self.state.map.submap(self.state.map.poses[key][:3, 3], self.state.config.submap_radius_m, exclude_keys=others)
        if self.state.static_landmarks is not None and self.state.config.static_landmark_surface_aug_enabled:
            # Layer 3: 将多视角融合且高持久的静态地标表面点回填进目标子图，增强遮挡下的 ICP 几何支撑。
            aug_world = self.state.static_landmarks.augmented_submap_points(self._candidate_target_keys[key])
            if len(aug_world) > 0:
                merged = aug_world if len(base_world) == 0 else np.vstack([base_world, aug_world])
                return voxel_downsample(merged, self.state.map.voxel_m)
        return base_world

    def search_with_rejection(
        self,
        store: MapStore,
        keyframe: Keyframe,
        desc,
        exclude,
        submap,
        *,
        apply_tilt_gate: bool = False,
        apply_degeneracy_gate: bool = False,
        apply_odom_gate: bool = False,
        use_gravity_prior: bool = False,
        return_hessian: bool = False,
    ):
        """返回误差最小的合规候选或最后拒绝的原因与类型。"""
        candidates = self.state.index.query(desc, exclude=exclude, candidates=self.state.config.scan_context_prefilter)
        source_body = None
        source_capture_ids = set()
        tried_initial_poses = {}
        query_source_keys: set = {keyframe.key}
        self.state.last_loop_query_keys = (keyframe.key,)
        self.state.last_loop_target_keys = ()
        target_cache: dict = {}

        def _get_source() -> np.ndarray:
            nonlocal source_body, query_source_keys
            if source_body is None:
                if self.state.config.use_measured_submaps and self.state.config.measured_submap.use_query_submap:
                    measured = build_submap(
                        [*self.state.source_frames, keyframe],
                        keyframe,
                        self.state.config.measured_submap,
                        track_sources=False,
                    )
                    source_body = measured.points_body
                    query_source_keys = set(measured.source_keys)
                    self.state.last_loop_query_keys = tuple(measured.source_keys)
                    self.state.measured_query_submaps += 1
                    self.state.measured_query_frames_total += len(measured.source_keys)
                else:
                    source_body = keyframe.points_body()
                    query_source_keys = {keyframe.key}
                    self.state.last_loop_query_keys = (keyframe.key,)
                source_frames = [frame for frame in self.state.source_frames if frame.key in query_source_keys]
                for frame in (*source_frames, keyframe):
                    source_capture_ids.update(frame.capture_ids or (frame.capture_id,))
                # 先验地图和当前采集可复用局部帧号；按采集身份核对两个集合。
                if store is not self.state.map or self.state.config.static_landmark_loop_enabled:
                    query_source_keys = {key for key, frame in store.keyframes.items()
                                         if not source_capture_ids.isdisjoint(frame.capture_ids or (frame.capture_id,))}
            return source_body

        def _get_target(key) -> np.ndarray:
            _get_source()
            if key not in target_cache:
                target_cache[key] = submap(key, exclude_keys=query_source_keys)
            return target_cache[key]

        def _register(key, cloud, target, initial):
            tried_initial_poses.setdefault(key, []).append(initial)
            return self.verifier.register(cloud, target, initial, source_up_body=up_body,
                                          return_hessian=return_hessian)

        best = None
        best_visual = False
        best_from_sc = False
        best_hybrid_mode: str | None = None
        last_reject = None
        last_reject_kind = None
        up_body = None
        if use_gravity_prior and self.state.config.icp_gravity_sigma_rad is not None:
            if self.state.config.floor_normal_gravity_enabled and keyframe.key in self.state.floor_normal_body:
                up_body = self.state.floor_normal_body[keyframe.key]
            else:
                up_body = self.verifier.verified_up_body(keyframe)

        def _check_gates(key, result: IcpResult | None, target_world: np.ndarray) -> IcpResult | None:
            nonlocal last_reject, last_reject_kind
            if result is None:
                return None
            if apply_tilt_gate:
                tilt_reject = self.verifier.tilt_rejection_reason(
                    keyframe, result.T_target_source, up_body=up_body
                )
                if tilt_reject is not None:
                    self.state.counters["loops_rejected_tilt"] += 1
                    last_reject = tilt_reject
                    last_reject_kind = "tilt"
                    return None
            if apply_degeneracy_gate:
                degen_reject = self.verifier.degeneracy_rejection_reason(result)
                if degen_reject is not None:
                    self.state.counters["loops_rejected_degenerate"] += 1
                    last_reject = degen_reject
                    last_reject_kind = "degenerate"
                    return None
            if apply_odom_gate:
                odom_reject = self.verifier.odometry_inconsistency(key, keyframe, result.T_target_source)
                if odom_reject is not None:
                    last_reject = odom_reject
                    last_reject_kind = "odom"
                    return None
            if self.state.config.use_surface_verification:
                self.state.surface_checks += 1
                aligned_source = transform_points(result.T_target_source, _get_source())
                check = compare_surfaces(
                    model_surfaces(aligned_source, config=self.state.config.surface),
                    model_surfaces(target_world, config=self.state.config.surface),
                    self.state.config.surface,
                )
                if check.accepted:
                    self.state.surface_accepted += 1
                else:
                    self.state.surface_rejected_by_reason[check.reason] = (
                        self.state.surface_rejected_by_reason.get(check.reason, 0) + 1
                    )
                    last_reject = f"surface {check.reason}"
                    last_reject_kind = "surface"
                    return None
            return result

        best_constellation = False

        def _try_constellation_candidates(visual_veto=(), *, hybrid=False) -> None:
            """对不同的星座初猜执行相同的精配准与适用的验收门。"""
            nonlocal best, best_visual, best_from_sc, best_hybrid_mode, best_constellation
            if (
                self.state.static_landmarks is None
                or not self.state.config.static_landmark_loop_enabled
                or not self.state.current_static_obs
            ):
                return
            # 1) 若 ScanContext/视觉已拿到高精度已验回环，直接跳过补充星座搜索
            if best is not None and best[1].rmse_m <= 0.06:
                return

            use_odom_bound = apply_odom_gate and keyframe.key in self.state.graph.index and keyframe.key in self.state.path_m
            curr_pos = self.state.graph.pose(keyframe.key)[:3, 3] if use_odom_bound else None
            curr_path = float(self.state.path_m.get(keyframe.key, 0.0)) if use_odom_bound else 0.0
            c_cfg = self.state.config

            def _odom_budget_m(cand_key: object) -> float:
                d_m = max(0.0, curr_path - float(self.state.path_m.get(cand_key, curr_path)))
                return float(c_cfg.loop_budget_translation_m + c_cfg.loop_budget_translation_per_m * d_m)

            def _constellation_exclude(cand_key: object) -> bool:
                if (exclude is not None and exclude(cand_key)) or cand_key in query_source_keys or cand_key in visual_veto:
                    return True
                if use_odom_bound and cand_key in store.poses:
                    # 2a) O(1) 远距粗界剪枝（保留 10 m 跨视点观测半径 + 里程计误差预算，数学上不误剪有效回环）
                    if float(np.linalg.norm(store.poses[cand_key][:3, 3] - curr_pos)) > (_odom_budget_m(cand_key) + 10.0):
                        return True
                return False

            src_cloud = _get_source()
            bridge = self.state.map_bridge
            if bridge is None:
                const_cands = self.state.static_landmarks.query_constellation_candidates(
                    self.state.current_static_obs, exclude=_constellation_exclude,
                    max_candidates=c_cfg.static_landmark_max_candidates)
            else:
                snapshot = self.state.scan_snapshot
                if snapshot is None:
                    return
                const_cands = self.state.static_landmarks.query_snapshot_constellations(
                    self.state.current_static_obs, bridge.constellations(snapshot), snapshot, store.poses,
                    excluded_capture_ids=source_capture_ids, stamp_ns=keyframe.stamp_ns,
                    exclude=_constellation_exclude, max_candidates=c_cfg.static_landmark_max_candidates)
            for cand in const_cands:
                if cand.key not in store.poses:
                    continue
                T_init = store.poses[cand.key] @ cand.T_target_query
                if any(np.allclose(T_init, prev, atol=1e-6, rtol=0.)
                       for prev in tried_initial_poses.get(cand.key, ())):
                    continue
                if use_odom_bound:
                    # 2b) 调用 ICP/子图前再以初猜位置核对里程计预算（+3 m 宽松容差），避免注定拒止的冗余 ICP
                    if float(np.linalg.norm(T_init[:3, 3] - curr_pos)) > (_odom_budget_m(cand.key) + 3.0):
                        continue
                self.state.counters["static_landmark_candidates_proposed"] += 1
                target = _get_target(cand.key)
                checked = _check_gates(
                    cand.key,
                    _register(cand.key, src_cloud, target, T_init),
                    target,
                )
                if checked is not None and hybrid:
                    reverse = (cand.key in reverse_sc_keys or
                               _final_heading_deg(cand.key, checked.T_target_source) >= hybrid_gate)
                    if reverse and _reverse_rejected(checked):
                        continue
                if checked is not None and (best is None or checked.rmse_m < best[1].rmse_m):
                    best = (cand.key, checked)
                    best_visual = False
                    best_from_sc = False
                    best_hybrid_mode = None
                    best_constellation = True

        # 所有视觉通道关闭时直接使用扫描上下文。
        if (
            not self.state.config.use_visual_retrieval
            and not self.state.config.use_visual_verification
            and self.state.color_index is None
        ):
            for key, dist, yaw in candidates[: self.state.config.icp_candidates]:
                if dist > self.state.config.max_scan_context_distance:
                    break
                src_cloud = _get_source()
                if key in query_source_keys:
                    continue
                T_init = store.poses[key] @ yaw_pose(yaw)
                target = _get_target(key)
                result = _check_gates(
                    key,
                    _register(key, src_cloud, target, T_init),
                    target,
                )
                if result is not None and (best is None or result.rmse_m < best[1].rmse_m):
                    best = (key, result)
            _try_constellation_candidates()
            self.state.last_match_visual = False
            self.state.last_match_visual_only = False
            self.state.last_match_constellation = bool(best is not None and best_constellation)
            if best is not None:
                return best, None, None
            return None, last_reject, last_reject_kind

        eligible_sc = [
            (key, dist, yaw) for key, dist, yaw in candidates if dist <= self.state.config.max_scan_context_distance
        ]
        if self.state.color_index is not None and eligible_sc:
            query_cdesc = (
                self.state.current_color_desc
                if self.state.current_color_desc is not None
                else self.state.color_index.compute(keyframe)
            )
            rescored, n_rescored, n_rejected = self.state.color_index.rescore(query_cdesc, eligible_sc)
            self.state.color_sc_rescored += n_rescored
            self.state.color_sc_rejected += n_rejected
            sc_pool = [(k, d, y) for k, d, y, _ in rescored[: self.state.config.icp_candidates]]
        else:
            sc_pool = eligible_sc[: self.state.config.icp_candidates]

        vr = self.state.config.visual_retrieval
        query_vdesc = None
        query_vfeat = None
        if self.state.current_visual_pair is not None:
            query_vdesc, query_vfeat = self.state.current_visual_pair
        elif self.state.visual_index is not None:
            query_vdesc, query_vfeat = self.state.visual_index.extract(keyframe)

        mv_radius = self.state.config.visual_multiview_radius
        store_keys = list(store.keyframes) if mv_radius > 0 else []
        store_key_pos = {k: idx for idx, k in enumerate(store_keys)} if mv_radius > 0 else {}
        hybrid_gate = self.state.config.hybrid_heading_gate_deg
        hybrid_active = hybrid_gate is not None and self.state.config.use_visual_retrieval
        reverse_sc_keys: set = set()

        def _final_heading_deg(target_key, T_world_query: np.ndarray) -> float:
            T_rel = invert(store.poses[target_key]) @ T_world_query
            return abs(float(np.degrees(wrap_angle(np.arctan2(T_rel[1, 0], T_rel[0, 0])))))

        def _window_keys(cand_key) -> list:
            idx = store_key_pos.get(cand_key)
            if idx is None:
                return [cand_key]
            epoch = cand_key[0] if isinstance(cand_key, tuple) else None
            lo = max(0, idx - mv_radius)
            hi = min(len(store_keys), idx + mv_radius + 1)
            return [
                k
                for k in store_keys[lo:hi]
                if (epoch is None or not isinstance(k, tuple) or k[0] == epoch)
                and (exclude is None or not exclude(k))
                and k not in query_source_keys
                and (not hybrid_active or k not in reverse_sc_keys)
            ]

        def _build_multiview_target_body(cand_key) -> np.ndarray | None:
            wkeys = _window_keys(cand_key)
            if len(wkeys) <= 1:
                return None
            T_cand_world = invert(store.poses[cand_key])
            chunks: list[np.ndarray] = []
            for k in wkeys:
                pts_b = store.keyframes[k].points_body()
                if len(pts_b) == 0:
                    continue
                if k == cand_key:
                    chunks.append(pts_b)
                else:
                    chunks.append(transform_points(T_cand_world @ store.poses[k], pts_b))
            return np.vstack(chunks) if chunks else None

        def _try_visual_candidate(key) -> tuple[object, IcpResult | None]:
            src_cloud = _get_source()
            if key in query_source_keys:
                return key, None
            target_key = key
            if mv_radius > 0 and self.state.visual_index is not None:
                wkeys = _window_keys(key)
                if not wkeys:
                    return key, None
                target_key = self.state.visual_index.select_best_window_view(query_vdesc, wkeys, key)
            if target_key in query_source_keys or (hybrid_active and target_key in reverse_sc_keys):
                return target_key, None
            target_pts_body = _build_multiview_target_body(target_key) if mv_radius > 0 else None
            target_vfeat = (
                None
                if (target_pts_body is not None or self.state.visual_index is None)
                else self.state.visual_index.local_features.get(target_key)
            )
            visual = verify_visual(
                keyframe,
                store.keyframes[target_key],
                feature_type=vr.feature_type,
                max_time_delta_s=vr.max_time_delta_s,
                inlier_m=vr.verify_inlier_m,
                min_inliers=vr.verify_min_inliers,
                ratio_threshold=vr.verify_ratio_threshold,
                max_features=vr.max_features,
                lidar_px_radius=vr.lidar_px_radius,
                source_features=query_vfeat,
                target_features=target_vfeat,
                target_points_body=target_pts_body,
            )
            if visual.status != "verified":
                return target_key, None
            self.state.visual_verified_count += 1
            T_init = store.poses[target_key] @ visual.T_target_source
            target = _get_target(target_key)
            result = _register(target_key, src_cloud, target, T_init)
            if result is None:
                return target_key, None
            translation, rotation = pose_difference(T_init, result.T_target_source)
            if (
                translation > self.state.config.visual_agree_translation_m
                or rotation > self.state.config.visual_agree_rotation_rad
            ):
                self.state.visual_disagreement_count += 1
                return target_key, None
            return target_key, _check_gates(target_key, result, target)

        def _reverse_rejected(result):
            cfg = self.state.config
            return ((cfg.reverse_icp_fitness_min is not None and result.fitness < cfg.reverse_icp_fitness_min)
                    or (cfg.reverse_icp_rmse_max is not None and result.rmse_m > cfg.reverse_icp_rmse_max))

        def _try_lidar_candidate(
            key, yaw: float, *, is_reverse_hybrid: bool = False
        ) -> tuple[IcpResult | None, bool]:
            src_cloud = _get_source()
            if key in query_source_keys:
                return None, False
            T_init = store.poses[key] @ yaw_pose(yaw)
            target = _get_target(key)
            result = _register(key, src_cloud, target, T_init)
            if result is None:
                return None, False
            final_deg = _final_heading_deg(key, result.T_target_source) if hybrid_active else 0.0
            is_rev_final = bool(is_reverse_hybrid or (hybrid_active and final_deg >= hybrid_gate))
            if is_rev_final and _reverse_rejected(result):
                return None, True
            checked = _check_gates(key, result, target)
            return checked, bool(hybrid_active and final_deg >= hybrid_gate)

        sc_pool_keys: set = set()
        tried_visual_keys: set = set()
        for key, _dist, yaw in sc_pool:
            sc_pool_keys.add(key)
            if hybrid_active:
                heading_deg = abs(float(np.degrees(wrap_angle(yaw))))
                has_visual_pair = keyframe.visual is not None and store.keyframes[key].visual is not None
                if heading_deg < hybrid_gate and has_visual_pair:
                    tried_visual_keys.add(key)
                    matched_key, result = _try_visual_candidate(key)
                    if result is None:
                        self.state.hybrid_same_heading_visual_rejected += 1
                    else:
                        final_deg = _final_heading_deg(matched_key, result.T_target_source)
                        if matched_key in reverse_sc_keys or final_deg >= hybrid_gate:
                            self.state.hybrid_same_heading_visual_rejected += 1
                        elif best is None or result.rmse_m < best[1].rmse_m:
                            best = (matched_key, result)
                            best_visual = True
                            best_from_sc = True
                            best_hybrid_mode = "same_heading_visual"
                else:
                    is_rev = heading_deg >= hybrid_gate
                    if is_rev:
                        reverse_sc_keys.add(key)
                    result, is_rev_final = _try_lidar_candidate(key, yaw, is_reverse_hybrid=is_rev)
                    if result is not None and (best is None or result.rmse_m < best[1].rmse_m):
                        best = (key, result)
                        best_visual = False
                        best_from_sc = True
                        best_hybrid_mode = "reverse_lidar" if is_rev_final else None
            elif self.state.config.use_visual_verification:
                tried_visual_keys.add(key)
                matched_key, result = _try_visual_candidate(key)
                if result is not None and (best is None or result.rmse_m < best[1].rmse_m):
                    best = (matched_key, result)
                    best_visual = True
                    best_from_sc = True
            else:
                result, _ = _try_lidar_candidate(key, yaw)
                if result is not None and (best is None or result.rmse_m < best[1].rmse_m):
                    best = (key, result)
                    best_visual = False
                    best_from_sc = True

        if self.state.visual_index is not None:
            same_epoch_only = self.state.prior is None and isinstance(keyframe.key, tuple)

            def _visual_exclude(key) -> bool:
                if exclude is not None and exclude(key):
                    return True
                if same_epoch_only and isinstance(key, tuple) and key[0] != keyframe.key[0]:
                    return True
                if hybrid_active and key in reverse_sc_keys:
                    return True
                return False

            visual_candidates = self.state.visual_index.query(
                keyframe, exclude=_visual_exclude, precomputed_desc=query_vdesc
            )
            self.state.visual_candidates_proposed += len(visual_candidates)
            for key, _distance in visual_candidates:
                if key in tried_visual_keys or (hybrid_active and key in reverse_sc_keys):
                    continue
                tried_visual_keys.add(key)
                matched_key, result = _try_visual_candidate(key)
                if result is None:
                    if (
                        not self.state.config.use_visual_verification
                        and not hybrid_active
                        and key in sc_pool_keys
                    ):
                        self.state.visual_fallback_count += 1
                    continue
                if hybrid_active:
                    final_deg = _final_heading_deg(matched_key, result.T_target_source)
                    if matched_key in reverse_sc_keys or final_deg >= hybrid_gate:
                        self.state.hybrid_same_heading_visual_rejected += 1
                        continue
                if (
                    best is None
                    or result.rmse_m < best[1].rmse_m
                    or (not best_visual and result.rmse_m <= best[1].rmse_m + 1e-9)
                ):
                    best = (matched_key, result)
                    best_visual = True
                    best_from_sc = key in sc_pool_keys
                    if hybrid_active:
                        best_hybrid_mode = "same_heading_visual"

        _try_constellation_candidates(tried_visual_keys, hybrid=hybrid_active)

        self.state.last_match_visual = best is not None and best_visual
        self.state.last_match_visual_only = self.state.last_match_visual and not best_from_sc
        self.state.last_match_constellation = bool(best is not None and best_constellation)
        if best is not None:
            if hybrid_active:
                if best_hybrid_mode == "same_heading_visual":
                    self.state.hybrid_same_heading_visual_accepted += 1
                elif best_hybrid_mode == "reverse_lidar":
                    self.state.hybrid_reverse_lidar_accepted += 1
            return best, None, None
        return None, last_reject, last_reject_kind

    def search(self, store: MapStore, keyframe: Keyframe, desc, exclude, submap):
        """寻找通过配准的最小误差候选。"""
        best, _, _ = self.search_with_rejection(store, keyframe, desc, exclude, submap)
        return best
