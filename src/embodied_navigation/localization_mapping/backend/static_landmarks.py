"""静态物体持久地标提取、星座回环提议与多视角表面增强（Layer 1 / Layer 2 联动 / Layer 3）。

本模块面向 B6 动态 SLAM 后端提供零深度学习依赖的纯 NumPy/SciPy 静态物体级增强：
1. 从单帧静化点云中分割脱离地面的有界静态物体簇，提取旋转不变尺寸与局部质心；
2. 在多帧之间按近邻与尺寸一致性维护持久静态物体实例及多视角融合表面点云（锚定于首次
   观测关键帧 body 系，位姿图/BA 更新时无需重聚类即可零重算刷新世界坐标）；
3. 联动前端自由射线穿空事件（Layer 2），当某个既往静态物体被射线击穿比例超阈值时
   执行半静态驱逐，使其立即退出星座回环检索与子图表面增强；
4. 通过静态物体两两距离+高度差+尺寸兼容的星座图匹配产生大视角/强遮挡回环初始猜测
   （含完整 SE(3) 相对位姿初值），并将高持久静态物体的完整融合表面回填进历史子图。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import wrap_angle

from .keyframes import transform_points, voxel_downsample
from .pose_graph import invert


@dataclass(frozen=True)
class StaticLandmarkConfig:
    """静态物体地标提取、星座匹配与表面增强配置。"""

    z_min_above_ground_m: float = 0.30
    z_max_above_ground_m: float = 3.50
    cluster_voxel_m: float = 0.15
    cluster_radius_m: float = 0.50
    min_cluster_points: int = 8
    min_height_m: float = 0.30
    max_footprint_m: float = 4.50
    max_sample_points: int = 64
    max_landmarks_per_kf: int = 16
    assoc_radius_m: float = 1.25
    assoc_extent_tol_m: float = 1.00
    min_landmark_persistence: float = 0.35
    min_constellation_landmarks: int = 3
    min_pair_dist_m: float = 1.20
    pair_dist_tol_m: float = 0.45
    pair_dz_tol_m: float = 0.45
    pair_extent_tol_m: float = 0.85
    inlier_radius_m: float = 0.90
    evict_cleared_ratio: float = 0.35
    aug_min_obs_count: int = 3
    aug_min_persistence: float = 0.65
    max_fused_points: int = 256
    fused_voxel_m: float = 0.10
    prefilter_keyframes: int = 10
    max_hypotheses_per_kf: int = 32

    def __post_init__(self) -> None:
        for name in (
            "cluster_voxel_m",
            "cluster_radius_m",
            "min_height_m",
            "max_footprint_m",
            "assoc_radius_m",
            "assoc_extent_tol_m",
            "min_pair_dist_m",
            "pair_dist_tol_m",
            "pair_dz_tol_m",
            "pair_extent_tol_m",
            "inlier_radius_m",
            "fused_voxel_m",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} 必须为有限正数，实际为 {val!r}")
        for name in (
            "min_cluster_points",
            "max_sample_points",
            "max_landmarks_per_kf",
            "min_constellation_landmarks",
            "aug_min_obs_count",
            "max_fused_points",
            "prefilter_keyframes",
            "max_hypotheses_per_kf",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} 必须为正整数，实际为 {val!r}")
        if not 0.0 <= float(self.evict_cleared_ratio) <= 1.0:
            raise ValueError(f"evict_cleared_ratio 必须位于 [0, 1]，实际为 {self.evict_cleared_ratio!r}")


@dataclass(frozen=True)
class StaticLandmarkObs:
    """单关键帧中提取的静态物体局部观测（带旋转不变几何特征）。"""

    obs_idx: int
    centroid_body: np.ndarray
    centroid_world: np.ndarray
    extent_xyz: np.ndarray  # [min_xy_span, max_xy_span, z_span]（绕 Z 旋转不变）
    verticality: float
    point_count: int
    persistence: float
    points_body: np.ndarray
    label: str | None = None
    embedding: np.ndarray | None = None


@dataclass
class PersistentStaticLandmark:
    """跨关键帧多视角融合的持久静态物体地标实例。"""

    landmark_id: int
    anchor_key: object
    obs_count: int
    fused_centroid_world: np.ndarray
    fused_extent: np.ndarray
    fused_points_anchor_body: np.ndarray
    fused_points_world: np.ndarray
    persistence: float
    evicted: bool
    observing_keys: set[object]


@dataclass(frozen=True)
class ConstellationCandidate:
    """静态物体星座图匹配产生的回环候选及其 SE(3) 初始相对变换 ``T_target_query``。"""

    key: object
    score: float
    inliers: int
    yaw_rad: float
    T_target_query: np.ndarray


def _voxel_downsample_with_weights(
    points: np.ndarray,
    voxel_m: float,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """按体素网格降采样并保留每个体素的平均静态持久度权重。"""
    if len(points) == 0:
        empty_w = np.empty((0,), dtype=np.float64) if weights is not None else None
        return np.empty((0, 3), dtype=np.float64), empty_w
    keys = np.floor(points / float(voxel_m)).astype(np.int64)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    kept_idx = first_idx[order]
    ds_pts = points[kept_idx]
    if weights is None:
        return ds_pts, None
    sums = np.bincount(inverse, weights=weights, minlength=len(first_idx))
    cnts = np.bincount(inverse, minlength=len(first_idx)).astype(np.float64)
    mean_w = sums[order] / np.maximum(cnts[order], 1.0)
    return ds_pts, mean_w


def _estimate_verticality(points: np.ndarray) -> float:
    """基于最小特征向量方向估计点簇竖直度，范围 ``[0, 1]``。"""
    if len(points) < 3:
        return 0.5
    centered = points - np.mean(points, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(len(points))
    try:
        _, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return 0.5
    # 最小特征值对应的法向越偏水平，说明点簇越接近竖直柱体/立面
    minor_z = abs(float(eigvecs[2, 0]))
    return float(np.clip(1.0 - minor_z, 0.0, 1.0))


def extract_keyframe_static_landmarks(
    points_body: np.ndarray,
    T_world_body: np.ndarray,
    config: StaticLandmarkConfig | None = None,
    *,
    persistence_weights: np.ndarray | None = None,
) -> list[StaticLandmarkObs]:
    """从单帧 body 系静化点云中提取有界静态物体地标观测列表。"""
    cfg = config or StaticLandmarkConfig()
    pts = np.asarray(points_body, dtype=np.float64).reshape(-1, 3)
    if len(pts) < cfg.min_cluster_points:
        return []
    finite = np.isfinite(pts).all(axis=1)
    if persistence_weights is not None:
        pw = np.asarray(persistence_weights, dtype=np.float64).reshape(-1)
        if len(pw) != len(pts):
            raise ValueError("persistence_weights 长度必须与 points_body 一致")
        finite = finite & np.isfinite(pw) & (pw >= 0.20)
    else:
        pw = None
    pts_valid = pts[finite]
    if len(pts_valid) < cfg.min_cluster_points:
        return []
    pw_valid = None if pw is None else pw[finite]

    z_ground = float(np.percentile(pts_valid[:, 2], 5.0))
    band = (pts_valid[:, 2] >= z_ground + cfg.z_min_above_ground_m) & (
        pts_valid[:, 2] <= z_ground + cfg.z_max_above_ground_m
    )
    pts_band = pts_valid[band]
    if len(pts_band) < cfg.min_cluster_points:
        return []
    pw_band = None if pw_valid is None else pw_valid[band]

    ds_pts, ds_w = _voxel_downsample_with_weights(pts_band, cfg.cluster_voxel_m, pw_band)
    if len(ds_pts) < cfg.min_cluster_points:
        return []

    tree = cKDTree(ds_pts)
    adj = tree.query_ball_tree(tree, r=cfg.cluster_radius_m)
    visited = np.zeros(len(ds_pts), dtype=bool)
    raw_obs: list[StaticLandmarkObs] = []

    T_wb = np.asarray(T_world_body, dtype=np.float64)
    R_wb = T_wb[:3, :3]
    t_wb = T_wb[:3, 3]

    for start in range(len(ds_pts)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) < cfg.min_cluster_points:
            continue
        c_pts = ds_pts[comp]
        mins = np.min(c_pts, axis=0)
        maxs = np.max(c_pts, axis=0)
        spans = maxs - mins
        z_span = float(spans[2])
        if z_span < cfg.min_height_m:
            continue
        footprint = math.hypot(float(spans[0]), float(spans[1]))
        if footprint > cfg.max_footprint_m:
            # 过滤长条形墙体或整排建筑立面，聚焦可分辨的独立物体/柱体/设施
            continue
        xy_min = float(min(spans[0], spans[1]))
        xy_max = float(max(spans[0], spans[1]))
        centroid_body = np.mean(c_pts, axis=0)
        centroid_world = R_wb @ centroid_body + t_wb
        pers = 0.65 if ds_w is None else float(np.clip(np.mean(ds_w[comp]), 0.0, 1.0))
        if len(c_pts) > cfg.max_sample_points:
            idx = np.linspace(0, len(c_pts) - 1, num=cfg.max_sample_points, dtype=np.int64)
            sample_pts = c_pts[idx].copy()
        else:
            sample_pts = c_pts.copy()
        raw_obs.append(
            StaticLandmarkObs(
                obs_idx=0,
                centroid_body=centroid_body,
                centroid_world=centroid_world,
                extent_xyz=np.array([xy_min, xy_max, z_span], dtype=np.float64),
                verticality=_estimate_verticality(c_pts),
                point_count=int(len(comp)),
                persistence=pers,
                points_body=sample_pts,
            )
        )

    raw_obs.sort(key=lambda o: (o.point_count * o.persistence, o.extent_xyz[2]), reverse=True)
    kept = raw_obs[: cfg.max_landmarks_per_kf]
    return [
        StaticLandmarkObs(
            obs_idx=idx,
            centroid_body=o.centroid_body,
            centroid_world=o.centroid_world,
            extent_xyz=o.extent_xyz,
            verticality=o.verticality,
            point_count=o.point_count,
            persistence=o.persistence,
            points_body=o.points_body,
            label=o.label,
            embedding=o.embedding,
        )
        for idx, o in enumerate(kept)
    ]


def _pairwise_distance_histogram(centroids_body: np.ndarray, *, max_range_m: float = 32.0, bins: int = 16) -> np.ndarray:
    """计算关键帧内静态物体质心的旋转不变两两水平距离归一化直方图。"""
    n = len(centroids_body)
    hist = np.zeros(bins, dtype=np.float64)
    if n < 2:
        return hist
    diffs = centroids_body[:, None, :2] - centroids_body[None, :, :2]
    dists = np.linalg.norm(diffs, axis=-1)
    iu = np.triu_indices(n, k=1)
    vals = dists[iu]
    vals = vals[(vals >= 0.5) & (vals < max_range_m)]
    if len(vals) == 0:
        return hist
    h, _ = np.histogram(vals, bins=bins, range=(0.0, max_range_m))
    s = float(np.sum(h))
    return h.astype(np.float64) / s if s > 0.0 else hist


def _solve_se2_kabsch(src_xy: np.ndarray, dst_xy: np.ndarray) -> tuple[float, np.ndarray]:
    """用 2D Kabsch/SVD 求解将 ``src_xy`` 对齐到 ``dst_xy`` 的偏航角与平移。"""
    src_mean = np.mean(src_xy, axis=0)
    dst_mean = np.mean(dst_xy, axis=0)
    H = (src_xy - src_mean).T @ (dst_xy - dst_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt_fix = Vt.copy()
        Vt_fix[-1, :] *= -1.0
        R = Vt_fix.T @ U.T
    yaw = wrap_angle(math.atan2(float(R[1, 0]), float(R[0, 0])))
    t_xy = dst_mean - R @ src_mean
    return yaw, t_xy


class StaticLandmarkMap:
    """维护全局持久静态物体地标，提供星座回环提议与多视角子图表面增强。"""

    def __init__(self, config: StaticLandmarkConfig | None = None) -> None:
        self.config = config or StaticLandmarkConfig()
        self._landmarks: dict[int, PersistentStaticLandmark] = {}
        self._next_id: int = 1
        self._key_records: dict[object, list[tuple[int, StaticLandmarkObs]]] = {}
        self._key_histograms: dict[object, np.ndarray] = {}
        self._poses: dict[object, np.ndarray] = {}

    @property
    def landmark_count(self) -> int:
        return len(self._landmarks)

    @property
    def evicted_count(self) -> int:
        return sum(1 for lm in self._landmarks.values() if lm.evicted)

    def _active_landmarks(self) -> list[PersistentStaticLandmark]:
        return [lm for lm in self._landmarks.values() if not lm.evicted]

    def _match_landmark(self, obs: StaticLandmarkObs) -> PersistentStaticLandmark | None:
        active = self._active_landmarks()
        if not active:
            return None
        centroids = np.asarray([lm.fused_centroid_world for lm in active], dtype=np.float64)
        dists = np.linalg.norm(centroids - obs.centroid_world[None, :], axis=1)
        candidates = np.flatnonzero(dists <= self.config.assoc_radius_m)
        if len(candidates) == 0:
            return None
        best_lm = None
        best_dist = float("inf")
        for idx in candidates:
            lm = active[int(idx)]
            if np.max(np.abs(lm.fused_extent - obs.extent_xyz)) > self.config.assoc_extent_tol_m:
                continue
            d = float(dists[int(idx)])
            if d < best_dist:
                best_dist = d
                best_lm = lm
        return best_lm

    def add_keyframe(
        self,
        key: object,
        points_body: np.ndarray,
        T_world_body: np.ndarray,
        *,
        persistence_weights: np.ndarray | None = None,
        precomputed_obs: Sequence[StaticLandmarkObs] | None = None,
    ) -> list[StaticLandmarkObs]:
        """将当前关键帧的静态物体观测关联或新建进全局地标表。"""
        T_wb = np.asarray(T_world_body, dtype=np.float64)
        self._poses[key] = T_wb.copy()
        obs_list = (
            list(precomputed_obs)
            if precomputed_obs is not None
            else extract_keyframe_static_landmarks(
                points_body,
                T_wb,
                self.config,
                persistence_weights=persistence_weights,
            )
        )
        linked: list[tuple[int, StaticLandmarkObs]] = []
        valid_centroids: list[np.ndarray] = []

        for obs in obs_list:
            matched = self._match_landmark(obs)
            if matched is None:
                lm_id = self._next_id
                self._next_id += 1
                pts_anchor = voxel_downsample(obs.points_body, self.config.fused_voxel_m)
                if len(pts_anchor) > self.config.max_fused_points:
                    pts_anchor = pts_anchor[: self.config.max_fused_points]
                pts_world = transform_points(T_wb, pts_anchor)
                self._landmarks[lm_id] = PersistentStaticLandmark(
                    landmark_id=lm_id,
                    anchor_key=key,
                    obs_count=1,
                    fused_centroid_world=obs.centroid_world.copy(),
                    fused_extent=obs.extent_xyz.copy(),
                    fused_points_anchor_body=pts_anchor,
                    fused_points_world=pts_world,
                    persistence=obs.persistence,
                    evicted=False,
                    observing_keys={key},
                )
            else:
                lm_id = matched.landmark_id
                anchor_pose = self._poses.get(matched.anchor_key)
                if anchor_pose is not None:
                    T_anchor_curr = invert(anchor_pose) @ T_wb
                    new_anchor_pts = transform_points(T_anchor_curr, obs.points_body)
                    merged = np.vstack([matched.fused_points_anchor_body, new_anchor_pts])
                    merged_ds = voxel_downsample(merged, self.config.fused_voxel_m)
                    if len(merged_ds) > self.config.max_fused_points:
                        stride = np.linspace(0, len(merged_ds) - 1, num=self.config.max_fused_points, dtype=np.int64)
                        merged_ds = merged_ds[stride]
                    matched.fused_points_anchor_body = merged_ds
                    matched.fused_points_world = transform_points(anchor_pose, merged_ds)
                    if len(matched.fused_points_world) > 0:
                        matched.fused_centroid_world = np.mean(matched.fused_points_world, axis=0)
                n_prev = matched.obs_count
                matched.obs_count = n_prev + 1
                alpha = 1.0 / float(matched.obs_count)
                matched.fused_extent = (1.0 - alpha) * matched.fused_extent + alpha * obs.extent_xyz
                matched.persistence = float(
                    np.clip((matched.persistence * n_prev + obs.persistence) / float(matched.obs_count), 0.0, 1.0)
                )
                matched.observing_keys.add(key)
            linked.append((lm_id, obs))
            valid_centroids.append(obs.centroid_body)

        self._key_records[key] = linked
        if valid_centroids:
            self._key_histograms[key] = _pairwise_distance_histogram(np.asarray(valid_centroids, dtype=np.float64))
        else:
            self._key_histograms[key] = np.zeros(16, dtype=np.float64)
        return obs_list

    def update_poses(self, poses: dict) -> None:
        """位姿图/BA 更新后，从各静态物体锚点坐标系零重算刷新全局坐标。"""
        for key, pose in poses.items():
            self._poses[key] = np.array(pose, dtype=np.float64)
        for lm in self._landmarks.values():
            if lm.evicted:
                continue
            anchor_pose = self._poses.get(lm.anchor_key)
            if anchor_pose is None or len(lm.fused_points_anchor_body) == 0:
                continue
            lm.fused_points_world = transform_points(anchor_pose, lm.fused_points_anchor_body)
            lm.fused_centroid_world = np.mean(lm.fused_points_world, axis=0)

    def evict_cleared_voxels(
        self,
        cleared_voxel_keys: frozenset[tuple[int, int, int]],
        voxel_m: float,
        *,
        poses_override: dict[object, np.ndarray] | None = None,
    ) -> int:
        """Layer 2 联动：当静态地标表面被自由射线大比例击穿时标记为半静态驱逐。

        若提供 ``poses_override``（例如回环跳变前的连续 ``T_odom_body``），优先从锚点
        重新投射到该坐标系后再与前端体素键比对，避免 world 跳变导致坐标系失配。
        """
        if not cleared_voxel_keys:
            return 0
        evicted_now = 0
        inv_voxel = 1.0 / float(voxel_m)
        thresh = self.config.evict_cleared_ratio
        for lm in self._landmarks.values():
            if lm.evicted or len(lm.fused_points_anchor_body) == 0:
                continue
            override_pose = None if poses_override is None else poses_override.get(lm.anchor_key)
            pts_eval = (
                transform_points(override_pose, lm.fused_points_anchor_body)
                if override_pose is not None
                else lm.fused_points_world
            )
            if len(pts_eval) == 0:
                continue
            v_arr = np.floor(pts_eval * inv_voxel).astype(np.int64)
            hit_cleared = sum(1 for row in v_arr if (int(row[0]), int(row[1]), int(row[2])) in cleared_voxel_keys)
            if float(hit_cleared) / float(len(v_arr)) >= thresh:
                lm.evicted = True
                lm.persistence = 0.0
                evicted_now += 1
        return evicted_now

    def _active_key_observations(self, key: object) -> list[tuple[int, StaticLandmarkObs]]:
        recs = self._key_records.get(key)
        if not recs:
            return []
        min_p = self.config.min_landmark_persistence
        out: list[tuple[int, StaticLandmarkObs]] = []
        for lm_id, obs in recs:
            lm = self._landmarks.get(lm_id)
            if lm is None or lm.evicted or lm.persistence < min_p:
                continue
            out.append((lm_id, obs))
        return out

    def query_constellation_candidates(
        self,
        query_obs: Sequence[StaticLandmarkObs],
        *,
        exclude: Any = None,
        max_candidates: int = 3,
    ) -> list[ConstellationCandidate]:
        """Layer 1：基于旋转/平移不变静态物体星座图匹配历史关键帧并产出 SE(3) 初始假设。"""
        histograms = {key: self._key_histograms[key] for key, recs in self._key_records.items()
                      if len(recs) >= self.config.min_constellation_landmarks and key in self._poses
                      and (exclude is None or not exclude(key))}

        def geometry(key):
            records = self._active_key_observations(key)
            return (np.asarray([obs.centroid_body for _, obs in records]),
                    np.asarray([obs.extent_xyz for _, obs in records]),
                    np.asarray([max(.1, self._landmarks[lm_id].persistence) for lm_id, _ in records]))

        return self._rank_constellations(query_obs, histograms, geometry, max_candidates)

    def query_snapshot_constellations(self, query_obs, rooms, snapshot, poses, *,
                                      excluded_capture_ids, stamp_ns, exclude, max_candidates):
        """只以同一固定快照内的永久几何生成初猜，保留来自不同房间的竞争解。"""
        from .map_core_bridge import key_fields

        if not rooms:
            return []
        sources = {}
        for surface in snapshot.surfaces:
            if surface.state == "verified" and surface.map_role == "permanent":
                for contribution in surface.contributions:
                    ref = contribution.evidence
                    sources[ref.event_id] = ref
        for obj in snapshot.objects:
            if obj.state == "verified" and obj.map_role == "permanent":
                sources.update((ref.event_id, ref) for ref in obj.evidence)
        reference, histograms = {}, {}
        for room in rooms:
            if key_fields(room.snapshot_key) != key_fields(snapshot.key):
                raise ValueError("constellation snapshot mismatch")
            stable = {}
            for anchor in room.anchors:
                refs = [sources.get(identifier) for identifier in anchor.evidence_refs]
                if (anchor.source_kind not in ("permanent", "wall") or anchor.valid_from_ns > stamp_ns
                        or (anchor.valid_until_ns is not None and stamp_ns >= anchor.valid_until_ns)
                        or not refs or any(ref is None or ref.capture_id in excluded_capture_ids
                                          or ref.learned_ns > snapshot.key.as_of_ns for ref in refs)):
                    continue
                stable[anchor.anchor_id] = anchor
            if len(stable) < self.config.min_constellation_landmarks:
                continue
            pts = np.asarray([a.center_W for a in stable.values()])
            extent = np.asarray([(*sorted(a.dimensions_m[:2]), a.dimensions_m[2]) for a in stable.values()])
            reference[room.room_id] = (pts, extent, np.ones(len(pts)))
            histograms[room.room_id] = _pairwise_distance_histogram(pts)
        candidates = self._rank_constellations(query_obs, histograms, reference.__getitem__, max_candidates)
        available = [key for key in poses if not exclude(key)]
        results = []
        for candidate in candidates:
            if not available:
                break
            guess = candidate.T_target_query
            key = min(available, key=lambda k: np.linalg.norm(poses[k][:3, 3] - guess[:3, 3]))
            relative = invert(poses[key]) @ guess
            results.append(ConstellationCandidate(key, candidate.score, candidate.inliers,
                                                  float(np.arctan2(relative[1, 0], relative[0, 0])), relative))
        return results

    def _rank_constellations(self, query_obs, histograms, geometry, max_candidates):
        """在目标坐标中核对两两距离、相对高度与不共线的唯一对应。"""
        cfg = self.config
        if len(query_obs) < cfg.min_constellation_landmarks or max_candidates < 1:
            return []
        q_pts = np.asarray([o.centroid_body for o in query_obs], dtype=np.float64)
        q_ext = np.asarray([o.extent_xyz for o in query_obs], dtype=np.float64)
        q_w = np.asarray([max(0.1, o.persistence) for o in query_obs], dtype=np.float64)
        q_hist = _pairwise_distance_histogram(q_pts)
        pool = sorted(histograms, key=lambda key: float(np.sum(np.abs(q_hist - histograms[key]))))
        q_diff = q_pts[:, None, :] - q_pts[None, :, :]
        q_xy = np.linalg.norm(q_diff[:, :, :2], axis=-1)
        q_dz = q_diff[:, :, 2]

        scored: list[ConstellationCandidate] = []
        for h_key in pool[:cfg.prefilter_keyframes]:
            h_pts, h_ext, h_w = geometry(h_key)
            if len(h_pts) < cfg.min_constellation_landmarks:
                continue

            h_diff = h_pts[:, None, :] - h_pts[None, :, :]
            h_xy = np.linalg.norm(h_diff[:, :, :2], axis=-1)
            h_dz = h_diff[:, :, 2]

            n_q = len(q_pts)
            best_for_kf: tuple[float, int, list[tuple[int, int]]] | None = None
            tested_poses = []
            compatible = np.max(np.abs(q_ext[:, None, :] - h_ext[None, :, :]), axis=2) <= cfg.pair_extent_tol_m
            max_hyps = int(cfg.max_hypotheses_per_kf)
            stop_kf = False

            for qi in range(n_q):
                if stop_kf:
                    break
                for qj in range(n_q):
                    if stop_kf:
                        break
                    if qi == qj or q_xy[qi, qj] < cfg.min_pair_dist_m:
                        continue
                    q_ang = math.atan2(float(q_diff[qi, qj, 1]), float(q_diff[qi, qj, 0]))
                    # 只保留与 (qi, qj) 尺寸兼容的 (ha, hb) 对
                    ha_cand = np.flatnonzero(compatible[qi])
                    hb_cand = np.flatnonzero(compatible[qj])
                    if len(ha_cand) == 0 or len(hb_cand) == 0:
                        continue
                    for ha in ha_cand:
                        if stop_kf:
                            break
                        for hb in hb_cand:
                            if stop_kf:
                                break
                            if ha == hb:
                                continue
                            if abs(float(h_xy[ha, hb] - q_xy[qi, qj])) > cfg.pair_dist_tol_m:
                                continue
                            if abs(float(h_dz[ha, hb] - q_dz[qi, qj])) > cfg.pair_dz_tol_m:
                                continue
                            h_ang = math.atan2(float(h_diff[ha, hb, 1]), float(h_diff[ha, hb, 0]))
                            yaw = wrap_angle(h_ang - q_ang)
                            c, s = math.cos(yaw), math.sin(yaw)
                            R2 = np.array([[c, -s], [s, c]], dtype=np.float64)
                            t_xy = h_pts[ha, :2] - R2 @ q_pts[qi, :2]
                            t_z = float(h_pts[ha, 2] - q_pts[qi, 2])
                            t = np.r_[t_xy, t_z]
                            if any(abs(wrap_angle(yaw - angle)) < .05 and np.linalg.norm(t - origin) < .1
                                   for angle, origin in tested_poses):
                                continue
                            tested_poses.append((yaw, t))
                            stop_kf = len(tested_poses) >= max_hyps
                            q_rot_xy = q_pts[:, :2] @ R2.T + t_xy
                            q_rot_z = q_pts[:, 2] + t_z
                            d_xy = np.linalg.norm(q_rot_xy[:, None, :] - h_pts[None, :, :2], axis=-1)
                            d_z = np.abs(q_rot_z[:, None] - h_pts[None, :, 2])
                            valid_mat = compatible & (d_xy <= cfg.inlier_radius_m) & (d_z <= cfg.pair_dz_tol_m)

                            # 1-to-1 贪心内点统计
                            pairs: list[tuple[int, int]] = []
                            used_h: set[int] = set()
                            q_rows, h_cols = np.where(valid_mat)
                            if len(q_rows) < cfg.min_constellation_landmarks:
                                continue
                            order = np.argsort(d_xy[q_rows, h_cols])
                            used_q: set[int] = set()
                            score = 0.0
                            for r_idx in order:
                                qk = int(q_rows[r_idx])
                                hk = int(h_cols[r_idx])
                                if qk in used_q or hk in used_h:
                                    continue
                                used_q.add(qk)
                                used_h.add(hk)
                                pairs.append((qk, hk))
                                score += float(q_w[qk] * h_w[hk])
                            if len(pairs) >= cfg.min_constellation_landmarks:
                                if best_for_kf is None or (len(pairs), score) > (best_for_kf[1], best_for_kf[0]):
                                    best_for_kf = (score, len(pairs), pairs)

            if best_for_kf is None:
                continue
            score, inlier_n, pairs = best_for_kf
            src_xy = np.asarray([q_pts[qk, :2] for qk, _ in pairs], dtype=np.float64)
            dst_xy = np.asarray([h_pts[hk, :2] for _, hk in pairs], dtype=np.float64)
            if np.linalg.matrix_rank(src_xy - src_xy.mean(axis=0)) < 2:
                continue
            yaw_ref, t_xy_ref = _solve_se2_kabsch(src_xy, dst_xy)
            dz_ref = float(np.median([h_pts[hk, 2] - q_pts[qk, 2] for qk, hk in pairs]))
            c, s = math.cos(yaw_ref), math.sin(yaw_ref)
            T_hq = np.eye(4, dtype=np.float64)
            T_hq[0, 0], T_hq[0, 1] = c, -s
            T_hq[1, 0], T_hq[1, 1] = s, c
            T_hq[0, 3], T_hq[1, 3], T_hq[2, 3] = float(t_xy_ref[0]), float(t_xy_ref[1]), dz_ref
            scored.append(
                ConstellationCandidate(
                    key=h_key,
                    score=float(score),
                    inliers=int(inlier_n),
                    yaw_rad=float(yaw_ref),
                    T_target_query=T_hq,
                )
            )

        scored.sort(key=lambda cand: (cand.inliers, cand.score), reverse=True)
        return scored[:max_candidates]

    def augmented_submap_points(
        self,
        keys: Sequence[object],
        *,
        min_obs_count: int | None = None,
        min_persistence: float | None = None,
    ) -> np.ndarray:
        """Layer 3：提取 ``keys`` 观测到的高持久静态地标多视角融合表面点（世界系）。"""
        min_obs = self.config.aug_min_obs_count if min_obs_count is None else int(min_obs_count)
        min_pers = self.config.aug_min_persistence if min_persistence is None else float(min_persistence)
        seen_ids: set[int] = set()
        chunks: list[np.ndarray] = []
        for k in keys:
            for lm_id, _ in self._key_records.get(k, ()):
                if lm_id in seen_ids:
                    continue
                seen_ids.add(lm_id)
                lm = self._landmarks.get(lm_id)
                if lm is None or lm.evicted:
                    continue
                if lm.obs_count < min_obs or lm.persistence < min_pers:
                    continue
                if len(lm.fused_points_world) > 0:
                    chunks.append(lm.fused_points_world)
        if not chunks:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(chunks)
