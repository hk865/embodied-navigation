"""``HybridSceneStore`` 构建、骨架拓扑挂载与回环位姿重投影。"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from threading import RLock
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..camera_calibration import resolve_camera_calibration
from ..causal_memory import (
    CausalMemoryLedger,
    _require_nonneg_int,
    backproject_depth_16bit_to_points,
    load_depth_16bit_png,
)
from ..core import validate_rigid_pose
from ..object_mesh_memory import (
    ObjectMeshConfig,
    _classify_geometry,
    cluster_foreground_objects,
    compute_obb_xy,
    estimate_oriented_normals,
    mesh_object_surface_nets,
    separate_foreground_objects,
)
from .contact import contact_supported, horizontal_hull, polygon_rows, surface_residuals, uncovered_samples
from .planes import _dominant_anchor, _extract_structural_plane_patches
from .raycast_io import _HybridStoreRaycastIOMixin
from .types import (
    _SUPPORT_GEOM_CATEGORIES,
    DetailPointResidual,
    HybridObjectRecord,
    PlanarMeshPatch,
    SkeletonEdge,
    SupportSurfaceMeta,
    _to_anchor_local,
    _to_world,
)

def scene_graph_skeleton(
    scene_graph: Any,
    anchor_poses_world: Mapping[str, np.ndarray],
    anchor_submaps: Mapping[str, str],
    *,
    require_all_sources: bool = False,
) -> list[SkeletonEdge]:
    """仅由已定位的关键帧锚点生成门洞与楼梯边，供在线索引与几何存储共用。"""
    topology = {}
    for door in scene_graph.doorways:
        anchors = sorted(set(door.bottleneck_anchor_ids))
        if require_all_sources and not all(k in anchor_submaps for k in anchors):
            continue
        anchor = next((a for a in anchors if a in anchor_submaps), None)
        if anchor is None:
            continue
        rooms = sorted((door.room_a, door.room_b))
        identity = json.dumps([rooms, anchors], separators=(",", ":"))
        gateway = _to_anchor_local(np.asarray([door.gateway_xyz]), anchor_poses_world[anchor])[0]
        edge = SkeletonEdge(
            edge_id=f"door_{identity}", parent_id=rooms[0], child_id=rooms[1],
            relation="doorway_pass", submap_id=anchor_submaps[anchor],
            anchor_observation_id=anchor, joint_origin_anchor=tuple(gateway),
            clearance_m=float(door.clearance_m), source_observation_ids=tuple(anchors))
        topology[edge.edge_id] = edge
    for stair in scene_graph.stairs:
        if not stair.keyframe_ids:
            continue
        if require_all_sources and not all(k in anchor_submaps for k in stair.keyframe_ids):
            continue
        first, last = stair.keyframe_ids[0], stair.keyframe_ids[-1]
        if first not in anchor_submaps or last not in anchor_poses_world:
            continue
        start = _to_anchor_local(np.asarray([stair.start_xyz]), anchor_poses_world[first])[0]
        end = _to_anchor_local(np.asarray([stair.end_xyz]), anchor_poses_world[last])[0]
        edge = SkeletonEdge(
            edge_id=f"stair_{stair.edge_id}", parent_id=stair.from_floor, child_id=stair.to_floor,
            relation="stair_link", submap_id=anchor_submaps[first], anchor_observation_id=first,
            joint_origin_anchor=tuple(start), end_anchor_xyz=tuple(end), end_anchor_observation_id=last,
            source_observation_ids=tuple(dict.fromkeys(stair.keyframe_ids)))
        topology[edge.edge_id] = edge
    return list(topology.values())


class _PointEvidence:
    """为不含账本深度文件的点云输入提供重放数据源。"""

    def __init__(self, points, observation_indices, observations, submaps, poses, normals,
                 colors, config, tolerance, min_plane_points, objects):
        self.config = config
        self.tolerance = tolerance
        self.min_plane_points = min_plane_points
        self.original_ids = frozenset(obj.object_id for obj in objects)
        self.samples = {}
        order = np.argsort(observation_indices, kind="stable")
        boundaries = np.cumsum(np.bincount(observation_indices))[:-1]
        for oid, sid, rows in zip(observations, submaps, np.split(order, boundaries)):
            pose = poses[oid]
            self.samples[oid] = (
                _to_anchor_local(points[rows], pose), sid,
                None if normals is None else np.asarray(normals)[rows] @ pose[:3, :3],
                None if colors is None else np.asarray(colors)[rows],
            )

    def rebuild(self, store, poses, revision):
        points, normals, colors = [], [], []
        observations, submaps = [], []
        for oid, (local, sid, local_normals, rgb) in self.samples.items():
            if oid not in poses:
                continue
            pose = poses[oid]
            points.append(_to_world(local, pose))
            observations.extend([oid] * len(local))
            submaps.extend([sid] * len(local))
            if local_normals is not None:
                normals.append(local_normals @ pose[:3, :3].T)
            if rgb is not None:
                colors.append(rgb)
        rebuilt = HybridSceneStore.build_from_point_observations(
            points_world=np.vstack(points) if points else np.empty((0, 3)),
            observation_ids=observations, submap_ids=submaps, obs_poses_world=poses,
            normals_world=np.vstack(normals) if normals else None,
            colors_rgb=np.vstack(colors) if colors else None,
            config=self.config, detail_residual_tol_m=self.tolerance,
            min_plane_points=self.min_plane_points, pose_revision=revision,
            retain_point_evidence=False,
        )
        # 显式观测局部残差资产与聚类过程相互独立。
        for obj in store.objects:
            detail = store.detail_residuals.get(obj.residual_id)
            if (obj.object_id not in self.original_ids and detail is not None
                    and obj.observation_ids == (obj.anchor_observation_id,)
                    and detail.source_observation_ids == obj.observation_ids
                    and detail.anchor_observation_id == obj.anchor_observation_id
                    and obj.anchor_observation_id in poses):
                rebuilt.objects.append(obj)
                rebuilt.detail_residuals[detail.residual_id] = detail
        return rebuilt


class HybridSceneStore(_HybridStoreRaycastIOMixin):
    """锚定到关键帧的融合 Mesh + 细节点云 + 支撑/骨架记忆存储。"""

    def __init__(
        self,
        *,
        planar_patches: list[PlanarMeshPatch] | None = None,
        objects: list[HybridObjectRecord] | None = None,
        detail_residuals: list[DetailPointResidual] | None = None,
        support_surfaces: list[SupportSurfaceMeta] | None = None,
        skeleton_edges: list[SkeletonEdge] | None = None,
        anchor_poses_world: dict[str, np.ndarray] | None = None,
        pose_revision: int = 0,
        published_ns: int | None = None,
        raw_points_count: int = 0,
        resolved_revisions: Mapping[str, int] | None = None,
        anchor_submaps: Mapping[str, str] | None = None,
    ) -> None:
        self.planar_patches: list[PlanarMeshPatch] = list(planar_patches or [])
        self.objects: list[HybridObjectRecord] = list(objects or [])
        self.detail_residuals: dict[str, DetailPointResidual] = {
            r.residual_id: r for r in (detail_residuals or [])
        }
        self.support_surfaces: list[SupportSurfaceMeta] = list(support_surfaces or [])
        self.skeleton_edges: list[SkeletonEdge] = list(skeleton_edges or [])
        self.anchor_poses_world: dict[str, np.ndarray] = {
            str(k): np.array(validate_rigid_pose(v), dtype=np.float64, copy=True)
            for k, v in (anchor_poses_world or {}).items()
        }
        self.pose_revision = int(pose_revision)
        self.published_ns = (None if published_ns is None else
                             _require_nonneg_int(published_ns, 'published_ns'))
        self.raw_points_count = int(raw_points_count)
        # 仅外部内存点云输入需要重放数据源；从账本构建时会重新打开
        # 不可变深度帧，而反序列化加载的存储也不携带此类数据源。
        self.point_evidence = None
        self.requires_ledger_replay = False
        self._lock = RLock()
        self._anchor_indices = None
        self.anchor_submaps = dict(anchor_submaps or {})
        self.resolved_revisions = dict(resolved_revisions) if resolved_revisions is not None else {
            oid: self.pose_revision for oid in self.anchor_poses_world
        }

    def transaction(self):
        """在同一版本的几何与骨架投影上完成查询。"""
        return self._lock

    def sync_scene_skeleton(self, scene_graph) -> bool:
        """按当前可见锚点替换门洞和楼梯投影并报告拓扑变化。"""
        with self._lock:
            edges = scene_graph_skeleton(
                scene_graph, self.anchor_poses_world, self.anchor_submaps, require_all_sources=True
            )
            kinds = ("stair_link", "doorway_pass")
            previous = [edge for edge in self.skeleton_edges if edge.relation in kinds]
            self.skeleton_edges = [edge for edge in self.skeleton_edges if edge.relation not in kinds] + edges
            return previous != edges

    def __deepcopy__(self, memo: dict[int, Any]) -> HybridSceneStore:
        """深拷贝混合存储内容并分配独立锁，支持沙箱原子重投影推演。"""
        with self._lock:
            cls = self.__class__
            clone = cls.__new__(cls)
            memo[id(self)] = clone
            clone._lock = RLock()
            for key, val in self.__dict__.items():
                if key == "_lock":
                    continue
                setattr(clone, key, copy.deepcopy(val, memo))
            return clone

    @classmethod
    def build_from_point_observations(
        cls,
        *,
        points_world: np.ndarray,
        observation_ids: Sequence[str],
        submap_ids: Sequence[str],
        obs_poses_world: Mapping[str, np.ndarray],
        colors_rgb: np.ndarray | None = None,
        normals_world: np.ndarray | None = None,
        pose_revision: int = 0,
        published_ns: int | None = None,
        config: ObjectMeshConfig | None = None,
        detail_residual_tol_m: float = 0.06,
        min_plane_points: int = 24,
        retain_point_evidence: bool = True,
    ) -> "HybridSceneStore":
        """从世界坐标系观测构建压缩的混合 Mesh + 残差 + 支撑面存储。"""
        cfg = config or ObjectMeshConfig()
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        n_pts = len(pts)
        poses = {
            str(k): np.array(validate_rigid_pose(v), dtype=np.float64, copy=True)
            for k, v in obs_poses_world.items()
        }
        if n_pts == 0:
            return cls(anchor_poses_world=poses, pose_revision=pose_revision, published_ns=published_ns,
                       raw_points_count=0)

        if len(observation_ids) != n_pts or len(submap_ids) != n_pts:
            raise ValueError("observation_ids and submap_ids must match points_world length")

        # 将每个唯一的 observation_id 映射为紧凑的整数索引
        uniq_obs: list[str] = []
        uniq_sub: list[str] = []
        obs_to_idx: dict[str, int] = {}
        obs_idx_arr = np.empty(n_pts, dtype=np.int64)
        for i, (oid, sid) in enumerate(zip(observation_ids, submap_ids)):
            idx = obs_to_idx.get(oid)
            if idx is None:
                idx = len(uniq_obs)
                obs_to_idx[oid] = idx
                uniq_obs.append(str(oid))
                uniq_sub.append(str(sid))
                if oid not in poses:
                    raise ValueError(f"missing pose for observation_id {oid!r}")
            elif uniq_sub[idx] != str(sid):
                raise ValueError(f"observation {oid!r} belongs to conflicting submaps")
            obs_idx_arr[i] = idx

        # 体素下采样，同时保留每个点的观测锚点与视线方向
        inv_v = 1.0 / max(0.02, float(cfg.cloud_voxel_m))
        vkeys = np.floor(pts * inv_v).astype(np.int64)
        _, keep_idx = np.unique(np.column_stack((obs_idx_arr, vkeys)), axis=0, return_index=True)
        keep_idx = np.sort(keep_idx)

        pts_v = pts[keep_idx]
        obs_v = obs_idx_arr[keep_idx]
        rgb_v = (
            np.asarray(colors_rgb, dtype=np.uint8)[keep_idx]
            if colors_rgb is not None
            else np.full((len(pts_v), 3), 165, dtype=np.uint8)
        )
        nrm_v = (np.asarray(normals_world, dtype=np.float64)[keep_idx]
                 if normals_world is not None else np.empty_like(pts_v))
        fg_mask = np.empty(len(pts_v), dtype=bool)
        z_floor_local = np.empty(len(pts_v))
        planar_patches = []
        residuals = []
        groups: dict[str, list[int]] = {}
        for i, obs_index in enumerate(obs_v):
            groups.setdefault(uniq_sub[obs_index], []).append(i)
        for rows in groups.values():
            indices = np.asarray(rows)
            block = pts_v[indices]
            if normals_world is None:
                origins = np.array([poses[uniq_obs[i]][:3, 3] for i in obs_v[indices]])
                # 同一体素的重复观测不得挤占几何邻域采样。
                _, sample, inverse = np.unique(vkeys[keep_idx[indices]], axis=0,
                                               return_index=True, return_inverse=True)
                directions = origins - block
                normals = estimate_oriented_normals(block[sample], directions[sample], knn=cfg.normal_knn)
                measured = normals[inverse.reshape(-1)]
                measured[np.einsum("ij,ij->i", measured, directions) < 0] *= -1
                nrm_v[indices] = measured
            fg, heights, _ = separate_foreground_objects(block, nrm_v[indices], cfg)
            fg_mask[indices], z_floor_local[indices] = fg, heights
            patches, detail = _extract_structural_plane_patches(
                block, nrm_v[indices], obs_v[indices], uniq_obs, uniq_sub, poses, fg, cfg,
                plane_residual_tol_m=float(detail_residual_tol_m),
                min_plane_points=min_plane_points, pose_revision=pose_revision,
                patch_offset=len(planar_patches),
            )
            planar_patches.extend(patches)
            residuals.extend(detail)

        # 构建前景物体网格，并为未网格化或高残差点保留细节残差
        fg_indices = np.where(fg_mask)[0]
        fg_pts = pts_v[fg_indices]
        fg_nrm = nrm_v[fg_indices]
        fg_rgb = rgb_v[fg_indices]
        fg_obs = obs_v[fg_indices]
        fg_zfl = z_floor_local[fg_indices]

        fg_groups: dict[str, list[int]] = {}
        for index, obs_index in enumerate(fg_obs):
            fg_groups.setdefault(uniq_sub[obs_index], []).append(index)
        clusters = []
        for rows in fg_groups.values():
            indices = np.asarray(rows)
            clusters.extend(indices[c] for c in cluster_foreground_objects(fg_pts[indices], cfg))
        clustered_local_mask = np.zeros(len(fg_pts), dtype=bool)
        objects: list[HybridObjectRecord] = []
        support_surfaces: list[SupportSurfaceMeta] = []
        skeleton_edges: list[SkeletonEdge] = []

        for patch in planar_patches:
            if patch.plane_kind == "floor":
                T_wa_f = poses[patch.anchor_observation_id]
                T_aw_f = invert(T_wa_f)
                v_w = patch.world_vertices(T_wa_f)
                ext_f, yaw_f_w = compute_obb_xy(v_w)
                dir_f_w = np.array([math.cos(yaw_f_w), math.sin(yaw_f_w), 0.0], dtype=np.float64)
                dir_f_a = T_aw_f[:3, :3] @ dir_f_w
                dir_f_a = dir_f_a / max(1e-9, float(np.linalg.norm(dir_f_a)))
                yaw_f_a = math.atan2(float(dir_f_a[1]), float(dir_f_a[0]))
                support_surfaces.append(
                    SupportSurfaceMeta(
                        surface_id=f"surf_{patch.plane_id}",
                        parent_entity_id=patch.plane_id,
                        surface_kind="floor",
                        submap_id=patch.submap_id,
                        anchor_observation_id=patch.anchor_observation_id,
                        center_anchor_xyz=patch.center_anchor_xyz,
                        normal_anchor=patch.normal_anchor,
                        extent_xy_m=(round(float(ext_f[0]), 3), round(float(ext_f[1]), 3)),
                        center_world_xyz=patch.center_world_xyz,
                        obb_yaw_anchor_rad=round(float(yaw_f_a), 4),
                        obb_yaw_world_rad=round(float(yaw_f_w), 4),
                        obb_dir_anchor=tuple(float(x) for x in dir_f_a),
                        obb_dir_world=tuple(float(x) for x in dir_f_w),
                        contact_polygon_anchor=polygon_rows(patch.vertices_anchor),
                        traversable=True,
                        pose_revision=pose_revision,
                    )
                )

        for obj_no, cl_idx in enumerate(clusters, start=1):
            clustered_local_mask[cl_idx] = True
            oid = f"geom_{obj_no:04d}"
            o_pts = fg_pts[cl_idx]
            o_nrm = fg_nrm[cl_idx]
            o_rgb = fg_rgb[cl_idx]
            o_obs = fg_obs[cl_idx]
            o_zfl = float(np.median(fg_zfl[cl_idx]))

            anchor_obs_id, submap_id, used_obs = _dominant_anchor(o_obs, uniq_obs, uniq_sub)
            T_wa = poses[anchor_obs_id]
            T_aw = invert(T_wa)

            mesh = mesh_object_surface_nets(
                o_pts,
                o_nrm,
                o_rgb,
                voxel_m=cfg.mesh_voxel_m,
                max_grid_dim=cfg.mesh_max_grid_dim,
                trunc_voxels=cfg.mesh_trunc_voxels,
                smooth_iters=cfg.mesh_smooth_iters,
            )

            res_id: str | None = None
            if mesh.num_faces == 0 or mesh.num_vertices == 0:
                # 细薄/稀疏几何体：在锚点坐标系下保留完整残差点云
                res_id = f"res_{oid}"
                residuals.append(
                    DetailPointResidual(
                        residual_id=res_id,
                        parent_entity_id=oid,
                        submap_id=submap_id,
                        anchor_observation_id=anchor_obs_id,
                        points_anchor=_to_anchor_local(o_pts, T_wa),
                        mean_residual_m=0.0,
                        source_observation_ids=used_obs,
                        pose_revision=pose_revision,
                    )
                )
                v_anchor = np.empty((0, 3), dtype=np.float64)
                f_arr = np.empty((0, 3), dtype=np.int32)
                c_arr = np.empty((0, 3), dtype=np.uint8)
            else:
                v_anchor = _to_anchor_local(mesh.vertices, T_wa)
                f_arr = mesh.faces
                c_arr = mesh.colors_rgb
                # 提取粗粒度 Surface Nets 网格未能充分表达的高细节残差点
                high_res, distances = surface_residuals(o_pts, mesh.vertices, mesh.faces, detail_residual_tol_m)
                if len(high_res):
                    res_id = f"res_{oid}"
                    residuals.append(
                        DetailPointResidual(
                            residual_id=res_id,
                            parent_entity_id=oid,
                            submap_id=submap_id,
                            anchor_observation_id=anchor_obs_id,
                            points_anchor=_to_anchor_local(o_pts[high_res], T_wa),
                            mean_residual_m=round(float(distances.mean()), 4),
                            source_observation_ids=tuple(uniq_obs[i] for i in np.unique(o_obs[high_res])),
                            pose_revision=pose_revision,
                        )
                    )

            extent_lwh, yaw_w = compute_obb_xy(o_pts)
            dir_w_vec = np.array([math.cos(yaw_w), math.sin(yaw_w), 0.0])
            axes = np.column_stack((dir_w_vec, [-dir_w_vec[1], dir_w_vec[0], 0], [0, 0, 1]))
            projected = o_pts @ axes
            center_w = (0.5 * (projected.min(axis=0) + projected.max(axis=0))) @ axes.T
            center_a = _to_anchor_local(center_w.reshape(1, 3), T_wa)[0]
            bottom_z = float(o_pts[:, 2].min())
            bottom = horizontal_hull(o_pts[o_pts[:, 2] <= bottom_z + cfg.mesh_voxel_m], bottom_z)
            dir_a = T_aw[:3, :3] @ dir_w_vec
            dir_a = dir_a / max(1e-9, float(np.linalg.norm(dir_a)))
            yaw_a = math.atan2(float(dir_a[1]), float(dir_a[0]))
            h_above_fl = max(0.0, float(o_pts[:, 2].min() - o_zfl))
            upper_band = (o_pts[:, 2] >= np.percentile(o_pts[:, 2], 70)) & (
                o_pts[:, 2] >= o_zfl + 0.25
            )
            flat_top_ratio = (
                float(np.mean(np.abs(o_nrm[upper_band, 2]) > 0.75))
                if np.any(upper_band)
                else 0.0
            )
            cat = _classify_geometry(extent_lwh, h_above_fl, flat_top_ratio)

            objects.append(
                HybridObjectRecord(
                    object_id=oid,
                    geometric_category=cat,
                    submap_id=submap_id,
                    anchor_observation_id=anchor_obs_id,
                    mesh_vertices_anchor=v_anchor,
                    mesh_faces=f_arr,
                    mesh_colors_rgb=c_arr,
                    center_anchor_xyz=(float(center_a[0]), float(center_a[1]), float(center_a[2])),
                    center_world_xyz=(float(center_w[0]), float(center_w[1]), float(center_w[2])),
                    obb_extent_lwh_m=(
                        round(float(extent_lwh[0]), 3),
                        round(float(extent_lwh[1]), 3),
                        round(float(extent_lwh[2]), 3),
                    ),
                    obb_yaw_anchor_rad=round(float(yaw_a), 4),
                    height_above_floor_m=round(h_above_fl, 3),
                    point_count=int(len(o_pts)),
                    obb_dir_anchor=tuple(float(x) for x in dir_a),
                    residual_id=res_id,
                    pose_revision=pose_revision,
                    observation_ids=used_obs,
                    bottom_polygon_anchor=polygon_rows(_to_anchor_local(bottom, T_wa)),
                )
            )

            # 提取水平家具顶面的支撑面
            if (cat in _SUPPORT_GEOM_CATEGORIES or flat_top_ratio >= 0.25) and (
                float(extent_lwh[0]) * float(extent_lwh[1]) >= 0.15
            ):
                top_z = float(np.percentile(o_pts[:, 2], 90))
                top_band = np.abs(o_pts[:, 2] - top_z) <= cfg.mesh_voxel_m
                top = horizontal_hull(o_pts[top_band], top_z)
                top_center_w = np.array([float(center_w[0]), float(center_w[1]), top_z], dtype=np.float64)
                top_center_a = _to_anchor_local(top_center_w.reshape(1, 3), T_wa)[0]
                n_top_a = T_aw[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
                surf_kind = "tabletop" if cat == "desk_or_table" else ("bench_seat" if cat == "sofa_or_bench" else "cabinet_top")
                support_surfaces.append(
                    SupportSurfaceMeta(
                        surface_id=f"surf_{oid}",
                        parent_entity_id=oid,
                        surface_kind=surf_kind,
                        submap_id=submap_id,
                        anchor_observation_id=anchor_obs_id,
                        center_anchor_xyz=(float(top_center_a[0]), float(top_center_a[1]), float(top_center_a[2])),
                        normal_anchor=(float(n_top_a[0]), float(n_top_a[1]), float(n_top_a[2])),
                        extent_xy_m=(round(float(extent_lwh[0]), 3), round(float(extent_lwh[1]), 3)),
                        center_world_xyz=(float(top_center_w[0]), float(top_center_w[1]), float(top_center_w[2])),
                        obb_yaw_anchor_rad=round(float(yaw_a), 4),
                        obb_yaw_world_rad=round(float(yaw_w), 4),
                        obb_dir_anchor=tuple(float(x) for x in dir_a),
                        obb_dir_world=tuple(float(x) for x in dir_w_vec),
                        contact_polygon_anchor=polygon_rows(_to_anchor_local(top, T_wa)),
                        traversable=False,
                        pose_revision=pose_revision,
                    )
                )

            skeleton_edges.append(
                SkeletonEdge(
                    edge_id=f"anchor_{oid}",
                    parent_id=anchor_obs_id,
                    child_id=oid,
                    relation="anchored_to",
                    submap_id=submap_id,
                    anchor_observation_id=anchor_obs_id,
                    dof_kind="rigid_6dof",
                )
            )

        # 将剩余未聚类的细小/细薄前景点保留为残差
        remaining: dict[int, list[int]] = {}
        for index in np.flatnonzero(~clustered_local_mask):
            remaining.setdefault(int(fg_obs[index]), []).append(index)
        for obs_index, indices in remaining.items():
            oid = uniq_obs[obs_index]
            residuals.append(DetailPointResidual(
                residual_id=f"res_fg_unclustered_{obs_index}",
                parent_entity_id="foreground_unclustered",
                submap_id=uniq_sub[obs_index],
                anchor_observation_id=oid,
                points_anchor=_to_anchor_local(fg_pts[indices], poses[oid]),
                mean_residual_m=0.0,
                source_observation_ids=(oid,),
                pose_revision=pose_revision,
            ))

        # 针对最终几何检查被体素采样剔除的原始测量点。
        # 仅共享体素本身并不足以约束点到拟合表面的距离。
        discarded = np.ones(n_pts, dtype=bool)
        discarded[keep_idx] = False
        skipped_by_obs: dict[int, list[int]] = {}
        for index in np.flatnonzero(discarded):
            skipped_by_obs.setdefault(int(obs_idx_arr[index]), []).append(index)
        if skipped_by_obs:
            meshes_by_obs: dict[str, list] = {}
            details_by_obs: dict[str, list] = {}
            for patch in planar_patches:
                mesh = patch.world_vertices(poses[patch.anchor_observation_id]), patch.faces
                for oid in patch.source_observation_ids:
                    meshes_by_obs.setdefault(oid, []).append(mesh)
            for obj in objects:
                if len(obj.mesh_faces):
                    mesh = _to_world(obj.mesh_vertices_anchor, poses[obj.anchor_observation_id]), obj.mesh_faces
                    for oid in obj.observation_ids:
                        meshes_by_obs.setdefault(oid, []).append(mesh)
            for residual in residuals:
                detail = _to_world(residual.points_anchor, poses[residual.anchor_observation_id])
                for oid in residual.source_observation_ids:
                    details_by_obs.setdefault(oid, []).append(detail)
            for obs_index, indices in skipped_by_obs.items():
                oid = uniq_obs[obs_index]
                missing = uncovered_samples(pts[indices], meshes_by_obs.get(oid, ()),
                                            details_by_obs.get(oid, ()), detail_residual_tol_m)
                if len(missing):
                    residuals.append(DetailPointResidual(
                        residual_id=f"res_voxel_{obs_index}", parent_entity_id="voxel_detail",
                        submap_id=uniq_sub[obs_index], anchor_observation_id=oid,
                        points_anchor=_to_anchor_local(missing, poses[oid]),
                        source_observation_ids=(oid,), pose_revision=pose_revision, mean_residual_m=0.0,
                    ))

        store = cls(
            anchor_submaps=dict(zip(uniq_obs, uniq_sub)),
            planar_patches=planar_patches,
            objects=objects,
            detail_residuals=residuals,
            support_surfaces=support_surfaces,
            skeleton_edges=skeleton_edges,
            anchor_poses_world=poses,
            pose_revision=pose_revision,
            published_ns=published_ns,
            raw_points_count=n_pts,
        )

        if retain_point_evidence:
            store.point_evidence = _PointEvidence(
                pts, obs_idx_arr, uniq_obs, uniq_sub, poses, normals_world, colors_rgb,
                cfg, detail_residual_tol_m, min_plane_points, objects,
            )
        store._refresh_support_relations()
        return store

    def _refresh_support_relations(self) -> None:
        self.skeleton_edges = [e for e in self.skeleton_edges if e.relation != "supports"]
        bottoms = {
            obj.object_id: _to_world(np.asarray(obj.bottom_polygon_anchor), self.anchor_poses_world[obj.anchor_observation_id])
            for obj in self.objects if obj.bottom_polygon_anchor
        }
        for surface in self.support_surfaces:
            supported = []
            if surface.contact_polygon_anchor:
                pose = self.anchor_poses_world[surface.anchor_observation_id]
                polygon = _to_world(np.asarray(surface.contact_polygon_anchor), pose)
                normal = pose[:3, :3] @ surface.normal_anchor
                for oid, bottom in bottoms.items():
                    if oid == surface.parent_entity_id or not contact_supported(polygon, bottom, normal):
                        continue
                    supported.append(oid)
                    self.skeleton_edges.append(SkeletonEdge(
                        edge_id=f"support_{surface.surface_id}_{oid}",
                        parent_id=surface.parent_entity_id, child_id=oid, relation="supports",
                        submap_id=surface.submap_id, anchor_observation_id=surface.anchor_observation_id,
                    ))
            surface.supported_object_ids = tuple(supported)

    @classmethod
    def build_from_causal_ledger(
        cls,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        published_ns: int | None = None,
        hfov_deg: float = 90.0,
        camera_height_m: float = 0.88,
        K: np.ndarray | Mapping[str, np.ndarray] | None = None,
        T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None = None,
        convention: str | None = None,
        stride: int = 4,
        config: ObjectMeshConfig | None = None,
        base_dir: str | Path | None = None,
        tolerate_invalid_frames: bool = False,
    ) -> "HybridSceneStore":
        """按账本时钟从 ``CausalMemoryLedger`` 的 16 位深度 PNG 构建因果前缀存储。

        同步前缀构建以截止时间作为其发布时间；异步构建请在相同时钟下
        传入实际发布时间。未指定界限且缺少该元数据时，发布时间保持未知。
        """
        if published_ns is None:
            published_ns = as_of_ns
        prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
        obs_rows = prefix["observations"]
        if not obs_rows:
            return cls(pose_revision=(pose_revision or 0), published_ns=published_ns)

        all_pts: list[np.ndarray] = []
        all_obs_ids: list[str] = []
        all_submap_ids: list[str] = []
        poses_world: dict[str, np.ndarray] = {}
        revisions = {}
        submaps = {}

        root = Path(base_dir) if base_dir is not None else None
        for row in obs_rows:
            oid = str(row["observation_id"])
            sid = str(row["submap_id"])
            revision = prefix["submap_poses"].get(sid)
            if revision is not None:
                T_wo = np.asarray(revision["T_world_submap"]) @ row["T_submap_obs"]
                rev_used = revision["pose_revision"]
                poses_world[oid] = T_wo
                revisions[oid] = rev_used
                submaps[oid] = sid

            dref = row.get("depth_16bit_png_ref")
            if not dref:
                continue
            dpath = Path(dref)
            if not dpath.is_absolute() and root is not None:
                dpath = root / dpath
            if not dpath.is_file():
                if tolerate_invalid_frames:
                    continue
                raise FileNotFoundError(f"observation {oid!r} references missing depth {dpath}")
            if revision is None:
                continue

            raw_depth_scale = row.get("depth_scale_m_per_unit", 0.001)
            if isinstance(raw_depth_scale, (bool, np.bool_)):
                if tolerate_invalid_frames:
                    continue
                raise ValueError(f"invalid depth_scale_m_per_unit for observation {oid!r}")
            try:
                depth_scale = float(raw_depth_scale)
            except (TypeError, ValueError, OverflowError) as exc:
                if tolerate_invalid_frames:
                    continue
                raise ValueError(f"invalid depth_scale_m_per_unit for observation {oid!r}") from exc
            if not math.isfinite(depth_scale) or depth_scale <= 0.0:
                if tolerate_invalid_frames:
                    continue
                raise ValueError(f"non-positive or non-finite depth_scale_m_per_unit for observation {oid!r}")
            try:
                depth_m = load_depth_16bit_png(dpath, scale_m_per_unit=depth_scale)
            except (OSError, ValueError):
                # 损坏或无法解码的冻结深度图仅跳过该帧 3D 重建，保留显式内/外参校验的 ValueError 语义
                continue
            raw_meta = row.get("metadata")
            if raw_meta is None:
                meta: Mapping[str, Any] = {}
            elif isinstance(raw_meta, Mapping):
                meta = raw_meta
            else:
                if tolerate_invalid_frames:
                    continue
                raise ValueError(f"invalid metadata mapping for observation {oid!r}")
            height, width = depth_m.shape
            dim_invalid = False
            for dim_key, actual_dim in (("height", int(height)), ("width", int(width))):
                if dim_key not in meta:
                    continue
                raw_dim = meta[dim_key]
                if isinstance(raw_dim, (bool, np.bool_)):
                    dim_invalid = True
                    break
                if isinstance(raw_dim, (int, np.integer)):
                    exp_dim = int(raw_dim)
                elif isinstance(raw_dim, (float, np.floating)):
                    if not math.isfinite(float(raw_dim)) or not float(raw_dim).is_integer():
                        dim_invalid = True
                        break
                    exp_dim = int(raw_dim)
                elif isinstance(raw_dim, str):
                    try:
                        exp_dim = int(raw_dim.strip())
                    except (ValueError, OverflowError):
                        dim_invalid = True
                        break
                else:
                    dim_invalid = True
                    break
                if exp_dim <= 0 or exp_dim != actual_dim:
                    dim_invalid = True
                    break
            if dim_invalid:
                if tolerate_invalid_frames:
                    continue
                raise ValueError("camera metadata dimensions differ from image dimensions")
            rgb_ref = row.get("rgb_ref")
            if rgb_ref:
                from PIL import Image, UnidentifiedImageError

                try:
                    rgb_path = (root or Path()) / rgb_ref
                    if rgb_path.is_file():
                        with Image.open(rgb_path) as rgb:
                            if rgb.size != (width, height):
                                if tolerate_invalid_frames:
                                    continue
                                raise ValueError("registered RGB and depth dimensions must match")
                except UnidentifiedImageError:
                    # 非真实图像占位文件（如单元测试 stub）不阻塞深度点云反投影
                    pass
                except (OSError, TypeError, Image.DecompressionBombError):
                    if tolerate_invalid_frames:
                        continue
                    raise
            if tolerate_invalid_frames:
                try:
                    obs_K, obs_T_bc = resolve_camera_calibration(
                        row,
                        width=width,
                        height=height,
                        hfov_deg=hfov_deg,
                        K=K,
                        convention=convention,
                        camera_height_m=camera_height_m,
                        T_body_cam_optical=T_body_cam_optical,
                    )
                    pts_w = backproject_depth_16bit_to_points(
                        depth_m,
                        T_wo,
                        hfov_deg=hfov_deg,
                        camera_height_m=camera_height_m,
                        K=obs_K,
                        T_body_cam_optical=obs_T_bc,
                        convention="pinhole_optical",
                        stride=stride,
                    )
                except (ValueError, TypeError, np.linalg.LinAlgError):
                    continue
            else:
                obs_K, obs_T_bc = resolve_camera_calibration(
                    row,
                    width=width,
                    height=height,
                    hfov_deg=hfov_deg,
                    K=K,
                    convention=convention,
                    camera_height_m=camera_height_m,
                    T_body_cam_optical=T_body_cam_optical,
                )
                pts_w = backproject_depth_16bit_to_points(
                    depth_m,
                    T_wo,
                    hfov_deg=hfov_deg,
                    camera_height_m=camera_height_m,
                    K=obs_K,
                    T_body_cam_optical=obs_T_bc,
                    convention="pinhole_optical",
                    stride=stride,
                )
            if len(pts_w) == 0:
                continue
            all_pts.append(pts_w)
            all_obs_ids.extend([oid] * len(pts_w))
            all_submap_ids.extend([sid] * len(pts_w))

        max_used_rev = max(revisions.values(), default=0)
        if not all_pts:
            return cls(anchor_poses_world=poses_world, pose_revision=max_used_rev, published_ns=published_ns,
                       resolved_revisions=revisions, anchor_submaps=submaps)

        store = cls.build_from_point_observations(
            points_world=np.vstack(all_pts),
            observation_ids=all_obs_ids,
            submap_ids=all_submap_ids,
            obs_poses_world=poses_world,
            pose_revision=max_used_rev, published_ns=published_ns,
            config=config,
            retain_point_evidence=False,
        )
        store.requires_ledger_replay = True
        store.resolved_revisions = revisions
        store.anchor_submaps = submaps
        store._refresh_entity_poses(set(revisions))
        return store

    def attach_scene_graph_skeleton(self, scene_graph: Any) -> int:
        """利用源关键帧与几何信息同步建筑拓扑骨架边。"""
        with self._lock:
            edges = scene_graph_skeleton(scene_graph, self.anchor_poses_world, self.anchor_submaps)
            previous = {e.edge_id for e in self.skeleton_edges}
            self.skeleton_edges = [e for e in self.skeleton_edges if e.relation not in
                                   ("stair_link", "doorway_pass")] + edges
            return sum(e.edge_id not in previous for e in edges)

    def reproject_poses(
        self, updated_obs_poses: Mapping[str, np.ndarray], *, pose_revision: int,
    ) -> int:
        """发布经校验的一批锚点位姿，并保留未变更锚点的原修订号。"""
        if isinstance(pose_revision, bool) or not isinstance(pose_revision, (int, np.integer)) or pose_revision < 0:
            raise ValueError("revision must be a nonnegative integer")
        return self._publish_poses(updated_obs_poses, dict.fromkeys(updated_obs_poses, int(pose_revision)))

    def _publish_poses(self, updates, revisions):
        with self._lock:
            poses = self.anchor_poses_world.copy()
            for oid, value in updates.items():
                rev = revisions[oid]
                pose = np.array(validate_rigid_pose(value), copy=True)
                previous = self.resolved_revisions.get(oid, -1)
                if rev < previous:
                    raise ValueError(f"stale pose revision for {oid}; build a historical prefix instead")
                if rev == previous and not np.array_equal(pose, poses[oid]):
                    raise ValueError(f"conflicting pose for {oid} at revision {rev}")
                poses[oid] = pose
            self.anchor_poses_world = poses
            self.resolved_revisions = {**self.resolved_revisions, **revisions}
            self.pose_revision = max(self.resolved_revisions.values(), default=self.pose_revision)
            return self._refresh_entity_poses(set(updates))

    def _refresh_entity_poses(self, changed):
        moved = 0
        for entities in (self.planar_patches, self.objects, self.support_surfaces):
            for entity in entities:
                anchor = entity.anchor_observation_id
                if anchor not in changed:
                    continue
                pose = self.anchor_poses_world[anchor]
                entity.center_world_xyz = tuple(pose[:3, :3] @ entity.center_anchor_xyz + pose[:3, 3])
                entity.pose_revision = self.resolved_revisions[anchor]
                if isinstance(entity, SupportSurfaceMeta):
                    direction = pose[:3, :3] @ entity.obb_dir_anchor
                    entity.obb_dir_world = tuple(direction)
                    entity.obb_yaw_world_rad = math.atan2(direction[1], direction[0])
                moved += 1
        for residual in self.detail_residuals.values():
            if residual.anchor_observation_id in changed:
                residual.pose_revision = self.resolved_revisions[residual.anchor_observation_id]
        self._refresh_support_relations()
        return moved

    def reproject_from_ledger(
        self, ledger: CausalMemoryLedger, *, as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> int:
        prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
        observations = {row["observation_id"]: row for row in prefix["observations"]}
        updates, revisions = {}, {}
        for oid in self.anchor_poses_world:
            row = observations.get(oid)
            revision = prefix["submap_poses"].get(row["submap_id"]) if row else None
            if revision is None:
                raise ValueError(f"anchor {oid} is unlocalized in requested prefix")
            updates[oid] = np.asarray(revision["T_world_submap"]) @ row["T_submap_obs"]
            revisions[oid] = revision["pose_revision"]
        return self._publish_poses(updates, revisions)

    def compression_stats(self) -> dict[str, Any]:
        with self._lock:
            plane_pts = sum(p.source_point_count for p in self.planar_patches)
            plane_verts = sum(len(p.vertices_anchor) for p in self.planar_patches)
            plane_tris = sum(len(p.faces) for p in self.planar_patches)
            obj_verts = sum(len(o.mesh_vertices_anchor) for o in self.objects)
            obj_tris = sum(len(o.mesh_faces) for o in self.objects)
            res_pts = sum(len(r.points_anchor) for r in self.detail_residuals.values())
            plane_ratio = float(plane_pts) / float(max(1, plane_verts)) if plane_pts > 0 else 1.0
            total_stored_verts = plane_verts + obj_verts + res_pts
            overall_ratio = (
                float(self.raw_points_count) / float(max(1, total_stored_verts))
                if self.raw_points_count > 0
                else 1.0
            )
            return {
                "pose_revision": self.pose_revision,
                "raw_points_count": self.raw_points_count,
                "planar_patches": len(self.planar_patches),
                "plane_source_points": plane_pts,
                "geometry_array_bytes": sum(
                    array.nbytes for p in self.planar_patches for array in (p.vertices_anchor, p.faces)
                ) + sum(array.nbytes for o in self.objects
                        for array in (o.mesh_vertices_anchor, o.mesh_faces, o.mesh_colors_rgb)
                ) + sum(r.points_anchor.nbytes for r in self.detail_residuals.values()),
                "plane_mesh_vertices": plane_verts,
                "plane_mesh_triangles": plane_tris,
                "plane_compression_ratio": round(plane_ratio, 2),
                "object_meshes": len(self.objects),
                "object_mesh_vertices": obj_verts,
                "object_mesh_triangles": obj_tris,
                "detail_residual_groups": len(self.detail_residuals),
                "detail_residual_points": res_pts,
                "overall_element_compression_ratio": round(overall_ratio, 2),
                "support_surfaces": len(self.support_surfaces),
                "skeleton_edges": len(self.skeleton_edges),
            }
