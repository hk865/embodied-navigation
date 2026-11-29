"""``HybridSceneStore`` construction, skeleton attachment, and loop reprojection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..causal_memory import (
    CausalMemoryLedger,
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

class HybridSceneStore(_HybridStoreRaycastIOMixin):
    """Hybrid Mesh + Detail Point-Cloud + Support/Skeleton Memory anchored to keyframes."""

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
        raw_points_count: int = 0,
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
        self.raw_points_count = int(raw_points_count)
        self._tri_cache_rev: int = -1
        self._tri_cache: tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]] | None = None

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
        config: ObjectMeshConfig | None = None,
        detail_residual_tol_m: float = 0.06,
        min_plane_points: int = 24,
    ) -> "HybridSceneStore":
        """Build a compressed hybrid Mesh + residual + support store from world observations."""
        cfg = config or ObjectMeshConfig()
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        n_pts = len(pts)
        poses = {
            str(k): np.array(validate_rigid_pose(v), dtype=np.float64, copy=True)
            for k, v in obs_poses_world.items()
        }
        if n_pts == 0:
            return cls(anchor_poses_world=poses, pose_revision=pose_revision, raw_points_count=0)

        if len(observation_ids) != n_pts or len(submap_ids) != n_pts:
            raise ValueError("observation_ids and submap_ids must match points_world length")

        # Map each unique observation_id to a compact integer index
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
            obs_idx_arr[i] = idx

        # Voxel downsample while preserving per-point observation anchor & view direction
        inv_v = 1.0 / max(0.02, float(cfg.cloud_voxel_m))
        vkeys = np.floor(pts * inv_v).astype(np.int64)
        _, keep_idx = np.unique(vkeys, axis=0, return_index=True)
        keep_idx = np.sort(keep_idx)

        pts_v = pts[keep_idx]
        obs_v = obs_idx_arr[keep_idx]
        rgb_v = (
            np.asarray(colors_rgb, dtype=np.uint8)[keep_idx]
            if colors_rgb is not None
            else np.full((len(pts_v), 3), 165, dtype=np.uint8)
        )
        if normals_world is not None:
            nrm_v = np.asarray(normals_world, dtype=np.float64)[keep_idx]
        else:
            sensor_origins = np.array([poses[uniq_obs[i]][:3, 3] for i in obs_v], dtype=np.float64)
            vdirs = sensor_origins - pts_v
            nrm_v = estimate_oriented_normals(pts_v, vdirs, knn=cfg.normal_knn)

        fg_mask, z_floor_local, _ = separate_foreground_objects(pts_v, nrm_v, cfg)
        planar_patches, residuals = _extract_structural_plane_patches(
            pts_v,
            nrm_v,
            obs_v,
            uniq_obs,
            uniq_sub,
            poses,
            fg_mask,
            cfg,
            plane_residual_tol_m=max(0.04, float(detail_residual_tol_m)),
            min_plane_points=min_plane_points,
        )

        # Build foreground object meshes + detail residuals for unmeshed/high-residual points
        fg_indices = np.where(fg_mask)[0]
        fg_pts = pts_v[fg_indices]
        fg_nrm = nrm_v[fg_indices]
        fg_rgb = rgb_v[fg_indices]
        fg_obs = obs_v[fg_indices]
        fg_zfl = z_floor_local[fg_indices]

        clusters = cluster_foreground_objects(fg_pts, cfg)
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
                        traversable=True,
                        pose_revision=pose_revision,
                    )
                )

        obj_world_boxes: list[tuple[str, np.ndarray, float]] = []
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
                # Thin/sparse geometry: preserve full residual point cloud in anchor frame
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
                # Extract high-detail residual points not well captured by coarse Surface Nets
                v_tree = cKDTree(mesh.vertices)
                dists, _ = v_tree.query(o_pts, k=1)
                high_res = dists > float(detail_residual_tol_m)
                if np.any(high_res):
                    res_id = f"res_{oid}"
                    residuals.append(
                        DetailPointResidual(
                            residual_id=res_id,
                            parent_entity_id=oid,
                            submap_id=submap_id,
                            anchor_observation_id=anchor_obs_id,
                            points_anchor=_to_anchor_local(o_pts[high_res], T_wa),
                            mean_residual_m=round(float(dists[high_res].mean()), 4),
                            source_observation_ids=used_obs,
                            pose_revision=pose_revision,
                        )
                    )

            center_w = o_pts.mean(axis=0)
            center_a = _to_anchor_local(center_w.reshape(1, 3), T_wa)[0]
            extent_lwh, yaw_w = compute_obb_xy(o_pts)
            dir_w_vec = np.array([math.cos(yaw_w), math.sin(yaw_w), 0.0], dtype=np.float64)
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
                )
            )
            obj_world_boxes.append((oid, o_pts, float(o_pts[:, 2].min())))

            # Support surface extraction for horizontal furniture tops
            if (cat in _SUPPORT_GEOM_CATEGORIES or flat_top_ratio >= 0.25) and (
                float(extent_lwh[0]) * float(extent_lwh[1]) >= 0.15
            ):
                top_z = float(np.percentile(o_pts[:, 2], 90))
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

        # Preserve remaining small/thin unclustered foreground points as residuals
        unclustered = np.where(~clustered_local_mask)[0]
        if len(unclustered) > 0:
            u_pts = fg_pts[unclustered]
            u_obs = fg_obs[unclustered]
            anchor_obs_id, submap_id, used_obs = _dominant_anchor(u_obs, uniq_obs, uniq_sub)
            residuals.append(
                DetailPointResidual(
                    residual_id="res_fg_unclustered",
                    parent_entity_id="foreground_unclustered",
                    submap_id=submap_id,
                    anchor_observation_id=anchor_obs_id,
                    points_anchor=_to_anchor_local(u_pts, poses[anchor_obs_id]),
                    mean_residual_m=0.0,
                    source_observation_ids=used_obs,
                    pose_revision=pose_revision,
                )
            )

        # Link supported objects to their supporting surfaces using oriented OBB footprints
        edge_seq = 0
        for surf in support_surfaces:
            sx, sy, sz = surf.center_world_xyz
            hx = 0.5 * surf.extent_xy_m[0] + 0.10
            hy = 0.5 * surf.extent_xy_m[1] + 0.10
            cy = math.cos(float(surf.obb_yaw_world_rad))
            sy_ang = math.sin(float(surf.obb_yaw_world_rad))
            supported: list[str] = []
            for oid, o_pts, o_min_z in obj_world_boxes:
                if oid == surf.parent_entity_id:
                    continue
                oc = o_pts.mean(axis=0)
                dx = float(oc[0]) - sx
                dy = float(oc[1]) - sy
                local_l = cy * dx + sy_ang * dy
                local_w = -sy_ang * dx + cy * dy
                if (
                    abs(local_l) <= hx
                    and abs(local_w) <= hy
                    and (sz - 0.08) <= o_min_z <= (sz + 0.22)
                ):
                    supported.append(oid)
                    edge_seq += 1
                    skeleton_edges.append(
                        SkeletonEdge(
                            edge_id=f"support_{edge_seq:04d}",
                            parent_id=surf.parent_entity_id,
                            child_id=oid,
                            relation="supports",
                            submap_id=surf.submap_id,
                            anchor_observation_id=surf.anchor_observation_id,
                            dof_kind="static",
                        )
                    )
            surf.supported_object_ids = tuple(supported)

        return cls(
            planar_patches=planar_patches,
            objects=objects,
            detail_residuals=residuals,
            support_surfaces=support_surfaces,
            skeleton_edges=skeleton_edges,
            anchor_poses_world=poses,
            pose_revision=pose_revision,
            raw_points_count=n_pts,
        )

    @classmethod
    def build_from_causal_ledger(
        cls,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
        hfov_deg: float = 90.0,
        camera_height_m: float = 0.88,
        K: np.ndarray | Mapping[str, np.ndarray] | None = None,
        T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None = None,
        convention: str = "robotics_zup",
        stride: int = 4,
        config: ObjectMeshConfig | None = None,
        base_dir: str | Path | None = None,
    ) -> "HybridSceneStore":
        """Build a causal-prefix HybridSceneStore directly from ``CausalMemoryLedger`` 16-bit PNGs."""
        prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
        obs_rows = prefix["observations"]
        if not obs_rows:
            return cls(pose_revision=(pose_revision or 0))

        all_pts: list[np.ndarray] = []
        all_obs_ids: list[str] = []
        all_submap_ids: list[str] = []
        poses_world: dict[str, np.ndarray] = {}
        max_used_rev = 0

        root = Path(base_dir) if base_dir is not None else None
        for row in obs_rows:
            oid = str(row["observation_id"])
            sid = str(row["submap_id"])
            ext_ver = str(row.get("extrinsic_ver", "v1"))
            meta = row.get("metadata") or {}
            T_wo, rev_used = ledger.resolve_observation_world_pose(
                oid, pose_revision=pose_revision, as_of_ns=as_of_ns
            )
            poses_world[oid] = T_wo
            max_used_rev = max(max_used_rev, int(rev_used))

            dref = row.get("depth_16bit_png_ref")
            if not dref:
                continue
            dpath = Path(dref)
            if not dpath.is_absolute() and root is not None:
                dpath = root / dpath
            if not dpath.is_file():
                continue

            if isinstance(K, Mapping):
                obs_K = K[oid] if oid in K else K.get(ext_ver)
            elif K is not None:
                obs_K = K
            elif meta.get("K") is not None:
                obs_K = np.asarray(meta["K"], dtype=np.float64)
            else:
                obs_K = None

            if isinstance(T_body_cam_optical, Mapping):
                obs_T_bc = T_body_cam_optical[oid] if oid in T_body_cam_optical else T_body_cam_optical.get(ext_ver)
            elif T_body_cam_optical is not None:
                obs_T_bc = T_body_cam_optical
            elif meta.get("T_body_cam_optical") is not None:
                obs_T_bc = np.asarray(meta["T_body_cam_optical"], dtype=np.float64)
            else:
                obs_T_bc = None

            depth_m = load_depth_16bit_png(
                dpath, scale_m_per_unit=float(row.get("depth_scale_m_per_unit", 0.001))
            )
            pts_w = backproject_depth_16bit_to_points(
                depth_m,
                T_wo,
                hfov_deg=hfov_deg,
                camera_height_m=camera_height_m,
                K=obs_K,
                T_body_cam_optical=obs_T_bc,
                convention=convention,
                stride=stride,
            )
            if len(pts_w) == 0:
                continue
            all_pts.append(pts_w)
            all_obs_ids.extend([oid] * len(pts_w))
            all_submap_ids.extend([sid] * len(pts_w))

        if not all_pts:
            return cls(anchor_poses_world=poses_world, pose_revision=max_used_rev)

        return cls.build_from_point_observations(
            points_world=np.vstack(all_pts),
            observation_ids=all_obs_ids,
            submap_ids=all_submap_ids,
            obs_poses_world=poses_world,
            pose_revision=max_used_rev,
            config=config,
        )

    def attach_scene_graph_skeleton(self, scene_graph: Any) -> int:
        """Merge architectural doorway/stair skeleton edges from ``KeyframeSceneGraph``."""
        added = 0
        existing_ids = {e.edge_id for e in self.skeleton_edges}
        for idx, door in enumerate(getattr(scene_graph, "doorways", ()), start=1):
            eid = f"door_{idx:04d}_{door.room_a}_{door.room_b}"
            if eid in existing_ids:
                continue
            anchors = list(getattr(door, "bottleneck_anchor_ids", ()) or ())
            anchor_id = anchors[0] if anchors else next(iter(self.anchor_poses_world), "root")
            self.skeleton_edges.append(
                SkeletonEdge(
                    edge_id=eid,
                    parent_id=str(door.room_a),
                    child_id=str(door.room_b),
                    relation="doorway_pass",
                    submap_id=str(door.room_a),
                    anchor_observation_id=str(anchor_id),
                    dof_kind="static",
                    clearance_m=float(door.clearance_m),
                )
            )
            existing_ids.add(eid)
            added += 1

        for stair in getattr(scene_graph, "stairs", ()):
            eid = f"stair_{stair.edge_id}"
            if eid in existing_ids:
                continue
            kfs = list(getattr(stair, "keyframe_ids", ()) or ())
            anchor_id = kfs[0] if kfs else next(iter(self.anchor_poses_world), "root")
            self.skeleton_edges.append(
                SkeletonEdge(
                    edge_id=eid,
                    parent_id=str(stair.from_floor),
                    child_id=str(stair.to_floor),
                    relation="stair_link",
                    submap_id=str(stair.from_floor),
                    anchor_observation_id=str(anchor_id),
                    dof_kind="static",
                )
            )
            existing_ids.add(eid)
            added += 1
        return added

    def reproject_poses(
        self,
        updated_obs_poses: Mapping[str, np.ndarray],
        *,
        pose_revision: int,
    ) -> int:
        """Rigidly reproject all planar meshes, object meshes, and supports on loop closure."""
        rev = int(pose_revision)
        if rev < self.pose_revision:
            raise ValueError(f"stale pose_revision {rev} < {self.pose_revision}")
        for oid, mat in updated_obs_poses.items():
            self.anchor_poses_world[str(oid)] = np.array(
                validate_rigid_pose(mat), dtype=np.float64, copy=True
            )
        self.pose_revision = rev
        self._tri_cache_rev = -1
        self._tri_cache = None

        moved = 0
        for p in self.planar_patches:
            T_wa = self.anchor_poses_world.get(p.anchor_observation_id)
            if T_wa is not None:
                c_a = np.asarray(p.center_anchor_xyz, dtype=np.float64).reshape(1, 3)
                c_w = _to_world(c_a, T_wa)[0]
                p.center_world_xyz = (float(c_w[0]), float(c_w[1]), float(c_w[2]))
                p.pose_revision = rev
                moved += 1

        for obj in self.objects:
            T_wa = self.anchor_poses_world.get(obj.anchor_observation_id)
            if T_wa is not None:
                c_a = np.asarray(obj.center_anchor_xyz, dtype=np.float64).reshape(1, 3)
                c_w = _to_world(c_a, T_wa)[0]
                obj.center_world_xyz = (float(c_w[0]), float(c_w[1]), float(c_w[2]))
                obj.pose_revision = rev
                moved += 1

        for surf in self.support_surfaces:
            T_wa = self.anchor_poses_world.get(surf.anchor_observation_id)
            if T_wa is not None:
                c_a = np.asarray(surf.center_anchor_xyz, dtype=np.float64).reshape(1, 3)
                c_w = _to_world(c_a, T_wa)[0]
                surf.center_world_xyz = (float(c_w[0]), float(c_w[1]), float(c_w[2]))
                dir_a_vec = np.asarray(surf.obb_dir_anchor, dtype=np.float64)
                if float(np.linalg.norm(dir_a_vec)) <= 1e-9:
                    dir_a_vec = np.array(
                        [math.cos(float(surf.obb_yaw_anchor_rad)), math.sin(float(surf.obb_yaw_anchor_rad)), 0.0],
                        dtype=np.float64,
                    )
                dir_w = T_wa[:3, :3] @ dir_a_vec
                dir_w = dir_w / max(1e-9, float(np.linalg.norm(dir_w)))
                surf.obb_dir_world = (float(dir_w[0]), float(dir_w[1]), float(dir_w[2]))
                surf.obb_yaw_world_rad = round(math.atan2(float(dir_w[1]), float(dir_w[0])), 4)
                surf.pose_revision = rev
                moved += 1

        return moved

    def reproject_from_ledger(
        self,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> int:
        """Synchronize all anchor poses directly from ``CausalMemoryLedger``."""
        updated: dict[str, np.ndarray] = {}
        max_rev = self.pose_revision
        for oid in list(self.anchor_poses_world.keys()):
            T_wo, rev = ledger.resolve_observation_world_pose(
                oid, pose_revision=pose_revision, as_of_ns=as_of_ns
            )
            updated[oid] = T_wo
            max_rev = max(max_rev, rev)
        return self.reproject_poses(updated, pose_revision=max_rev)


    def compression_stats(self) -> dict[str, Any]:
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
