"""Hybrid Mesh + Detail Point-Cloud + Skeleton/Support-Surface spatial memory store.

Combines:
1. Large-plane mesh compression: structural floors, ceilings, and walls are
   compressed into keyframe-anchored planar quad meshes (4 vertices, 2 triangles
   per continuous plane segment), eliminating 70-85% of redundant structural points.
2. Fine-detail point-cloud residuals: foreground objects use local Surface Nets
   meshes plus retained sub-voxel point residuals for thin legs/edges or small
   unmeshed props.
3. Keyframe & submap anchoring: all geometries are stored in anchor-local frames
   so SLAM loop closures (``pose_revision`` upgrades) reproject rigidly in O(1)
   per entity without recomputing meshes or visual features.
4. Support-surface & architectural/kinematic skeleton metadata: tabletop/floor
   support planes, parent-child support edges, doorway/stair links, and 4D
   kinematic joint stubs.
5. Vectorized Moller-Trumbore first-hit ray-triangle intersection for fast
   causal occlusion checking.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.pose_graph import invert

from .causal_memory import (
    CausalMemoryLedger,
    backproject_depth_16bit_to_points,
    load_depth_16bit_png,
)
from .core import validate_rigid_pose
from .object_mesh_memory import (
    ObjectMeshConfig,
    TriangleMesh,
    _classify_geometry,
    _compute_obb_xy,
    _estimate_oriented_normals,
    cluster_foreground_objects,
    mesh_object_surface_nets,
    separate_foreground_objects,
)

HYBRID_STORE_SCHEMA = "embodied_navigation.hybrid_scene_store.v1"

_SUPPORT_GEOM_CATEGORIES = frozenset(
    {"desk_or_table", "sofa_or_bench", "tall_cabinet_or_shelf", "cabinet_or_door_panel"}
)


def _to_anchor_local(points_world: np.ndarray, T_world_anchor: np.ndarray) -> np.ndarray:
    T_aw = invert(T_world_anchor)
    return points_world @ T_aw[:3, :3].T + T_aw[:3, 3]


def _to_world(points_anchor: np.ndarray, T_world_anchor: np.ndarray) -> np.ndarray:
    return points_anchor @ T_world_anchor[:3, :3].T + T_world_anchor[:3, 3]


@dataclass
class PlanarMeshPatch:
    """Compressed planar quad mesh (4 vertices, 2 triangles) in anchor-local frame."""

    plane_id: str
    plane_kind: str  # floor | ceiling | wall
    submap_id: str
    anchor_observation_id: str
    vertices_anchor: np.ndarray  # (4, 3) float64
    faces: np.ndarray  # (2, 3) int32
    normal_anchor: tuple[float, float, float]
    center_anchor_xyz: tuple[float, float, float]
    area_m2: float
    source_point_count: int
    residual_rms_m: float
    pose_revision: int = 0
    center_world_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def compression_ratio(self) -> float:
        return float(self.source_point_count) / float(max(1, len(self.vertices_anchor)))

    def world_vertices(self, T_world_anchor: np.ndarray) -> np.ndarray:
        return _to_world(self.vertices_anchor, T_world_anchor)


@dataclass
class DetailPointResidual:
    """Anchor-local high-detail residual points retained alongside coarse/object meshes."""

    residual_id: str
    parent_entity_id: str
    submap_id: str
    anchor_observation_id: str
    points_anchor: np.ndarray  # (N, 3) float64
    mean_residual_m: float
    source_observation_ids: tuple[str, ...] = ()
    pose_revision: int = 0


@dataclass
class HybridObjectRecord:
    """Keyframe-anchored object combining local Surface Nets mesh + detail point residuals."""

    object_id: str
    geometric_category: str
    submap_id: str
    anchor_observation_id: str
    mesh_vertices_anchor: np.ndarray  # (V, 3) float64
    mesh_faces: np.ndarray  # (F, 3) int32
    mesh_colors_rgb: np.ndarray  # (V, 3) uint8
    center_anchor_xyz: tuple[float, float, float]
    center_world_xyz: tuple[float, float, float]
    obb_extent_lwh_m: tuple[float, float, float]
    obb_yaw_anchor_rad: float
    height_above_floor_m: float
    point_count: int
    obb_dir_anchor: tuple[float, float, float] = (1.0, 0.0, 0.0)
    residual_id: str | None = None
    pose_revision: int = 0
    semantic_label: str | None = None
    observation_ids: tuple[str, ...] = ()


@dataclass
class SupportSurfaceMeta:
    """Traversable floor or furniture support plane metadata in anchor-local frame."""

    surface_id: str
    parent_entity_id: str
    surface_kind: str  # floor | tabletop | bench_seat | cabinet_top | shelf
    submap_id: str
    anchor_observation_id: str
    center_anchor_xyz: tuple[float, float, float]
    normal_anchor: tuple[float, float, float]
    extent_xy_m: tuple[float, float]
    center_world_xyz: tuple[float, float, float]
    obb_yaw_anchor_rad: float = 0.0
    obb_yaw_world_rad: float = 0.0
    obb_dir_anchor: tuple[float, float, float] = (1.0, 0.0, 0.0)
    obb_dir_world: tuple[float, float, float] = (1.0, 0.0, 0.0)
    traversable: bool = False
    supported_object_ids: tuple[str, ...] = ()
    pose_revision: int = 0


@dataclass(frozen=True)
class SkeletonEdge:
    """Architectural or kinematic skeleton link connecting structural/object entities."""

    edge_id: str
    parent_id: str
    child_id: str
    relation: str  # supports | connects_room | stair_link | doorway_pass | anchored_to
    submap_id: str
    anchor_observation_id: str
    dof_kind: str = "static"  # static | rigid_6dof | revolute | prismatic
    joint_origin_anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_axis_anchor: tuple[float, float, float] = (0.0, 0.0, 1.0)
    joint_limits: tuple[float, float] = (0.0, 0.0)
    clearance_m: float | None = None


def _fit_planar_quads_world(
    pts: np.ndarray,
    normal_unit: np.ndarray,
    *,
    cell_m: float = 0.25,
) -> list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray]]:
    """Decompose a 3D plane point cluster into hole-preserving maximal planar quads.

    Uses a 2D occupancy grid in the plane's PCA frame so doorway openings,
    windows, and L-shaped footprints stay unblocked instead of being sealed by
    a single bounding rectangle.
    """
    center = pts.mean(axis=0)
    n = normal_unit / max(1e-9, float(np.linalg.norm(normal_unit)))
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(ref, n)
    u = u / max(1e-9, float(np.linalg.norm(u)))
    v = np.cross(n, u)
    v = v / max(1e-9, float(np.linalg.norm(v)))

    rel = pts - center
    cu = rel @ u
    cv = rel @ v
    cn = rel @ n

    # 2D PCA rotation in (u, v) plane for tight oriented axes
    uv = np.column_stack([cu, cv])
    if len(uv) >= 3:
        cov = np.cov(uv.T)
        _, eigvecs = np.linalg.eigh(cov)
        e0 = eigvecs[:, 1]
        e1 = eigvecs[:, 0]
        u_rot = e0[0] * u + e0[1] * v
        v_rot = e1[0] * u + e1[1] * v
        if float(np.dot(np.cross(u_rot, v_rot), n)) < 0.0:
            v_rot = -v_rot
        u, v = u_rot, v_rot
        cu = rel @ u
        cv = rel @ v

    cu_min, cu_max = float(cu.min()), float(cu.max())
    cv_min, cv_max = float(cv.min()), float(cv.max())
    bbox_area = max(0.05, (cu_max - cu_min) * (cv_max - cv_min))
    est_spacing = math.sqrt(bbox_area / max(1, len(pts)))
    step = max(0.10, float(cell_m), min(0.75, 1.5 * est_spacing))
    iu = np.floor((cu - cu_min) / step).astype(np.int64)
    iv = np.floor((cv - cv_min) / step).astype(np.int64)

    occupied = {(int(a), int(b)) for a, b in zip(iu.tolist(), iv.tolist())}
    if not occupied:
        return []

    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    unconsumed = set(occupied)
    quads: list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray]] = []
    for cell_u, cell_v in sorted(occupied, key=lambda c: (c[1], c[0])):
        if (cell_u, cell_v) not in unconsumed:
            continue
        u1 = cell_u
        while (u1 + 1, cell_v) in unconsumed:
            u1 += 1
        v1 = cell_v
        while all((uu, v1 + 1) in unconsumed for uu in range(cell_u, u1 + 1)):
            v1 += 1
        for uu in range(cell_u, u1 + 1):
            for vv in range(cell_v, v1 + 1):
                unconsumed.discard((uu, vv))

        in_rect = (iu >= cell_u) & (iu <= u1) & (iv >= cell_v) & (iv <= v1)
        if not np.any(in_rect):
            continue
        u0_m = max(cu_min, float(cell_u) * step + cu_min)
        u1_m = min(cu_max, float(u1 + 1) * step + cu_min)
        v0_m = max(cv_min, float(cell_v) * step + cv_min)
        v1_m = min(cv_max, float(v1 + 1) * step + cv_min)
        area = max(0.0, (u1_m - u0_m) * (v1_m - v0_m))
        if area < 0.08:
            continue
        corners = np.vstack(
            [
                center + u0_m * u + v0_m * v,
                center + u1_m * u + v0_m * v,
                center + u1_m * u + v1_m * v,
                center + u0_m * u + v1_m * v,
            ]
        )
        cn_rect = cn[in_rect]
        rms = float(np.sqrt(np.mean(cn_rect * cn_rect))) if len(cn_rect) > 0 else 0.0
        quads.append((corners, faces, area, rms, in_rect))

    return quads


def _dominant_anchor(
    obs_indices: np.ndarray,
    obs_ids: Sequence[str],
    submap_ids: Sequence[str],
) -> tuple[str, str, tuple[str, ...]]:
    uniq, counts = np.unique(obs_indices, return_counts=True)
    best_idx = int(uniq[int(np.argmax(counts))])
    all_obs = tuple(dict.fromkeys(obs_ids[int(i)] for i in uniq.tolist()))
    return obs_ids[best_idx], submap_ids[best_idx], all_obs


def _extract_structural_plane_patches(
    pts_world: np.ndarray,
    normals_world: np.ndarray,
    obs_indices: np.ndarray,
    obs_ids: Sequence[str],
    submap_ids: Sequence[str],
    obs_poses: Mapping[str, np.ndarray],
    fg_mask: np.ndarray,
    config: ObjectMeshConfig,
    *,
    plane_residual_tol_m: float = 0.08,
    min_plane_points: int = 24,
) -> tuple[list[PlanarMeshPatch], list[DetailPointResidual]]:
    """Compress floor, ceiling, and wall point sets into planar quad meshes + residuals."""
    patches: list[PlanarMeshPatch] = []
    residuals: list[DetailPointResidual] = []
    struct_idx = np.where(~fg_mask)[0]
    if len(struct_idx) < min_plane_points:
        return patches, residuals

    s_pts = pts_world[struct_idx]
    s_nrm = normals_world[struct_idx]
    s_obs = obs_indices[struct_idx]

    horiz_mask = np.abs(s_nrm[:, 2]) >= 0.65
    vert_mask = ~horiz_mask

    patch_seq = 0

    def _emit_patch(
        local_indices: np.ndarray,
        kind: str,
        fixed_normal: np.ndarray | None = None,
    ) -> None:
        nonlocal patch_seq
        if len(local_indices) < min_plane_points:
            return
        c_pts = s_pts[local_indices]
        c_nrm = s_nrm[local_indices]
        c_obs = s_obs[local_indices]
        if fixed_normal is not None:
            n_w = fixed_normal
        else:
            # Align two-sided wall normals into one consistent hemisphere before averaging
            ref_idx = int(np.argmax(np.linalg.norm(c_nrm, axis=1)))
            ref_n = c_nrm[ref_idx]
            signs = np.where((c_nrm @ ref_n) >= 0.0, 1.0, -1.0)[:, None]
            n_w = (c_nrm * signs).mean(axis=0)
            nn = float(np.linalg.norm(n_w))
            n_w = (n_w / nn) if nn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

        cell_size = 0.25 if kind == "wall" else 0.35
        quads = _fit_planar_quads_world(c_pts, n_w, cell_m=cell_size)
        for corners_w, faces, area_m2, rms_m, in_rect in quads:
            if area_m2 < 0.12 or int(in_rect.sum()) < 4:
                continue
            r_pts = c_pts[in_rect]
            r_obs = c_obs[in_rect]
            anchor_obs_id, submap_id, used_obs = _dominant_anchor(r_obs, obs_ids, submap_ids)
            T_wa = obs_poses[anchor_obs_id]
            T_aw = invert(T_wa)
            corners_a = _to_anchor_local(corners_w, T_wa)
            n_a = T_aw[:3, :3] @ n_w
            n_a = n_a / max(1e-9, float(np.linalg.norm(n_a)))
            center_w = corners_w.mean(axis=0)
            center_a = corners_a.mean(axis=0)

            patch_seq += 1
            pid = f"plane_{kind}_{patch_seq:04d}"
            patches.append(
                PlanarMeshPatch(
                    plane_id=pid,
                    plane_kind=kind,
                    submap_id=submap_id,
                    anchor_observation_id=anchor_obs_id,
                    vertices_anchor=corners_a,
                    faces=faces,
                    normal_anchor=(float(n_a[0]), float(n_a[1]), float(n_a[2])),
                    center_anchor_xyz=(float(center_a[0]), float(center_a[1]), float(center_a[2])),
                    area_m2=round(area_m2, 4),
                    source_point_count=int(len(r_pts)),
                    residual_rms_m=round(rms_m, 4),
                    center_world_xyz=(float(center_w[0]), float(center_w[1]), float(center_w[2])),
                )
            )

            # Keep fine-detail residual points where planar approximation error exceeds tolerance
            signed_dist = np.abs((r_pts - center_w) @ n_w)
            res_mask = signed_dist > float(plane_residual_tol_m)
            if np.any(res_mask):
                res_pts_w = r_pts[res_mask]
                res_pts_a = _to_anchor_local(res_pts_w, T_wa)
                residuals.append(
                    DetailPointResidual(
                        residual_id=f"res_{pid}",
                        parent_entity_id=pid,
                        submap_id=submap_id,
                        anchor_observation_id=anchor_obs_id,
                        points_anchor=res_pts_a,
                        mean_residual_m=round(float(signed_dist[res_mask].mean()), 4),
                        source_observation_ids=used_obs,
                    )
                )

    # 1. Floor & ceiling patches (clustered by 0.25m Z bin + 2.0m XY connectivity)
    h_idx = np.where(horiz_mask)[0]
    if len(h_idx) >= min_plane_points:
        z_vals = s_pts[h_idx, 2]
        z_bins = np.round(z_vals / 0.35).astype(np.int64)
        for zb in np.unique(z_bins):
            in_z = h_idx[z_bins == zb]
            if len(in_z) < min_plane_points:
                continue
            # Split floor (+Z normal) vs ceiling (-Z normal)
            nz = s_nrm[in_z, 2]
            for kind, mask_dir, fixed_n in (
                ("floor", nz >= 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
                ("ceiling", nz < 0.0, np.array([0.0, 0.0, -1.0], dtype=np.float64)),
            ):
                dir_idx = in_z[mask_dir]
                if len(dir_idx) < min_plane_points:
                    continue
                # Connected XY grid components (cell = tile_size_m)
                cell = max(0.5, float(config.tile_size_m))
                xy_keys = np.floor(s_pts[dir_idx, :2] / cell).astype(np.int64)
                cell_map: dict[tuple[int, int], list[int]] = {}
                for li, row in zip(dir_idx.tolist(), xy_keys.tolist()):
                    cell_map.setdefault((row[0], row[1]), []).append(li)
                visited_cells: set[tuple[int, int]] = set()
                for ck in cell_map:
                    if ck in visited_cells:
                        continue
                    q = deque([ck])
                    visited_cells.add(ck)
                    comp: list[int] = []
                    while q:
                        cur = q.popleft()
                        comp.extend(cell_map[cur])
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                if dx == 0 and dy == 0:
                                    continue
                                nb = (cur[0] + dx, cur[1] + dy)
                                if nb in cell_map and nb not in visited_cells:
                                    visited_cells.add(nb)
                                    q.append(nb)
                    _emit_patch(np.asarray(comp, dtype=np.int64), kind, fixed_normal=fixed_n)

    # 2. Structural wall patches (15 deg normal bins + plane intercept + 0.8m gap split)
    v_idx = np.where(vert_mask)[0]
    if len(v_idx) >= min_plane_points:
        v_pts = s_pts[v_idx]
        v_n = s_nrm[v_idx, :2]
        v_n_norm = np.linalg.norm(v_n, axis=1, keepdims=True)
        v_n = np.divide(v_n, np.maximum(v_n_norm, 1e-9))
        ang = np.mod(np.arctan2(v_n[:, 1], v_n[:, 0]), math.pi)
        step_rad = math.radians(15.0)
        ang_bin = np.floor((ang + 0.5 * step_rad) / step_rad).astype(np.int32) % 12
        bin_mean_ang = np.arange(12, dtype=np.float64) * step_rad
        for b in range(12):
            mb = ang_bin == b
            if np.count_nonzero(mb) >= 10:
                a2 = 2.0 * ang[mb]
                bin_mean_ang[b] = 0.5 * math.atan2(float(np.sin(a2).mean()), float(np.cos(a2).mean()))
        eff_ang = bin_mean_ang[ang_bin]
        plane_d = np.cos(eff_ang) * v_pts[:, 0] + np.sin(eff_ang) * v_pts[:, 1]
        d_bin = np.floor(plane_d / max(0.05, config.wall_plane_tol_m)).astype(np.int64)
        tang_s = -np.sin(eff_ang) * v_pts[:, 0] + np.cos(eff_ang) * v_pts[:, 1]

        plane_groups: dict[tuple[int, int], list[int]] = {}
        for local_i in range(len(v_idx)):
            plane_groups.setdefault((int(ang_bin[local_i]), int(d_bin[local_i])), []).append(local_i)

        for local_list in plane_groups.values():
            if len(local_list) < min_plane_points:
                continue
            li = np.asarray(local_list, dtype=np.int64)
            order = np.argsort(tang_s[li])
            li = li[order]
            splits = np.where(np.diff(tang_s[li]) > 0.80)[0] + 1
            for seg in np.split(li, splits):
                if len(seg) >= min_plane_points:
                    _emit_patch(v_idx[seg], "wall", fixed_normal=None)

    return patches, residuals


class HybridSceneStore:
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
            nrm_v = _estimate_oriented_normals(pts_v, vdirs, knn=cfg.normal_knn)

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
                ext_f, yaw_f_w = _compute_obb_xy(v_w)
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
            extent_lwh, yaw_w = _compute_obb_xy(o_pts)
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

    def _build_world_triangle_soup(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
        if self._tri_cache is not None and self._tri_cache_rev == self.pose_revision:
            return self._tri_cache

        v0_list: list[np.ndarray] = []
        v1_list: list[np.ndarray] = []
        v2_list: list[np.ndarray] = []
        owners: list[tuple[str, str]] = []

        for patch in self.planar_patches:
            T_wa = self.anchor_poses_world.get(patch.anchor_observation_id)
            if T_wa is None or len(patch.faces) == 0:
                continue
            vw = _to_world(patch.vertices_anchor, T_wa)
            f = patch.faces
            v0_list.append(vw[f[:, 0]])
            v1_list.append(vw[f[:, 1]])
            v2_list.append(vw[f[:, 2]])
            owners.extend([(patch.plane_id, f"plane_{patch.plane_kind}")] * len(f))

        for obj in self.objects:
            T_wa = self.anchor_poses_world.get(obj.anchor_observation_id)
            if T_wa is None or len(obj.mesh_faces) == 0:
                continue
            vw = _to_world(obj.mesh_vertices_anchor, T_wa)
            f = obj.mesh_faces
            v0_list.append(vw[f[:, 0]])
            v1_list.append(vw[f[:, 1]])
            v2_list.append(vw[f[:, 2]])
            owners.extend([(obj.object_id, "object_mesh")] * len(f))

        if not v0_list:
            empty = np.empty((0, 3), dtype=np.float64)
            self._tri_cache = (empty, empty, empty, [])
        else:
            self._tri_cache = (
                np.vstack(v0_list),
                np.vstack(v1_list),
                np.vstack(v2_list),
                owners,
            )
        self._tri_cache_rev = self.pose_revision
        return self._tri_cache

    def raycast_first_hit(
        self,
        origin_world: Sequence[float],
        direction_world: Sequence[float],
        *,
        max_range_m: float = 12.0,
        min_range_m: float = 0.05,
    ) -> dict[str, Any] | None:
        """Vectorized Moller-Trumbore ray-triangle first-hit query over hybrid meshes."""
        orig = np.asarray(origin_world, dtype=np.float64).reshape(3)
        d = np.asarray(direction_world, dtype=np.float64).reshape(3)
        d_norm = float(np.linalg.norm(d))
        if d_norm <= 1e-12:
            raise ValueError("direction_world must be non-zero")
        d = d / d_norm

        v0, v1, v2, owners = self._build_world_triangle_soup()
        if len(v0) == 0:
            return None

        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-8
        if not np.any(valid):
            return None

        idx = np.where(valid)[0]
        f = 1.0 / a[idx]
        s = orig[None, :] - v0[idx]
        u = f * np.einsum("ij,ij->i", s, h[idx])
        keep_u = (u >= 0.0) & (u <= 1.0)
        if not np.any(keep_u):
            return None

        idx = idx[keep_u]
        f = f[keep_u]
        s = s[keep_u]
        u = u[keep_u]
        q = np.cross(s, e1[idx])
        v = f * (q @ d)
        keep_v = (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(keep_v):
            return None

        idx = idx[keep_v]
        f = f[keep_v]
        q = q[keep_v]
        t = f * np.einsum("ij,ij->i", e2[idx], q)
        keep_t = (t >= float(min_range_m)) & (t <= float(max_range_m))
        if not np.any(keep_t):
            return None

        idx = idx[keep_t]
        t = t[keep_t]
        best_pos = int(np.argmin(t))
        hit_t = float(t[best_pos])
        ent_id, ent_kind = owners[int(idx[best_pos])]
        hit_xyz = orig + hit_t * d
        return {
            "distance_m": hit_t,
            "entity_id": ent_id,
            "entity_kind": ent_kind,
            "hit_world_xyz": [float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])],
        }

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

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}

        planes_meta: list[dict[str, Any]] = []
        for p in self.planar_patches:
            v_key = f"{p.plane_id}__v"
            f_key = f"{p.plane_id}__f"
            arrays[v_key] = np.asarray(p.vertices_anchor, dtype=np.float64)
            arrays[f_key] = np.asarray(p.faces, dtype=np.int32)
            planes_meta.append(
                {
                    "plane_id": p.plane_id,
                    "plane_kind": p.plane_kind,
                    "submap_id": p.submap_id,
                    "anchor_observation_id": p.anchor_observation_id,
                    "normal_anchor": list(p.normal_anchor),
                    "center_anchor_xyz": list(p.center_anchor_xyz),
                    "center_world_xyz": list(p.center_world_xyz),
                    "area_m2": p.area_m2,
                    "source_point_count": p.source_point_count,
                    "residual_rms_m": p.residual_rms_m,
                    "pose_revision": p.pose_revision,
                    "v_key": v_key,
                    "f_key": f_key,
                }
            )

        objects_meta: list[dict[str, Any]] = []
        for o in self.objects:
            v_key = f"{o.object_id}__v"
            f_key = f"{o.object_id}__f"
            c_key = f"{o.object_id}__c"
            arrays[v_key] = np.asarray(o.mesh_vertices_anchor, dtype=np.float64)
            arrays[f_key] = np.asarray(o.mesh_faces, dtype=np.int32)
            arrays[c_key] = np.asarray(o.mesh_colors_rgb, dtype=np.uint8)
            objects_meta.append(
                {
                    "object_id": o.object_id,
                    "geometric_category": o.geometric_category,
                    "submap_id": o.submap_id,
                    "anchor_observation_id": o.anchor_observation_id,
                    "center_anchor_xyz": list(o.center_anchor_xyz),
                    "center_world_xyz": list(o.center_world_xyz),
                    "obb_extent_lwh_m": list(o.obb_extent_lwh_m),
                    "obb_yaw_anchor_rad": o.obb_yaw_anchor_rad,
                    "obb_dir_anchor": list(o.obb_dir_anchor),
                    "height_above_floor_m": o.height_above_floor_m,
                    "point_count": o.point_count,
                    "residual_id": o.residual_id,
                    "pose_revision": o.pose_revision,
                    "semantic_label": o.semantic_label,
                    "observation_ids": list(o.observation_ids),
                    "v_key": v_key,
                    "f_key": f_key,
                    "c_key": c_key,
                }
            )

        residuals_meta: list[dict[str, Any]] = []
        for r in self.detail_residuals.values():
            p_key = f"{r.residual_id}__pts"
            arrays[p_key] = np.asarray(r.points_anchor, dtype=np.float64)
            residuals_meta.append(
                {
                    "residual_id": r.residual_id,
                    "parent_entity_id": r.parent_entity_id,
                    "submap_id": r.submap_id,
                    "anchor_observation_id": r.anchor_observation_id,
                    "mean_residual_m": r.mean_residual_m,
                    "source_observation_ids": list(r.source_observation_ids),
                    "pose_revision": r.pose_revision,
                    "p_key": p_key,
                }
            )

        geom_filename = f"hybrid_geometry_rev{self.pose_revision}_{uuid.uuid4().hex[:8]}.npz"
        geom_path = out_dir / geom_filename
        fd, tmp_npz_name = tempfile.mkstemp(
            dir=out_dir, prefix=".hybrid_geometry.", suffix=".tmp.npz"
        )
        os.close(fd)
        tmp_npz = Path(tmp_npz_name)
        try:
            np.savez_compressed(tmp_npz, **arrays)
            os.replace(tmp_npz, geom_path)
        except BaseException:
            tmp_npz.unlink(missing_ok=True)
            raise

        manifest = {
            "schema": HYBRID_STORE_SCHEMA,
            "geometry_file": geom_filename,
            "pose_revision": self.pose_revision,
            "raw_points_count": self.raw_points_count,
            "anchor_poses_world": {k: v.tolist() for k, v in self.anchor_poses_world.items()},
            "planar_patches": planes_meta,
            "objects": objects_meta,
            "detail_residuals": residuals_meta,
            "support_surfaces": [asdict(s) for s in self.support_surfaces],
            "skeleton_edges": [asdict(e) for e in self.skeleton_edges],
            "stats": self.compression_stats(),
        }
        atomic_write_json(out_dir / "hybrid_store.json", manifest)
        return out_dir / "hybrid_store.json"

    @classmethod
    def load(cls, directory: str | Path) -> "HybridSceneStore":
        root = Path(directory).resolve()
        manifest = json.loads((root / "hybrid_store.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != HYBRID_STORE_SCHEMA:
            raise ValueError(f"unsupported hybrid store schema: {manifest.get('schema')!r}")
        geom_rel = str(manifest.get("geometry_file") or "hybrid_geometry.npz")
        geom_path = (root / geom_rel).resolve()
        if geom_path == root or not geom_path.is_relative_to(root):
            raise ValueError(f"geometry_file escapes store directory: {geom_rel!r}")
        with np.load(geom_path, allow_pickle=False) as arrays:
            planes = [
                PlanarMeshPatch(
                    plane_id=m["plane_id"],
                    plane_kind=m["plane_kind"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    vertices_anchor=np.asarray(arrays[m["v_key"]], dtype=np.float64),
                    faces=np.asarray(arrays[m["f_key"]], dtype=np.int32),
                    normal_anchor=tuple(m["normal_anchor"]),
                    center_anchor_xyz=tuple(m["center_anchor_xyz"]),
                    center_world_xyz=tuple(m["center_world_xyz"]),
                    area_m2=float(m["area_m2"]),
                    source_point_count=int(m["source_point_count"]),
                    residual_rms_m=float(m["residual_rms_m"]),
                    pose_revision=int(m["pose_revision"]),
                )
                for m in manifest.get("planar_patches", [])
            ]
            objs = [
                HybridObjectRecord(
                    object_id=m["object_id"],
                    geometric_category=m["geometric_category"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    mesh_vertices_anchor=np.asarray(arrays[m["v_key"]], dtype=np.float64),
                    mesh_faces=np.asarray(arrays[m["f_key"]], dtype=np.int32),
                    mesh_colors_rgb=np.asarray(arrays[m["c_key"]], dtype=np.uint8),
                    center_anchor_xyz=tuple(m["center_anchor_xyz"]),
                    center_world_xyz=tuple(m["center_world_xyz"]),
                    obb_extent_lwh_m=tuple(m["obb_extent_lwh_m"]),
                    obb_yaw_anchor_rad=float(m["obb_yaw_anchor_rad"]),
                    height_above_floor_m=float(m["height_above_floor_m"]),
                    point_count=int(m["point_count"]),
                    obb_dir_anchor=tuple(
                        m.get(
                            "obb_dir_anchor",
                            (
                                math.cos(float(m["obb_yaw_anchor_rad"])),
                                math.sin(float(m["obb_yaw_anchor_rad"])),
                                0.0,
                            ),
                        )
                    ),
                    residual_id=m.get("residual_id"),
                    pose_revision=int(m["pose_revision"]),
                    semantic_label=m.get("semantic_label"),
                    observation_ids=tuple(m.get("observation_ids", ())),
                )
                for m in manifest.get("objects", [])
            ]
            residuals = [
                DetailPointResidual(
                    residual_id=m["residual_id"],
                    parent_entity_id=m["parent_entity_id"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    points_anchor=np.asarray(arrays[m["p_key"]], dtype=np.float64),
                    mean_residual_m=float(m["mean_residual_m"]),
                    source_observation_ids=tuple(m.get("source_observation_ids", ())),
                    pose_revision=int(m["pose_revision"]),
                )
                for m in manifest.get("detail_residuals", [])
            ]
        surfaces = [
            SupportSurfaceMeta(
                surface_id=s["surface_id"],
                parent_entity_id=s["parent_entity_id"],
                surface_kind=s["surface_kind"],
                submap_id=s["submap_id"],
                anchor_observation_id=s["anchor_observation_id"],
                center_anchor_xyz=tuple(s["center_anchor_xyz"]),
                normal_anchor=tuple(s["normal_anchor"]),
                extent_xy_m=tuple(s["extent_xy_m"]),
                center_world_xyz=tuple(s["center_world_xyz"]),
                obb_yaw_anchor_rad=float(s.get("obb_yaw_anchor_rad", 0.0)),
                obb_yaw_world_rad=float(s.get("obb_yaw_world_rad", 0.0)),
                obb_dir_anchor=tuple(
                    s.get(
                        "obb_dir_anchor",
                        (
                            math.cos(float(s.get("obb_yaw_anchor_rad", 0.0))),
                            math.sin(float(s.get("obb_yaw_anchor_rad", 0.0))),
                            0.0,
                        ),
                    )
                ),
                obb_dir_world=tuple(
                    s.get(
                        "obb_dir_world",
                        (
                            math.cos(float(s.get("obb_yaw_world_rad", 0.0))),
                            math.sin(float(s.get("obb_yaw_world_rad", 0.0))),
                            0.0,
                        ),
                    )
                ),
                traversable=bool(s.get("traversable", False)),
                supported_object_ids=tuple(s.get("supported_object_ids", ())),
                pose_revision=int(s.get("pose_revision", 0)),
            )
            for s in manifest.get("support_surfaces", [])
        ]
        edges = [
            SkeletonEdge(
                edge_id=e["edge_id"],
                parent_id=e["parent_id"],
                child_id=e["child_id"],
                relation=e["relation"],
                submap_id=e["submap_id"],
                anchor_observation_id=e["anchor_observation_id"],
                dof_kind=e.get("dof_kind", "static"),
                joint_origin_anchor=tuple(e.get("joint_origin_anchor", (0.0, 0.0, 0.0))),
                joint_axis_anchor=tuple(e.get("joint_axis_anchor", (0.0, 0.0, 1.0))),
                joint_limits=tuple(e.get("joint_limits", (0.0, 0.0))),
                clearance_m=e.get("clearance_m"),
            )
            for e in manifest.get("skeleton_edges", [])
        ]
        poses = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (manifest.get("anchor_poses_world") or {}).items()
        }
        return cls(
            planar_patches=planes,
            objects=objs,
            detail_residuals=residuals,
            support_surfaces=surfaces,
            skeleton_edges=edges,
            anchor_poses_world=poses,
            pose_revision=int(manifest.get("pose_revision", 0)),
            raw_points_count=int(manifest.get("raw_points_count", 0)),
        )
