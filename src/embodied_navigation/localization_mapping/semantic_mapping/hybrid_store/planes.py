"""平面四边形网格分解与建筑结构平面压缩辅助函数。"""

from __future__ import annotations

from collections import deque
from itertools import product
import math
from typing import Mapping, Sequence

import numpy as np

from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..object_mesh_memory import ObjectMeshConfig
from .types import DetailPointResidual, PlanarMeshPatch, _to_anchor_local


def plane_box_boundary(center, normal, bounds):
    """求平面与实测包围盒的有限截面，只供缺少实测轮廓时标注范围。"""
    lower, upper = np.asarray(bounds, dtype=float)
    corners = np.array(list(product(*zip(lower, upper))))
    signed = (corners - center) @ normal
    points = list(corners[np.abs(signed) <= 1e-9])
    for i, s in enumerate(signed):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j and s * signed[j] < 0:
                points.append(corners[i] + s / (s - signed[j]) * (corners[j] - corners[i]))
    if len(points) < 3:
        return ()
    points = np.unique(np.round(points, 12), axis=0)
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    v = np.cross(normal, u)
    rel = points - points.mean(axis=0)
    order = np.argsort(np.arctan2(rel @ v, rel @ u))
    return tuple(map(tuple, points[order]))


def _fit_planar_quads_world(
    pts: np.ndarray,
    normal_unit: np.ndarray,
    *,
    cell_m: float = 0.25,
    center: np.ndarray | None = None,
    return_indices: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, float, float, np.ndarray]]:
    """将三维平面点簇分解为保留孔洞的极大平面四边形。

    在平面的 PCA 局部坐标系中使用二维占据网格，确保门洞、窗户与 L 形轮廓
    保持敞开，不会被单一外接矩形封闭。
    """
    if center is None:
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

    # 在 (u, v) 平面内执行二维 PCA 旋转，以获得紧凑的定向主轴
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

    cell_points: dict[tuple[int, int], list[int]] = {}
    for index, key in enumerate(zip(iu.tolist(), iv.tolist())):
        cell_points.setdefault(key, []).append(index)
    occupied = cell_points.keys()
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
        indices = []
        for uu in range(cell_u, u1 + 1):
            for vv in range(cell_v, v1 + 1):
                key = (uu, vv)
                unconsumed.remove(key)
                indices.extend(cell_points[key])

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
        cn_rect = cn[indices]
        rms = float(np.sqrt(np.mean(cn_rect * cn_rect))) if len(cn_rect) > 0 else 0.0
        selected = np.asarray(indices, dtype=np.int64)
        if not return_indices:
            mask = np.zeros(len(pts), dtype=bool)
            mask[selected] = True
            selected = mask
        quads.append((corners, faces, area, rms, selected))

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


def _robust_plane(points, expected_normal, ranges, tolerance, min_points):
    """先执行法向约束的三点共识拟合，再进行距离加权总体最小二乘（TLS）精修。"""
    sigma = max(tolerance, 1e-9) * (1.0 + 0.02 * ranges)
    rng = np.random.default_rng(0)
    best = None
    best_score = (0, -np.inf)
    for _ in range(48):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if abs(normal @ expected_normal) < 0.75:
            continue
        error = np.abs(np.einsum("ij,j->i", points - a, normal)) / sigma
        inliers = error <= 1.0
        count = np.count_nonzero(inliers)
        if count < min_points:
            continue
        score = (count, -error[inliers].sum())
        if score > best_score:
            best, best_score = inliers, score
        if count == len(points):
            break
    if best is None:
        return None
    weights = 1.0 / sigma[best] ** 2
    center = np.average(points[best], axis=0, weights=weights)
    offsets = points[best] - center
    values, axes = np.linalg.eigh((offsets * weights[:, None]).T @ offsets)
    if values[1] <= 1e-12 * values[2]:
        return None
    normal = axes[:, 0]
    if normal @ expected_normal < 0:
        normal = -normal
    return center, normal, best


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
    pose_revision: int = 0,
    patch_offset: int = 0,
) -> tuple[list[PlanarMeshPatch], list[DetailPointResidual]]:
    """将地面、天花板与墙面点集压缩为平面四边形网格及残差点。"""
    patches: list[PlanarMeshPatch] = []
    residuals: list[DetailPointResidual] = []
    struct_idx = np.where(~fg_mask)[0]
    if not len(struct_idx):
        return patches, residuals
    represented = np.zeros(len(struct_idx), dtype=bool)

    s_pts = pts_world[struct_idx]
    s_nrm = normals_world[struct_idx]
    s_obs = obs_indices[struct_idx]

    horiz_mask = np.abs(s_nrm[:, 2]) >= 0.65
    vert_mask = ~horiz_mask

    patch_seq = patch_offset
    origins = {i: obs_poses[obs_ids[i]][:3, 3] for i in np.unique(s_obs)}
    ranges = np.linalg.norm(s_pts - np.array([origins[i] for i in s_obs]), axis=1)

    def _emit_patch(
        local_indices: np.ndarray,
        kind: str,
        orientation: np.ndarray | None = None,
    ) -> None:
        nonlocal patch_seq
        if len(local_indices) < max(3, min_plane_points):
            return
        c_pts = s_pts[local_indices]
        c_nrm = s_nrm[local_indices]
        c_obs = s_obs[local_indices]
        # 由实测表面法向约束共识拟合（包含倾斜地面）。
        # 重力方向仅用于区分地面或天花板半球。
        ref_n = c_nrm[np.argmax(np.linalg.norm(c_nrm, axis=1))]
        signs = np.where((c_nrm @ ref_n) >= 0.0, 1.0, -1.0)
        n_w = (c_nrm * signs[:, None]).mean(axis=0)
        length = np.linalg.norm(n_w)
        if length <= 1e-9:
            return
        n_w /= length
        if orientation is not None and n_w @ orientation < 0:
            n_w = -n_w

        fit = _robust_plane(c_pts, n_w, ranges[local_indices], plane_residual_tol_m, max(3, min_plane_points))
        if fit is None:
            return
        center, n_w, inliers = fit
        local_indices = local_indices[inliers]
        c_pts, c_obs = c_pts[inliers], c_obs[inliers]
        cell_size = 0.25 if kind == "wall" else 0.35
        quads = _fit_planar_quads_world(c_pts, n_w, cell_m=cell_size, center=center, return_indices=True)
        for corners_w, faces, area_m2, rms_m, in_rect in quads:
            if area_m2 < 0.12 or len(in_rect) < 4:
                continue
            represented[local_indices[in_rect]] = True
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
                    pose_revision=pose_revision,
                    source_observation_ids=used_obs,
                    source_point_count=int(len(r_pts)),
                    residual_rms_m=round(rms_m, 4),
                    center_world_xyz=(float(center_w[0]), float(center_w[1]), float(center_w[2])),
                )
            )

            # 保留平面近似误差超过容差的高细节残差点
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
                        source_observation_ids=tuple(obs_ids[i] for i in np.unique(r_obs[res_mask])),
                        pose_revision=pose_revision,
                    )
                )

    # 1. 地面与天花板面片（按 0.25 m Z 分箱与 2.0 m XY 连通性聚类）
    h_idx = np.where(horiz_mask)[0]
    if len(h_idx) >= min_plane_points:
        z_vals = s_pts[h_idx, 2]
        z_bins = np.round(z_vals / 0.35).astype(np.int64)
        for zb in np.unique(z_bins):
            in_z = h_idx[z_bins == zb]
            if len(in_z) < min_plane_points:
                continue
            # 区分地面（+Z 法向）与天花板（-Z 法向）
            nz = s_nrm[in_z, 2]
            for kind, mask_dir, fixed_n in (
                ("floor", nz >= 0.0, np.array([0.0, 0.0, 1.0], dtype=np.float64)),
                ("ceiling", nz < 0.0, np.array([0.0, 0.0, -1.0], dtype=np.float64)),
            ):
                dir_idx = in_z[mask_dir]
                if len(dir_idx) < min_plane_points:
                    continue
                # XY 网格连通分量（单元尺寸 = tile_size_m）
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
                    _emit_patch(np.asarray(comp, dtype=np.int64), kind, orientation=fixed_n)

    # 2. 结构墙面面片（15 度法向分箱 + 平面截距 + 0.8 m 间隙切分）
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
        d_bin = np.rint(plane_d / max(0.05, config.wall_plane_tol_m)).astype(np.int64)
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
                    _emit_patch(v_idx[seg], "wall", orientation=None)

    missing_by_obs: dict[int, list[int]] = {}
    for index in np.flatnonzero(~represented):
        missing_by_obs.setdefault(int(s_obs[index]), []).append(index)
    for obs_index, indices in missing_by_obs.items():
        oid = obs_ids[obs_index]
        residuals.append(DetailPointResidual(
            residual_id=f"res_structure_{obs_index}",
            parent_entity_id="structure_unmeshed",
            submap_id=submap_ids[obs_index],
            anchor_observation_id=oid,
            points_anchor=_to_anchor_local(s_pts[indices], obs_poses[oid]),
            mean_residual_m=0.0,
            source_observation_ids=(oid,),
            pose_revision=pose_revision,
        ))

    return patches, residuals
