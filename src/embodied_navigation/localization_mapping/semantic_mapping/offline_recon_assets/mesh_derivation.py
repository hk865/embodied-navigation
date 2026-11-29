"""Connected mesh cleanup, normal orientation, OBJ/MTL export, and causal memory derivation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..causal_memory import CausalMemoryLedger
from ..core import validate_rigid_pose
from ..hybrid_store import DetailPointResidual, HybridObjectRecord, HybridSceneStore
from ..object_mesh_memory import (
    ObjectMeshConfig,
    TriangleMesh,
    compute_obb_xy,
    estimate_oriented_normals,
    mesh_object_surface_nets,
    write_ply_mesh,
)

_compute_obb_xy = compute_obb_xy
_estimate_oriented_normals = estimate_oriented_normals
from ._common import (
    OFFLINE_RECON_MANIFEST_SCHEMA,
    _assert_relative_path_text,
    _robotics_zup_to_optical_extrinsic,
    _to_local,
    _to_world,
)

@dataclass(frozen=True)
class MeshCleanStats:
    raw_vertices: int
    raw_faces: int
    welded_vertices: int
    removed_degenerate_faces: int
    removed_duplicate_faces: int
    num_components_before: int
    num_components_kept: int
    flipped_faces_count: int
    final_vertices: int
    final_faces: int


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted per-vertex unit normals."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if len(v) == 0:
        return np.empty((0, 3), dtype=np.float64)
    v_nrm = np.zeros_like(v)
    if len(f) > 0:
        e1 = v[f[:, 1]] - v[f[:, 0]]
        e2 = v[f[:, 2]] - v[f[:, 0]]
        fn = np.cross(e1, e2)
        for col in (0, 1, 2):
            np.add.at(v_nrm, f[:, col], fn)
    norms = np.linalg.norm(v_nrm, axis=1, keepdims=True)
    fallback = np.zeros_like(v_nrm)
    fallback[:, 2] = 1.0
    return np.where(norms > 1e-12, v_nrm / np.maximum(norms, 1e-12), fallback)


def clean_and_orient_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_rgb: np.ndarray | None = None,
    *,
    weld_tol_m: float = 1e-4,
    min_area_m2: float = 1e-10,
    min_component_triangles: int = 4,
    min_component_fraction: float = 0.0,
    reference_normal: Sequence[float] | None = None,
    camera_origins: Sequence[Sequence[float]] = (),
) -> tuple[TriangleMesh, np.ndarray, MeshCleanStats]:
    """Weld duplicate vertices, prune degenerate/isolated noise, and orient normals consistently."""
    v_raw = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f_raw = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    raw_v_cnt = int(len(v_raw))
    raw_f_cnt = int(len(f_raw))
    c_raw = (
        np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
        if colors_rgb is not None and len(colors_rgb) == len(v_raw)
        else np.full((len(v_raw), 3), 165, dtype=np.uint8)
    )
    if raw_v_cnt == 0 or raw_f_cnt == 0:
        empty_mesh = TriangleMesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int32),
            colors_rgb=np.empty((0, 3), dtype=np.uint8),
        )
        return (
            empty_mesh,
            np.empty((0, 3), dtype=np.float64),
            MeshCleanStats(raw_v_cnt, raw_f_cnt, 0, 0, 0, 0, 0, 0, 0, 0),
        )

    # Filter out-of-range face indices first
    in_bounds = (
        (f_raw[:, 0] >= 0)
        & (f_raw[:, 1] >= 0)
        & (f_raw[:, 2] >= 0)
        & (f_raw[:, 0] < raw_v_cnt)
        & (f_raw[:, 1] < raw_v_cnt)
        & (f_raw[:, 2] < raw_v_cnt)
    )
    f_work = f_raw[in_bounds]
    if len(f_work) == 0:
        empty_mesh = TriangleMesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int32),
            colors_rgb=np.empty((0, 3), dtype=np.uint8),
        )
        return (
            empty_mesh,
            np.empty((0, 3), dtype=np.float64),
            MeshCleanStats(raw_v_cnt, raw_f_cnt, raw_v_cnt, raw_f_cnt, 0, 0, 0, 0, 0, 0),
        )

    # 1. Vertex welding (grid quantization + symmetric centroid/color averaging)
    tol = max(1e-7, float(weld_tol_m))
    keys = np.round(v_raw / tol).astype(np.int64)
    _, unique_first, inv_idx = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    n_welded = len(unique_first)
    v_sum = np.zeros((n_welded, 3), dtype=np.float64)
    c_sum = np.zeros((n_welded, 3), dtype=np.float64)
    counts = np.bincount(inv_idx, minlength=n_welded).astype(np.float64)
    np.add.at(v_sum, inv_idx, v_raw)
    np.add.at(c_sum, inv_idx, c_raw.astype(np.float64))
    v_w = v_sum / counts[:, None]
    c_w = np.clip(np.round(c_sum / counts[:, None]), 0.0, 255.0).astype(np.uint8)
    f_w = inv_idx[f_work].astype(np.int32)

    # 2. Remove degenerate & duplicate faces
    non_degen_idx = (f_w[:, 0] != f_w[:, 1]) & (f_w[:, 1] != f_w[:, 2]) & (f_w[:, 2] != f_w[:, 0])
    f_nd = f_w[non_degen_idx]
    if len(f_nd) > 0:
        e1 = v_w[f_nd[:, 1]] - v_w[f_nd[:, 0]]
        e2 = v_w[f_nd[:, 2]] - v_w[f_nd[:, 0]]
        area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
        f_nd = f_nd[area2 > 2.0 * float(min_area_m2)]
    removed_degen = int(len(f_w) - len(f_nd))

    if len(f_nd) > 0:
        sorted_tri = np.sort(f_nd, axis=1)
        _, keep_first = np.unique(sorted_tri, axis=0, return_index=True)
        keep_first = np.sort(keep_first)
        removed_dup = int(len(f_nd) - len(keep_first))
        f_clean = f_nd[keep_first]
    else:
        removed_dup = 0
        f_clean = f_nd

    if len(f_clean) == 0:
        empty_mesh = TriangleMesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int32),
            colors_rgb=np.empty((0, 3), dtype=np.uint8),
        )
        return (
            empty_mesh,
            np.empty((0, 3), dtype=np.float64),
            MeshCleanStats(raw_v_cnt, raw_f_cnt, n_welded, removed_degen, removed_dup, 0, 0, 0, 0, 0),
        )

    # 3. Connected-component clustering via shared vertices (Union-Find)
    n_f = len(f_clean)
    parent = list(range(n_f))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    vert_first_face: dict[int, int] = {}
    for fi in range(n_f):
        for vi in (int(f_clean[fi, 0]), int(f_clean[fi, 1]), int(f_clean[fi, 2])):
            prev = vert_first_face.get(vi)
            if prev is None:
                vert_first_face[vi] = fi
            else:
                _union(prev, fi)

    comps: dict[int, list[int]] = {}
    for fi in range(n_f):
        comps.setdefault(_find(fi), []).append(fi)

    num_comp_before = len(comps)
    max_comp_size = max(len(c) for c in comps.values())
    min_req = max(1, int(min_component_triangles))
    frac_req = int(math.ceil(float(min_component_fraction) * float(max_comp_size))) if min_component_fraction > 0.0 else 0
    keep_threshold = max(min_req, frac_req)

    kept_faces_idx: list[int] = []
    kept_comps = 0
    for c_list in comps.values():
        if len(c_list) >= keep_threshold:
            kept_comps += 1
            kept_faces_idx.extend(c_list)

    if not kept_faces_idx:
        empty_mesh = TriangleMesh(
            vertices=np.empty((0, 3), dtype=np.float64),
            faces=np.empty((0, 3), dtype=np.int32),
            colors_rgb=np.empty((0, 3), dtype=np.uint8),
        )
        return (
            empty_mesh,
            np.empty((0, 3), dtype=np.float64),
            MeshCleanStats(raw_v_cnt, raw_f_cnt, n_welded, removed_degen, removed_dup, num_comp_before, 0, 0, 0, 0),
        )

    kept_faces_idx.sort()
    f_kept = f_clean[kept_faces_idx].copy()

    # 4. Compact unused vertices
    used_verts, remap_inv = np.unique(f_kept.reshape(-1), return_inverse=True)
    v_final = v_w[used_verts].copy()
    c_final = c_w[used_verts].copy()
    f_final = remap_inv.reshape(-1, 3).astype(np.int32)

    # 5. Consistent winding & outward/camera-facing normal orientation
    flipped_count = 0
    if reference_normal is not None:
        ref_n = np.asarray(reference_normal, dtype=np.float64).reshape(3)
        rn = float(np.linalg.norm(ref_n))
        if rn > 1e-12:
            ref_n = ref_n / rn
            fn = np.cross(
                v_final[f_final[:, 1]] - v_final[f_final[:, 0]],
                v_final[f_final[:, 2]] - v_final[f_final[:, 0]],
            )
            bad = (fn @ ref_n) < 0.0
            flipped_count = int(np.count_nonzero(bad))
            if flipped_count > 0:
                f_final[bad] = f_final[bad][:, [0, 2, 1]]
    else:
        edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
        n_ff = len(f_final)
        for fi in range(n_ff):
            i0, i1, i2 = int(f_final[fi, 0]), int(f_final[fi, 1]), int(f_final[fi, 2])
            for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                ekey = (a, b) if a < b else (b, a)
                edir = 1 if a < b else -1
                edge_map.setdefault(ekey, []).append((fi, edir))

        visited = np.zeros(n_ff, dtype=bool)
        cams = (
            np.asarray(camera_origins, dtype=np.float64).reshape(-1, 3)
            if len(camera_origins) > 0
            else np.empty((0, 3), dtype=np.float64)
        )
        mesh_centroid = v_final.mean(axis=0)

        for seed_fi in range(n_ff):
            if visited[seed_fi]:
                continue
            visited[seed_fi] = True
            q = deque([seed_fi])
            sheet: list[int] = [seed_fi]
            # Track flips from consistent propagation relative to seed
            while q:
                cur = q.popleft()
                ci0, ci1, ci2 = int(f_final[cur, 0]), int(f_final[cur, 1]), int(f_final[cur, 2])
                for a, b in ((ci0, ci1), (ci1, ci2), (ci2, ci0)):
                    ekey = (a, b) if a < b else (b, a)
                    cur_dir = 1 if a < b else -1
                    inc = edge_map[ekey]
                    if len(inc) != 2:
                        continue
                    nb_fi, nb_dir = inc[1] if inc[0][0] == cur else inc[0]
                    if visited[nb_fi]:
                        continue
                    visited[nb_fi] = True
                    # Consistent manifold winding requires opposite traversal directions
                    if nb_dir == cur_dir:
                        f_final[nb_fi] = f_final[nb_fi][[0, 2, 1]]
                        flipped_count += 1
                    q.append(nb_fi)
                    sheet.append(nb_fi)

            # Determine sheet global sign: signed volume if closed, else view/centroid
            s_arr = np.asarray(sheet, dtype=np.int64)
            s_edges_open = False
            for fi in sheet:
                i0, i1, i2 = int(f_final[fi, 0]), int(f_final[fi, 1]), int(f_final[fi, 2])
                for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                    ekey = (a, b) if a < b else (b, a)
                    if len(edge_map[ekey]) != 2:
                        s_edges_open = True
                        break
                if s_edges_open:
                    break

            sf = f_final[s_arr]
            sv0 = v_final[sf[:, 0]]
            sv1 = v_final[sf[:, 1]]
            sv2 = v_final[sf[:, 2]]
            flip_sheet = False

            if not s_edges_open:
                s_cent = (sv0 + sv1 + sv2).mean(axis=0) / 3.0
                vol6 = np.sum(
                    np.einsum(
                        "ij,ij->i",
                        sv0 - s_cent,
                        np.cross(sv1 - s_cent, sv2 - s_cent),
                    )
                )
                if abs(float(vol6)) > 1e-10 and float(vol6) < 0.0:
                    flip_sheet = True
            else:
                area_nrm = 0.5 * np.cross(sv1 - sv0, sv2 - sv0)
                f_cent = (sv0 + sv1 + sv2) / 3.0
                if len(cams) > 0:
                    cam_tree = cKDTree(cams)
                    _, nn_cam = cam_tree.query(f_cent, k=1)
                    view_score = float(np.sum(np.einsum("ij,ij->i", area_nrm, cams[nn_cam] - f_cent)))
                    if abs(view_score) > 1e-8:
                        flip_sheet = view_score < 0.0
                    else:
                        cent_score = float(np.sum(np.einsum("ij,ij->i", area_nrm, f_cent - mesh_centroid)))
                        flip_sheet = cent_score < 0.0
                else:
                    cent_score = float(np.sum(np.einsum("ij,ij->i", area_nrm, f_cent - mesh_centroid)))
                    flip_sheet = cent_score < 0.0

            if flip_sheet:
                f_final[s_arr] = f_final[s_arr][:, [0, 2, 1]]
                flipped_count += len(s_arr)

    v_normals = compute_vertex_normals(v_final, f_final)
    stats = MeshCleanStats(
        raw_vertices=raw_v_cnt,
        raw_faces=raw_f_cnt,
        welded_vertices=n_welded,
        removed_degenerate_faces=removed_degen,
        removed_duplicate_faces=removed_dup,
        num_components_before=num_comp_before,
        num_components_kept=kept_comps,
        flipped_faces_count=flipped_count,
        final_vertices=int(len(v_final)),
        final_faces=int(len(f_final)),
    )
    return TriangleMesh(vertices=v_final, faces=f_final, colors_rgb=c_final), v_normals, stats


def write_obj_and_mtl(
    obj_path: str | Path,
    mesh: TriangleMesh,
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    material_name: str = "material_0",
    mtl_filename: str | None = None,
    albedo_texture_rel: str | None = None,
    roughness_texture_rel: str | None = None,
    metallic_texture_rel: str | None = None,
    normal_texture_rel: str | None = None,
    roughness_scalar: float = 0.75,
    metallic_scalar: float = 0.0,
) -> tuple[Path, Path]:
    """Write standard Wavefront ``.obj`` + companion ``.mtl`` with strictly relative refs."""
    out_obj = Path(obj_path)
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    mtl_name = mtl_filename or f"{out_obj.stem}.mtl"
    mtl_rel = _assert_relative_path_text(mtl_name, "mtl_filename")
    out_mtl = out_obj.parent / mtl_rel

    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int32).reshape(-1, 3)
    c = np.asarray(mesh.colors_rgb, dtype=np.uint8).reshape(-1, 3)
    vn = (
        np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        if normals is not None and len(normals) == len(v)
        else compute_vertex_normals(v, f)
    )
    mean_kd = (c.astype(np.float64).mean(axis=0) / 255.0) if len(c) > 0 else np.array([0.65, 0.65, 0.65])

    mtl_lines = [
        f"# Material for {out_obj.stem}",
        f"newmtl {material_name}",
        "Ka 0.0500 0.0500 0.0500",
        f"Kd {mean_kd[0]:.4f} {mean_kd[1]:.4f} {mean_kd[2]:.4f}",
        "Ks 0.1200 0.1200 0.1200",
        f"Ns {max(2.0, (1.0 - float(roughness_scalar)) * 200.0):.2f}",
        "d 1.0000",
        "illum 2",
        f"Pr {float(roughness_scalar):.4f}",
        f"Pm {float(metallic_scalar):.4f}",
    ]
    if albedo_texture_rel:
        mtl_lines.append(f"map_Kd {_assert_relative_path_text(albedo_texture_rel, 'albedo_texture_rel')}")
    if roughness_texture_rel:
        mtl_lines.append(f"map_Pr {_assert_relative_path_text(roughness_texture_rel, 'roughness_texture_rel')}")
    if metallic_texture_rel:
        mtl_lines.append(f"map_Pm {_assert_relative_path_text(metallic_texture_rel, 'metallic_texture_rel')}")
    if normal_texture_rel:
        mtl_lines.append(f"map_Bump {_assert_relative_path_text(normal_texture_rel, 'normal_texture_rel')}")
    out_mtl.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    has_uv = uvs is not None and len(uvs) == len(v)
    obj_lines = [
        f"# Derived offline mesh ({len(v)} vertices, {len(f)} faces)",
        f"mtllib {mtl_rel}",
        f"usemtl {material_name}",
    ]
    for i in range(len(v)):
        obj_lines.append(
            f"v {v[i, 0]:.6f} {v[i, 1]:.6f} {v[i, 2]:.6f} "
            f"{c[i, 0] / 255.0:.4f} {c[i, 1] / 255.0:.4f} {c[i, 2] / 255.0:.4f}"
        )
    if has_uv:
        uv_arr = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
        for i in range(len(uv_arr)):
            obj_lines.append(f"vt {uv_arr[i, 0]:.6f} {uv_arr[i, 1]:.6f}")
    for i in range(len(vn)):
        obj_lines.append(f"vn {vn[i, 0]:.6f} {vn[i, 1]:.6f} {vn[i, 2]:.6f}")
    for j in range(len(f)):
        a, b, d = int(f[j, 0]) + 1, int(f[j, 1]) + 1, int(f[j, 2]) + 1
        if has_uv:
            obj_lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {d}/{d}/{d}")
        else:
            obj_lines.append(f"f {a}//{a} {b}//{b} {d}//{d}")
    out_obj.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return out_obj, out_mtl


@dataclass
class DerivedMeshEntity:
    """Single provenance-bound derived mesh anchored to an observation/submap."""

    entity_id: str
    entity_kind: str  # plane_floor | plane_wall | plane_ceiling | object
    geometric_category: str
    submap_id: str
    anchor_observation_id: str
    pose_revision: int
    T_world_anchor: np.ndarray
    mesh_anchor: TriangleMesh
    normals_anchor: np.ndarray
    clean_stats: MeshCleanStats
    center_world_xyz: tuple[float, float, float]
    obb_extent_lwh_m: tuple[float, float, float]
    center_anchor_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_observation_ids: tuple[str, ...] = ()
    semantic_label: str | None = None
    appearance_keys: tuple[str, ...] = ()
    feature_vector: tuple[float, ...] | None = None
    reused_prototype_id: str | None = None
    completion_mode: str = "surface_nets"

    def __post_init__(self) -> None:
        if self.center_anchor_xyz == (0.0, 0.0, 0.0) and self.mesh_anchor.num_vertices > 0:
            ca = self.mesh_anchor.vertices.mean(axis=0)
            self.center_anchor_xyz = (float(ca[0]), float(ca[1]), float(ca[2]))

    def world_vertices(self) -> np.ndarray:
        return _to_world(self.mesh_anchor.vertices, self.T_world_anchor)

    def world_normals(self) -> np.ndarray:
        if len(self.normals_anchor) == 0:
            return np.empty((0, 3), dtype=np.float64)
        return self.normals_anchor @ self.T_world_anchor[:3, :3].T

    def world_mesh(self) -> TriangleMesh:
        return TriangleMesh(
            vertices=self.world_vertices(),
            faces=self.mesh_anchor.faces.copy(),
            colors_rgb=self.mesh_anchor.colors_rgb.copy(),
        )


class DerivedMeshScene:
    """Offline connected-mesh scene derived from a strict causal prefix snapshot.

    Supports O(1)-per-entity rigid reprojection on SLAM loop closure updates
    without re-running voxelization or Surface Nets reconstruction.
    """

    def __init__(
        self,
        *,
        entities: list[DerivedMeshEntity],
        as_of_ns: int | None,
        pose_revision_cap: int | None,
        anchor_poses_world: dict[str, np.ndarray],
        raw_points_count: int = 0,
        voxel_rebuild_count: int = 1,
    ) -> None:
        self.entities: list[DerivedMeshEntity] = list(entities)
        self.as_of_ns = as_of_ns
        self.pose_revision_cap = pose_revision_cap
        self.anchor_poses_world: dict[str, np.ndarray] = {
            str(k): np.array(validate_rigid_pose(v), dtype=np.float64, copy=True)
            for k, v in anchor_poses_world.items()
        }
        self.raw_points_count = int(raw_points_count)
        self.voxel_rebuild_count = int(voxel_rebuild_count)
        self.reprojection_count = 0

    def get_entity(self, entity_id: str) -> DerivedMeshEntity | None:
        for ent in self.entities:
            if ent.entity_id == entity_id:
                return ent
        return None

    def object_entities(self) -> list[DerivedMeshEntity]:
        return [e for e in self.entities if e.entity_kind == "object"]

    def plane_entities(self) -> list[DerivedMeshEntity]:
        return [e for e in self.entities if e.entity_kind.startswith("plane_")]

    def apply_world_mesh_completion(
        self,
        entity_id: str,
        world_mesh: TriangleMesh,
        *,
        reused_prototype_id: str | None = None,
        completion_mode: str = "completed",
    ) -> DerivedMeshEntity:
        """Store a completed/aligned world mesh back in anchor-local frame for O(1) loop refresh."""
        ent = self.get_entity(entity_id)
        if ent is None:
            raise KeyError(f"unknown entity_id: {entity_id!r}")
        v_anchor = _to_local(world_mesh.vertices, ent.T_world_anchor)
        cleaned, nrm_a, cstats = clean_and_orient_mesh(
            v_anchor,
            world_mesh.faces,
            world_mesh.colors_rgb,
            weld_tol_m=1e-4,
            min_component_triangles=2,
        )
        ent.mesh_anchor = cleaned
        ent.normals_anchor = nrm_a
        ent.clean_stats = cstats
        ent.reused_prototype_id = reused_prototype_id
        ent.completion_mode = str(completion_mode)
        if cleaned.num_vertices > 0:
            ca = cleaned.vertices.mean(axis=0)
            ent.center_anchor_xyz = (float(ca[0]), float(ca[1]), float(ca[2]))
            cw = _to_world(ca.reshape(1, 3), ent.T_world_anchor)[0]
            ent.center_world_xyz = (float(cw[0]), float(cw[1]), float(cw[2]))
            ext, _ = _compute_obb_xy(cleaned.vertices)
            ent.obb_extent_lwh_m = (float(ext[0]), float(ext[1]), float(ext[2]))
        return ent

    def reproject_poses(
        self,
        updated_obs_poses: Mapping[str, np.ndarray],
        *,
        pose_revision: int,
    ) -> int:
        """Rigidly refresh entity poses atomically in O(1) per entity without voxel rebuild."""
        rev = int(pose_revision)
        for ent in self.entities:
            if rev < ent.pose_revision:
                raise ValueError(
                    f"stale pose_revision {rev} < {ent.pose_revision} for {ent.entity_id!r}"
                )
        validated_poses = {
            str(oid): np.array(validate_rigid_pose(mat), dtype=np.float64, copy=True)
            for oid, mat in updated_obs_poses.items()
        }
        self.anchor_poses_world.update(validated_poses)
        moved = 0
        for ent in self.entities:
            T_wa = self.anchor_poses_world.get(ent.anchor_observation_id)
            if T_wa is None:
                continue
            ent.T_world_anchor = np.array(T_wa, dtype=np.float64, copy=True)
            ent.pose_revision = rev
            ca = np.asarray(ent.center_anchor_xyz, dtype=np.float64)
            cw = T_wa[:3, :3] @ ca + T_wa[:3, 3]
            ent.center_world_xyz = (float(cw[0]), float(cw[1]), float(cw[2]))
            moved += 1
        self.pose_revision_cap = rev
        self.reprojection_count += 1
        return moved

    def reproject_from_ledger(
        self,
        ledger: CausalMemoryLedger,
        *,
        as_of_ns: int | None = None,
        pose_revision: int | None = None,
    ) -> int:
        """O(1)-per-entity refresh of world transforms directly from ``CausalMemoryLedger``."""
        effective_as_of_ns = self.as_of_ns if as_of_ns is None else int(as_of_ns)
        if (
            effective_as_of_ns is not None
            and self.as_of_ns is not None
            and effective_as_of_ns < int(self.as_of_ns)
        ):
            raise ValueError(
                f"causal regression rejected: as_of_ns={effective_as_of_ns} < scene.as_of_ns={self.as_of_ns}"
            )
        updated: dict[str, np.ndarray] = {}
        resolved_revs: list[int] = []
        target_oids = {e.anchor_observation_id for e in self.entities} | set(self.anchor_poses_world.keys())
        for oid in sorted(target_oids):
            if oid not in ledger._observations:
                continue
            T_wo, rev = ledger.resolve_observation_world_pose(
                oid, pose_revision=pose_revision, as_of_ns=effective_as_of_ns
            )
            updated[oid] = T_wo
            resolved_revs.append(int(rev))
        if pose_revision is not None:
            target_rev = int(pose_revision)
        elif resolved_revs:
            target_rev = max(resolved_revs)
        else:
            target_rev = 0
        moved = self.reproject_poses(updated, pose_revision=target_rev)
        self.as_of_ns = effective_as_of_ns
        return moved

    def to_combined_world_mesh(
        self,
        *,
        include_planes: bool = True,
        include_objects: bool = True,
    ) -> TriangleMesh:
        verts: list[np.ndarray] = []
        faces: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        offset = 0
        for ent in self.entities:
            is_plane = ent.entity_kind.startswith("plane_")
            if is_plane and not include_planes:
                continue
            if (not is_plane) and not include_objects:
                continue
            if ent.mesh_anchor.num_vertices == 0 or ent.mesh_anchor.num_faces == 0:
                continue
            vw = ent.world_vertices()
            verts.append(vw)
            faces.append(ent.mesh_anchor.faces + offset)
            colors.append(ent.mesh_anchor.colors_rgb)
            offset += len(vw)
        if not verts:
            return TriangleMesh(
                vertices=np.empty((0, 3), dtype=np.float64),
                faces=np.empty((0, 3), dtype=np.int32),
                colors_rgb=np.empty((0, 3), dtype=np.uint8),
            )
        return TriangleMesh(
            vertices=np.vstack(verts),
            faces=np.vstack(faces).astype(np.int32),
            colors_rgb=np.vstack(colors).astype(np.uint8),
        )

    def export_meshes(self, output_dir: str | Path) -> Path:
        """Export per-entity `.ply` and `.obj`/`.mtl` plus relative manifest."""
        root = Path(output_dir)
        root.mkdir(parents=True, exist_ok=True)
        manifest_entities: list[dict[str, Any]] = []
        for ent in self.entities:
            w_mesh = ent.world_mesh()
            w_nrm = ent.world_normals()
            ply_rel = f"meshes/{ent.entity_id}.ply"
            obj_rel = f"meshes/{ent.entity_id}.obj"
            write_ply_mesh(root / ply_rel, w_mesh)
            write_obj_and_mtl(
                root / obj_rel,
                w_mesh,
                normals=w_nrm,
                material_name=f"mat_{ent.entity_id}",
            )
            manifest_entities.append(
                {
                    "entity_id": ent.entity_id,
                    "entity_kind": ent.entity_kind,
                    "geometric_category": ent.geometric_category,
                    "submap_id": ent.submap_id,
                    "anchor_observation_id": ent.anchor_observation_id,
                    "pose_revision": ent.pose_revision,
                    "semantic_label": ent.semantic_label,
                    "reused_prototype_id": ent.reused_prototype_id,
                    "completion_mode": ent.completion_mode,
                    "num_vertices": w_mesh.num_vertices,
                    "num_faces": w_mesh.num_faces,
                    "ply_rel": ply_rel,
                    "obj_rel": obj_rel,
                }
            )
        manifest_path = root / "derived_meshes_manifest.json"
        atomic_write_json(
            manifest_path,
            {
                "schema": OFFLINE_RECON_MANIFEST_SCHEMA,
                "as_of_ns": self.as_of_ns,
                "pose_revision_cap": self.pose_revision_cap,
                "voxel_rebuild_count": self.voxel_rebuild_count,
                "reprojection_count": self.reprojection_count,
                "entities": manifest_entities,
            },
        )
        return manifest_path


def _match_causal_instance_metadata(
    obj: HybridObjectRecord,
    center_w: np.ndarray,
    prefix: Mapping[str, Any],
    ledger: CausalMemoryLedger,
) -> tuple[str | None, tuple[str, ...], tuple[float, ...] | None]:
    """Bind semantic label & appearance vector strictly from causal prefix instances."""
    obj_obs_set = set(obj.observation_ids) | {obj.anchor_observation_id}
    max_same_frame_dist = max(0.85, 0.75 * float(max(obj.obb_extent_lwh_m)) + 0.45)
    best_inst: dict[str, Any] | None = None
    best_score = -1.0
    for inst in prefix.get("instances", []):
        inst_obs = set(inst.get("observation_ids", ()))
        overlap = len(obj_obs_set & inst_obs)
        dist = float(np.linalg.norm(np.asarray(inst["world_center_xyz"], dtype=np.float64) - center_w))
        if overlap == 0 and dist > 0.65:
            continue
        if overlap > 0 and dist > max_same_frame_dist:
            continue
        score = float(overlap) * 2.0 + max(0.0, 1.0 - dist)
        if score > best_score:
            best_score = score
            best_inst = inst

    if best_inst is None:
        return None, (), None

    app_keys = tuple(str(k) for k in best_inst.get("appearance_keys", ()))
    vec: tuple[float, ...] | None = None
    for ak in app_keys:
        if ak in prefix.get("appearance_keys", ()):
            vec = ledger.get_appearance_vector(ak)
            if vec is not None:
                break
    return str(best_inst["label"]), app_keys, vec


def _resolve_obs_optical_extrinsic(
    obs_row: Mapping[str, Any],
    *,
    T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None,
    convention: str,
    camera_height_m: float,
    require_explicit_pinhole: bool = False,
) -> np.ndarray:
    oid = str(obs_row["observation_id"])
    ext_ver = str(obs_row.get("extrinsic_ver", "v1"))
    meta = obs_row.get("metadata") or {}
    if isinstance(T_body_cam_optical, Mapping):
        obs_T_bc = T_body_cam_optical[oid] if oid in T_body_cam_optical else T_body_cam_optical.get(ext_ver)
    elif T_body_cam_optical is not None:
        obs_T_bc = T_body_cam_optical
    elif meta.get("T_body_cam_optical") is not None:
        obs_T_bc = np.asarray(meta["T_body_cam_optical"], dtype=np.float64)
    elif convention == "robotics_zup":
        obs_T_bc = _robotics_zup_to_optical_extrinsic(camera_height_m)
    elif require_explicit_pinhole:
        raise ValueError(
            f"pinhole_optical export requires explicit T_body_cam_optical for {oid!r}"
        )
    else:
        obs_T_bc = np.eye(4, dtype=np.float64)
    return validate_rigid_pose(obs_T_bc)


def derive_connected_meshes_from_memory(
    ledger: CausalMemoryLedger,
    store: HybridSceneStore | None = None,
    *,
    as_of_ns: int | None = None,
    pose_revision: int | None = None,
    base_dir: str | Path | None = None,
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
    K: np.ndarray | Mapping[str, np.ndarray] | None = None,
    T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None = None,
    convention: str = "robotics_zup",
    stride: int = 4,
    config: ObjectMeshConfig | None = None,
    weld_tol_m: float = 1e-4,
    min_object_component_triangles: int = 4,
    min_planar_component_triangles: int = 2,
    min_component_fraction: float = 0.0,
) -> DerivedMeshScene:
    """Derive cleaned, consistently oriented connected meshes from a causal prefix snapshot."""
    cfg = config or ObjectMeshConfig()
    prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
    visible_obs_ids = {str(o["observation_id"]) for o in prefix["observations"]}

    obs_poses: dict[str, np.ndarray] = {}
    obs_cam_poses: dict[str, np.ndarray] = {}
    obs_revs: dict[str, int] = {}
    obs_submaps: dict[str, str] = {}
    for row in prefix["observations"]:
        oid = str(row["observation_id"])
        T_wo, rev_used = ledger.resolve_observation_world_pose(
            oid, pose_revision=pose_revision, as_of_ns=as_of_ns
        )
        obs_poses[oid] = T_wo
        obs_T_bc = _resolve_obs_optical_extrinsic(
            row,
            T_body_cam_optical=T_body_cam_optical,
            convention=convention,
            camera_height_m=camera_height_m,
            require_explicit_pinhole=False,
        )
        obs_cam_poses[oid] = T_wo @ obs_T_bc
        obs_revs[oid] = int(rev_used)
        obs_submaps[oid] = str(row["submap_id"])

    if store is None:
        active_store = HybridSceneStore.build_from_causal_ledger(
            ledger,
            as_of_ns=as_of_ns,
            pose_revision=pose_revision,
            hfov_deg=hfov_deg,
            camera_height_m=camera_height_m,
            K=K,
            T_body_cam_optical=T_body_cam_optical,
            convention=convention,
            stride=stride,
            config=cfg,
            base_dir=base_dir,
        )
    else:
        active_store = store

    residuals_by_parent: dict[str, DetailPointResidual] = {}
    for res in active_store.detail_residuals.values():
        if res.anchor_observation_id not in visible_obs_ids:
            continue
        if any(oid not in visible_obs_ids for oid in res.source_observation_ids):
            continue
        residuals_by_parent[res.parent_entity_id] = res

    entities: list[DerivedMeshEntity] = []

    # 1. Structural planar patches (strictly filtered to causal prefix observations)
    for patch in active_store.planar_patches:
        if patch.anchor_observation_id not in visible_obs_ids:
            continue
        parent_res = active_store.detail_residuals.get(f"res_{patch.plane_id}")
        if parent_res is not None and any(
            oid not in visible_obs_ids for oid in parent_res.source_observation_ids
        ):
            continue
        T_wa = obs_poses[patch.anchor_observation_id]
        rev_used = obs_revs[patch.anchor_observation_id]
        color_val = (175, 175, 170) if patch.plane_kind == "floor" else (210, 210, 215)
        raw_c = np.tile(np.array(color_val, dtype=np.uint8), (len(patch.vertices_anchor), 1))
        mesh_a, nrm_a, cstats = clean_and_orient_mesh(
            patch.vertices_anchor,
            patch.faces,
            raw_c,
            weld_tol_m=weld_tol_m,
            min_component_triangles=min_planar_component_triangles,
            reference_normal=patch.normal_anchor,
        )
        if mesh_a.num_faces == 0:
            continue
        cw = _to_world(mesh_a.vertices.mean(axis=0, keepdims=True), T_wa)[0]
        ext, _ = _compute_obb_xy(mesh_a.vertices)
        entities.append(
            DerivedMeshEntity(
                entity_id=patch.plane_id,
                entity_kind=f"plane_{patch.plane_kind}",
                geometric_category=patch.plane_kind,
                submap_id=obs_submaps[patch.anchor_observation_id],
                anchor_observation_id=patch.anchor_observation_id,
                pose_revision=rev_used,
                T_world_anchor=T_wa.copy(),
                mesh_anchor=mesh_a,
                normals_anchor=nrm_a,
                clean_stats=cstats,
                center_world_xyz=(float(cw[0]), float(cw[1]), float(cw[2])),
                obb_extent_lwh_m=(float(ext[0]), float(ext[1]), float(ext[2])),
                source_observation_ids=(patch.anchor_observation_id,),
                completion_mode="planar_quad",
            )
        )

    # 2. Foreground object meshes + residual-only objects
    for obj in active_store.objects:
        if obj.anchor_observation_id not in visible_obs_ids:
            continue
        if any(oid not in visible_obs_ids for oid in obj.observation_ids):
            continue
        if obj.residual_id and obj.residual_id in active_store.detail_residuals:
            res_check = active_store.detail_residuals[obj.residual_id]
            if any(oid not in visible_obs_ids for oid in res_check.source_observation_ids):
                continue

        # Guard against multi-submap stores baked at a higher per-submap revision than resolved causally
        used_obs_for_rev = obj.observation_ids or (obj.anchor_observation_id,)
        used_subs = {obs_submaps[oid] for oid in used_obs_for_rev if oid in obs_submaps}
        if len(used_subs) > 1:
            effective_store_rev = max(int(active_store.pose_revision), int(obj.pose_revision))
            for oid in used_obs_for_rev:
                if oid not in obs_submaps:
                    continue
                sm_id = obs_submaps[oid]
                resolved_rev = obs_revs[oid]
                store_sub_rev = ledger.resolve_submap_pose(sm_id, pose_revision=effective_store_rev)
                store_rev_val = int(store_sub_rev.pose_revision) if store_sub_rev is not None else 0
                if store_rev_val > resolved_rev:
                    raise ValueError(
                        f"object {obj.object_id!r} spans multiple submaps with submap {sm_id!r} "
                        f"baked at pose_revision={store_rev_val} > resolved causal revision {resolved_rev}"
                    )

        T_wa = obs_poses[obj.anchor_observation_id]
        T_aw = invert(T_wa)
        rev_used = obs_revs[obj.anchor_observation_id]

        # Camera optical centers observing this object, transformed into anchor frame
        used_obs = obj.observation_ids or (obj.anchor_observation_id,)
        cam_origins_anchor = [
            (T_aw @ obs_cam_poses[oid])[:3, 3] for oid in used_obs if oid in obs_cam_poses
        ]

        comp_mode = "surface_nets"
        v_raw = obj.mesh_vertices_anchor
        f_raw = obj.mesh_faces
        c_raw = obj.mesh_colors_rgb

        if len(f_raw) == 0 or len(v_raw) == 0:
            res_ent = residuals_by_parent.get(obj.object_id)
            if res_ent is None or len(res_ent.points_anchor) < 8:
                continue
            pts_a = res_ent.points_anchor
            cam_pts = np.vstack(cam_origins_anchor) if cam_origins_anchor else np.zeros((1, 3))
            vdirs = cam_pts.mean(axis=0, keepdims=True) - pts_a
            nrm_est = _estimate_oriented_normals(pts_a, vdirs, knn=cfg.normal_knn)
            rgb_est = np.full((len(pts_a), 3), 165, dtype=np.uint8)
            rebuilt = mesh_object_surface_nets(
                pts_a,
                nrm_est,
                rgb_est,
                voxel_m=cfg.mesh_voxel_m,
                max_grid_dim=cfg.mesh_max_grid_dim,
                trunc_voxels=cfg.mesh_trunc_voxels,
                smooth_iters=cfg.mesh_smooth_iters,
            )
            v_raw, f_raw, c_raw = rebuilt.vertices, rebuilt.faces, rebuilt.colors_rgb
            comp_mode = "residual_surface_nets"

        mesh_a, nrm_a, cstats = clean_and_orient_mesh(
            v_raw,
            f_raw,
            c_raw,
            weld_tol_m=weld_tol_m,
            min_component_triangles=min_object_component_triangles,
            min_component_fraction=min_component_fraction,
            camera_origins=cam_origins_anchor,
        )
        if mesh_a.num_faces == 0:
            continue

        cw = _to_world(mesh_a.vertices.mean(axis=0, keepdims=True), T_wa)[0]
        ext, _ = _compute_obb_xy(mesh_a.vertices)
        sem_label, app_keys, feat_vec = _match_causal_instance_metadata(obj, cw, prefix, ledger)
        entities.append(
            DerivedMeshEntity(
                entity_id=obj.object_id,
                entity_kind="object",
                geometric_category=obj.geometric_category,
                submap_id=obs_submaps[obj.anchor_observation_id],
                anchor_observation_id=obj.anchor_observation_id,
                pose_revision=rev_used,
                T_world_anchor=T_wa.copy(),
                mesh_anchor=mesh_a,
                normals_anchor=nrm_a,
                clean_stats=cstats,
                center_world_xyz=(float(cw[0]), float(cw[1]), float(cw[2])),
                obb_extent_lwh_m=(float(ext[0]), float(ext[1]), float(ext[2])),
                source_observation_ids=tuple(used_obs),
                semantic_label=sem_label,
                appearance_keys=app_keys,
                feature_vector=feat_vec,
                completion_mode=comp_mode,
            )
        )

    return DerivedMeshScene(
        entities=entities,
        as_of_ns=as_of_ns,
        pose_revision_cap=pose_revision,
        anchor_poses_world=obs_poses,
        raw_points_count=active_store.raw_points_count,
        voxel_rebuild_count=1,
    )
