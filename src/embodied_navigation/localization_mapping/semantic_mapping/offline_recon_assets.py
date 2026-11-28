"""Pure-CPU offline 3D connected-mesh derivation, completion, PBR/COLMAP export, and 2DGS comparison.

Strict offline bypass layer:
- Never modifies online SLAM or agent hot paths.
- Reads causal prefix snapshots ``(as_of_ns, pose_revision)`` from
  ``CausalMemoryLedger`` + ``HybridSceneStore`` with zero future leakage.
- Enforces single-GPU serial execution budgets (<= 14 GB for Hunyuan3D,
  <= 16 GB for 2DGS/PGSR) while providing deterministic pure-CPU fallbacks
  for tests without GPU or external weights.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry import quaternion_matrix, wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.pose_graph import invert

from .causal_memory import (
    CausalMemoryLedger,
    backproject_depth_16bit_to_points,
    load_depth_16bit_png,
)
from .core import validate_rigid_pose
from .hybrid_store import DetailPointResidual, HybridObjectRecord, HybridSceneStore, PlanarMeshPatch
from .object_mesh_memory import (
    ObjectMeshConfig,
    TriangleMesh,
    _compute_obb_xy,
    _estimate_oriented_normals,
    mesh_object_surface_nets,
    write_ply_mesh,
)
from .offline_recon_eval import (
    FreeSpaceRay,
    OfflineReconEvalReport,
    OfflineReconEvaluator,
    compute_free_space_intrusion,
    raycast_triangles_moller_trumbore,
    sample_mesh_surface_uniform,
)

OFFLINE_RECON_MANIFEST_SCHEMA = "embodied_navigation.offline_recon_assets.v1"
PROTOTYPE_LIBRARY_SCHEMA = "embodied_navigation.object_prototype_library.v1"
PBR_BUNDLE_SCHEMA = "embodied_navigation.pbr_asset_bundle.v1"
COLMAP_MANIFEST_SCHEMA = "embodied_navigation.colmap_export.v1"

HUNYUAN3D_VRAM_BUDGET_LIMIT_GB = 14.0
TWODGS_VRAM_BUDGET_LIMIT_GB = 16.0

_GPU_SERIAL_LOCK = threading.Lock()


def _to_world(points_local: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    return pts @ T_world_local[:3, :3].T + T_world_local[:3, 3]


def _to_local(points_world: np.ndarray, T_world_local: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float64)
    T_lw = invert(T_world_local)
    return pts @ T_lw[:3, :3].T + T_lw[:3, 3]


def _rot_z(yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _robotics_zup_to_optical_extrinsic(camera_height_m: float) -> np.ndarray:
    """Exact ``T_body_cam_optical`` matching ``backproject_depth_16bit_to_points(..., 'robotics_zup')``."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T[:3, 3] = np.array([0.0, 0.0, float(camera_height_m)], dtype=np.float64)
    return T


def _matrix_to_colmap_qvec_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 SO(3) rotation matrix to canonical unit ``[qw, qx, qy, qz]``."""
    quat_xyzw = Rotation.from_matrix(np.asarray(R, dtype=np.float64)).as_quat()
    qw, qx, qy, qz = float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    return (qw, qx, qy, qz)


def _assert_relative_path_text(rel: str | Path, name: str = "path") -> str:
    text = str(rel).replace("\\", "/")
    if not text or text.startswith("/") or (len(text) >= 2 and text[1] == ":"):
        raise ValueError(f"{name} must be a relative path without drive/root prefix: {rel!r}")
    if ".." in Path(text).parts:
        raise ValueError(f"{name} must not escape bundle root via '..': {rel!r}")
    return text


# ---------------------------------------------------------------------------
# 1. Connected Mesh Cleanup, Welding, Normal Orientation & OBJ/PLY Export
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. Object Prototype Library + Hunyuan3D Backend + Gravity-Locked Aligner
# ---------------------------------------------------------------------------


def _normalize_feature(vector: Sequence[float]) -> tuple[float, ...]:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("feature_vector must be non-empty and finite")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("feature_vector must have positive norm")
    return tuple(float(v) for v in (arr / norm))


def _canonical_extent_and_ratios(extent_lwh_m: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float]]:
    ext = np.asarray(extent_lwh_m, dtype=np.float64).reshape(3)
    if np.any(~np.isfinite(ext)) or np.any(ext <= 0.0):
        raise ValueError("extent_lwh_m must contain 3 finite positive values")
    horiz_major = max(float(ext[0]), float(ext[1]))
    horiz_minor = min(float(ext[0]), float(ext[1]))
    h = float(ext[2])
    return (horiz_major, horiz_minor, h), (horiz_minor / horiz_major, h / horiz_major)


@dataclass
class ObjectPrototype:
    prototype_id: str
    label: str
    feature_vector: tuple[float, ...]
    extent_lwh_m: tuple[float, float, float]
    aspect_ratios: tuple[float, float]
    mesh: TriangleMesh
    completion_backend: str
    source_observation_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrototypeMatch:
    prototype: ObjectPrototype
    visual_cosine_sim: float
    aspect_ratio_diff: float
    score: float


class ObjectPrototypeLibrary:
    """Deduplicating object prototype library keyed by visual embedding + aspect ratios."""

    def __init__(
        self,
        *,
        visual_sim_threshold: float = 0.88,
        max_aspect_ratio_diff: float = 0.30,
        require_same_label: bool = True,
    ) -> None:
        self.visual_sim_threshold = float(visual_sim_threshold)
        self.max_aspect_ratio_diff = float(max_aspect_ratio_diff)
        self.require_same_label = bool(require_same_label)
        self._prototypes: dict[str, ObjectPrototype] = {}

    def __len__(self) -> int:
        return len(self._prototypes)

    def register_prototype(
        self,
        *,
        prototype_id: str,
        label: str,
        feature_vector: Sequence[float],
        extent_lwh_m: Sequence[float],
        mesh: TriangleMesh,
        completion_backend: str = "cpu_fallback",
        source_observation_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> ObjectPrototype:
        norm_feat = _normalize_feature(feature_vector)
        canon_ext, ratios = _canonical_extent_and_ratios(extent_lwh_m)
        # Store canonical mesh centered at (0,0,0)
        verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        if len(verts) > 0:
            center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
            verts = verts - center
        centered_mesh = TriangleMesh(
            vertices=verts,
            faces=np.asarray(mesh.faces, dtype=np.int32).reshape(-1, 3).copy(),
            colors_rgb=np.asarray(mesh.colors_rgb, dtype=np.uint8).reshape(-1, 3).copy(),
        )
        proto = ObjectPrototype(
            prototype_id=str(prototype_id),
            label=str(label).strip() or "object",
            feature_vector=norm_feat,
            extent_lwh_m=canon_ext,
            aspect_ratios=ratios,
            mesh=centered_mesh,
            completion_backend=str(completion_backend),
            source_observation_id=str(source_observation_id),
            metadata=dict(metadata or {}),
        )
        self._prototypes[proto.prototype_id] = proto
        return proto

    def match_prototype(
        self,
        *,
        feature_vector: Sequence[float] | None,
        extent_lwh_m: Sequence[float],
        label: str | None = None,
    ) -> PrototypeMatch | None:
        if feature_vector is None or not self._prototypes:
            return None
        q_feat = np.asarray(_normalize_feature(feature_vector), dtype=np.float64)
        _, q_ratios = _canonical_extent_and_ratios(extent_lwh_m)
        q_label = str(label).strip().lower() if label else ""

        best: PrototypeMatch | None = None
        for proto in self._prototypes.values():
            if len(proto.feature_vector) != len(q_feat):
                continue
            if self.require_same_label and q_label and proto.label.lower() != q_label:
                continue
            p_feat = np.asarray(proto.feature_vector, dtype=np.float64)
            cos_sim = float(np.dot(q_feat, p_feat))
            if cos_sim < self.visual_sim_threshold:
                continue
            dw = abs(q_ratios[0] - proto.aspect_ratios[0]) / max(q_ratios[0], proto.aspect_ratios[0], 1e-4)
            dh = abs(q_ratios[1] - proto.aspect_ratios[1]) / max(q_ratios[1], proto.aspect_ratios[1], 1e-4)
            aspect_diff = max(dw, dh)
            if aspect_diff > self.max_aspect_ratio_diff:
                continue
            score = cos_sim - 0.35 * aspect_diff
            if best is None or score > best.score:
                best = PrototypeMatch(
                    prototype=proto,
                    visual_cosine_sim=round(cos_sim, 6),
                    aspect_ratio_diff=round(aspect_diff, 6),
                    score=round(score, 6),
                )
        return best

    def instantiate_prototype(
        self,
        prototype_id: str,
        *,
        target_extent_lwh_m: Sequence[float] | None = None,
    ) -> TriangleMesh:
        proto = self._prototypes.get(prototype_id)
        if proto is None:
            raise KeyError(f"unknown prototype_id: {prototype_id!r}")
        verts = proto.mesh.vertices.copy()
        if target_extent_lwh_m is not None and len(verts) > 0:
            tgt = np.asarray(target_extent_lwh_m, dtype=np.float64).reshape(3)
            span = np.maximum(verts.max(axis=0) - verts.min(axis=0), 1e-4)
            # Match sorted horizontal axes proportionally before yaw optimization
            sx = max(0.1, float(tgt[0]) / float(span[0]))
            sy = max(0.1, float(tgt[1]) / float(span[1]))
            sz = max(0.1, float(tgt[2]) / float(span[2]))
            verts = verts * np.array([sx, sy, sz], dtype=np.float64)[None, :]
        return TriangleMesh(
            vertices=verts,
            faces=proto.mesh.faces.copy(),
            colors_rgb=proto.mesh.colors_rgb.copy(),
        )

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        entries: list[dict[str, Any]] = []
        for pid, proto in sorted(self._prototypes.items()):
            vk, fk, ck = f"{pid}__v", f"{pid}__f", f"{pid}__c"
            arrays[vk] = proto.mesh.vertices
            arrays[fk] = proto.mesh.faces
            arrays[ck] = proto.mesh.colors_rgb
            entries.append(
                {
                    "prototype_id": proto.prototype_id,
                    "label": proto.label,
                    "feature_vector": list(proto.feature_vector),
                    "extent_lwh_m": list(proto.extent_lwh_m),
                    "aspect_ratios": list(proto.aspect_ratios),
                    "completion_backend": proto.completion_backend,
                    "source_observation_id": proto.source_observation_id,
                    "metadata": proto.metadata,
                    "v_key": vk,
                    "f_key": fk,
                    "c_key": ck,
                }
            )
        npz_name = "prototypes_geom.npz"
        np.savez_compressed(root / npz_name, **arrays)
        manifest_path = root / "prototype_library.json"
        atomic_write_json(
            manifest_path,
            {
                "schema": PROTOTYPE_LIBRARY_SCHEMA,
                "visual_sim_threshold": self.visual_sim_threshold,
                "max_aspect_ratio_diff": self.max_aspect_ratio_diff,
                "require_same_label": self.require_same_label,
                "geometry_file": npz_name,
                "prototypes": entries,
            },
        )
        return manifest_path

    @classmethod
    def load(cls, directory: str | Path) -> "ObjectPrototypeLibrary":
        root = Path(directory).resolve()
        manifest = json.loads((root / "prototype_library.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != PROTOTYPE_LIBRARY_SCHEMA:
            raise ValueError(f"unsupported prototype library schema: {manifest.get('schema')!r}")
        lib = cls(
            visual_sim_threshold=float(manifest.get("visual_sim_threshold", 0.88)),
            max_aspect_ratio_diff=float(manifest.get("max_aspect_ratio_diff", 0.30)),
            require_same_label=bool(manifest.get("require_same_label", True)),
        )
        geom_path = (root / _assert_relative_path_text(manifest["geometry_file"], "geometry_file")).resolve()
        if not geom_path.is_relative_to(root):
            raise ValueError("geometry_file escapes prototype library directory")
        with np.load(geom_path, allow_pickle=False) as arrays:
            for item in manifest.get("prototypes", []):
                mesh = TriangleMesh(
                    vertices=np.asarray(arrays[item["v_key"]], dtype=np.float64),
                    faces=np.asarray(arrays[item["f_key"]], dtype=np.int32),
                    colors_rgb=np.asarray(arrays[item["c_key"]], dtype=np.uint8),
                )
                lib.register_prototype(
                    prototype_id=str(item["prototype_id"]),
                    label=str(item["label"]),
                    feature_vector=item["feature_vector"],
                    extent_lwh_m=item["extent_lwh_m"],
                    mesh=mesh,
                    completion_backend=str(item.get("completion_backend", "cpu_fallback")),
                    source_observation_id=str(item.get("source_observation_id", "")),
                    metadata=dict(item.get("metadata") or {}),
                )
        return lib


@dataclass(frozen=True)
class CompletionResult:
    canonical_mesh: TriangleMesh
    init_center_world: tuple[float, float, float]
    init_yaw_rad: float
    estimated_extent_lwh_m: tuple[float, float, float]
    backend_name: str
    protocol: dict[str, Any]
    elapsed_s: float


def _parse_obj_mesh_simple(obj_path: Path) -> TriangleMesh:
    verts: list[list[float]] = []
    colors: list[list[int]] = []
    faces: list[list[int]] = []
    for raw in obj_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(parts) >= 7:
                colors.append(
                    [
                        int(round(max(0.0, min(1.0, float(parts[4]))) * 255.0)),
                        int(round(max(0.0, min(1.0, float(parts[5]))) * 255.0)),
                        int(round(max(0.0, min(1.0, float(parts[6]))) * 255.0)),
                    ]
                )
            else:
                colors.append([165, 165, 165])
        elif parts[0] == "f" and len(parts) >= 4:
            idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return TriangleMesh(
        vertices=np.asarray(verts, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        colors_rgb=np.asarray(colors, dtype=np.uint8).reshape(-1, 3),
    )


class Hunyuan3DCompletionBackend:
    """Offline single-GPU serial Hunyuan3D completion adapter with pure-CPU symmetry fallback."""

    def __init__(
        self,
        *,
        mode: str = "cpu_fallback",
        vram_budget_gb: float = 12.0,
        serial_only: bool = True,
        cli_template: Sequence[str] | None = None,
        timeout_s: float = 120.0,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        if mode not in ("cpu_fallback", "external_cli"):
            raise ValueError(f"unsupported completion mode: {mode!r}")
        budget = float(vram_budget_gb)
        if not math.isfinite(budget) or budget <= 0.0 or budget > HUNYUAN3D_VRAM_BUDGET_LIMIT_GB:
            raise ValueError(
                f"vram_budget_gb must be in (0, {HUNYUAN3D_VRAM_BUDGET_LIMIT_GB}], got {vram_budget_gb}"
            )
        if not serial_only:
            raise ValueError("Hunyuan3D completion requires serial_only=True to avoid GPU contention")
        if mode == "external_cli" and not cli_template:
            raise ValueError("cli_template is required when mode='external_cli'")
        self.mode = mode
        self.vram_budget_gb = budget
        self.serial_only = True
        self.cli_template = tuple(str(t) for t in (cli_template or ()))
        self.timeout_s = float(timeout_s)
        self._subprocess_runner = subprocess_runner or subprocess.run
        self.call_count = 0

    def execution_protocol(self) -> dict[str, Any]:
        return {
            "backend": "hunyuan3d" if self.mode == "external_cli" else "cpu_symmetry_fallback",
            "mode": self.mode,
            "vram_budget_gb": self.vram_budget_gb,
            "vram_limit_gb": HUNYUAN3D_VRAM_BUDGET_LIMIT_GB,
            "serial_only": self.serial_only,
            "forbid_concurrent_gpu_jobs": ["online_sim", "2dgs", "pgsr"],
        }

    def _cpu_complete(
        self,
        observed_points_world: np.ndarray,
        observed_colors_rgb: np.ndarray | None,
        *,
        expected_extent_lwh_m: Sequence[float] | None = None,
        camera_origin_world: Sequence[float] | None = None,
    ) -> CompletionResult:
        t0 = time.perf_counter()
        pts = np.asarray(observed_points_world, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 4:
            raise ValueError("observed_points_world requires at least 4 points for completion")
        cols = (
            np.asarray(observed_colors_rgb, dtype=np.uint8).reshape(-1, 3)
            if observed_colors_rgb is not None and len(observed_colors_rgb) == len(pts)
            else np.full((len(pts), 3), 165, dtype=np.uint8)
        )

        span_raw, yaw_init = _compute_obb_xy(pts)
        R_z_inv = _rot_z(-yaw_init)
        pts_mean = pts.mean(axis=0)
        pts_rot = (pts - pts_mean) @ R_z_inv.T

        pmin = pts_rot.min(axis=0)
        pmax = pts_rot.max(axis=0)
        obs_span = pmax - pmin

        if expected_extent_lwh_m is not None:
            exp = np.asarray(expected_extent_lwh_m, dtype=np.float64).reshape(3)
            target_span = np.maximum(obs_span, np.maximum(exp, 0.25))
        else:
            # Infer missing depth on thin partial scans while keeping vertical Z
            min_horiz = max(0.35, 0.55 * float(max(obs_span[0], obs_span[1])))
            target_span = np.array(
                [
                    max(float(obs_span[0]), min_horiz),
                    max(float(obs_span[1]), min_horiz),
                    max(float(obs_span[2]), 0.25),
                ],
                dtype=np.float64,
            )

        # Shift center away from observed camera when front-only scan is thinner than target_span
        box_center_rot = 0.5 * (pmin + pmax)
        if camera_origin_world is not None:
            cam_rot = (np.asarray(camera_origin_world, dtype=np.float64).reshape(3) - pts_mean) @ R_z_inv.T
            for ax in (0, 1):
                deficit = max(0.0, float(target_span[ax] - obs_span[ax]))
                if deficit > 1e-4:
                    away_dir = 1.0 if box_center_rot[ax] >= cam_rot[ax] else -1.0
                    box_center_rot[ax] += 0.5 * away_dir * deficit

        local_pts = pts_rot - box_center_rot[None, :]
        # Mirror across X and Y symmetry planes around completed center to synthesize occluded back
        pts_mx = local_pts.copy()
        pts_mx[:, 0] *= -1.0
        pts_my = local_pts.copy()
        pts_my[:, 1] *= -1.0
        pts_mxy = local_pts.copy()
        pts_mxy[:, 0] *= -1.0
        pts_mxy[:, 1] *= -1.0
        completed_pts = np.vstack([local_pts, pts_mx, pts_my, pts_mxy])
        completed_cols = np.vstack([cols, cols, cols, cols])

        # Outward normals from local origin (object center)
        norms = np.linalg.norm(completed_pts, axis=1, keepdims=True)
        outward_nrm = np.divide(completed_pts, np.maximum(norms, 1e-6))

        voxel_m = max(0.04, float(target_span.max()) / 12.0)
        raw_mesh = mesh_object_surface_nets(
            completed_pts,
            outward_nrm,
            completed_cols,
            voxel_m=voxel_m,
            max_grid_dim=18,
            trunc_voxels=2.4,
            smooth_iters=2,
        )
        if raw_mesh.num_faces == 0:
            # Deterministic watertight cuboid envelope fallback for extremely sparse inputs
            hx, hy, hz = 0.5 * target_span
            box_v = np.array(
                [
                    [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                    [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
                ],
                dtype=np.float64,
            )
            box_f = np.array(
                [
                    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                    [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
                ],
                dtype=np.int32,
            )
            mean_rgb = np.median(cols, axis=0).astype(np.uint8)
            box_c = np.tile(mean_rgb, (8, 1))
            raw_mesh = TriangleMesh(vertices=box_v, faces=box_f, colors_rgb=box_c)

        cleaned_mesh, _, _ = clean_and_orient_mesh(
            raw_mesh.vertices,
            raw_mesh.faces,
            raw_mesh.colors_rgb,
            weld_tol_m=1e-4,
            min_component_triangles=4,
        )
        # Re-center canonical mesh cleanly around its bounding center
        if cleaned_mesh.num_vertices > 0:
            c_mid = 0.5 * (cleaned_mesh.vertices.min(axis=0) + cleaned_mesh.vertices.max(axis=0))
            cleaned_mesh = TriangleMesh(
                vertices=cleaned_mesh.vertices - c_mid[None, :],
                faces=cleaned_mesh.faces,
                colors_rgb=cleaned_mesh.colors_rgb,
            )
            box_center_rot = box_center_rot + c_mid

        center_world = pts_mean + (_rot_z(yaw_init) @ box_center_rot)
        final_span = (
            cleaned_mesh.vertices.max(axis=0) - cleaned_mesh.vertices.min(axis=0)
            if cleaned_mesh.num_vertices > 0
            else target_span
        )
        return CompletionResult(
            canonical_mesh=cleaned_mesh,
            init_center_world=(float(center_world[0]), float(center_world[1]), float(center_world[2])),
            init_yaw_rad=float(wrap_angle(yaw_init)),
            estimated_extent_lwh_m=(float(final_span[0]), float(final_span[1]), float(final_span[2])),
            backend_name="cpu_symmetry_fallback",
            protocol=self.execution_protocol(),
            elapsed_s=round(time.perf_counter() - t0, 6),
        )

    def complete(
        self,
        *,
        observed_points_world: np.ndarray,
        observed_colors_rgb: np.ndarray | None = None,
        expected_extent_lwh_m: Sequence[float] | None = None,
        camera_origin_world: Sequence[float] | None = None,
        image_path: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> CompletionResult:
        """Run serialized offline completion (external CLI or CPU symmetry fallback)."""
        with _GPU_SERIAL_LOCK:
            self.call_count += 1
            if self.mode == "cpu_fallback":
                return self._cpu_complete(
                    observed_points_world,
                    observed_colors_rgb,
                    expected_extent_lwh_m=expected_extent_lwh_m,
                    camera_origin_world=camera_origin_world,
                )

            t0 = time.perf_counter()
            if work_dir is None:
                raise ValueError("work_dir is required for mode='external_cli'")
            wdir = Path(work_dir)
            wdir.mkdir(parents=True, exist_ok=True)
            out_obj = wdir / "hunyuan3d_output.obj"
            cmd = [
                tok.format(
                    image=str(image_path or ""),
                    output_obj=str(out_obj),
                    vram_budget_gb=str(self.vram_budget_gb),
                )
                for tok in self.cli_template
            ]
            res = self._subprocess_runner(cmd, check=True, timeout=self.timeout_s, capture_output=True, text=True)
            _ = res
            mesh = _parse_obj_mesh_simple(out_obj)
            cleaned, _, _ = clean_and_orient_mesh(mesh.vertices, mesh.faces, mesh.colors_rgb)
            pts = np.asarray(observed_points_world, dtype=np.float64).reshape(-1, 3)
            _, yaw_init = _compute_obb_xy(pts) if len(pts) >= 3 else (np.ones(3), 0.0)
            cw = pts.mean(axis=0) if len(pts) > 0 else np.zeros(3)
            span = (
                cleaned.vertices.max(axis=0) - cleaned.vertices.min(axis=0)
                if cleaned.num_vertices > 0
                else np.ones(3)
            )
            return CompletionResult(
                canonical_mesh=cleaned,
                init_center_world=(float(cw[0]), float(cw[1]), float(cw[2])),
                init_yaw_rad=float(wrap_angle(yaw_init)),
                estimated_extent_lwh_m=(float(span[0]), float(span[1]), float(span[2])),
                backend_name="hunyuan3d_cli",
                protocol={**self.execution_protocol(), "command": cmd},
                elapsed_s=round(time.perf_counter() - t0, 6),
            )


@dataclass(frozen=True)
class GravityLockedAlignmentResult:
    aligned_mesh: TriangleMesh
    translation_xyz: tuple[float, float, float]
    yaw_rad: float
    scale_xyz: tuple[float, float, float]
    T_world_canonical: np.ndarray  # rigid SE(3) with roll=0, pitch=0
    initial_loss: float
    final_loss: float
    initial_surface_rmse_m: float
    final_surface_rmse_m: float
    initial_intrusion_rate: float
    final_intrusion_rate: float
    iterations: int


class GravityLockedSurfaceAligner:
    """Gravity-Z-locked 4-DoF (tx, ty, tz, yaw) + 3-scale (sx, sy, sz) surface & free-space aligner."""

    def __init__(
        self,
        *,
        surface_weight: float = 1.0,
        visible_reverse_weight: float = 0.8,
        free_space_weight: float = 2.5,
        free_space_depth_weight: float = 4.0,
        scale_reg_weight: float = 0.05,
        surface_sample_count: int = 320,
        scale_bounds: tuple[float, float] = (0.25, 3.0),
        max_iter: int = 200,
    ) -> None:
        self.surface_weight = float(surface_weight)
        self.visible_reverse_weight = float(visible_reverse_weight)
        self.free_space_weight = float(free_space_weight)
        self.free_space_depth_weight = float(free_space_depth_weight)
        self.scale_reg_weight = float(scale_reg_weight)
        self.surface_sample_count = int(surface_sample_count)
        self.scale_bounds = (float(scale_bounds[0]), float(scale_bounds[1]))
        self.max_iter = int(max_iter)

    def _transform_points(
        self,
        pts_local: np.ndarray,
        tx: float,
        ty: float,
        tz: float,
        yaw: float,
        sx: float,
        sy: float,
        sz: float,
    ) -> np.ndarray:
        scaled = pts_local * np.array([sx, sy, sz], dtype=np.float64)[None, :]
        Rz = _rot_z(yaw)
        return scaled @ Rz.T + np.array([tx, ty, tz], dtype=np.float64)[None, :]

    @staticmethod
    def _sample_surface_with_normals(
        vertices: np.ndarray,
        faces: np.ndarray,
        num_samples: int,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(cross, axis=1)
        valid = area2 > 1e-12
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        v0, v1, v2 = v0[valid], v1[valid], v2[valid]
        fn = cross[valid] / area2[valid][:, None]
        probs = area2[valid] / float(area2[valid].sum())
        rng = np.random.default_rng(int(seed))
        tri_idx = rng.choice(len(v0), size=int(num_samples), replace=True, p=probs)
        r1 = rng.random(int(num_samples))
        r2 = rng.random(int(num_samples))
        sr1 = np.sqrt(r1)
        pts = (
            (1.0 - sr1)[:, None] * v0[tri_idx]
            + (sr1 * (1.0 - r2))[:, None] * v1[tri_idx]
            + (sr1 * r2)[:, None] * v2[tri_idx]
        )
        return pts, fn[tri_idx]

    def align(
        self,
        *,
        canonical_mesh: TriangleMesh,
        measured_points_world: np.ndarray,
        free_space_rays: Sequence[FreeSpaceRay] = (),
        init_center_world: Sequence[float] | None = None,
        init_yaw_rad: float | None = None,
        init_scale_xyz: Sequence[float] | None = None,
    ) -> GravityLockedAlignmentResult:
        q_pts = np.asarray(measured_points_world, dtype=np.float64).reshape(-1, 3)
        if len(q_pts) == 0 or canonical_mesh.num_vertices == 0 or canonical_mesh.num_faces == 0:
            raise ValueError("canonical_mesh and measured_points_world must be non-empty")

        c_verts = np.asarray(canonical_mesh.vertices, dtype=np.float64).reshape(-1, 3)
        c_faces = np.asarray(canonical_mesh.faces, dtype=np.int32).reshape(-1, 3)
        surf_samples, surf_normals = self._sample_surface_with_normals(
            c_verts, c_faces, self.surface_sample_count, seed=42
        )
        q_tree = cKDTree(q_pts)

        # Precompute free-space ray tensors once for fast objective evaluation
        ray_origins: list[np.ndarray] = []
        ray_dirs: list[np.ndarray] = []
        ray_min_t: list[float] = []
        ray_max_t: list[float] = []
        for r in free_space_rays:
            d_vec, dist = r.direction_and_range
            t_free = dist - float(r.surface_margin_m)
            t_start = float(r.start_skip_m)
            if t_free > t_start + 1e-6:
                ray_origins.append(np.asarray(r.origin_world, dtype=np.float64).reshape(3))
                ray_dirs.append(d_vec)
                ray_min_t.append(t_start)
                ray_max_t.append(t_free)
        has_rays = len(ray_origins) > 0
        if has_rays:
            ro_arr = np.vstack(ray_origins)
            rd_arr = np.vstack(ray_dirs)
            rmin_arr = np.asarray(ray_min_t, dtype=np.float64)
            rmax_arr = np.asarray(ray_max_t, dtype=np.float64)
            mean_cam_origin = ro_arr.mean(axis=0)
        else:
            ro_arr = rd_arr = np.empty((0, 3), dtype=np.float64)
            rmin_arr = rmax_arr = np.empty(0, dtype=np.float64)
            mean_cam_origin = None

        if init_center_world is None:
            c0 = q_pts.mean(axis=0)
        else:
            c0 = np.asarray(init_center_world, dtype=np.float64).reshape(3)
        if init_yaw_rad is None:
            _, yaw0 = _compute_obb_xy(q_pts) if len(q_pts) >= 3 else (np.ones(3), 0.0)
        else:
            yaw0 = float(init_yaw_rad)
        if init_scale_xyz is None:
            c_span = np.maximum(c_verts.max(axis=0) - c_verts.min(axis=0), 1e-3)
            q_span = np.maximum(q_pts.max(axis=0) - q_pts.min(axis=0), 1e-3)
            s_guess = np.clip(q_span / c_span, self.scale_bounds[0], self.scale_bounds[1])
            s0 = np.array([s_guess[0], s_guess[1], s_guess[2]], dtype=np.float64)
        else:
            s0 = np.clip(
                np.asarray(init_scale_xyz, dtype=np.float64).reshape(3),
                self.scale_bounds[0],
                self.scale_bounds[1],
            )
        # Regularize toward canonical unit scale (or slight prior) rather than a perturbed initial scale
        s_reg_ref = np.ones(3, dtype=np.float64)
        log_s_ref = np.log(s_reg_ref)
        log_s0 = np.log(s0)
        log_lo, log_hi = math.log(self.scale_bounds[0]), math.log(self.scale_bounds[1])

        def _eval_terms(params: np.ndarray) -> tuple[float, float, float]:
            tx, ty, tz, yaw, lsx, lsy, lsz = [float(x) for x in params]
            sx = math.exp(max(log_lo, min(log_hi, lsx)))
            sy = math.exp(max(log_lo, min(log_hi, lsy)))
            sz = math.exp(max(log_lo, min(log_hi, lsz)))

            # 1. Surface point-to-mesh distance (measured points -> transformed surface)
            p_world = self._transform_points(surf_samples, tx, ty, tz, yaw, sx, sy, sz)
            tree = cKDTree(p_world)
            dists, _ = tree.query(q_pts, k=1)
            surf_mse = float(np.mean(dists * dists))
            surf_rmse = math.sqrt(surf_mse)

            # 2. Visible-side reverse Chamfer: penalize front-facing mesh samples protruding beyond Q
            rev_mse = 0.0
            if mean_cam_origin is not None and len(surf_normals) > 0:
                Rz = _rot_z(yaw)
                inv_s = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64)
                n_world = (surf_normals * inv_s[None, :]) @ Rz.T
                nn = np.linalg.norm(n_world, axis=1, keepdims=True)
                n_world = np.divide(n_world, np.maximum(nn, 1e-9))
                vis_mask = np.einsum("ij,ij->i", n_world, mean_cam_origin[None, :] - p_world) > 0.15
                if np.any(vis_mask):
                    rev_d, _ = q_tree.query(p_world[vis_mask], k=1)
                    rev_mse = float(np.mean(rev_d * rev_d))

            # 3. Free-space ray intrusion via exact Moller-Trumbore intersection
            intrusion_rate = 0.0
            intrusion_penalty = 0.0
            if has_rays:
                v_world = self._transform_points(c_verts, tx, ty, tz, yaw, sx, sy, sz)
                hit_mask, first_t = raycast_triangles_moller_trumbore(
                    ro_arr, rd_arr, v_world, c_faces, min_t=rmin_arr, max_t=rmax_arr
                )
                n_hit = int(np.count_nonzero(hit_mask))
                if n_hit > 0:
                    intrusion_rate = float(n_hit) / float(len(ro_arr))
                    depths = np.maximum(0.0, rmax_arr[hit_mask] - first_t[hit_mask])
                    intrusion_penalty = (
                        intrusion_rate
                        + self.free_space_depth_weight * float(np.mean(depths * depths))
                    )

            reg = (
                (lsx - log_s_ref[0]) ** 2
                + (lsy - log_s_ref[1]) ** 2
                + (lsz - log_s_ref[2]) ** 2
            )
            loss = (
                self.surface_weight * surf_mse
                + self.visible_reverse_weight * rev_mse
                + self.free_space_weight * intrusion_penalty
                + self.scale_reg_weight * reg
            )
            return loss, surf_rmse, intrusion_rate

        x0 = np.array(
            [c0[0], c0[1], c0[2], yaw0, log_s0[0], log_s0[1], log_s0[2]], dtype=np.float64
        )
        init_loss, init_rmse, init_intr = _eval_terms(x0)

        # Coarse multi-yaw screening (0, +90, -90, 180 deg) to avoid local symmetry traps
        candidates: list[tuple[float, np.ndarray]] = [(init_loss, x0)]
        for delta_yaw in (0.5 * math.pi, -0.5 * math.pi, math.pi):
            xc = x0.copy()
            xc[3] = wrap_angle(yaw0 + delta_yaw)
            lc, _, _ = _eval_terms(xc)
            candidates.append((lc, xc))
        candidates.sort(key=lambda item: item[0])

        best_x = candidates[0][1]
        best_loss = candidates[0][0]
        total_iters = 0
        for _, seed_x in candidates[:2]:
            res = minimize(
                lambda p: _eval_terms(p)[0],
                seed_x,
                method="Powell",
                options={"maxiter": self.max_iter, "ftol": 1e-5, "xtol": 1e-4},
            )
            total_iters += int(getattr(res, "nit", 0))
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_x = np.asarray(res.x, dtype=np.float64)

        tx, ty, tz, yaw, lsx, lsy, lsz = [float(v) for v in best_x]
        yaw = float(wrap_angle(yaw))
        sx = math.exp(max(log_lo, min(log_hi, lsx)))
        sy = math.exp(max(log_lo, min(log_hi, lsy)))
        sz = math.exp(max(log_lo, min(log_hi, lsz)))

        final_loss, final_rmse, final_intr = _eval_terms(
            np.array([tx, ty, tz, yaw, math.log(sx), math.log(sy), math.log(sz)], dtype=np.float64)
        )
        aligned_v = self._transform_points(c_verts, tx, ty, tz, yaw, sx, sy, sz)
        aligned_mesh = TriangleMesh(
            vertices=aligned_v,
            faces=c_faces.copy(),
            colors_rgb=canonical_mesh.colors_rgb.copy(),
        )
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = _rot_z(yaw)
        T_wc[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)

        return GravityLockedAlignmentResult(
            aligned_mesh=aligned_mesh,
            translation_xyz=(round(tx, 6), round(ty, 6), round(tz, 6)),
            yaw_rad=round(yaw, 6),
            scale_xyz=(round(sx, 6), round(sy, 6), round(sz, 6)),
            T_world_canonical=T_wc,
            initial_loss=round(init_loss, 6),
            final_loss=round(final_loss, 6),
            initial_surface_rmse_m=round(init_rmse, 6),
            final_surface_rmse_m=round(final_rmse, 6),
            initial_intrusion_rate=round(init_intr, 6),
            final_intrusion_rate=round(final_intr, 6),
            iterations=total_iters,
        )


# ---------------------------------------------------------------------------
# 3. PBR Asset Bundle Export (OBJ/MTL + Textures + USDA) & COLMAP / 2DGS
# ---------------------------------------------------------------------------


def _compute_box_uvs(vertices: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Deterministic triplanar-style UV coordinates in [0.02, 0.98]^2 for texture baking."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(v) == 0:
        return np.empty((0, 2), dtype=np.float64)
    vmin = v.min(axis=0)
    span = np.maximum(v.max(axis=0) - vmin, 1e-4)
    vn = (v - vmin[None, :]) / span[None, :]
    abs_n = np.abs(normals)
    dom = np.argmax(abs_n, axis=1)
    uv = np.empty((len(v), 2), dtype=np.float64)
    # Project onto dominant orthogonal axes and tile into 3 horizontal strips to avoid overlap
    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2
    uv[m0, 0] = 0.02 + 0.30 * vn[m0, 1]
    uv[m0, 1] = 0.04 + 0.92 * vn[m0, 2]
    uv[m1, 0] = 0.35 + 0.30 * vn[m1, 0]
    uv[m1, 1] = 0.04 + 0.92 * vn[m1, 2]
    uv[m2, 0] = 0.68 + 0.30 * vn[m2, 0]
    uv[m2, 1] = 0.04 + 0.92 * vn[m2, 1]
    return np.clip(uv, 0.01, 0.99)


def _rasterize_albedo_texture(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors_rgb: np.ndarray,
    *,
    size: int = 64,
) -> np.ndarray:
    """Bake vertex colors onto a UV albedo image using barycentric triangle rasterization."""
    c = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
    fill = np.median(c, axis=0).astype(np.uint8) if len(c) > 0 else np.array([165, 165, 165], dtype=np.uint8)
    img = np.tile(fill, (size, size, 1))
    if len(uvs) == 0 or len(faces) == 0:
        return img
    px_coords = np.column_stack([uvs[:, 0] * (size - 1), (1.0 - uvs[:, 1]) * (size - 1)])
    for tri in faces:
        p0, p1, p2 = px_coords[tri[0]], px_coords[tri[1]], px_coords[tri[2]]
        c0, c1, c2 = c[tri[0]].astype(np.float64), c[tri[1]].astype(np.float64), c[tri[2]].astype(np.float64)
        xmin = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        xmax = min(size - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        ymin = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        ymax = min(size - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            continue
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denom
                w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denom
                w2 = 1.0 - w0 - w1
                if w0 >= -0.05 and w1 >= -0.05 and w2 >= -0.05:
                    rgb = np.clip(w0 * c0 + w1 * c1 + w2 * c2, 0.0, 255.0).astype(np.uint8)
                    img[py, px] = rgb
    return img


def _write_entity_usda(
    usda_path: Path,
    *,
    prim_name: str,
    mesh: TriangleMesh,
    normals: np.ndarray,
    uvs: np.ndarray,
    roughness_scalar: float,
    metallic_scalar: float,
) -> None:
    """Emit a lightweight, valid Z-up `.usda` mesh + UsdPreviewSurface with relative texture paths."""
    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int32).reshape(-1, 3)
    pts_str = ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in v)
    nrm_str = ", ".join(f"({n[0]:.5f}, {n[1]:.5f}, {n[2]:.5f})" for n in normals)
    uv_str = ", ".join(f"({uv[0]:.5f}, {uv[1]:.5f})" for uv in uvs)
    counts_str = ", ".join(["3"] * len(f))
    idx_str = ", ".join(f"{int(t[0])}, {int(t[1])}, {int(t[2])}" for t in f)

    safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in prim_name)
    if not safe_name or safe_name[0].isdigit():
        safe_name = f"asset_{safe_name}"

    content = f"""#usda 1.0
(
    defaultPrim = "{safe_name}"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "{safe_name}"
{{
    def Mesh "mesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </{safe_name}/Looks/PBRMaterial>
        int[] faceVertexCounts = [{counts_str}]
        int[] faceVertexIndices = [{idx_str}]
        point3f[] points = [{pts_str}]
        normal3f[] normals = [{nrm_str}] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [{uv_str}] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}

    def Scope "Looks"
    {{
        def Material "PBRMaterial"
        {{
            token outputs:surface.connect = </{safe_name}/Looks/PBRMaterial/PreviewSurface.outputs:surface>

            def Shader "PreviewSurface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </{safe_name}/Looks/PBRMaterial/AlbedoTex.outputs:rgb>
                float inputs:roughness = {float(roughness_scalar):.4f}
                float inputs:roughness.connect = </{safe_name}/Looks/PBRMaterial/RoughnessTex.outputs:r>
                float inputs:metallic = {float(metallic_scalar):.4f}
                float inputs:metallic.connect = </{safe_name}/Looks/PBRMaterial/MetallicTex.outputs:r>
                normal3f inputs:normal.connect = </{safe_name}/Looks/PBRMaterial/NormalTex.outputs:rgb>
                token outputs:surface
            }}

            def Shader "STReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}

            def Shader "AlbedoTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/albedo.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                color3f outputs:rgb
            }}

            def Shader "RoughnessTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/roughness.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                float outputs:r
            }}

            def Shader "MetallicTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/metallic.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                float outputs:r
            }}

            def Shader "NormalTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/normal.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                normal3f outputs:rgb
            }}
        }}
    }}
}}
"""
    usda_path.write_text(content, encoding="utf-8")


def export_pbr_asset_bundle(
    scene: DerivedMeshScene,
    output_dir: str | Path,
    *,
    texture_size: int = 64,
    default_roughness: float = 0.78,
    default_metallic: float = 0.0,
) -> Path:
    """Export relative-path PBR asset bundle (OBJ+MTL+textures+USDA) for Blender/UE5/Isaac Sim."""
    from PIL import Image

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    asset_entries: list[dict[str, Any]] = []
    scene_refs: list[str] = []

    for ent in scene.entities:
        if ent.mesh_anchor.num_faces == 0 or ent.mesh_anchor.num_vertices == 0:
            continue
        w_mesh = ent.world_mesh()
        w_nrm = ent.world_normals()
        uvs = _compute_box_uvs(w_mesh.vertices, w_nrm)

        ent_rel_dir = _assert_relative_path_text(f"assets/{ent.entity_id}", "entity_dir")
        ent_dir = root / ent_rel_dir
        tex_dir = ent_dir / "textures"
        tex_dir.mkdir(parents=True, exist_ok=True)

        rough_val = 0.86 if ent.entity_kind.startswith("plane_") else float(default_roughness)
        metal_val = float(default_metallic)

        albedo_img = _rasterize_albedo_texture(uvs, w_mesh.faces, w_mesh.colors_rgb, size=int(texture_size))
        rough_img = np.full((int(texture_size), int(texture_size)), int(round(rough_val * 255.0)), dtype=np.uint8)
        metal_img = np.full((int(texture_size), int(texture_size)), int(round(metal_val * 255.0)), dtype=np.uint8)
        normal_img = np.tile(np.array([128, 128, 255], dtype=np.uint8), (int(texture_size), int(texture_size), 1))

        Image.fromarray(albedo_img, mode="RGB").save(tex_dir / "albedo.png")
        Image.fromarray(rough_img, mode="L").save(tex_dir / "roughness.png")
        Image.fromarray(metal_img, mode="L").save(tex_dir / "metallic.png")
        Image.fromarray(normal_img, mode="RGB").save(tex_dir / "normal.png")

        write_obj_and_mtl(
            ent_dir / "mesh.obj",
            w_mesh,
            normals=w_nrm,
            uvs=uvs,
            material_name=f"{ent.entity_id}_mat",
            mtl_filename="material.mtl",
            albedo_texture_rel="textures/albedo.png",
            roughness_texture_rel="textures/roughness.png",
            metallic_texture_rel="textures/metallic.png",
            normal_texture_rel="textures/normal.png",
            roughness_scalar=rough_val,
            metallic_scalar=metal_val,
        )
        _write_entity_usda(
            ent_dir / "asset.usda",
            prim_name=ent.entity_id,
            mesh=w_mesh,
            normals=w_nrm,
            uvs=uvs,
            roughness_scalar=rough_val,
            metallic_scalar=metal_val,
        )

        safe_prim = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in ent.entity_id)
        if not safe_prim or safe_prim[0].isdigit():
            safe_prim = f"asset_{safe_prim}"
        scene_refs.append(
            f'    def Xform "{safe_prim}" (\n'
            f'        prepend references = @./{ent_rel_dir}/asset.usda@\n'
            f"    )\n    {{\n    }}"
        )

        asset_entries.append(
            {
                "entity_id": ent.entity_id,
                "entity_kind": ent.entity_kind,
                "geometric_category": ent.geometric_category,
                "semantic_label": ent.semantic_label,
                "submap_id": ent.submap_id,
                "anchor_observation_id": ent.anchor_observation_id,
                "pose_revision": ent.pose_revision,
                "reused_prototype_id": ent.reused_prototype_id,
                "completion_mode": ent.completion_mode,
                "obj_rel": f"{ent_rel_dir}/mesh.obj",
                "mtl_rel": f"{ent_rel_dir}/material.mtl",
                "usda_rel": f"{ent_rel_dir}/asset.usda",
                "pbr_slots": {
                    "albedo": f"{ent_rel_dir}/textures/albedo.png",
                    "roughness": f"{ent_rel_dir}/textures/roughness.png",
                    "metallic": f"{ent_rel_dir}/textures/metallic.png",
                    "normal": f"{ent_rel_dir}/textures/normal.png",
                },
            }
        )

    scene_usda_path = root / "scene.usda"
    scene_usda_content = (
        '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1.0\n    upAxis = "Z"\n)\n\n'
        'def Xform "World"\n{\n' + "\n".join(scene_refs) + "\n}\n"
    )
    scene_usda_path.write_text(scene_usda_content, encoding="utf-8")

    manifest_path = root / "asset_manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "schema": PBR_BUNDLE_SCHEMA,
            "as_of_ns": scene.as_of_ns,
            "pose_revision_cap": scene.pose_revision_cap,
            "scene_usda_rel": "scene.usda",
            "assets": asset_entries,
        },
    )
    return manifest_path


def export_colmap_dataset(
    ledger: CausalMemoryLedger,
    output_dir: str | Path,
    *,
    as_of_ns: int | None = None,
    pose_revision: int | None = None,
    K: np.ndarray | Mapping[str, np.ndarray] | None = None,
    T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None = None,
    convention: str = "robotics_zup",
    width: int = 512,
    height: int = 512,
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
    base_dir: str | Path | None = None,
    copy_images: bool = True,
    depth_stride: int = 8,
    max_points3d: int = 4000,
    points_world: np.ndarray | None = None,
    point_observation_ids: Sequence[str] | None = None,
    point_pose_revisions: Sequence[int] | None = None,
    occlusion_mesh: TriangleMesh | DerivedMeshScene | None = None,
    depth_occlusion_tol_m: float = 0.15,
) -> dict[str, Any]:
    """Export strictly causal-prefix camera poses, intrinsics & 3D points to COLMAP text format.

    COLMAP convention strictly enforced:
    - ``T_world_cam = T_world_obs @ T_body_cam_optical``
    - ``T_cam_world = inv(T_world_cam)`` (``p_cam = R_cw @ p_world + t_cw``)
    - ``qvec = [qw, qx, qy, qz]`` representing ``R_cw`` such that
      ``quaternion_matrix(*qvec) == R_cw`` and camera world origin is ``-R_cw.T @ t_cw``.
    """
    prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
    obs_rows = prefix["observations"]
    visible_obs_ids = {str(r["observation_id"]) for r in obs_rows}
    if points_world is not None and point_observation_ids is None:
        raise ValueError(
            "point_observation_ids is required when points_world is provided to enforce causal prefix filtering"
        )

    out_root = Path(output_dir)
    sparse_dir = out_root / "sparse" / "0"
    images_dir = out_root / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    root_base = Path(base_dir) if base_dir is not None else None
    camera_table: dict[tuple[int, int, float, float, float, float], int] = {}
    cameras_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    ]
    image_records: list[dict[str, Any]] = []
    obs_revs: dict[str, int] = {}
    obs_depth_maps: dict[int, np.ndarray] = {}
    pts3d_xyz: list[np.ndarray] = []
    used_img_names: set[str] = set()
    copied_images_count = 0
    missing_images: list[str] = []
    skipped_no_rgb: list[str] = []

    for row in obs_rows:
        oid = str(row["observation_id"])
        ext_ver = str(row.get("extrinsic_ver", "v1"))
        meta = row.get("metadata") or {}
        T_wo, used_rev = ledger.resolve_observation_world_pose(
            oid, pose_revision=pose_revision, as_of_ns=as_of_ns
        )
        obs_revs[oid] = int(used_rev)

        # Intrinsics
        w_px = int(meta.get("width", width))
        h_px = int(meta.get("height", height))
        if isinstance(K, Mapping):
            obs_K = K[oid] if oid in K else K.get(ext_ver)
        elif K is not None:
            obs_K = K
        elif meta.get("K") is not None:
            obs_K = np.asarray(meta["K"], dtype=np.float64)
        else:
            obs_K = None

        if obs_K is not None:
            Km = np.asarray(obs_K, dtype=np.float64).reshape(3, 3)
            fx, fy, cx, cy = float(Km[0, 0]), float(Km[1, 1]), float(Km[0, 2]), float(Km[1, 2])
        else:
            fx = (0.5 * float(w_px)) / math.tan(math.radians(float(hfov_deg)) * 0.5)
            fy = fx
            cx, cy = 0.5 * float(w_px), 0.5 * float(h_px)

        T_bc = _resolve_obs_optical_extrinsic(
            row,
            T_body_cam_optical=T_body_cam_optical,
            convention=convention,
            camera_height_m=camera_height_m,
            require_explicit_pinhole=True,
        )
        T_wc = T_wo @ T_bc
        T_cw = invert(T_wc)
        R_cw = T_cw[:3, :3]
        t_cw = T_cw[:3, 3]
        qw, qx, qy, qz = _matrix_to_colmap_qvec_wxyz(R_cw)

        # Require usable RGB image (and flat collision-free filename without '/')
        rgb_ref = row.get("rgb_ref")
        if not rgb_ref or not str(rgb_ref).strip():
            skipped_no_rgb.append(oid)
            continue

        safe_oid = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in oid).strip("._") or "obs"
        raw_src_name = Path(str(rgb_ref)).name
        safe_src_name = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in raw_src_name).strip(".") or "img.png"
        suffix = Path(safe_src_name).suffix or ".png"
        if safe_src_name == f"{safe_oid}{suffix}" and safe_src_name not in used_img_names:
            cand_name = safe_src_name
        else:
            cand_name = f"{safe_oid}__{safe_src_name}"
        while cand_name in used_img_names:
            cand_name = f"{len(image_records) + 1}_{cand_name}"

        if copy_images:
            src_img = Path(str(rgb_ref))
            if not src_img.is_absolute() and root_base is not None:
                src_img = root_base / src_img
            if not src_img.is_file():
                missing_images.append(oid)
                continue
            dst_img = images_dir / cand_name
            if src_img.resolve() != dst_img.resolve():
                shutil.copy2(src_img, dst_img)
            copied_images_count += 1

        used_img_names.add(cand_name)
        img_id = len(image_records) + 1

        cam_key = (w_px, h_px, round(fx, 6), round(fy, 6), round(cx, 6), round(cy, 6))
        cam_id = camera_table.get(cam_key)
        if cam_id is None:
            cam_id = len(camera_table) + 1
            camera_table[cam_key] = cam_id
            cameras_lines.append(
                f"{cam_id} PINHOLE {w_px} {h_px} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}"
            )

        image_records.append(
            {
                "image_id": img_id,
                "observation_id": oid,
                "pose_revision": int(used_rev),
                "camera_id": cam_id,
                "qvec_wxyz": (qw, qx, qy, qz),
                "tvec": (float(t_cw[0]), float(t_cw[1]), float(t_cw[2])),
                "R_cw": R_cw,
                "t_cw": t_cw,
                "cam_origin_world": T_wc[:3, 3].copy(),
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "width": w_px,
                "height": h_px,
                "name": cand_name,
            }
        )

        # Optional 3D points backprojected from causal depth PNG
        dref = row.get("depth_16bit_png_ref")
        if dref:
            dpath = Path(str(dref))
            if not dpath.is_absolute() and root_base is not None:
                dpath = root_base / dpath
            if dpath.is_file():
                depth_m = load_depth_16bit_png(
                    dpath, scale_m_per_unit=float(row.get("depth_scale_m_per_unit", 0.001))
                )
                obs_depth_maps[img_id] = depth_m
                Km_obs = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
                pts_w = backproject_depth_16bit_to_points(
                    depth_m,
                    T_wo,
                    K=Km_obs,
                    T_body_cam_optical=T_bc,
                    convention="pinhole_optical",
                    stride=depth_stride,
                )
                if len(pts_w) > 0:
                    pts3d_xyz.append(pts_w)

    if points_world is not None:
        ext_pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        assert point_observation_ids is not None
        if len(point_observation_ids) != len(ext_pts):
            raise ValueError("point_observation_ids must match points_world length")
        if (as_of_ns is not None or pose_revision is not None) and point_pose_revisions is None:
            raise ValueError(
                "point_pose_revisions is required when points_world is exported under as_of_ns or pose_revision constraints"
            )
        keep = np.array([str(oid) in visible_obs_ids for oid in point_observation_ids], dtype=bool)
        if point_pose_revisions is not None:
            if len(point_pose_revisions) != len(ext_pts):
                raise ValueError("point_pose_revisions must match points_world length")
            keep &= np.array(
                [
                    (str(oid) in obs_revs) and (int(pr) == obs_revs[str(oid)])
                    for oid, pr in zip(point_observation_ids, point_pose_revisions)
                ],
                dtype=bool,
            )
        ext_pts = ext_pts[keep]
        if len(ext_pts) > 0:
            pts3d_xyz.append(ext_pts)

    # Deduplicate / cap sparse 3D points and synthesize visibility-checked 2D-3D tracks
    if pts3d_xyz:
        all_pts = np.vstack(pts3d_xyz)
        if len(all_pts) > max_points3d:
            step = max(1, len(all_pts) // int(max_points3d))
            all_pts = all_pts[::step][:max_points3d]
    else:
        all_pts = np.empty((0, 3), dtype=np.float64)

    occ_mesh_obj: TriangleMesh | None = None
    if isinstance(occlusion_mesh, DerivedMeshScene):
        if as_of_ns is not None and (
            occlusion_mesh.as_of_ns is None or int(occlusion_mesh.as_of_ns) > int(as_of_ns)
        ):
            raise ValueError(
                f"occlusion_mesh as_of_ns={occlusion_mesh.as_of_ns} exceeds export cutoff as_of_ns={as_of_ns}"
            )
        if pose_revision is not None and (
            occlusion_mesh.pose_revision_cap is None
            or int(occlusion_mesh.pose_revision_cap) > int(pose_revision)
        ):
            raise ValueError(
                f"occlusion_mesh pose_revision_cap={occlusion_mesh.pose_revision_cap} exceeds export cap {pose_revision}"
            )
        for ent in occlusion_mesh.entities:
            if ent.anchor_observation_id not in visible_obs_ids:
                raise ValueError(
                    f"occlusion_mesh entity {ent.entity_id!r} references future anchor {ent.anchor_observation_id!r}"
                )
            if ent.anchor_observation_id in obs_revs and ent.pose_revision > obs_revs[ent.anchor_observation_id]:
                raise ValueError(
                    f"occlusion_mesh entity {ent.entity_id!r} pose_revision={ent.pose_revision} > resolved {obs_revs[ent.anchor_observation_id]}"
                )
        occ_mesh_obj = occlusion_mesh.to_combined_world_mesh()
    elif isinstance(occlusion_mesh, TriangleMesh):
        occ_mesh_obj = occlusion_mesh

    img_points2d: dict[int, list[tuple[float, float, int]]] = {r["image_id"]: [] for r in image_records}
    point_tracks: list[list[tuple[int, int]]] = [[] for _ in range(len(all_pts))]
    occ_tol = float(depth_occlusion_tol_m)

    if len(all_pts) > 0:
        for rec in image_records:
            iid = rec["image_id"]
            p_cam = all_pts @ rec["R_cw"].T + rec["t_cw"][None, :]
            zc = p_cam[:, 2]
            u = rec["fx"] * (p_cam[:, 0] / np.maximum(zc, 1e-9)) + rec["cx"]
            v = rec["fy"] * (p_cam[:, 1] / np.maximum(zc, 1e-9)) + rec["cy"]
            vis = (
                (zc > 0.15)
                & (u >= 0.0)
                & (u < float(rec["width"]))
                & (v >= 0.0)
                & (v < float(rec["height"]))
            )
            cand_indices = np.where(vis)[0]
            if len(cand_indices) == 0:
                continue

            # 1. Depth-map occlusion check when causal depth frame is available
            dmap = obs_depth_maps.get(iid)
            if dmap is not None:
                dh, dw = dmap.shape[:2]
                iu = np.clip(np.round(u[cand_indices]).astype(np.int32), 0, dw - 1)
                iv = np.clip(np.round(v[cand_indices]).astype(np.int32), 0, dh - 1)
                d_meas = dmap[iv, iu]
                unoccluded_d = (~np.isfinite(d_meas)) | (d_meas <= 0.05) | (zc[cand_indices] <= d_meas + occ_tol)
                cand_indices = cand_indices[unoccluded_d]
                if len(cand_indices) == 0:
                    continue

            # 2. Geometric mesh raycast occlusion check when occlusion_mesh is provided
            if occ_mesh_obj is not None and occ_mesh_obj.num_faces > 0:
                cam_o = rec["cam_origin_world"]
                deltas = all_pts[cand_indices] - cam_o[None, :]
                dists = np.linalg.norm(deltas, axis=1)
                valid_ray = dists > occ_tol + 0.10
                if np.any(valid_ray):
                    r_idx = cand_indices[valid_ray]
                    r_dirs = deltas[valid_ray] / dists[valid_ray][:, None]
                    r_orig = np.tile(cam_o, (len(r_idx), 1))
                    hit_occ, _ = raycast_triangles_moller_trumbore(
                        r_orig,
                        r_dirs,
                        occ_mesh_obj.vertices,
                        occ_mesh_obj.faces,
                        min_t=0.05,
                        max_t=np.maximum(0.06, dists[valid_ray] - occ_tol),
                    )
                    keep_occ = np.ones(len(cand_indices), dtype=bool)
                    keep_occ[valid_ray] = ~hit_occ
                    cand_indices = cand_indices[keep_occ]
                    if len(cand_indices) == 0:
                        continue

            # 3. Per-pixel Z-buffer deduplication to prevent background bleed-through
            pixel_min_z: dict[tuple[int, int], float] = {}
            pix_keys: list[tuple[int, int]] = []
            for pt_idx in cand_indices.tolist():
                pk = (int(round(float(u[pt_idx]))), int(round(float(v[pt_idx]))))
                pix_keys.append(pk)
                zv = float(zc[pt_idx])
                prev_z = pixel_min_z.get(pk)
                if prev_z is None or zv < prev_z:
                    pixel_min_z[pk] = zv

            for pt_idx, pk in zip(cand_indices.tolist(), pix_keys):
                if float(zc[pt_idx]) > pixel_min_z[pk] + occ_tol:
                    continue
                p2d_idx = len(img_points2d[iid])
                p3d_id = pt_idx + 1
                img_points2d[iid].append((float(u[pt_idx]), float(v[pt_idx]), p3d_id))
                point_tracks[pt_idx].append((iid, p2d_idx))

    images_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for rec in image_records:
        qw, qx, qy, qz = rec["qvec_wxyz"]
        tx, ty, tz = rec["tvec"]
        images_lines.append(
            f"{rec['image_id']} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{tx:.8f} {ty:.8f} {tz:.8f} {rec['camera_id']} {rec['name']}"
        )
        p2d_tokens = [f"{x:.3f} {y:.3f} {pid}" for x, y, pid in img_points2d[rec["image_id"]]]
        images_lines.append(" ".join(p2d_tokens))

    points3d_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    for pt_idx in range(len(all_pts)):
        x, y, z = all_pts[pt_idx]
        trk = " ".join(f"{iid} {pidx}" for iid, pidx in point_tracks[pt_idx])
        line = f"{pt_idx + 1} {x:.6f} {y:.6f} {z:.6f} 165 165 165 0.0"
        if trk:
            line = f"{line} {trk}"
        points3d_lines.append(line)

    (sparse_dir / "cameras.txt").write_text("\n".join(cameras_lines) + "\n", encoding="utf-8")
    (sparse_dir / "images.txt").write_text("\n".join(images_lines) + "\n", encoding="utf-8")
    (sparse_dir / "points3D.txt").write_text("\n".join(points3d_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema": COLMAP_MANIFEST_SCHEMA,
        "as_of_ns": as_of_ns,
        "pose_revision_cap": pose_revision,
        "camera_pose_convention": "T_cw_qvec_wxyz",
        "num_cameras": len(camera_table),
        "num_images": len(image_records),
        "num_points3d": int(len(all_pts)),
        "copied_images_count": copied_images_count,
        "missing_images": missing_images,
        "skipped_no_rgb": skipped_no_rgb,
        "sparse_dir_rel": "sparse/0",
        "images_dir_rel": "images",
    }
    atomic_write_json(out_root / "colmap_manifest.json", manifest)
    return manifest


class TwoDGSComparisonRunner:
    """Offline serial 2DGS / PGSR runner & mesh-vs-GS comparison wrapper."""

    def __init__(
        self,
        *,
        backend: str = "2dgs",
        vram_budget_gb: float = 16.0,
        serial_only: bool = True,
        repo_dir: str | Path | None = None,
        python_executable: str = "python3",
        iterations: int = 7000,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        if backend not in ("2dgs", "pgsr"):
            raise ValueError(f"unsupported backend {backend!r}; expected '2dgs' or 'pgsr'")
        budget = float(vram_budget_gb)
        if not math.isfinite(budget) or budget <= 0.0 or budget > TWODGS_VRAM_BUDGET_LIMIT_GB:
            raise ValueError(
                f"vram_budget_gb must be in (0, {TWODGS_VRAM_BUDGET_LIMIT_GB}], got {vram_budget_gb}"
            )
        if not serial_only:
            raise ValueError("TwoDGSComparisonRunner requires serial_only=True")
        self.backend = backend
        self.vram_budget_gb = budget
        self.serial_only = True
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.python_executable = str(python_executable)
        self.iterations = int(iterations)
        self._subprocess_runner = subprocess_runner or subprocess.run

    def execution_protocol(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "vram_budget_gb": self.vram_budget_gb,
            "vram_limit_gb": TWODGS_VRAM_BUDGET_LIMIT_GB,
            "serial_only": self.serial_only,
            "forbid_concurrent_gpu_jobs": ["online_sim", "hunyuan3d"],
        }

    def build_command(
        self,
        *,
        colmap_dir: str | Path,
        output_dir: str | Path,
    ) -> list[str]:
        train_script = "train.py"
        if self.repo_dir is not None:
            train_script = str(self.repo_dir / "train.py")
        cmd = [
            self.python_executable,
            train_script,
            "-s",
            str(colmap_dir),
            "-m",
            str(output_dir),
            "--iterations",
            str(self.iterations),
        ]
        if self.backend == "2dgs":
            cmd.append("--depth_ratio")
            cmd.append("0")
        elif self.backend == "pgsr":
            cmd.extend(["--max_abs_split_points", "0"])
        return cmd

    def run(
        self,
        *,
        colmap_dir: str | Path,
        output_dir: str | Path,
        dry_run: bool = True,
        timeout_s: float = 1800.0,
    ) -> dict[str, Any]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command(colmap_dir=colmap_dir, output_dir=out_path)
        if dry_run:
            return {
                "status": "planned_dry_run",
                "command": cmd,
                "protocol": self.execution_protocol(),
                "colmap_dir": str(colmap_dir),
                "output_dir": str(out_path),
            }
        with _GPU_SERIAL_LOCK:
            for stale_name in ("results.json", "metrics.json"):
                stale_file = out_path / stale_name
                if stale_file.is_file():
                    stale_file.unlink()
            t0 = time.perf_counter()
            proc = self._subprocess_runner(
                cmd, check=True, timeout=float(timeout_s), capture_output=True, text=True
            )
            elapsed_s = round(time.perf_counter() - t0, 4)
        metrics = self.load_metrics(out_path)
        return {
            "status": "completed",
            "command": cmd,
            "protocol": self.execution_protocol(),
            "elapsed_s": elapsed_s,
            "returncode": int(getattr(proc, "returncode", 0)),
            "metrics": metrics,
        }

    def load_metrics(self, output_dir: str | Path) -> dict[str, Any]:
        out_path = Path(output_dir)
        for fname in ("results.json", "metrics.json"):
            cand = out_path / fname
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                return dict(data)
        return {}

    def compare_with_mesh_reconstruction(
        self,
        *,
        mesh_eval: OfflineReconEvalReport,
        gs_output_dir: str | Path,
        gs_mesh: TriangleMesh | None = None,
        gt_mesh: TriangleMesh | None = None,
        free_space_rays: Sequence[FreeSpaceRay] = (),
        evaluator: OfflineReconEvaluator | None = None,
    ) -> dict[str, Any]:
        gs_metrics = self.load_metrics(gs_output_dir)
        gs_geom_report: dict[str, Any] | None = None
        if gs_mesh is not None and gt_mesh is not None:
            ev = evaluator or OfflineReconEvaluator()
            gs_geom_report = ev.evaluate(
                pred_mesh=gs_mesh,
                gt_mesh=gt_mesh,
                free_space_rays=free_space_rays,
            ).to_dict()
        return {
            "protocol": self.execution_protocol(),
            "connected_mesh_eval": mesh_eval.to_dict(),
            "gs_appearance_metrics": gs_metrics,
            "gs_geometry_eval": gs_geom_report,
        }


# ---------------------------------------------------------------------------
# 4. End-to-End Smoke / Offline Pipeline Helper
# ---------------------------------------------------------------------------


def _make_box_mesh(
    center: tuple[float, float, float],
    extent: tuple[float, float, float],
    *,
    yaw_rad: float = 0.0,
    color: tuple[int, int, int] = (140, 100, 70),
) -> TriangleMesh:
    hx, hy, hz = 0.5 * extent[0], 0.5 * extent[1], 0.5 * extent[2]
    local_v = np.array(
        [
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    verts = local_v @ _rot_z(yaw_rad).T + np.asarray(center, dtype=np.float64)[None, :]
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [1, 2, 6], [1, 6, 5],
            [3, 0, 4], [3, 4, 7],
        ],
        dtype=np.int32,
    )
    cols = np.tile(np.asarray(color, dtype=np.uint8), (8, 1))
    return TriangleMesh(vertices=verts, faces=faces, colors_rgb=cols)


def run_offline_recon_smoke(output_dir: str | Path) -> dict[str, Any]:
    """Run an end-to-end pure-CPU synthetic offline reconstruction & asset smoke benchmark."""
    from .causal_memory import ImmutableObservation, InstanceObservationLink

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    def _se3(xyz: tuple[float, float, float], yaw: float = 0.0) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = _rot_z(yaw)
        T[:3, 3] = list(xyz)
        return T

    # 1. Held-out GT objects (never passed to reconstruction, completion, or alignment!)
    gt_chair_1 = _make_box_mesh((2.6, 0.0, 0.45), (0.60, 0.55, 0.90), yaw_rad=0.15, color=(150, 95, 60))
    gt_chair_2 = _make_box_mesh((2.6, 1.4, 0.45), (0.60, 0.55, 0.90), yaw_rad=0.15, color=(150, 95, 60))

    # Simulate physical first-hit LiDAR/depth scans from two camera viewpoints (GT never passed to recon!)
    def _simulate_sensor_scan(
        gt_mesh: TriangleMesh, cam_origin: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[FreeSpaceRay]]:
        center = 0.5 * (gt_mesh.vertices.min(axis=0) + gt_mesh.vertices.max(axis=0))
        dirs_list: list[np.ndarray] = []
        for dy in np.linspace(-0.75, 0.75, 14):
            for dz in np.linspace(-0.75, 0.45, 12):
                d = (center - cam_origin) + np.array([0.0, dy, dz], dtype=np.float64)
                dirs_list.append(d / max(1e-9, float(np.linalg.norm(d))))
        dirs_arr = np.vstack(dirs_list)
        orig_arr = np.tile(cam_origin, (len(dirs_arr), 1))
        hit_m, hit_t = raycast_triangles_moller_trumbore(
            orig_arr, dirs_arr, gt_mesh.vertices, gt_mesh.faces, min_t=0.10, max_t=5.0
        )
        hit_pts = orig_arr[hit_m] + hit_t[hit_m, None] * dirs_arr[hit_m]
        hit_nrm = np.divide(
            orig_arr[hit_m] - hit_pts,
            np.maximum(np.linalg.norm(orig_arr[hit_m] - hit_pts, axis=1, keepdims=True), 1e-9),
        )
        scan_rays = [
            FreeSpaceRay(tuple(cam_origin.tolist()), tuple(p.tolist()), surface_margin_m=0.04)
            for p in hit_pts[::2]
        ]
        for miss_idx in np.where(~hit_m)[0][::4]:
            miss_end = cam_origin + 4.0 * dirs_arr[miss_idx]
            scan_rays.append(
                FreeSpaceRay(tuple(cam_origin.tolist()), tuple(miss_end.tolist()), surface_margin_m=0.05)
            )
        return hit_pts, hit_nrm, scan_rays

    cam1_origin = np.array([0.5, -0.5, 0.88], dtype=np.float64)
    cam2_origin = np.array([0.5, 0.9, 0.88], dtype=np.float64)
    q1, n1, rays1 = _simulate_sensor_scan(gt_chair_1, cam1_origin)
    q2, n2, rays2 = _simulate_sensor_scan(gt_chair_2, cam2_origin)

    # Observed measurement priors derived strictly from partial scans q1/q2 (zero GT leakage)
    q1_span, _ = _compute_obb_xy(q1)
    q2_span, _ = _compute_obb_xy(q2)
    obs_ext_1 = (
        max(0.30, round(float(q1_span[0]), 3)),
        max(0.30, round(float(q1_span[1]), 3)),
        max(0.30, round(float(q1_span[2]), 3)),
    )
    obs_ext_2 = (
        max(0.30, round(float(q2_span[0]), 3)),
        max(0.30, round(float(q2_span[1]), 3)),
        max(0.30, round(float(q2_span[2]), 3)),
    )
    q1_center = q1.mean(axis=0)
    q2_center = q2.mean(axis=0)

    # 2. CausalMemoryLedger with pre-loop rev=0 and post-loop rev=1
    ledger = CausalMemoryLedger()
    ledger.publish_submap_pose("sm_A", 0, _se3((0.15, -0.08, 0.0), 0.05), published_ns=0, source="odom")
    ledger.publish_submap_pose("sm_A", 1, _se3((0.0, 0.0, 0.0), 0.0), published_ns=250, source="slam_loop")

    obs1 = ImmutableObservation(
        observation_id="obs_1",
        timestamp_ns=100,
        frame_id="cam:1",
        submap_id="sm_A",
        rgb_ref="frames/obs_1.png",
        T_submap_obs=_se3((0.5, 0.0, 0.0), 0.0),
    )
    obs2 = ImmutableObservation(
        observation_id="obs_2",
        timestamp_ns=200,
        frame_id="cam:2",
        submap_id="sm_A",
        rgb_ref="frames/obs_2.png",
        T_submap_obs=_se3((0.5, 1.4, 0.0), 0.0),
    )
    obs_future = ImmutableObservation(
        observation_id="obs_future",
        timestamp_ns=500,
        frame_id="cam:3",
        submap_id="sm_A",
        rgb_ref="frames/obs_future.png",
        T_submap_obs=_se3((5.0, 0.0, 0.0), 0.0),
    )
    for ob in (obs1, obs2, obs_future):
        ledger.record_observation(ob)

    feat_chair = [0.82, 0.45, 0.30, 0.18]
    k1, _ = ledger.attach_appearance_embedding(
        "obs_1", "cam:1", "siglip-v1", feat_chair, produced_ns=120, crop_id="c1", source_label="chair"
    )
    k2, _ = ledger.attach_appearance_embedding(
        "obs_2", "cam:2", "siglip-v1", feat_chair, produced_ns=220, crop_id="c2", source_label="chair"
    )
    # Local centers expressed strictly in each observation's own local frame (obs_2 is at Y=1.4 -> local Y≈0.0)
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_1",
            instance_id="chair_1",
            observation_id="obs_1",
            frame_id="cam:1",
            timestamp_ns=100,
            learned_ns=130,
            local_center_xyz=(float(q1_center[0] - 0.5), float(q1_center[1] - 0.0), float(q1_center[2])),
            local_extent_xyz=obs_ext_1,
            label="chair",
            confidence=0.92,
            feature_model_ver="siglip-v1",
            appearance_key=k1,
        )
    )
    ledger.attach_instance_observation(
        InstanceObservationLink(
            link_id="lnk_2",
            instance_id="chair_2",
            observation_id="obs_2",
            frame_id="cam:2",
            timestamp_ns=200,
            learned_ns=230,
            local_center_xyz=(float(q2_center[0] - 0.5), float(q2_center[1] - 1.4), float(q2_center[2])),
            local_extent_xyz=obs_ext_2,
            label="chair",
            confidence=0.90,
            feature_model_ver="siglip-v1",
            appearance_key=k2,
        )
    )

    # Build HybridSceneStore at rev=1 world frame + synthetic floor
    fx_pts = np.vstack([q1, q2])
    floor_g = np.meshgrid(np.linspace(0.0, 4.0, 14), np.linspace(-1.0, 2.5, 14))
    floor_pts = np.column_stack([floor_g[0].ravel(), floor_g[1].ravel(), np.zeros(floor_g[0].size)])
    floor_nrm = np.tile(np.array([0.0, 0.0, 1.0]), (len(floor_pts), 1))
    q_nrm = np.vstack([n1, n2])
    all_scan_pts = np.vstack([floor_pts, fx_pts])
    all_scan_nrm = np.vstack([floor_nrm, q_nrm])
    obs_ids = ["obs_1"] * len(floor_pts) + ["obs_1"] * len(q1) + ["obs_2"] * len(q2)
    sub_ids = ["sm_A"] * len(all_scan_pts)

    T_o1_rev1, _ = ledger.resolve_observation_world_pose("obs_1", pose_revision=1)
    T_o2_rev1, _ = ledger.resolve_observation_world_pose("obs_2", pose_revision=1)
    store = HybridSceneStore.build_from_point_observations(
        points_world=all_scan_pts,
        observation_ids=obs_ids,
        submap_ids=sub_ids,
        obs_poses_world={"obs_1": T_o1_rev1, "obs_2": T_o2_rev1},
        normals_world=all_scan_nrm,
        pose_revision=1,
        config=ObjectMeshConfig(cloud_voxel_m=0.05, min_cluster_points=12, mesh_voxel_m=0.05),
    )

    # Stage 1: Causal derivation (check rev=0 vs rev=1 O(1) reprojection & future exclusion)
    t_der0 = time.perf_counter()
    derived_rev0 = derive_connected_meshes_from_memory(
        ledger, store, as_of_ns=240, pose_revision=0
    )
    derived_rev1 = derive_connected_meshes_from_memory(
        ledger, store, as_of_ns=300, pose_revision=1
    )
    reproj_count_before = derived_rev0.voxel_rebuild_count
    derived_rev0.reproject_from_ledger(ledger, as_of_ns=300, pose_revision=1)
    timings["derive_s"] = round(time.perf_counter() - t_der0, 6)

    # Physical first-hit free-space rays from sensor simulator
    rays: list[FreeSpaceRay] = [*rays1, *rays2]

    # Stage 2: Prototype library deduplication + Hunyuan3D completion + Gravity-locked alignment
    t_comp0 = time.perf_counter()
    proto_lib = ObjectPrototypeLibrary()
    backend = Hunyuan3DCompletionBackend(mode="cpu_fallback", vram_budget_gb=12.0, serial_only=True)
    aligner = GravityLockedSurfaceAligner(max_iter=160)

    obj_entities = sorted(derived_rev1.object_entities(), key=lambda e: e.center_world_xyz[1])
    comp_res = backend.complete(
        observed_points_world=q1,
        expected_extent_lwh_m=obs_ext_1,
        camera_origin_world=cam1_origin,
    )
    proto_lib.register_prototype(
        prototype_id="proto_chair_001",
        label="chair",
        feature_vector=feat_chair,
        extent_lwh_m=comp_res.estimated_extent_lwh_m,
        mesh=comp_res.canonical_mesh,
        completion_backend=comp_res.backend_name,
        source_observation_id="obs_1",
    )
    # Second instance matches and reuses prototype strictly from observed extent/feature!
    match_2 = proto_lib.match_prototype(
        feature_vector=feat_chair,
        extent_lwh_m=obs_ext_2,
        label="chair",
    )
    timings["complete_s"] = round(time.perf_counter() - t_comp0, 6)

    # Shared initial perturbed state evaluated before alignment AND passed directly to aligner
    init_scale = (1.45, 1.45, 1.25)
    init_center_1 = (2.15, 0.0, 0.45)
    init_yaw_1 = 0.0
    unaligned_mesh_1 = TriangleMesh(
        vertices=(
            comp_res.canonical_mesh.vertices * np.asarray(init_scale, dtype=np.float64)[None, :]
            + np.asarray(init_center_1, dtype=np.float64)[None, :]
        ),
        faces=comp_res.canonical_mesh.faces,
        colors_rgb=comp_res.canonical_mesh.colors_rgb,
    )

    t_align0 = time.perf_counter()
    align_1 = aligner.align(
        canonical_mesh=comp_res.canonical_mesh,
        measured_points_world=q1,
        free_space_rays=rays,
        init_center_world=init_center_1,
        init_yaw_rad=init_yaw_1,
        init_scale_xyz=init_scale,
    )
    if len(obj_entities) >= 1:
        derived_rev1.apply_world_mesh_completion(
            obj_entities[0].entity_id,
            align_1.aligned_mesh,
            completion_mode=comp_res.backend_name,
        )
    if match_2 is not None and len(obj_entities) >= 2:
        inst_2_canon = proto_lib.instantiate_prototype(
            match_2.prototype.prototype_id, target_extent_lwh_m=obs_ext_2
        )
        align_2 = aligner.align(
            canonical_mesh=inst_2_canon,
            measured_points_world=q2,
            free_space_rays=rays,
            init_center_world=(float(q2_center[0]), float(q2_center[1]), float(q2_center[2])),
            init_yaw_rad=0.0,
        )
        derived_rev1.apply_world_mesh_completion(
            obj_entities[1].entity_id,
            align_2.aligned_mesh,
            reused_prototype_id=match_2.prototype.prototype_id,
            completion_mode="prototype_reuse",
        )
    timings["align_s"] = round(time.perf_counter() - t_align0, 6)

    # Stage 3: Export PBR bundle (with completed & prototype-reused entities!) & COLMAP + 2DGS plan
    t_pbr0 = time.perf_counter()
    pbr_manifest = export_pbr_asset_bundle(derived_rev1, out_root / "pbr_bundle")
    timings["export_pbr_s"] = round(time.perf_counter() - t_pbr0, 6)

    t_col0 = time.perf_counter()
    colmap_manifest = export_colmap_dataset(
        ledger,
        out_root / "colmap_dataset",
        as_of_ns=300,
        pose_revision=1,
        copy_images=False,
        occlusion_mesh=derived_rev1,
    )
    gs_runner = TwoDGSComparisonRunner(backend="2dgs", vram_budget_gb=16.0, serial_only=True)
    gs_plan = gs_runner.run(
        colmap_dir=out_root / "colmap_dataset",
        output_dir=out_root / "2dgs_out",
        dry_run=True,
    )
    timings["export_colmap_s"] = round(time.perf_counter() - t_col0, 6)

    # Stage 4: Evaluate unaligned vs aligned against held-out GT chair_1
    evaluator = OfflineReconEvaluator(voxel_size_m=0.05, chamfer_samples=4000, f_score_tau_m=0.06, seed=0)
    eval_before = evaluator.evaluate(
        pred_mesh=unaligned_mesh_1,
        gt_mesh=gt_chair_1,
        free_space_rays=rays,
        raw_points_count=len(q1),
    )
    eval_after = evaluator.evaluate(
        pred_mesh=align_1.aligned_mesh,
        gt_mesh=gt_chair_1,
        free_space_rays=rays,
        raw_points_count=len(q1),
        stage_timings_s=timings,
    )

    report = {
        "schema": OFFLINE_RECON_MANIFEST_SCHEMA,
        "derived_rev0_entities": len(derived_rev0.entities),
        "derived_rev1_entities": len(derived_rev1.entities),
        "o1_reprojection_voxel_rebuilds": derived_rev0.voxel_rebuild_count - reproj_count_before,
        "future_observation_excluded": "obs_future" not in derived_rev1.anchor_poses_world,
        "prototype_reused_id": match_2.prototype.prototype_id if match_2 is not None else None,
        "hunyuan3d_calls": backend.call_count,
        "alignment": {
            "translation_xyz": align_1.translation_xyz,
            "yaw_rad": align_1.yaw_rad,
            "scale_xyz": align_1.scale_xyz,
            "initial_loss": align_1.initial_loss,
            "final_loss": align_1.final_loss,
        },
        "eval_before_alignment": eval_before.to_dict(),
        "eval_after_alignment": eval_after.to_dict(),
        "chamfer_improved": eval_after.chamfer.chamfer_l1_mean_m < eval_before.chamfer.chamfer_l1_mean_m,
        "intrusion_improved": eval_after.free_space.free_space_intrusion_rate < eval_before.free_space.free_space_intrusion_rate,
        "pbr_manifest_rel": str(pbr_manifest.relative_to(out_root)),
        "colmap_manifest": colmap_manifest,
        "twodgs_plan": gs_plan,
    }
    atomic_write_json(out_root / "smoke_eval_report.json", report)
    return report
